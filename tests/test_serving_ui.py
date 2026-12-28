"""The static UI: served by the app, no unsafe DOM sinks, no external requests, and the
SSE parser (run with node when it is installed; skipped otherwise)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from paperpilot.serving.app import UI_DIR, create_app
from serving_fakes import make_service, make_settings

UI_FILES = ["index.html", "app.js", "sse.js", "style.css"]
JS_FILES = ["app.js", "sse.js"]


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    settings = make_settings(tmp_path, serve_api_key=None, serve_log_dir=None)
    return TestClient(create_app(settings, make_service(settings)))


def test_ui_files_exist() -> None:
    for name in UI_FILES:
        assert (UI_DIR / name).is_file(), name


def test_root_serves_the_page(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "PaperPilot" in resp.text
    assert 'src="app.js"' in resp.text and 'href="style.css"' in resp.text


@pytest.mark.parametrize(
    ("path", "kind"),
    [("/app.js", "javascript"), ("/sse.js", "javascript"), ("/style.css", "text/css")],
)
def test_assets_are_served(client: TestClient, path: str, kind: str) -> None:
    resp = client.get(path)
    assert resp.status_code == 200
    assert kind in resp.headers["content-type"]


def test_api_routes_still_win(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/v1/models").status_code == 200


@pytest.mark.parametrize("name", JS_FILES)
def test_js_has_no_unsafe_sinks(name: str) -> None:
    source = (UI_DIR / name).read_text()
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "eval(", "document.write"):
        assert sink not in source, f"{name} uses {sink}"
    assert "new Function" not in source
    assert "localStorage" not in source and "sessionStorage" not in source  # API key: memory only


@pytest.mark.parametrize("name", UI_FILES)
def test_no_external_requests(name: str) -> None:
    source = (UI_DIR / name).read_text()
    # the only absolute URL allowed is the arXiv prefix the UI checks passage links against
    urls = set(re.findall(r"(?:https?:)?//[A-Za-z0-9.-]+\.[A-Za-z]{2,}[^\s\"'`)]*", source))
    assert urls <= {"https://arxiv.org/"}, urls
    assert "@import" not in source


def test_page_shows_no_headline_metrics() -> None:
    html = (UI_DIR / "index.html").read_text()
    assert "%" not in re.sub(r"<[^>]+>", "", html)
    assert "can be wrong" in html


SSE_SCRIPT = """
const { createSSEParser } = require(process.argv[1]);
const out = [];
const p = createSSEParser((name, data) => out.push([name, data]));
const chunks = JSON.parse(process.argv[2]);
for (const c of chunks) p.push(c);
p.end();
process.stdout.write(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_sse_parser_with_node() -> None:
    chunks = [
        ": ping\n\n",
        'event: meta\ndata: {"a"',
        ": 1}\n\nevent: token\r",
        '\ndata: {"text": "x"}\r\n\r\n',
        "data: line1\ndata: line2\n\n",
        "event: answer\ndata: tail",
    ]
    result = subprocess.run(
        ["node", "-e", SSE_SCRIPT, str(UI_DIR / "sse.js"), json.dumps(chunks)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert json.loads(result.stdout) == [
        ["meta", '{"a": 1}'],
        ["token", '{"text": "x"}'],
        ["message", "line1\nline2"],
        ["answer", "tail"],
    ]


def test_papers_request_sends_the_key() -> None:
    source = (UI_DIR / "app.js").read_text()
    call = source[source.index("fetch(`v1/papers") :][:200]
    assert "headers: headers(" in call  # X-API-Key from memory, when set
