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


# ---------- Part 9: public search, key from the fragment, query-log notice ----------


def test_public_search_app_serves_the_log_notice(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, serve_log_dir=None, serve_public_search=True)
    c = TestClient(create_app(settings, make_service(settings)))
    assert c.get("/v1/models").json()["public_search"] is True
    html = c.get("/").text
    notice = html[html.index('id="log-notice"') :][:400]
    assert "hidden" in notice  # shown by app.js only when /v1/models says public_search
    assert "query text only" in notice
    assert "never your IP address, API key or the answer text" in notice


def test_ui_shows_the_notice_and_skips_the_key_for_search_when_public() -> None:
    source = (UI_DIR / "app.js").read_text()
    assert '$("log-notice").hidden = info.public_search !== true' in source
    call = source[source.index('fetch("v1/search"') :][:200]
    assert "headers: headers(" in call  # the key only when one is set; none for public search
    ask = source[source.index("async function ask(") :][:400]
    assert "state.models.public_search === true" in ask and "promptForKey(" in ask


def test_key_from_the_fragment_is_removed_and_kept_in_memory() -> None:
    source = (UI_DIR / "app.js").read_text()
    body = source[source.index("function keyFromFragment") :][:800]
    assert "window.location.hash" in body
    assert "history.replaceState(" in body
    assert "window.location.pathname + window.location.search" in body  # no fragment kept
    assert "state.apiKey = key" in body
    assert "keyFromFragment();" in source
    # the key goes only into the X-API-Key header: never a query string, the page or a log
    assert re.search(r"[?&]key=", source) is None
    assert "console." not in source
    assert ".value = state.apiKey" not in source and "textContent = key" not in source


@pytest.mark.parametrize(
    "code", ["rate_limited", "answer_budget_exhausted", "llm_budget_exhausted", "unauthorized"]
)
def test_ui_has_a_friendly_message_for(code: str) -> None:
    source = (UI_DIR / "app.js").read_text()
    assert f'code === "{code}"' in source


def test_ui_shows_retry_after() -> None:
    source = (UI_DIR / "app.js").read_text()
    assert 'resp.headers.get("Retry-After")' in source
    assert "Search still works" in source  # answers paused, search stays usable


def test_key_link_pasted_into_an_open_tab_is_read() -> None:
    source = (UI_DIR / "app.js").read_text()
    # same function as on page load: key into memory, fragment stripped
    assert 'window.addEventListener("hashchange", keyFromFragment);' in source


# ---------- Part 9: restyle (theme toggle, panels revealed on the first question) ----------


def test_theme_toggle_button_has_a_label() -> None:
    html = (UI_DIR / "index.html").read_text()
    button = re.search(r'<button[^>]*id="theme-toggle"[^>]*>.*?</button>', html, re.DOTALL)
    assert button is not None
    assert re.search(r'aria-label="[^"]+"', button.group(0))
    assert 'class="theme-label"' in button.group(0)


def test_theme_is_kept_in_memory_only() -> None:
    source = (UI_DIR / "app.js").read_text()
    theme = source[source.index("(function theme()") :]
    assert "prefers-color-scheme: light" in theme
    assert "root.dataset.theme =" in theme and 'setAttribute("aria-label"' in theme
    for store in ("localStorage", "sessionStorage", "document.cookie", "indexedDB"):
        assert store not in theme


@pytest.mark.parametrize("status", ["Retrieving passages...", "Searching..."])
def test_asking_or_searching_reveals_the_result_panels(status: str) -> None:
    source = (UI_DIR / "app.js").read_text()
    assert re.search(
        r'document\.body\.dataset\.asked = "1";\s*setStatus\("' + re.escape(status), source
    )
    assert "body:not([data-asked])" in (UI_DIR / "style.css").read_text()


def test_stylesheet_loads_nothing() -> None:
    css = (UI_DIR / "style.css").read_text()
    for token in ("url(", "@import", "http", "data:"):
        assert token not in css, token


def test_page_keeps_the_csp_and_has_no_inline_styles() -> None:
    html = (UI_DIR / "index.html").read_text()
    assert "default-src 'self'" in html
    assert "<style" not in html and " style=" not in html


def test_optional_inputs_have_placeholders() -> None:
    html = (UI_DIR / "index.html").read_text()
    for field, text in (
        ("paper-search", "Optional filter, e.g. LoRA"),
        ("api-key", "Enter X-API-Key"),
    ):
        tag = re.search(rf'<input[^>]*id="{field}"[^>]*>', html)
        assert tag is not None and f'placeholder="{text}"' in tag.group(0)


@pytest.mark.parametrize(("box", "role"), [("error", "alert"), ("warning", "status")])
def test_messages_are_in_the_question_card(box: str, role: str) -> None:
    # the Answer panel is hidden until the first question, so messages must not live there
    html = (UI_DIR / "index.html").read_text()
    form = html[html.index('<form id="ask-form"') : html.index("</form>")]
    tag = re.search(rf'<div[^>]*id="{box}"[^>]*>', form)
    assert tag is not None and f'role="{role}"' in tag.group(0)
    assert html.count(f'id="{box}"') == 1


def test_answer_panel_keeps_its_own_status() -> None:
    html = (UI_DIR / "index.html").read_text()
    answer = html[html.index('id="answer-heading"') : html.index('id="passages-heading"')]
    assert 'id="status" class="status" role="status"' in answer


def test_startup_and_input_problems_use_the_question_card() -> None:
    source = (UI_DIR / "app.js").read_text()
    assert 'showWarning("Warning: the LLM was not reachable' in source
    assert 'showError("Type a question first.")' in source
    load = source[source.index("async function loadModels") :][:500]
    assert load.count("showError(") == 2
    prompt = source[source.index("function promptForKey") :][:100]
    assert "showError(text)" in prompt
