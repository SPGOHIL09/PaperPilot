"""The static UI: served by the app, no unsafe DOM sinks, no external requests, and the
SSE parser (run with node when it is installed; skipped otherwise)."""

# ruff: noqa: RUF001  (math symbols in the expected formulas)

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from paperpilot.serving.app import UI_DIR, create_app
from serving_fakes import make_service, make_settings

UI_FILES = ["index.html", "app.js", "math.js", "sse.js", "style.css"]
JS_FILES = ["app.js", "math.js", "sse.js"]
MATHML_NAMESPACE = "http://www.w3.org/1998/Math/MathML"  # an identifier, never requested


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
    [
        ("/app.js", "javascript"),
        ("/math.js", "javascript"),
        ("/sse.js", "javascript"),
        ("/style.css", "text/css"),
    ],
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
    allowed = {"https://arxiv.org/"} | ({MATHML_NAMESPACE} if name == "math.js" else set())
    assert urls <= allowed, urls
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


# ---------- restyle (theme toggle, panels revealed on the first question) ----------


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


def test_asking_reveals_the_result_panels() -> None:
    source = (UI_DIR / "app.js").read_text()
    assert re.search(
        r'document\.body\.dataset\.asked = "1";\s*setStatus\("Retrieving passages\.\.\."', source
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


# ---------- formulas (math.js) ----------

MATH_SCRIPT = """
const M = require(process.argv[1]);
const show = (n) => n.text !== undefined ? n.text : `${n.tag}(${n.children.map(show).join(" ")})`;
const out = JSON.parse(process.argv[2]).map((text) => ({
  settled: M.settled(text),
  parts: M.split(text).map((p) => ({
    text: p.text,
    math: p.tree ? p.tree.map(show).join(" ") : null,
    display: Boolean(p.display),
    literal: Boolean(p.literal),
  })),
}));
process.stdout.write(JSON.stringify(out));
"""


def split_math(text: str) -> dict[str, Any]:
    result = subprocess.run(
        ["node", "-e", MATH_SCRIPT, str(UI_DIR / "math.js"), json.dumps([text])],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    out: dict[str, Any] = json.loads(result.stdout)[0]
    assert "".join(p["text"] for p in out["parts"]) == text  # nothing is ever lost
    return out


def formulas(text: str) -> list[str]:
    return [p["math"] for p in split_math(text)["parts"] if p["math"] is not None]


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@needs_node
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # delimited, as the LLM writes it
        (r"the rank \( r \).", ["r"]),
        (r"\( W_{q} \)", ["msub(W q)"]),
        (
            r"\( |\Theta| = 2 \times \hat{L}_{LoRA} \times d_{model} \times r \)",
            ["| Θ | = 2 × msub(mover(L ^) LoRA) × msub(d model) × r"],
        ),
        (r"\[ \frac{a}{\sqrt{d_k}} \]", ["mfrac(a msqrt(msub(d k)))"]),
        ("$$a = b$$ and $r=4$ and $x$-axis", ["a = b", "r = 4", "x"]),
        # no delimiters, as in the paper text
        (
            r"|\Theta|=2\times\hat{L}_{LoRA}\times d_{model}\times r , where",
            ["| Θ | = 2 × msub(mover(L ^) LoRA) × msub(d model) × r"],
        ),
        (r"with r\ll d_{model} .", ["r ≪ msub(d model)"]),
        ("so W=W_{0}+BA, then", ["W = msub(W 0) + B A"]),
        (r"10,000 \times smaller", ["×"]),
        (r"\text{Adapter}^{\text{L}}", ["msup(Adapter L)"]),
        (r"(in \mathbb{R}^{d\times k})", ["msup(ℝ mrow(d × k))"]),
        (r"\pi_{0.5} and \lambda is a weight", ["msub(π 0.5)", "λ"]),
        (r"the \ell_{2}-norm", ["msub(ℓ 2)"]),
        (r"\( \operatorname{\mathsf{Att}}(x) \)", ["Att ( x )"]),
        (r"{\rm KL} and {\bm{x}}", ["KL", "𝐱"]),
        # prose in braces stays prose (with its spaces); only the symbol in it is rendered
        (r"{every live branch is forced ( \leq 1 candidate)}", ["≤"]),
        (r"{first use of \tau : no trajectory value exists yet}", ["τ"]),
        (r"\( a\:b \)", ["a mspace() b"]),
        # spaces that belong to LaTeX are not prose
        (r"d_{{\rm model}}", ["msub(d model)"]),
        (r"\frac{\partial Loss}{2}", ["mfrac(mrow(∂ Loss) 2)"]),
    ],
)
def test_formulas_are_parsed(text: str, expected: list[str]) -> None:
    assert formulas(text) == expected


@needs_node
@pytest.mark.parametrize(
    "text",
    [
        "It costs $5 and $10, or US$5 = 4 EUR, not 10$.",
        "set $HOME/$USER or $A=$B",
        "snake_case, __init__, a_b_c and max_rounds=5",
        "src/a_b/run_{seed}.json /data/v_{n}/x.txt https://x.y/a_{i}",
        r"C:\temp\new path\to\file path\to",
        'f"{a}_{b}" x_{} {"k_1": 2} `\\(x\\)` `x_{i}`',
        r"re.compile(r'\[.*?\]') \(\d+\)",
        r"\[Smith et al., 2024\] \[0.1, 0.2\] \(see the appendix\)",
        r"half \( W_{q",  # still streaming
        r"\( " + "x + " * 600 + r"x \)",  # over the length limit
        r"\unknowncommand{x} \begin{cases} \alpha \end{cases} \( \foo{x} \)",
        r"\(" + "{" * 200 + "x" + "}" * 200 + r"\)",
    ],
)
def test_everything_else_stays_raw(text: str) -> None:
    assert formulas(text) == []


@needs_node
def test_citations_in_and_around_formulas() -> None:
    parts = split_math(r"\( x[1] \) [1] W_{q}[2] \sqrt[3]{x} \( \foo [4] \)")["parts"]
    prose = "".join(p["text"] for p in parts if p["math"] is None and not p["literal"])
    assert re.findall(r"\[\d+\]", prose) == ["[1]", "[2]"]
    assert [p["text"] for p in parts if p["literal"]] == [r"\( \foo [4] \)"]


@needs_node
def test_streamed_formula_waits_until_it_is_closed() -> None:
    assert split_math(r"rank \( r ")["settled"] == 0
    assert split_math(r"rank \( r \)")["settled"] == 0  # the next token may still change it
    assert split_math(r"rank \( r \) is")["settled"] == len(r"rank \( r \)")
    assert split_math("$$x$")["settled"] == 0


LAYOUT_SCRIPT = """
const M = require(process.argv[1]);
const { text, valid, size } = JSON.parse(process.argv[2]);
const show = (p) => [p.tree ? p.text : p.shown, ...p.cites.map((n) => `<${n}>`)];
const final = M.layout(text, new Set(valid)).flatMap(show).filter(Boolean);
const stream = M.createStream();
const streamed = [];
let tail = "";
for (let i = 0; i < text.length; i += size) {
  const update = stream.push(text.slice(i, i + size));
  streamed.push(...update.parts.flatMap(show));
  tail = update.tail;
}
process.stdout.write(JSON.stringify([final, [...streamed, tail].filter(Boolean)]));
"""


def run_layout(text: str, valid: list[int], size: int = 4) -> tuple[list[str], list[str]]:
    """What the final answer shows and what the stream leaves on screen (<n> is a citation chip)."""
    request = json.dumps({"text": text, "valid": valid, "size": size})
    result = subprocess.run(
        ["node", "-e", LAYOUT_SCRIPT, str(UI_DIR / "math.js"), request],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    final, streamed = json.loads(result.stdout)
    return final, streamed


@needs_node
@pytest.mark.parametrize("size", [1, 3, 4, 1000])
def test_streamed_and_final_spacing_match(size: int) -> None:
    text = (
        "The update is:\n\n\\[ W = W_0 + BA \\]\n\nwhere \\( r \\) is the rank."
        "\n\n\\[ x = y \\]\n\nDone here."
    )
    final, streamed = run_layout(text, [], size)
    assert final == streamed
    assert final == [
        "The update is:",
        r"\[ W = W_0 + BA \]",
        "where ",
        r"\( r \)",
        " is the rank.",
        r"\[ x = y \]",
        "Done here.",
    ]


@needs_node
def test_valid_citations_inside_formulas_get_chips_after_them() -> None:
    final, _ = run_layout(r"\( x [1] + y [9] \) and \( \foo{x} [2] \).", [1, 2])
    assert final == [r"\( x [1] + y [9] \)", "<1>", " and ", r"\( \foo{x} [2] \)", "<2>", "."]
    # optional arguments and sized brackets are not citations
    for formula in (r"\( \sqrt[3]{x} \)", r"\( \foo[3]{x} \)", r"\( \big[3] \)"):
        assert run_layout(formula, [3])[0] == [formula]


@needs_node
def test_text_after_a_block_with_citations_starts_on_a_new_line() -> None:
    final, _ = run_layout("\\[ x = y [1] \\]\n\nwhere", [1])
    assert final == [r"\[ x = y [1] \]", "<1>", "\n\nwhere"]


def test_page_loads_math_before_the_app() -> None:
    html = (UI_DIR / "index.html").read_text()
    assert html.index('src="math.js"') < html.index('src="app.js"')


def test_answers_and_passages_render_formulas() -> None:
    source = (UI_DIR / "app.js").read_text()
    assert "appendMath(text, PaperMath.layout(p.text))" in source
    assert "appendMath(box, PaperMath.layout(resp.answer, valid), valid)" in source
    assert "onToken(data.text)" in source
