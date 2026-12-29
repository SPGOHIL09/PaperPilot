"""Smoke test of a running API (C2): `run_smoke` calls `/health`, `/ready`, `/v1/models`,
`/v1/search` and (unless `no_llm`) `/v1/ask/stream`, and returns one pass/fail check per step.

The stream check needs the events in the order `meta`, `passages`, `token`*, `answer` (no
`error`), and at least one citation of the answer that resolves to a passage of the stream (same
`n` and `chunk_id`). Also home of the small HTTP helpers that `bench` and `parity` share: the
client (with `X-API-Key` when `serve_api_key` is set) and an SSE line parser.
"""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import ValidationError

from paperpilot.config import Settings
from paperpilot.serving.schemas import (
    AskResponse,
    HealthResponse,
    ModelsResponse,
    Passage,
    ReadyResponse,
    SearchResponse,
)

API_KEY_HEADER = "X-API-Key"
DEFAULT_TIMEOUT_S = 120.0  # generous: a cold local LLM can take a while for its first answer
SMOKE_QUERY = "What does LoRA train instead of the full pretrained weights?"
STREAM_ORDER = ("meta", "passages", "token", "answer")


# ---------- shared HTTP helpers ----------


def make_client(
    settings: Settings,
    url: str,
    transport: httpx.BaseTransport | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> httpx.Client:
    """An httpx client on `url`, sending `X-API-Key` when `settings.serve_api_key` is set.

    `transport` is for tests (`httpx.MockTransport`); httpx clients are thread-safe."""
    headers = {}
    if settings.serve_api_key is not None:
        headers[API_KEY_HEADER] = settings.serve_api_key.get_secret_value()
    return httpx.Client(base_url=url, headers=headers, timeout=timeout, transport=transport)


def iter_sse(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    """(event, data) per server-sent event from response lines; comments (keep-alives) and
    events without a name are skipped, multi-line data is joined with newlines."""
    event: str | None = None
    data: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if event is not None:
                yield event, "\n".join(data)
            event, data = None, []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data.append(line[len("data:") :].removeprefix(" "))
    if event is not None:
        yield event, "\n".join(data)


def error_code(response: httpx.Response) -> str:
    """The typed error code of a failed response (`http_<status>` if the body has none)."""
    try:
        code = response.json()["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return f"http_{response.status_code}"
    return str(code)


# ---------- smoke checks ----------


@dataclass(frozen=True)
class SmokeCheck:
    name: str
    passed: bool
    reason: str


def check_stream_events(events: list[tuple[str, str]]) -> tuple[bool, str]:
    """(passed, reason) for the events of one `/v1/ask/stream` reply."""
    names = [name for name, _ in events]
    if "error" in names:
        data = dict(events)["error"]
        return False, f"error event: {data[:300]}"
    if not names:
        return False, "no events"
    expected = ["meta", "passages"]
    tokens = names[2:-1]
    if names[:2] != expected or names[-1:] != ["answer"] or any(n != "token" for n in tokens):
        return False, f"event order {names[:6]}{'...' if len(names) > 6 else ''} is not " + (
            "meta, passages, token*, answer"
        )
    try:
        passages = [Passage.model_validate(p) for p in json.loads(events[1][1])["passages"]]
        answer = AskResponse.model_validate(json.loads(events[-1][1])["response"])
    except (ValueError, KeyError, TypeError, ValidationError) as e:
        return False, f"unreadable passages or answer event: {e}"
    by_n = {p.n: p.chunk_id for p in passages}
    resolved = [c for c in answer.citations if by_n.get(c.n) == c.chunk_id]
    if not resolved:
        return False, (
            f"no citation resolves to a passage ({len(answer.citations)} citations, "
            f"{len(passages)} passages, abstained={answer.abstained})"
        )
    return True, (
        f"{len(tokens)} token events, {len(resolved)} of {len(answer.citations)} citations "
        "resolve to passages"
    )


def _get(client: httpx.Client, name: str, path: str, model: type[Any]) -> tuple[SmokeCheck, Any]:
    try:
        response = client.get(path)
    except httpx.HTTPError as e:
        return SmokeCheck(name, False, f"request failed: {type(e).__name__}: {e}"), None
    if response.status_code != 200:
        return SmokeCheck(name, False, f"status {response.status_code}: {error_code(response)}"), (
            None
        )
    try:
        body = model.model_validate(response.json())
    except (ValueError, ValidationError) as e:
        return SmokeCheck(name, False, f"unexpected body: {e}"), None
    return SmokeCheck(name, True, "200"), body


def run_smoke(
    settings: Settings,
    url: str,
    no_llm: bool = False,
    *,
    query: str = SMOKE_QUERY,
    transport: httpx.BaseTransport | None = None,
    client: httpx.Client | None = None,
) -> list[SmokeCheck]:
    """The C2 smoke checks against the API at `url`; every check runs (no early stop).

    `client` (tests, e.g. FastAPI's `TestClient`) replaces the client built from `url`; it is
    used as given (its own headers) and not closed."""
    if client is not None:
        return _checks(client, no_llm, query)
    with make_client(settings, url, transport) as owned:
        return _checks(owned, no_llm, query)


def _checks(client: httpx.Client, no_llm: bool, query: str) -> list[SmokeCheck]:
    checks: list[SmokeCheck] = []
    check, _ = _get(client, "health", "/health", HealthResponse)
    checks.append(check)
    checks.append(_ready(client))
    check, models = _get(client, "models", "/v1/models", ModelsResponse)
    if models is not None:
        reranker = models.reranker.name if models.reranker else "none"
        check = SmokeCheck(
            "models", True, f"retriever {models.retriever.name}, reranker {reranker}"
        )
    checks.append(check)
    checks.append(_search(client, query))
    if not no_llm:
        checks.append(_stream(client, query))
    return checks


def _ready(client: httpx.Client) -> SmokeCheck:
    """A 503 from /ready still carries a `ReadyResponse` with the problems."""
    try:
        response = client.get("/ready")
        body = ReadyResponse.model_validate(response.json())
    except (httpx.HTTPError, ValueError, ValidationError) as e:
        return SmokeCheck("ready", False, f"no readiness answer: {type(e).__name__}: {e}")
    if response.status_code == 200 and body.ready:
        return SmokeCheck("ready", True, "200")
    return SmokeCheck("ready", False, f"status {response.status_code}, problems {body.problems}")


def _search(client: httpx.Client, query: str) -> SmokeCheck:
    try:
        response = client.post("/v1/search", json={"query": query})
    except httpx.HTTPError as e:
        return SmokeCheck("search", False, f"request failed: {type(e).__name__}: {e}")
    if response.status_code != 200:
        return SmokeCheck("search", False, f"status {response.status_code}: {error_code(response)}")
    try:
        body = SearchResponse.model_validate(response.json())
    except (ValueError, ValidationError) as e:
        return SmokeCheck("search", False, f"unexpected body: {e}")
    if not body.passages:
        return SmokeCheck("search", False, "no passages")
    return SmokeCheck("search", True, f"{len(body.passages)} passages")


def _stream(client: httpx.Client, query: str) -> SmokeCheck:
    try:
        with client.stream("POST", "/v1/ask/stream", json={"query": query}) as response:
            if response.status_code != 200:
                response.read()
                return SmokeCheck(
                    "ask_stream", False, f"status {response.status_code}: {error_code(response)}"
                )
            events = list(iter_sse(response.iter_lines()))
    except httpx.HTTPError as e:
        return SmokeCheck("ask_stream", False, f"request failed: {type(e).__name__}: {e}")
    passed, reason = check_stream_events(events)
    return SmokeCheck("ask_stream", passed, reason)
