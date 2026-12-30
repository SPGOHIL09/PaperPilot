"""The HTTP API through `TestClient` with an injected fake `ServingService` (no models, no LLM)."""

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

import anyio
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from paperpilot.config import Settings
from paperpilot.serving import app as app_module
from paperpilot.serving.app import create_app, openapi_json, print_openapi, run_api, sse_events
from paperpilot.serving.errors import (
    LLMBadReply,
    LLMBudgetExhausted,
    LLMRateLimited,
    LLMTimeout,
    LLMUnavailable,
)
from paperpilot.serving.requestlog import FEEDBACK_FILE, SCHEMA, RequestLog
from paperpilot.serving.schemas import AskRequest
from paperpilot.serving.service import ServingService
from serving_fakes import FakeLLM, FakeReranker, FakeStreamLLM, make_service, make_settings

QUERY = "which model freezes pretrained weights with low-rank adapters"
KEY = "sk-secret-serve"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No exported PAPERPILOT_* variable leaks into the settings (make_settings skips .env)."""
    for name in [n for n in os.environ if n.startswith("PAPERPILOT_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path, serve_api_key=None, serve_log_dir=tmp_path / "logs")


def client(settings: Settings, service: ServingService | None = None, **kw: Any) -> TestClient:
    svc = service if service is not None else make_service(settings, **kw)
    return TestClient(create_app(settings, svc), raise_server_exceptions=False)


def parse_sse(text: str) -> list[tuple[str, Any]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.split("\n")
        name = next(ln[len("event: ") :] for ln in lines if ln.startswith("event: "))
        data = "\n".join(ln[len("data: ") :] for ln in lines if ln.startswith("data: "))
        events.append((name, json.loads(data)))
    return events


def request_logs(settings: Settings) -> list[dict[str, Any]]:
    assert settings.serve_log_dir is not None
    return [
        json.loads(line)
        for path in sorted(settings.serve_log_dir.glob("requests-*.jsonl"))
        for line in path.read_text().splitlines()
    ]


def error_of(resp: Any) -> dict[str, Any]:
    body = resp.json()
    assert set(body) == {"error"}
    assert body["error"]["request_id"] == resp.headers["x-request-id"]
    return body["error"]  # type: ignore[no-any-return]


# ---------- ops ----------


def test_health_never_touches_the_service(settings: Settings) -> None:
    c = TestClient(create_app(settings, service=None))  # no lifespan: nothing is loaded
    r = c.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
    r = c.get("/ready")
    assert r.status_code == 503
    assert r.json()["ready"] is False
    r = c.get("/v1/models")
    assert r.status_code == 503
    assert error_of(r)["code"] == "not_ready"


def test_ready(settings: Settings) -> None:
    service = make_service(settings)
    c = client(settings, service)
    assert c.get("/ready").json() == {"ready": True, "problems": []}
    service.problems = ["selfcheck: min cosine 0.91 < 0.999"]
    r = c.get("/ready")
    assert r.status_code == 503
    assert r.json() == {"ready": False, "problems": ["selfcheck: min cosine 0.91 < 0.999"]}


def test_models_has_no_secrets(settings: Settings) -> None:
    r = client(settings).get("/v1/models")
    assert r.status_code == 200
    body = r.json()
    assert body["retriever"]["name"] == "base"
    assert body["retriever"]["label"] == "default"
    assert body["llm"]["api_base_set"] is True
    for secret in ["sk-secret", "hunter2"]:
        assert secret not in r.text


def test_papers(settings: Settings) -> None:
    c = client(settings)
    body = c.get("/v1/papers").json()
    assert body["total"] == 4
    body = c.get("/v1/papers", params={"q": "lora", "limit": 1}).json()
    assert body["total"] == 2
    assert len(body["papers"]) == 1
    assert body["papers"][0]["url"].startswith("https://arxiv.org/abs/")
    r = c.get("/v1/papers", params={"limit": 0})
    assert r.status_code == 422
    assert error_of(r)["code"] == "validation_error"


# ---------- search and ask ----------


def test_search(settings: Settings) -> None:
    r = client(settings, reranker=FakeReranker()).post(
        "/v1/search", json={"query": QUERY, "k": 3, "paper_id": "2106.09685"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["request_id"] == r.headers["x-request-id"]
    assert len(body["passages"]) == 3
    assert body["reranked"] is True
    assert body["retrieval_query"].endswith('(paper: "LoRA")')
    assert body["models"]["llm"] is None


def test_ask(settings: Settings) -> None:
    r = client(settings).post("/v1/ask", json={"query": QUERY})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "LoRA freezes the weights [1]."
    assert [c["n"] for c in body["citations"]] == [1]
    assert body["passages"][0]["cited"] is True
    assert body["cached"] is False


@pytest.mark.parametrize(
    ("path", "payload", "status", "code"),
    [
        ("/v1/search", {"query": ""}, 422, "validation_error"),
        ("/v1/search", {"query": "q", "k": 0}, 422, "validation_error"),
        ("/v1/ask", {"query": "q", "extra": 1}, 422, "validation_error"),
        ("/v1/search", {"query": "q", "paper_id": "9999.99999"}, 404, "unknown_paper"),
        ("/v1/ask", {"query": "q", "paper_id": "9999.99999"}, 404, "unknown_paper"),
        ("/v1/ask", {"query": "q", "mode": "bm25"}, 422, "mode_unavailable"),
        ("/v1/ask/stream", {"query": "q", "paper_id": "9999.99999"}, 404, "unknown_paper"),
        ("/v1/ask/stream", {"query": "q", "mode": "hybrid"}, 422, "mode_unavailable"),
        ("/v1/ask/stream", {"query": ""}, 422, "validation_error"),
    ],
)
def test_request_errors(
    settings: Settings, path: str, payload: dict[str, Any], status: int, code: str
) -> None:
    r = client(settings, modes=["dense"]).post(path, json=payload)
    assert r.status_code == status
    assert r.headers["content-type"].startswith("application/json")
    assert error_of(r)["code"] == code


def test_malformed_json_is_a_validation_error(settings: Settings) -> None:
    r = client(settings).post(
        "/v1/ask", content=b"{not json", headers={"content-type": "application/json"}
    )
    assert r.status_code == 422
    assert error_of(r)["code"] == "validation_error"


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (LLMTimeout(), 504, "llm_timeout"),
        (LLMBadReply(), 502, "llm_bad_reply"),
        (LLMUnavailable(), 503, "llm_unavailable"),
        (LLMRateLimited(), 429, "llm_rate_limited"),
        (LLMBudgetExhausted(), 503, "llm_budget_exhausted"),
    ],
)
def test_ask_llm_errors(settings: Settings, error: Exception, status: int, code: str) -> None:
    r = client(settings, llm=FakeLLM(error=error)).post("/v1/ask", json={"query": QUERY})
    assert r.status_code == status
    assert error_of(r)["code"] == code


def test_ask_busy(settings: Settings) -> None:
    service = make_service(settings)  # serve_max_concurrent_answers=1
    assert service._answer_slots.acquire(blocking=False)  # another answer holds the slot
    r = client(settings, service).post("/v1/ask", json={"query": QUERY})
    assert r.status_code == 429
    assert error_of(r)["code"] == "busy"
    service._answer_slots.release()
    assert client(settings, service).post("/v1/ask", json={"query": QUERY}).status_code == 200


class _BrokenRetriever:
    def search(self, query: str, k: int = 5, mode: str = "dense") -> list[Any]:
        raise RuntimeError("db password=hunter2 and key sk-secret-llm leaked")

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Any]:
        return {}


def test_unexpected_error_is_a_generic_500(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    c = client(settings, retriever=_BrokenRetriever())
    with caplog.at_level(logging.ERROR, logger="paperpilot.serving.app"):
        r = c.post("/v1/search", json={"query": QUERY}, headers={"X-Request-ID": "request-500"})
    assert r.status_code == 500
    assert r.headers["x-request-id"] == "request-500"
    err = error_of(r)
    assert err == {
        "code": "internal_error",
        "message": "internal error",
        "request_id": "request-500",
    }
    assert "hunter2" not in r.text and "sk-secret-llm" not in r.text
    # the traceback is only in the log, and redacted there too
    assert "RuntimeError: db password=*** and key *** leaked" in caplog.text
    assert "hunter2" not in caplog.text and "sk-secret-llm" not in caplog.text
    assert request_logs(settings)[-1]["status"] == 500


# ---------- streaming ----------


def test_stream_events(settings: Settings) -> None:
    r = client(settings).post("/v1/ask/stream", json={"query": QUERY})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache"
    assert r.headers["x-accel-buffering"] == "no"
    events = parse_sse(r.text)
    names = [name for name, _ in events]
    assert names == ["meta", "passages", "token", "token", "token", "answer"]
    meta, answer = events[0][1], events[-1][1]
    assert meta["request_id"] == r.headers["x-request-id"]
    tokens = "".join(data["text"] for name, data in events if name == "token")
    assert tokens == answer["response"]["answer"] == "LoRA freezes the weights [1]."
    log = request_logs(settings)[-1]
    assert log["endpoint"] == "/v1/ask/stream"
    assert log["status"] == 200
    assert log["cited_chunk_ids"] == [answer["response"]["citations"][0]["chunk_id"]]


def test_stream_error_in_the_middle(settings: Settings) -> None:
    stream = FakeStreamLLM(pieces=["LoRA ", "freezes"], error=LLMTimeout())
    r = client(settings, streaming_llm=stream).post("/v1/ask/stream", json={"query": QUERY})
    assert r.status_code == 200  # the stream was already open
    events = parse_sse(r.text)
    assert [name for name, _ in events] == ["meta", "passages", "token", "token", "error"]
    error = events[-1][1]
    assert error["status"] == 504
    assert error["error"]["code"] == "llm_timeout"
    assert error["error"]["request_id"] == r.headers["x-request-id"]
    log = request_logs(settings)[-1]
    assert (log["status"], log["error"]) == (504, "llm_timeout")


def test_stream_client_disconnect_closes_the_service_stream(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    service = make_service(settings)  # one generation slot
    requestlog = RequestLog.from_settings(settings)

    async def run() -> list[str]:
        gen = sse_events(service, AskRequest(query=QUERY), "rid-gone-1", requestlog)
        names = [(await gen.__anext__()).event for _ in range(3)]  # meta, passages, a token
        assert not service._answer_slots.acquire(blocking=False)  # the slot is taken
        with caplog.at_level(logging.INFO, logger="paperpilot.serving.app"):
            await gen.aclose()  # what the request teardown does when the client goes away
        return [n for n in names if n is not None]

    assert anyio.run(run) == ["meta", "passages", "token"]
    assert "client_disconnected" in caplog.text
    assert service._answer_slots.acquire(blocking=False)  # the slot was released
    log = request_logs(settings)[-1]
    assert (log["request_id"], log["status"], log["error"]) == (
        "rid-gone-1",
        499,
        "client_disconnected",
    )


def test_stream_guard_closes_a_suspended_stream(settings: Settings) -> None:
    """The request teardown closes a stream left suspended at a `yield` (FastAPI stopped
    iterating it while an event was being sent): the slot is freed right away."""
    service = make_service(settings)
    requestlog = RequestLog.from_settings(settings)

    async def run() -> None:
        guard_cm = app_module.stream_guard()
        guard = await guard_cm.__anext__()
        guard.stream = sse_events(service, AskRequest(query=QUERY), "rid-guarded", requestlog)
        for _ in range(3):
            await guard.stream.__anext__()
        assert not service._answer_slots.acquire(blocking=False)
        with pytest.raises(StopAsyncIteration):
            await guard_cm.__anext__()  # the dependency's teardown

    anyio.run(run)
    assert service._answer_slots.acquire(blocking=False)
    assert request_logs(settings)[-1]["status"] == 499


class _ClosableStreamLLM(FakeStreamLLM):
    """Signals when generation started (the slot is held), waits for `gate` before the first
    piece, and records whether its stream was closed."""

    def __init__(self, gate: threading.Event) -> None:
        super().__init__(pieces=["LoRA ", "freezes ", "weights [1]."], gate=gate)
        self.started = threading.Event()
        self.closed = threading.Event()

    def stream(self, req: Any) -> Any:
        self.started.set()
        try:
            yield from super().stream(req)
        except GeneratorExit:
            self.closed.set()
            raise


def test_stream_http_disconnect_releases_the_slot(settings: Settings) -> None:
    """A raw ASGI request whose client disconnects mid-generation: when the app returns, the
    slot is free, the LLM stream was closed and the 499 log line was written (no GC needed)."""
    gate = threading.Event()
    llm = _ClosableStreamLLM(gate)
    service = make_service(settings, streaming_llm=llm)
    app = create_app(settings, service)
    body = json.dumps({"query": QUERY}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.0"},  # starlette listens for disconnect
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/ask/stream",
        "raw_path": b"/v1/ask/stream",
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"host", b"test"),
            (b"content-type", b"application/json"),
            (b"x-request-id", b"rid-disconnect"),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
    }
    sent: list[dict[str, Any]] = []
    calls = 0

    async def receive() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"type": "http.request", "body": body, "more_body": False}
        while not llm.started.is_set():  # generation started: the slot is held
            await anyio.sleep(0.01)
        assert not service._answer_slots.acquire(blocking=False)
        threading.Timer(0.05, gate.set).start()  # let the blocked LLM call return
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    async def run() -> None:
        with anyio.fail_after(10):
            await app(scope, receive, send)

    anyio.run(run)
    assert sent[0]["type"] == "http.response.start" and sent[0]["status"] == 200
    assert not any(m.get("more_body") is False for m in sent)  # the stream never finished
    assert service._answer_slots.acquire(blocking=False)  # released
    assert llm.closed.is_set()  # the LLM stream was closed
    log = request_logs(settings)[-1]
    assert (log["request_id"], log["status"], log["error"]) == (
        "rid-disconnect",
        499,
        "client_disconnected",
    )


def test_stream_busy_is_an_error_event(settings: Settings) -> None:
    gate = threading.Event()
    service = make_service(settings, streaming_llm=FakeStreamLLM(gate=gate))
    assert service._answer_slots.acquire(blocking=False)
    r = client(settings, service).post("/v1/ask/stream", json={"query": QUERY})
    events = parse_sse(r.text)
    assert events[-1][0] == "error"
    assert (events[-1][1]["status"], events[-1][1]["error"]["code"]) == (429, "busy")


# ---------- request id ----------


def test_request_id_echoed_or_generated(settings: Settings) -> None:
    c = client(settings)
    r = c.get("/health", headers={"X-Request-ID": "abc-12345"})
    assert r.headers["x-request-id"] == "abc-12345"
    r = c.post("/v1/search", json={"query": QUERY}, headers={"X-Request-ID": "abc-12345"})
    assert r.json()["request_id"] == "abc-12345"
    generated = c.get("/health").headers["x-request-id"]
    assert len(generated) == 32
    for bad_id in ["bad id\twith spaces", "short", "x" * 65, "dots.and:colons", "a/b/c/d/e/f"]:
        bad = c.get("/health", headers={"X-Request-ID": bad_id})
        assert bad.headers["x-request-id"] != bad_id
        assert len(bad.headers["x-request-id"]) == 32  # generated instead
    ok = "A" * 8 + "_-" + "9" * 54  # 64 characters
    assert c.get("/health", headers={"X-Request-ID": ok}).headers["x-request-id"] == ok
    r = c.post(
        "/v1/ask", json={"query": "q", "paper_id": "nope"}, headers={"X-Request-ID": "error-0001"}
    )
    assert r.headers["x-request-id"] == "error-0001"
    assert error_of(r)["request_id"] == "error-0001"


# ---------- API key ----------


def test_api_key_required_when_set(tmp_path: Path) -> None:
    keyed = make_settings(tmp_path, serve_log_dir=None)  # serve_api_key="sk-secret-serve"
    c = client(keyed)
    for path, payload in [
        ("/v1/search", {"query": QUERY}),
        ("/v1/ask", {"query": QUERY}),
        ("/v1/ask/stream", {"query": QUERY}),
        ("/v1/feedback", {"request_id": "r", "rating": "up"}),
    ]:
        r = c.post(path, json=payload)
        assert r.status_code == 401, path
        assert error_of(r)["code"] == "unauthorized"
        assert c.post(path, json=payload, headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.post(path, json=payload, headers={"X-API-Key": KEY}).status_code in (200, 202)
    # 401 comes before body validation
    assert c.post("/v1/search", json={"query": ""}).status_code == 401
    # the catalog is private data too
    assert error_of(c.get("/v1/papers"))["code"] == "unauthorized"
    assert c.get("/v1/papers", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/v1/papers", headers={"X-API-Key": KEY}).json()["total"] == 4
    for path in ["/health", "/ready", "/v1/models"]:
        assert c.get(path).status_code == 200, path


def test_api_key_off(settings: Settings) -> None:
    assert settings.serve_api_key is None
    r = client(settings).post("/v1/search", json={"query": QUERY})
    assert r.status_code == 200


# ---------- CORS ----------


def test_cors_only_when_configured(tmp_path: Path) -> None:
    origin = {"Origin": "http://localhost:5173"}
    plain = make_settings(tmp_path, serve_api_key=None, serve_log_dir=None)
    r = client(plain).get("/health", headers=origin)
    assert "access-control-allow-origin" not in r.headers

    cors = plain.model_copy(update={"serve_cors_origins": ["http://localhost:5173"]})
    c = client(cors)
    r = c.get("/health", headers=origin)
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "x-request-id" in r.headers["access-control-expose-headers"].lower()
    r = c.options(
        "/v1/ask",
        headers={**origin, "Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "x-api-key"},
    )  # fmt: skip
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
    r = c.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers


# ---------- feedback and request logs ----------


def test_feedback(settings: Settings) -> None:
    payload = {"request_id": "answer-1", "rating": "down", "comment": "wrong paper"}
    r = client(settings).post("/v1/feedback", json=payload, headers={"X-Request-ID": "feedback-1"})
    assert r.status_code == 202
    assert r.json() == {"request_id": "feedback-1", "stored": True}
    assert settings.serve_log_dir is not None
    lines = (settings.serve_log_dir / FEEDBACK_FILE).read_text().splitlines()
    record = json.loads(lines[-1])
    assert record["schema"] == SCHEMA
    assert (record["answer_request_id"], record["rating"]) == ("answer-1", "down")
    assert (record["comment"], record["comment_len"]) == ("wrong paper", 11)
    bad = client(settings).post("/v1/feedback", json={"request_id": "a", "rating": "meh"})
    assert bad.status_code == 422


def test_feedback_without_queries_or_log_dir(settings: Settings, tmp_path: Path) -> None:
    private = settings.model_copy(update={"serve_log_queries": False})
    payload = {"request_id": "a", "rating": "up", "comment": "secret text"}
    assert client(private).post("/v1/feedback", json=payload).json()["stored"] is True
    assert private.serve_log_dir is not None
    record = json.loads((private.serve_log_dir / FEEDBACK_FILE).read_text())
    assert "comment" not in record
    assert record["comment_len"] == 11

    off = settings.model_copy(update={"serve_log_dir": None})
    r = client(off).post("/v1/feedback", json=payload)
    assert (r.status_code, r.json()["stored"]) == (202, False)


def test_request_log_records(settings: Settings) -> None:
    c = client(settings)
    c.post("/v1/ask", json={"query": QUERY, "k": 3}, headers={"X-Request-ID": "request-1"})
    c.post(
        "/v1/search",
        json={"query": QUERY, "paper_id": "nope"},
        headers={"X-Request-ID": "request-2"},
    )
    c.post("/v1/search", json={"query": ""}, headers={"X-Request-ID": "request-3"})
    c.get("/v1/papers")  # not logged
    ask, missing, invalid = request_logs(settings)
    assert ask["schema"] == SCHEMA
    assert (ask["request_id"], ask["endpoint"], ask["status"], ask["error"]) == (
        "request-1",
        "/v1/ask",
        200,
        None,
    )
    assert ask["query"] == QUERY
    assert ask["k"] == 3
    assert ask["retriever"] == "base"
    assert ask["llm"] == "ollama_chat/fake"
    assert ask["prompt_version"] == "rag-v1"
    assert len(ask["context_chunk_ids"]) == 3
    assert ask["cited_chunk_ids"] == [ask["context_chunk_ids"][0]]
    assert ask["invalid_citations"] == []
    assert ask["abstained"] is False
    assert ask["answer_len"] == len("LoRA freezes the weights [1].")
    assert ask["top_stage1_score"] is not None
    assert ask["top_reranker_score"] is None
    assert set(ask["timings"]) >= {"retrieve_ms", "total_ms"}
    assert (missing["status"], missing["error"], missing["paper_id"]) == (
        404,
        "unknown_paper",
        "nope",
    )
    assert (invalid["status"], invalid["error"], invalid["request_id"]) == (
        422,
        "validation_error",
        "request-3",
    )


def test_request_log_reranked_scores(settings: Settings) -> None:
    client(settings, reranker=FakeReranker()).post("/v1/search", json={"query": QUERY})
    record = request_logs(settings)[-1]
    assert record["reranker"] == "ft-minilm"
    assert record["top_reranker_score"] is not None
    assert record["top_stage1_score"] is None


def test_request_log_without_queries(settings: Settings) -> None:
    private = settings.model_copy(update={"serve_log_queries": False})
    client(private).post("/v1/search", json={"query": QUERY})
    record = request_logs(private)[-1]
    assert "query" not in record
    assert record["query_len"] == len(QUERY)
    assert QUERY not in json.dumps(record)


def test_failing_log_dir_never_fails_a_request(settings: Settings, tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    broken = settings.model_copy(update={"serve_log_dir": blocker})
    c = client(broken)
    assert c.post("/v1/search", json={"query": QUERY}).status_code == 200
    assert c.post("/v1/ask/stream", json={"query": QUERY}).status_code == 200
    r = c.post("/v1/feedback", json={"request_id": "a", "rating": "up"})
    assert (r.status_code, r.json()["stored"]) == (202, False)


def test_request_log_auth_without_a_configured_key(settings: Settings) -> None:
    assert settings.serve_api_key is None
    c = client(settings)
    c.post("/v1/search", json={"query": QUERY}, headers={"X-Request-ID": "request-open"})
    c.post("/v1/search", json={"query": QUERY}, headers={"X-API-Key": "anything-at-all"})
    c.post("/v1/ask", json={"query": QUERY}, headers={"X-Request-ID": "bench-ask-0001"})
    c.post("/v1/ask/stream", json={"query": QUERY}, headers={"X-Request-ID": "bench-stream-01"})
    c.post("/v1/search", json={"query": ""}, headers={"X-Request-ID": "bench-invalid-1"})
    c.post("/v1/search", json={"query": QUERY}, headers={"X-Request-ID": "xbench-not-01"})
    assert [r["auth"] for r in request_logs(settings)] == [
        "public",
        "public",  # no key is configured, so a sent key is not "keyed"
        "bench",
        "bench",
        "bench",  # failures are classed too
        "public",  # only a `bench-` prefix counts
    ]


def test_request_log_auth_with_a_key(settings: Settings) -> None:
    keyed = settings.model_copy(update={"serve_api_key": SecretStr(KEY)})
    c = client(keyed)
    good = {"X-API-Key": KEY}
    c.post("/v1/search", json={"query": QUERY}, headers=good)
    c.post("/v1/ask", json={"query": QUERY}, headers=good)
    c.post("/v1/ask/stream", json={"query": QUERY}, headers=good)
    c.post("/v1/search", json={"query": ""}, headers=good)  # 422 after the key check
    assert c.post("/v1/search", json={"query": QUERY}).status_code == 401
    wrong = {"X-API-Key": "wrong-key"}
    assert c.post("/v1/ask", json={"query": QUERY}, headers=wrong).status_code == 401
    c.post("/v1/search", json={"query": QUERY}, headers={**good, "X-Request-ID": "bench-key-01"})
    # With a configured key, the prefix alone is not "bench" (anyone can send it).
    assert (
        c.post(
            "/v1/ask", json={"query": QUERY}, headers={"X-Request-ID": "bench-nokey-1"}
        ).status_code
        == 401
    )
    records = request_logs(keyed)
    assert [(r["status"], r["auth"]) for r in records] == [
        (200, "keyed"),
        (200, "keyed"),
        (200, "keyed"),
        (422, "keyed"),
        (401, "public"),
        (401, "public"),  # a wrong key is rejected, never "keyed"
        (200, "bench"),  # a valid key and the bench prefix
        (401, "public"),
    ]
    for path in keyed.serve_log_dir.iterdir() if keyed.serve_log_dir else []:
        text = path.read_text()
        assert KEY not in text and "wrong-key" not in text, path
        assert "LoRA freezes the weights" not in text  # never the answer text
        assert "testclient" not in text  # never the client address


def test_stdout_sink_writes_json_lines_and_no_files(
    settings: Settings, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_dir = tmp_path / "never-created"
    stdout = settings.model_copy(
        update={
            "serve_log_sink": "stdout",
            "serve_log_dir": log_dir,
            "serve_api_key": SecretStr(KEY),
        }
    )
    c = client(stdout)
    capsys.readouterr()
    good = {"X-API-Key": KEY, "X-Request-ID": "request-stdout"}
    assert c.post("/v1/search", json={"query": QUERY}, headers=good).status_code == 200
    assert c.post("/v1/ask/stream", json={"query": QUERY}, headers=good).status_code == 200
    assert c.post("/v1/ask", json={"query": QUERY}).status_code == 401
    r = c.post("/v1/feedback", json={"request_id": "a", "rating": "up"}, headers=good)
    assert r.json()["stored"] is True
    out = capsys.readouterr().out
    records = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    assert [(r["log"], r.get("endpoint"), r.get("auth")) for r in records] == [
        ("requests", "/v1/search", "keyed"),
        ("requests", "/v1/ask/stream", "keyed"),
        ("requests", "/v1/ask", "public"),
        ("feedback", None, None),
    ]
    assert all(r["schema"] == SCHEMA for r in records)
    assert records[0]["query"] == QUERY
    assert KEY not in out
    assert not log_dir.exists()


def test_stdout_sink_needs_no_log_dir(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    stdout = settings.model_copy(update={"serve_log_sink": "stdout", "serve_log_dir": None})
    c = client(stdout)
    capsys.readouterr()
    assert c.post("/v1/search", json={"query": QUERY}).status_code == 200
    (line,) = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")]
    assert json.loads(line)["endpoint"] == "/v1/search"


def test_stdout_sink_failure_never_fails_a_request(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Broken:
        def write(self, text: str) -> int:
            raise OSError("stdout closed")

        def flush(self) -> None:
            pass

    stdout = settings.model_copy(update={"serve_log_sink": "stdout"})
    c = client(stdout)
    monkeypatch.setattr("sys.stdout", _Broken())
    assert c.post("/v1/search", json={"query": QUERY}).status_code == 200
    r = c.post("/v1/feedback", json={"request_id": "a", "rating": "up"})
    assert (r.status_code, r.json()["stored"]) == (202, False)


def test_stream_budget_error_comes_after_the_passages(settings: Settings) -> None:
    stream = FakeStreamLLM(pieces=[], error=LLMBudgetExhausted())
    r = client(settings, streaming_llm=stream).post("/v1/ask/stream", json={"query": QUERY})
    events = parse_sse(r.text)
    assert [name for name, _ in events] == ["meta", "passages", "error"]
    assert events[1][1]["passages"]  # the user still sees sources
    assert (events[-1][1]["status"], events[-1][1]["error"]["code"]) == (
        503,
        "llm_budget_exhausted",
    )
    log = request_logs(settings)[-1]
    assert (log["status"], log["error"]) == (503, "llm_budget_exhausted")


def test_log_dir_none_disables_request_logs(settings: Settings) -> None:
    off = settings.model_copy(update={"serve_log_dir": None})
    assert client(off).post("/v1/search", json={"query": QUERY}).status_code == 200
    assert settings.serve_log_dir is not None
    assert not settings.serve_log_dir.exists()


# ---------- static UI ----------


def test_ui_mounted_when_present(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = tmp_path / "ui"
    ui.mkdir()
    (ui / "index.html").write_text("<html><body>PaperPilot</body></html>")
    monkeypatch.setattr(app_module, "UI_DIR", ui)
    c = client(settings)
    r = c.get("/")
    assert r.status_code == 200
    assert "PaperPilot" in r.text
    assert c.get("/health").json() == {"status": "ok"}  # API routes win over the mount


def test_ui_skipped_when_absent(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_module, "UI_DIR", tmp_path / "missing")
    assert client(settings).get("/").status_code == 404


# ---------- lifespan and entry points ----------


class _ClosingService:
    def __init__(self, inner: ServingService) -> None:
        self.inner = inner
        self.closed = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def close(self) -> None:
        self.closed = True


def test_lifespan_loads_and_closes(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    from paperpilot.serving import loader

    loaded = _ClosingService(make_service(settings))
    calls: list[Settings] = []

    def fake_load(s: Settings) -> Any:
        calls.append(s)
        return loaded

    monkeypatch.setattr(loader, "load_service", fake_load)
    app = create_app(settings)
    with TestClient(app) as c:
        assert c.get("/ready").status_code == 200
        assert calls == [settings]
    assert loaded.closed
    assert app.state.service is None


def test_injected_service_is_not_loaded_or_closed(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paperpilot.serving import loader

    def fail(s: Settings) -> Any:
        raise AssertionError("must not load")

    monkeypatch.setattr(loader, "load_service", fail)
    service = _ClosingService(make_service(settings))
    with TestClient(create_app(settings, service)) as c:  # type: ignore[arg-type]
        assert c.get("/ready").status_code == 200
    assert not service.closed


def test_run_api(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append((app, kw)))
    run_api(settings)
    app, kw = calls[-1]
    assert app.state.settings is settings
    assert kw == {"host": "127.0.0.1", "port": 8000, "workers": 1}
    run_api(settings, host="0.0.0.0", port=9000, reload=True)
    app, kw = calls[-1]
    assert app == "paperpilot.serving.app:create_app"
    assert kw == {"factory": True, "host": "0.0.0.0", "port": 9000, "reload": True, "workers": 1}


def test_print_openapi(capsys: pytest.CaptureFixture[str]) -> None:
    print_openapi()
    out = capsys.readouterr().out
    assert out == openapi_json()
    assert json.loads(out)["info"]["title"] == "PaperPilot API"


def test_cli_api_and_openapi(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn
    from typer.testing import CliRunner

    from paperpilot.serving import cli as serving_cli

    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append((app, kw)))
    monkeypatch.setattr(serving_cli, "get_settings", lambda: settings)
    runner = CliRunner()

    ok = runner.invoke(serving_cli.serve_app, ["api"])
    assert ok.exit_code == 0, ok.output
    app, kw = calls[-1]
    assert app.state.settings is settings
    assert kw == {"host": "127.0.0.1", "port": 8000, "workers": 1}

    ok = runner.invoke(
        serving_cli.serve_app, ["api", "--host", "0.0.0.0", "--port", "9000", "--reload"]
    )
    assert ok.exit_code == 0, ok.output
    app, kw = calls[-1]
    assert app == "paperpilot.serving.app:create_app"
    assert kw == {"factory": True, "host": "0.0.0.0", "port": 9000, "reload": True, "workers": 1}

    bad = runner.invoke(serving_cli.serve_app, ["api", "--port", "70000"])
    assert bad.exit_code == 2
    assert len(calls) == 2

    spec = runner.invoke(serving_cli.serve_app, ["openapi"])
    assert spec.exit_code == 0, spec.output
    assert spec.stdout == openapi_json()


def test_serve_cli_rejects_bad_options() -> None:
    from typer.testing import CliRunner

    from paperpilot.serving.cli import serve_app

    runner = CliRunner()
    assert (
        runner.invoke(serve_app, ["bench", "--profile", "x", "--endpoint", "nope"]).exit_code == 2
    )
    assert runner.invoke(serve_app, ["parity", "--profile", "x", "--check", "P9"]).exit_code == 2
    assert runner.invoke(serve_app, ["bundle", "--help"]).exit_code == 0
    assert runner.invoke(serve_app, ["fetch", "--help"]).exit_code == 0
    assert runner.invoke(serve_app, ["smoke", "--help"]).exit_code == 0


# ---------- log redaction ----------


def test_log_redaction_installed_once_per_logger(tmp_path: Path) -> None:
    from paperpilot.serving.redact import REDACTED_LOGGERS, RedactingFilter

    keyed = make_settings(tmp_path, serve_log_dir=None)
    create_app(keyed, make_service(keyed))
    create_app(keyed, make_service(keyed))  # a second app replaces the filter
    for name in REDACTED_LOGGERS:
        filters = [f for f in logging.getLogger(name).filters if isinstance(f, RedactingFilter)]
        assert len(filters) == 1, name
        assert "sk-secret-serve" in filters[0].secrets


def test_log_records_are_redacted(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    keyed = make_settings(tmp_path, serve_log_dir=None, serve_api_key="plain-serve-key-1")
    create_app(keyed, make_service(keyed))
    with caplog.at_level(logging.INFO):
        logging.getLogger("paperpilot.serving.llm").warning(
            "LLM failed (%s) at %s", "key plain-serve-key-1", "http://u:pw@host:11434"
        )
        logging.getLogger("paperpilot.serving.service").info("password=%s", "hunter2")
        # uvicorn's access formatter unpacks the five arguments: they must stay a tuple
        logging.getLogger("uvicorn.access").info(
            '%s - "%s %s HTTP/%s" %d', "1.2.3.4:5", "GET", "/x?api_key=abc123", "1.1", 200
        )
    text = caplog.text
    for secret in ("plain-serve-key-1", "pw@", "hunter2", "abc123"):
        assert secret not in text, secret
    assert "LLM failed (key ***) at http://***@host:11434" in text
    assert "password=***" in text
    assert '"GET /x?' in text and ' HTTP/1.1" 200' in text  # still formatted
    access = next(r for r in caplog.records if r.name == "uvicorn.access")
    assert isinstance(access.args, tuple) and access.args[-1] == 200
