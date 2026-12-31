"""Public search, the search k cap, request limits and the bench exemption through the API
(`TestClient`, fake service, fake clock; no network, no models)."""

import json
import logging
import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from paperpilot.config import Settings
from paperpilot.serving.app import create_app
from paperpilot.serving.ratelimit import DAY, HOUR, RateLimiter
from serving_fakes import FakeLLM, FakeStreamLLM, make_service, make_settings

QUERY = "which model freezes pretrained weights with low-rank adapters"
KEY = "sk-secret-serve"
GOOD = {"X-API-Key": KEY}
WRONG = {"X-API-Key": "sk-wrong-key"}
T0 = 1_767_225_600.0  # 2026-01-01T00:00:00Z


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No exported PAPERPILOT_* variable leaks into the settings (make_settings skips .env)."""
    for name in [n for n in os.environ if n.startswith("PAPERPILOT_")]:
        monkeypatch.delenv(name)


class Clock:
    def __init__(self, t: float = T0 + 15) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def settings_of(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {"serve_log_dir": tmp_path / "logs", "serve_max_k": 10}
    values.update(overrides)
    return make_settings(tmp_path, **values)  # serve_api_key = KEY unless overridden


class Api:
    """A test client with a fake clock for the limiter and the fakes it was built with."""

    def __init__(self, settings: Settings, **kw: Any) -> None:
        self.settings = settings
        self.clock = Clock()
        self.llm = kw.setdefault("llm", FakeLLM())
        self.stream = kw.setdefault("streaming_llm", FakeStreamLLM())
        self.svc = make_service(settings, cache_size=0, **kw)
        app = create_app(settings, self.svc)
        app.state.limiter = RateLimiter(self.clock)
        self.c = TestClient(app, raise_server_exceptions=False)

    def search(self, headers: dict[str, str] | None = None, **body: Any) -> Any:
        return self.c.post("/v1/search", json={"query": QUERY, **body}, headers=headers or {})

    def post(self, path: str, headers: dict[str, str] | None = None, **body: Any) -> Any:
        return self.c.post(path, json={"query": QUERY, **body}, headers=headers or {})

    def logs(self) -> list[dict[str, Any]]:
        assert self.settings.serve_log_dir is not None
        return [
            json.loads(line)
            for path in sorted(self.settings.serve_log_dir.glob("requests-*.jsonl"))
            for line in path.read_text().splitlines()
        ]

    def log_text(self) -> str:
        assert self.settings.serve_log_dir is not None
        return "".join(p.read_text() for p in sorted(self.settings.serve_log_dir.iterdir()))


def xff(ip: str, **extra: str) -> dict[str, str]:
    return {"X-Forwarded-For": ip, **extra}


def assert_limited(r: Any, code: str, retry_after: int) -> None:
    assert r.status_code == 429, r.text
    assert r.headers["content-type"].startswith("application/json")
    assert r.headers["retry-after"] == str(retry_after)
    body = r.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert body["error"]["request_id"] == r.headers["x-request-id"]


# ---------- defaults ----------


def test_flags_and_limits_default_off(tmp_path: Path) -> None:
    s = Settings(_env_file=None)
    assert s.serve_public_search is False
    assert (
        s.serve_search_per_client_minute,
        s.serve_search_per_client_day,
        s.serve_search_global_per_minute,
        s.serve_search_global_per_day,
        s.serve_answers_per_client_hour,
        s.serve_answer_budget_per_day,
    ) == (0, 0, 0, 0, 0, 0)
    api = Api(settings_of(tmp_path))
    assert api.search().status_code == 401  # search still needs the key by default
    assert api.c.get("/v1/models").json()["public_search"] is False


def test_disabled_limits_never_limit(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_public_search=True))
    for _ in range(80):
        assert api.search().status_code == 200
        assert api.post("/v1/ask", GOOD).status_code == 200
    assert api.post("/v1/ask/stream", GOOD).status_code == 200


def test_public_search_needs_a_configured_key(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="serve_api_key"):
        settings_of(tmp_path, serve_api_key=None, serve_public_search=True)
    with pytest.raises(ValidationError, match="serve_api_key"):
        Settings(_env_file=None, serve_public_search=True)


def test_without_a_configured_key_nothing_changes(tmp_path: Path) -> None:
    """Dev (no key, flag off): search is open as before and k is not capped."""
    api = Api(settings_of(tmp_path, serve_api_key=None, serve_max_k=2))
    r = api.search(k=8)
    assert r.status_code == 200 and len(r.json()["passages"]) == 8


# ---------- public search ----------


def test_public_search_without_and_with_a_key(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_public_search=True))
    assert api.c.get("/v1/models").json()["public_search"] is True
    assert api.search().status_code == 200
    assert api.search(GOOD).status_code == 200
    r = api.search(WRONG)
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
    assert [(r["status"], r["auth"]) for r in api.logs()] == [
        (200, "public"),
        (200, "keyed"),
        (401, "public"),  # a wrong key is never downgraded to a public request
    ]
    assert KEY not in api.log_text() and "sk-wrong-key" not in api.log_text()


def test_an_empty_key_header_counts_as_no_key(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_public_search=True))
    assert api.search({"X-API-Key": ""}).status_code == 200
    assert api.post("/v1/ask", {"X-API-Key": ""}).status_code == 401


def test_public_search_does_not_open_the_other_endpoints(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_public_search=True))
    assert api.post("/v1/ask").status_code == 401
    assert api.post("/v1/ask/stream").status_code == 401
    assert api.c.get("/v1/papers").status_code == 401
    r = api.c.post("/v1/feedback", json={"request_id": "a", "rating": "up"})
    assert r.status_code == 401
    for headers in (WRONG, {"X-Request-ID": "bench-sneaky-01"}):
        assert api.post("/v1/ask", headers).status_code == 401
        assert api.post("/v1/ask/stream", headers).status_code == 401
    assert api.llm.requests == [] and api.stream.requests == []


def test_open_endpoints_are_never_limited(tmp_path: Path) -> None:
    api = Api(
        settings_of(
            tmp_path,
            serve_public_search=True,
            serve_search_per_client_minute=1,
            serve_search_global_per_minute=1,
            serve_answer_budget_per_day=1,
        )
    )
    for _ in range(20):
        assert api.c.get("/health").status_code == 200
        assert api.c.get("/ready").status_code == 200
        assert api.c.get("/v1/models").status_code == 200
    assert api.search().status_code == 200  # the limits were not used by the open endpoints


# ---------- the k cap ----------


def test_public_search_caps_k_and_keyed_search_does_not(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_public_search=True, serve_max_k=2))
    assert len(api.search(k=8).json()["passages"]) == 2  # silently capped, like ask
    assert len(api.search(k=1).json()["passages"]) == 1
    assert len(api.search(GOOD, k=8).json()["passages"]) == 8
    bench = {**GOOD, "X-Request-ID": "bench-parity-01"}
    assert len(api.search(bench, k=8).json()["passages"]) == 8
    unkeyed_bench = {"X-Request-ID": "bench-parity-02"}
    assert len(api.search(unkeyed_bench, k=8).json()["passages"]) == 2
    assert api.search(k=51).status_code == 422  # MAX_K still bounds everyone
    assert [r["k"] for r in api.logs()[:2]] == [8, 1]  # the log keeps the requested k


def test_public_search_default_k_is_top_k(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_public_search=True, serve_max_k=10, top_k=5))
    assert len(api.search().json()["passages"]) == 5


# ---------- search limits ----------


def test_per_client_minute_limit_and_rollover(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_public_search=True, serve_search_per_client_minute=2))
    assert api.search().status_code == 200
    assert api.search().status_code == 200
    assert_limited(api.search(), "rate_limited", 45)  # the clock is 15 s into the minute
    api.clock.t = T0 + 60
    assert api.search().status_code == 200


def test_keyed_search_is_not_limited(tmp_path: Path) -> None:
    api = Api(
        settings_of(
            tmp_path,
            serve_public_search=True,
            serve_search_per_client_minute=1,
            serve_search_global_per_minute=1,
        )
    )
    assert api.search().status_code == 200
    assert api.search().status_code == 429
    for _ in range(30):
        assert api.search(GOOD).status_code == 200


def test_search_clients_are_counted_by_the_last_forwarded_entry(tmp_path: Path) -> None:
    api = Api(
        settings_of(
            tmp_path,
            serve_public_search=True,
            serve_search_per_client_minute=1,
            serve_client_ip_header="X-Forwarded-For",
        )
    )
    assert api.search(xff("6.6.6.1, 1.1.1.1")).status_code == 200
    # Spoofed leftmost entries do not make a new client.
    assert api.search(xff("6.6.6.2, 1.1.1.1")).status_code == 429
    assert api.search(xff("1.1.1.1")).status_code == 429
    assert api.search(xff("1.1.1.1, 2.2.2.2")).status_code == 200  # another client
    # Without the header: the socket peer (one more client).
    assert api.search().status_code == 200
    assert api.search().status_code == 429


def test_the_header_is_ignored_unless_configured(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_public_search=True, serve_search_per_client_minute=1))
    assert api.search(xff("1.1.1.1")).status_code == 200
    assert api.search(xff("2.2.2.2")).status_code == 429  # same socket peer


def test_global_search_limits(tmp_path: Path) -> None:
    api = Api(
        settings_of(
            tmp_path,
            serve_public_search=True,
            serve_search_global_per_minute=3,
            serve_search_global_per_day=4,
            serve_client_ip_header="X-Forwarded-For",
        )
    )
    assert [api.search(xff(f"1.1.1.{i}")).status_code for i in range(4)] == [200, 200, 200, 429]
    api.clock.t = T0 + 60
    assert api.search(xff("1.1.1.9")).status_code == 200
    assert_limited(api.search(xff("1.1.1.10")), "rate_limited", DAY - 60)


def test_per_client_day_limit(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_public_search=True, serve_search_per_client_day=2))
    api.search()
    api.search()
    api.clock.t = T0 + 5 * HOUR
    assert_limited(api.search(), "rate_limited", 19 * HOUR)


def test_failed_requests_use_no_search_quota(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_public_search=True, serve_search_per_client_minute=1))
    assert api.search(WRONG).status_code == 401
    assert api.c.post("/v1/search", json={"query": ""}).status_code == 422
    assert api.search().status_code == 200


def test_search_validation_comes_before_the_limit(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_public_search=True, serve_search_per_client_minute=1))
    for _ in range(3):
        assert api.search(paper_id="9999.99999").status_code == 404
    assert api.search().status_code == 200  # the unknown paper used no quota
    assert api.search().status_code == 429
    assert api.search(paper_id="9999.99999").status_code == 404  # validated first, even now


def test_unkeyed_bench_prefix_is_not_exempt(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_public_search=True, serve_search_per_client_minute=1))
    assert api.search({"X-Request-ID": "bench-spoofed-01"}).status_code == 200
    assert api.search({"X-Request-ID": "bench-spoofed-02"}).status_code == 429
    for i in range(10):
        r = api.search({**GOOD, "X-Request-ID": f"bench-q3-{i:04d}"})
        assert r.status_code == 200
    assert [r["auth"] for r in api.logs()] == ["public", "public"] + ["bench"] * 10


# ---------- answer limits ----------


def test_answer_limit_per_client_covers_ask_and_stream(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_answers_per_client_hour=2))
    assert api.post("/v1/ask", GOOD).status_code == 200
    assert api.post("/v1/ask/stream", GOOD).status_code == 200
    assert_limited(api.post("/v1/ask", GOOD), "rate_limited", HOUR - 15)
    assert_limited(api.post("/v1/ask/stream", GOOD), "rate_limited", HOUR - 15)
    api.clock.t = T0 + HOUR
    assert api.post("/v1/ask", GOOD).status_code == 200


def test_stream_is_rejected_before_it_opens(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_answers_per_client_hour=1))
    assert api.post("/v1/ask/stream", GOOD).status_code == 200
    calls = len(api.stream.requests)
    r = api.post("/v1/ask/stream", GOOD)
    assert_limited(r, "rate_limited", HOUR - 15)
    assert "event:" not in r.text
    assert len(api.stream.requests) == calls  # no generation started
    assert api.logs()[-1]["endpoint"] == "/v1/ask/stream"
    assert (api.logs()[-1]["status"], api.logs()[-1]["error"]) == (429, "rate_limited")


def test_daily_budget_and_rejected_requests_do_not_use_it(tmp_path: Path) -> None:
    api = Api(
        settings_of(
            tmp_path,
            serve_answers_per_client_hour=1,
            serve_answer_budget_per_day=3,
            serve_client_ip_header="X-Forwarded-For",
        )
    )
    assert api.post("/v1/ask", {**GOOD, **xff("1.1.1.1")}).status_code == 200
    for _ in range(5):  # rejected per client: the budget is not used
        assert api.post("/v1/ask", {**GOOD, **xff("1.1.1.1")}).status_code == 429
    # Requests that fail validation or name an unknown paper use nothing either.
    assert api.post("/v1/ask", {**GOOD, **xff("1.1.1.2")}, k=0).status_code == 422
    r = api.post("/v1/ask", {**GOOD, **xff("1.1.1.2")}, paper_id="9999.99999")
    assert r.status_code == 404
    r = api.post("/v1/ask/stream", {**GOOD, **xff("1.1.1.2")}, paper_id="9999.99999")
    assert r.status_code == 404
    assert api.post("/v1/ask", {**GOOD, **xff("1.1.1.2")}).status_code == 200
    assert api.post("/v1/ask/stream", {**GOOD, **xff("1.1.1.3")}).status_code == 200
    api.clock.t = T0 + 2 * HOUR  # a new hour, the same day
    r = api.post("/v1/ask", {**GOOD, **xff("1.1.1.4")})
    assert_limited(r, "answer_budget_exhausted", DAY - 2 * HOUR)
    r = api.post("/v1/ask/stream", {**GOOD, **xff("1.1.1.4")})
    assert_limited(r, "answer_budget_exhausted", DAY - 2 * HOUR)
    api.clock.t = T0 + DAY  # UTC midnight
    assert api.post("/v1/ask", {**GOOD, **xff("1.1.1.4")}).status_code == 200


def test_a_busy_ask_gives_back_its_answer_quota(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_answers_per_client_hour=1, serve_answer_budget_per_day=1))
    assert api.svc._answer_slots.acquire(blocking=False)  # another answer holds the slot
    for _ in range(3):
        r = api.post("/v1/ask", GOOD)
        assert (r.status_code, r.json()["error"]["code"]) == (429, "busy")
    api.svc._answer_slots.release()
    assert api.post("/v1/ask", GOOD).status_code == 200  # neither limit was used
    assert_limited(api.post("/v1/ask", GOOD), "answer_budget_exhausted", DAY - 15)


def test_a_busy_stream_gives_back_its_answer_quota(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_answers_per_client_hour=1, serve_answer_budget_per_day=1))
    assert api.svc._answer_slots.acquire(blocking=False)
    for _ in range(3):
        r = api.post("/v1/ask/stream", GOOD)
        assert r.status_code == 200 and '"code":"busy"' in r.text.replace(" ", "")
    api.svc._answer_slots.release()
    r = api.post("/v1/ask/stream", GOOD)
    assert r.status_code == 200 and "event: answer" in r.text  # neither limit was used
    assert_limited(api.post("/v1/ask/stream", GOOD), "answer_budget_exhausted", DAY - 15)


def test_a_failed_answer_still_counts(tmp_path: Path) -> None:
    """Only `busy` is given back: an answer that fails after admission (here the LLM) counts."""
    api = Api(
        settings_of(tmp_path, serve_answer_budget_per_day=1),
        llm=FakeLLM(error=RuntimeError("boom")),
    )
    assert api.post("/v1/ask", GOOD).status_code == 502
    assert_limited(api.post("/v1/ask", GOOD), "answer_budget_exhausted", DAY - 15)


def test_keyed_bench_is_exempt_from_the_client_limit_not_the_budget(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_answers_per_client_hour=1, serve_answer_budget_per_day=5))
    for i in range(5):
        r = api.post("/v1/ask/stream", {**GOOD, "X-Request-ID": f"bench-q2-{i:04d}"})
        assert r.status_code == 200
    r = api.post("/v1/ask", {**GOOD, "X-Request-ID": "bench-q2-0005"})
    assert_limited(r, "answer_budget_exhausted", DAY - 15)
    assert [r["auth"] for r in api.logs()] == ["bench"] * 6


def test_unkeyed_bench_gets_no_answer_exemption_without_a_key_configured(
    tmp_path: Path,
) -> None:
    """Dev (no key): the prefix still labels the log "bench" but exempts nothing."""
    api = Api(settings_of(tmp_path, serve_api_key=None, serve_answers_per_client_hour=1))
    assert api.post("/v1/ask", {"X-Request-ID": "bench-dev-0001"}).status_code == 200
    assert api.post("/v1/ask", {"X-Request-ID": "bench-dev-0002"}).status_code == 429
    assert [r["auth"] for r in api.logs()] == ["bench", "bench"]


# ---------- what a rejection reveals and logs ----------


@pytest.mark.parametrize("endpoint", ["/v1/search", "/v1/ask", "/v1/ask/stream"])
def test_rejections_are_logged_without_ip_or_key(tmp_path: Path, endpoint: str) -> None:
    api = Api(
        settings_of(
            tmp_path,
            serve_public_search=True,
            serve_search_per_client_minute=1,
            serve_answers_per_client_hour=1,
            serve_client_ip_header="X-Forwarded-For",
        )
    )
    headers = xff("6.6.6.6, 203.0.113.77")
    if endpoint != "/v1/search":
        headers.update(GOOD)
    assert api.post(endpoint, headers).status_code == 200
    r = api.post(endpoint, {**headers, "X-Request-ID": "request-limited"})
    assert r.status_code == 429
    record = api.logs()[-1]
    assert (record["endpoint"], record["status"], record["error"]) == (
        endpoint,
        429,
        "rate_limited",
    )
    assert record["request_id"] == "request-limited"
    assert record["auth"] == ("public" if endpoint == "/v1/search" else "keyed")
    text = api.log_text()
    for secret in ("203.0.113.77", "6.6.6.6", "testclient", KEY):
        assert secret not in text
        assert secret not in r.text
    # The admitted request logged its query; the rejected one only the query's length.
    assert api.logs()[-2]["query"] == QUERY
    assert "query" not in record and record["query_len"] == len(QUERY)


def test_a_budget_rejection_is_logged_without_the_query(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_answer_budget_per_day=1))
    assert api.post("/v1/ask", GOOD).status_code == 200
    assert api.post("/v1/ask", GOOD).status_code == 429
    record = api.logs()[-1]
    assert record["error"] == "answer_budget_exhausted"
    assert "query" not in record and record["query_len"] == len(QUERY)
    assert api.post("/v1/ask", GOOD, paper_id="9999.99999").status_code == 404
    assert api.logs()[-1]["query"] == QUERY  # other failures keep it (serve_log_queries)


def test_retry_after_is_exposed_to_browsers(tmp_path: Path) -> None:
    api = Api(settings_of(tmp_path, serve_cors_origins=["http://localhost:5173"]))
    r = api.c.get("/health", headers={"Origin": "http://localhost:5173"})
    assert "retry-after" in r.headers["access-control-expose-headers"].lower()


@pytest.mark.parametrize(
    ("overrides", "warned"),
    [
        ({"serve_search_per_client_minute": 5}, True),
        ({"serve_answers_per_client_hour": 5}, True),
        ({"serve_search_per_client_minute": 5, "serve_client_ip_header": "X-Forwarded-For"}, False),
        ({"serve_search_global_per_minute": 5}, False),  # no per-client limit
        # the answer limit counts keyed callers: it warns without public search too
        ({"serve_answers_per_client_hour": 5, "serve_public_search": False}, True),
        # search limits count only unkeyed callers: none without public search and with a key
        ({"serve_search_per_client_minute": 5, "serve_public_search": False}, False),
        # ... but an API without a key has only unkeyed callers
        (
            {
                "serve_search_per_client_minute": 5,
                "serve_public_search": False,
                "serve_api_key": None,
            },
            True,
        ),
    ],
)
def test_warns_when_every_public_client_would_share_one_limit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, overrides: dict[str, Any], warned: bool
) -> None:
    settings = settings_of(tmp_path, **({"serve_public_search": True} | overrides))
    with caplog.at_level(logging.WARNING, logger="paperpilot.serving.app"):
        create_app(settings, make_service(settings))
    assert ("serve_client_ip_header" in caplog.text) is warned


def test_a_limited_public_search_looks_the_same_with_or_without_a_configured_key(
    tmp_path: Path,
) -> None:
    """Public search with a key, and a dev API with no key (search open to everyone)."""
    bodies = []
    for key in (KEY, None):
        api = Api(
            settings_of(
                tmp_path / str(key),
                serve_api_key=key,
                serve_public_search=key is not None,
                serve_search_per_client_minute=1,
            )
        )
        api.search()
        r = api.search({"X-Request-ID": "request-same-1"})
        assert_limited(r, "rate_limited", 45)
        bodies.append(r.json())
    assert bodies[0] == bodies[1]
    assert "key" not in json.dumps(bodies[0]).lower()
