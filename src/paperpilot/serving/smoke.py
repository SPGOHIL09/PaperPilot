"""Smoke test of a running API (C2): `run_smoke` calls `/health`, `/ready`, `/v1/models`,
`/v1/search` and (unless `no_llm`) `/v1/ask/stream`, and returns one pass/fail check per step.

The stream check needs the events in the order `meta`, `passages`, `token`*, `answer` (no
`error`), and at least one citation of the answer that resolves to a passage of the stream (same
`n` and `chunk_id`). `Expectations` (Part 9, `serve smoke --expect-*`) adds one check per
expected `/v1/models` field (commit, release, bundle sha256, points, ...). `wait_ready`
(`serve smoke --ready-timeout`) polls `/ready` first, so a cold start is not a failure;
`time_to_ready` is the same poll as `bench` measures it.

Also home of the small HTTP helpers that `bench` and `parity` share: the client (with
`X-API-Key` when `serve_api_key` is set, and request ids `bench-<profile>-<nonce>-<n>`) and an
SSE line parser.
"""

import itertools
import json
import re
import secrets
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, fields
from typing import Any

import httpx
from pydantic import ValidationError

from paperpilot.config import Settings
from paperpilot.serving.requestlog import BENCH_PREFIX
from paperpilot.serving.schemas import (
    AskResponse,
    HealthResponse,
    ModelsResponse,
    Passage,
    ReadyResponse,
    SearchResponse,
)

API_KEY_HEADER = "X-API-Key"
REQUEST_ID_HEADER = "X-Request-ID"
REQUEST_ID_MAX = 64  # the API keeps a client request id only if it matches [A-Za-z0-9_-]{8,64}
DEFAULT_TIMEOUT_S = 120.0  # generous: a cold local LLM can take a while for its first answer
SMOKE_QUERY = "What does LoRA train instead of the full pretrained weights?"
SMOKE_PROFILE = "smoke"  # request ids `bench-smoke-<nonce>-<n>`
STREAM_ORDER = ("meta", "passages", "token", "answer")


# ---------- shared HTTP helpers ----------


def bench_request_id(profile: str, n: int, nonce: str = "") -> str:
    """`bench-<profile>-<nonce>-<n>` (`bench-<profile>-<n>` without a nonce): the request id of
    the n-th request of a bench, parity or smoke run. The profile is cut (and characters
    outside [A-Za-z0-9_-] replaced) so the id stays a valid request id; the API logs it as
    `auth=bench` only with a valid key."""
    suffix = f"-{nonce}-{n}" if nonce else f"-{n}"
    room = REQUEST_ID_MAX - len(BENCH_PREFIX) - len(suffix)
    safe = re.sub(r"[^A-Za-z0-9_-]", "-", profile)[:room] or "run"
    return f"{BENCH_PREFIX}{safe}{suffix}"


class RequestIds:
    """An httpx request hook numbering every request `bench-<profile>-<nonce>-1`, `-2`, ... in
    the `X-Request-ID` header (thread-safe: bench sends from a thread pool). The nonce (6 hex
    characters, new per run) keeps the ids of two runs of the same profile apart in the logs."""

    def __init__(self, profile: str, nonce: str | None = None) -> None:
        self.profile = profile
        self.nonce = secrets.token_hex(3) if nonce is None else nonce
        self._n = itertools.count(1)
        self._lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> None:
        with self._lock:
            n = next(self._n)
        request.headers[REQUEST_ID_HEADER] = bench_request_id(self.profile, n, self.nonce)


def install_request_ids(client: httpx.Client, profile: str, nonce: str | None = None) -> None:
    """Make `client` send `bench-<profile>-<nonce>-<n>` request ids (see `RequestIds`)."""
    hooks = client.event_hooks
    hooks["request"] = [*hooks.get("request", []), RequestIds(profile, nonce)]
    client.event_hooks = hooks


def make_client(
    settings: Settings,
    url: str,
    transport: httpx.BaseTransport | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    request_ids: str | None = None,
) -> httpx.Client:
    """An httpx client on `url`, sending `X-API-Key` when `settings.serve_api_key` is set, and
    with `request_ids` (a profile) the request ids `bench-<profile>-<nonce>-<n>`.

    `transport` is for tests (`httpx.MockTransport`); httpx clients are thread-safe."""
    headers = {}
    if settings.serve_api_key is not None:
        headers[API_KEY_HEADER] = settings.serve_api_key.get_secret_value()
    client = httpx.Client(base_url=url, headers=headers, timeout=timeout, transport=transport)
    if request_ids is not None:
        install_request_ids(client, request_ids)
    return client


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


@dataclass(frozen=True)
class Expectations:
    """What `/v1/models` must report (Part 9 Q0, `serve smoke --expect-*`); None: not checked.
    Each set field is one `expect_<field>` check."""

    revision: str | None = None  # app.git_commit (the image's revision label)
    release: str | None = None  # release.id
    release_sha: str | None = None  # release.file_sha256
    no_overrides: bool | None = None  # True: release.overrides is empty
    reranker: str | None = None  # the reranker name, "none" for no reranker
    points: int | None = None  # retriever.points
    chunks_digest: str | None = None  # retriever.chunks_digest
    bundle_sha: str | None = None  # bundle_sha256
    public_search: bool | None = None  # public_search


def _observed(models: ModelsResponse, name: str) -> Any:
    release = models.release
    if name == "revision":
        return models.app.git_commit
    if name == "release":
        return release.id if release else None
    if name == "release_sha":
        return release.file_sha256 if release else None
    if name == "no_overrides":
        return (not release.overrides) if release else None  # no release file: not "none"
    if name == "reranker":
        return models.reranker.name if models.reranker else "none"
    if name == "points":
        return models.retriever.points
    if name == "chunks_digest":
        return models.retriever.chunks_digest
    if name == "bundle_sha":
        return models.bundle_sha256
    if name == "public_search":
        return models.public_search
    raise KeyError(name)


def check_expectations(models: ModelsResponse | None, expect: Expectations) -> list[SmokeCheck]:
    """One `expect_<field>` check per set field of `expect` against the `/v1/models` body (all
    fail without one)."""
    checks = []
    for f in fields(expect):
        want = getattr(expect, f.name)
        if want is None:
            continue
        name = f"expect_{f.name}"
        if models is None:
            checks.append(SmokeCheck(name, False, "no /v1/models body to check"))
            continue
        got = _observed(models, f.name)
        passed = got == want
        checks.append(
            SmokeCheck(name, passed, f"{got!r}" if passed else f"expected {want!r}, got {got!r}")
        )
    return checks


# ---------- readiness wait ----------


def wait_ready(
    client: httpx.Client,
    timeout_s: float,
    *,
    expect_revision: str | None = None,
    interval_s: float = 1.0,
    backoff: float = 1.5,
    max_interval_s: float = 5.0,
    cap_requests: bool = True,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> float:
    """Seconds until `GET /ready` answers 200 and, with `expect_revision`, `/v1/models` reports
    that `app.git_commit`. Everything else (connection errors, timeouts, 429, 503, any other
    status) is retried, with pauses growing by `backoff` up to `max_interval_s`.

    TimeoutError after `timeout_s`, naming the last observed status (never a body or an
    exception text). `cap_requests` limits each request to the time left (at least 1 s), so a
    request held by a cold start cannot overrun the wait."""
    start = clock()
    left, pause = timeout_s, interval_s
    while True:
        request_timeout = min(DEFAULT_TIMEOUT_S, max(left, 1.0)) if cap_requests else None
        problem = _not_ready(client, expect_revision, request_timeout)
        elapsed = clock() - start
        if problem is None:
            return round(elapsed, 3)
        if elapsed >= timeout_s:
            raise TimeoutError(f"the API was not ready within {timeout_s:g} s (last: {problem})")
        delay = min(pause, timeout_s - elapsed)
        sleep(delay)
        left = timeout_s - elapsed - delay
        pause = min(pause * backoff, max_interval_s)


def time_to_ready(
    client: httpx.Client,
    timeout_s: float = 600.0,
    interval_s: float = 0.25,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> float:
    """`wait_ready` for a measurement (`serve bench --wait-ready`, L4): a fixed short interval
    and the client's own request timeout. Start it right after starting the service."""
    return wait_ready(
        client,
        timeout_s,
        interval_s=interval_s,
        backoff=1.0,
        cap_requests=False,
        clock=clock,
        sleep=sleep,
    )


def _not_ready(
    client: httpx.Client, expect_revision: str | None, request_timeout: float | None
) -> str | None:
    """Why the API is not ready yet (safe to print), or None if it is."""
    timeout = httpx.USE_CLIENT_DEFAULT if request_timeout is None else request_timeout
    path = "/ready"
    try:
        response = client.get(path, timeout=timeout)
        if response.status_code != 200:
            return f"{path} status {response.status_code}"
        if expect_revision is None:
            return None
        path = "/v1/models"
        response = client.get(path, timeout=timeout)
        if response.status_code != 200:
            return f"{path} status {response.status_code}"
        models = ModelsResponse.model_validate(response.json())
    except httpx.HTTPError as e:
        return f"{path} {type(e).__name__}"
    except ValueError:  # not JSON, or not a ModelsResponse (ValidationError is a ValueError)
        return f"{path} status 200, unexpected body"
    [check] = check_expectations(models, Expectations(revision=expect_revision))
    return None if check.passed else f"{path} status 200, revision: {check.reason}"


def run_smoke(
    settings: Settings,
    url: str,
    no_llm: bool = False,
    *,
    query: str = SMOKE_QUERY,
    expect: Expectations | None = None,
    transport: httpx.BaseTransport | None = None,
    client: httpx.Client | None = None,
) -> list[SmokeCheck]:
    """The C2 smoke checks against the API at `url`, plus one check per `expect` field; every
    check runs (no early stop). Requests carry the ids `bench-smoke-<nonce>-<n>`.

    `client` (tests, e.g. FastAPI's `TestClient`) replaces the client built from `url`; it is
    used as given (its own headers and hooks) and not closed."""
    expect = expect or Expectations()
    if client is not None:
        return _checks(client, no_llm, query, expect)
    with make_client(settings, url, transport, request_ids=SMOKE_PROFILE) as owned:
        return _checks(owned, no_llm, query, expect)


def _checks(
    client: httpx.Client, no_llm: bool, query: str, expect: Expectations
) -> list[SmokeCheck]:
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
    checks += check_expectations(models, expect)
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
