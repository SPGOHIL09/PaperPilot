"""The HTTP API (FastAPI): `create_app` builds it, `run_api` serves it with uvicorn.

Endpoints are sync `def`s, so FastAPI runs them in its threadpool; `ServingService` does the
work (with its own retrieval lock and generation semaphore). `POST /v1/ask/stream` streams
server-sent events over POST with `fastapi.sse.EventSourceResponse` (keep-alive comment every
15 s, `Cache-Control: no-cache`, `X-Accel-Buffering: no`). The request is validated in a
dependency, before the stream opens, so an unknown paper or mode still gets a 404 / 422 status;
later failures arrive as an `error` event.

The stream is an async generator that pulls each event from the service's sync generator in
the threadpool and, however it ends (finished, failed, or the client went away), closes that
generator in the threadpool: that frees the generation slot, closes the LLM stream and writes
the request log line. A request-scoped dependency closes the stream when the request ends, so
the cleanup never waits for garbage collection.

Every response carries `X-Request-ID` (the client's, if it matches `[A-Za-z0-9_-]{8,64}`, else
a new one) and every error body is an `ErrorResponse` with a stable code. With `serve_api_key`
set, `/v1/papers`, the query and the feedback endpoints need `X-API-Key`; `/health`, `/ready`
and `/v1/models` stay open. With `serve_public_search`, `/v1/search` also takes callers without a
key (a wrong key is still a 401); such a public caller gets k capped at `serve_max_k`.

Limits (`serving.ratelimit`, in memory, 0 = off) are checked after the key and the request body,
before any work, and a limited request gets a 429 with `Retry-After` (a stream: before it opens):
public search callers per client and globally; answers per client per hour and per UTC day
globally. A request with a valid key and a `bench-` request id is exempt from all but the daily
answer budget. The client is the socket peer or `serve_client_ip_header`; it is never logged.

Log records of the serving and uvicorn loggers are redacted (configured secrets, URL
credentials, token-like strings).
"""

import hmac
import importlib
import json
import logging
import re
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, cast

import anyio
from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.sse import EventSourceResponse, ServerSentEvent
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from paperpilot.config import Settings, get_settings
from paperpilot.serving.errors import (
    AnswerBudgetExhausted,
    Busy,
    Internal,
    NotReady,
    RateLimited,
    ServingError,
    Unauthorized,
)
from paperpilot.serving.ratelimit import (
    RateLimiter,
    Rule,
    answer_budget_rule,
    answer_client_rule,
    client_id,
    search_rules,
)
from paperpilot.serving.redact import install_log_redaction, secrets_of
from paperpilot.serving.requestlog import BENCH_PREFIX, AuthClass, RequestLog, auth_class
from paperpilot.serving.schemas import (
    AskRequest,
    AskResponse,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelsResponse,
    PapersResponse,
    ReadyResponse,
    SearchRequest,
    SearchResponse,
)
from paperpilot.serving.service import (
    AnswerEvent,
    AskEvent,
    ErrorEvent,
    ServingService,
    error_body,
)

log = logging.getLogger(__name__)

API_VERSION = "1.0.0"  # the HTTP contract (tests/fixtures/openapi_v1.json), not the package
UI_DIR = Path(__file__).parent / "ui"
REQUEST_ID_HEADER = "X-Request-ID"
API_KEY_HEADER = "X-API-Key"
_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")
LOGGED_ENDPOINTS = frozenset({"/v1/search", "/v1/ask", "/v1/ask/stream"})
LIMIT_CODES = frozenset({RateLimited.CODE, AnswerBudgetExhausted.CODE})  # logged without query


def _errors(*statuses: int, stream: bool = False) -> dict[int | str, dict[str, Any]]:
    """OpenAPI error responses. A streaming route's errors are JSON too (sent before the
    stream opens), so they reference `ErrorResponse` explicitly instead of the route's media
    type (other routes register the schema)."""
    if stream:
        ref = {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}
        return {s: {"description": "Error", "content": {"application/json": ref}} for s in statuses}
    return {s: {"model": ErrorResponse} for s in statuses}


# ---------- request id ----------


class RequestIdMiddleware:
    """Puts the request id on `request.state.request_id` and the `X-Request-ID` header."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        given = Headers(scope=scope).get(REQUEST_ID_HEADER)
        rid = given if given and _REQUEST_ID.fullmatch(given) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = rid

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = rid
            await send(message)

        await self.app(scope, receive, send_with_id)


def request_id(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    return rid if isinstance(rid, str) else uuid.uuid4().hex


# ---------- dependencies ----------


def get_service(request: Request) -> ServingService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise NotReady()
    return service


def get_requestlog(request: Request) -> RequestLog:
    return request.app.state.requestlog


_api_key = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def _check_key(request: Request, key: str | None, optional: bool) -> None:
    """401 unless the configured key was sent (`optional`: or no key at all was sent); a match
    sets `request.state.keyed` (the log's `auth`). Without a configured key every request
    passes and none is "keyed". A key that was sent and is wrong is always a 401."""
    expected = request.app.state.settings.serve_api_key
    if expected is None:
        return
    if key is None and optional:
        return
    if key is None or not hmac.compare_digest(key.encode(), expected.get_secret_value().encode()):
        raise Unauthorized()
    request.state.keyed = True


def require_api_key(request: Request, key: Annotated[str | None, Depends(_api_key)]) -> None:
    _check_key(request, key, optional=False)


def search_api_key(request: Request, key: Annotated[str | None, Depends(_api_key)]) -> None:
    """`require_api_key`, except that with `serve_public_search` a request without a key passes
    (as a public caller)."""
    _check_key(request, key, optional=request.app.state.settings.serve_public_search)


def is_keyed(request: Request) -> bool:
    return getattr(request.state, "keyed", False) is True


def is_bench(request: Request) -> bool:
    """Exempt from the public search and per-client answer limits: a valid key AND a `bench-`
    request id (anyone can send the prefix; only the key holder gets the exemption)."""
    return is_keyed(request) and request_id(request).startswith(BENCH_PREFIX)


def request_auth(request: Request) -> AuthClass:
    """The request log's `auth` class of this request (see `requestlog.auth_class`)."""
    configured = request.app.state.settings.serve_api_key is not None
    return auth_class(request_id(request), is_keyed(request), configured)


def request_client(request: Request) -> str:
    """The client this request is counted against (see `ratelimit.client_id`); never logged."""
    header = request.app.state.settings.serve_client_ip_header
    values = request.headers.getlist(header) if header.strip() else []
    peer = request.client.host if request.client is not None else None
    return client_id(header, values, peer)


def admit(request: Request, rules: Sequence[Rule]) -> None:
    """Count the request in `rules`, or raise `RateLimited` / `AnswerBudgetExhausted` (429)."""
    if not rules:
        return
    limiter: RateLimiter = request.app.state.limiter
    rejection = limiter.admit(rules, request_client(request))
    if rejection is None:
        return
    if rejection.rule.code == "answer_budget_exhausted":
        raise AnswerBudgetExhausted(rejection.retry_after)
    raise RateLimited(rejection.retry_after)


def admit_answer(request: Request) -> None:
    """The answer limits: the daily budget (everyone) and the per-client hourly limit (all but
    keyed bench requests). Checked together, so a rejected request uses neither.

    A request is counted when it is admitted, before the service runs, so an answer served from
    the cache (or the abstention for no context) and an answer that fails later (LLM error,
    timeout, a stream the client left) count against both limits. Only a `busy` refusal (no free
    generation slot, nothing generated) is given back, by `refund_answer`."""
    settings = request.app.state.settings
    rules = answer_budget_rule(settings)
    if not is_bench(request):
        rules += answer_client_rule(settings)
    admit(request, rules)
    request.state.answer_rules = rules


def refund_answer(request: Request) -> None:
    """Give back the answer limits this request was admitted under (see `admit_answer`)."""
    rules: Sequence[Rule] = getattr(request.state, "answer_rules", ())
    if rules:
        limiter: RateLimiter = request.app.state.limiter
        limiter.refund(rules, request_client(request))


ServiceDep = Annotated[ServingService, Depends(get_service)]
RequestLogDep = Annotated[RequestLog, Depends(get_requestlog)]


def validated_ask(req: AskRequest, request: Request, service: ServiceDep) -> AskRequest:
    """The streamed request, validated before the stream opens (real 404 / 422 statuses)."""
    request.state.log_req = req
    service.validate(req)
    admit_answer(request)
    return req


# ---------- SSE ----------

_END = object()


async def sse_events(
    service: ServingService,
    req: AskRequest,
    rid: str,
    requestlog: RequestLog,
    auth: AuthClass | None = None,
    on_busy: Callable[[], None] | None = None,
) -> AsyncGenerator[ServerSentEvent, None]:
    """The service's ask events as SSE events, each pulled from the sync generator in the
    threadpool. On exit (end, error, cancellation, `aclose()`) the sync generator is closed in
    the threadpool (shielded from cancellation): its generation slot is freed and its LLM stream
    closed; then the request is logged (status 499 if the stream did not finish). `on_busy` is
    called once if the stream ends with a `busy` error (to give back the answer limits)."""
    events = service.ask_events(req, rid)
    status, code = 200, None
    response: AskResponse | None = None
    finished = False
    try:
        while True:
            item = await run_in_threadpool(next, events, _END)
            if item is _END:
                break
            event = cast(AskEvent, item)
            if isinstance(event, ErrorEvent):
                status, code = event.status, event.error.code
                if code == Busy.CODE and on_busy is not None:
                    on_busy()
            elif isinstance(event, AnswerEvent):
                response = event.response
            yield ServerSentEvent(event=event.EVENT, data=event)
        finished = True
    finally:
        with anyio.CancelScope(shield=True):
            await run_in_threadpool(events.close)
        if not finished:
            log.info("client_disconnected request_id=%s", rid)
            status, code = 499, code or "client_disconnected"
        requestlog.request(
            endpoint="/v1/ask/stream",
            status=status,
            request_id=rid,
            req=req,
            response=response,
            error_code=code,
            info=service.info,
            auth=auth,
        )


class StreamGuard:
    """Holds a request's SSE stream so the request's teardown can close it (see `stream_guard`)."""

    def __init__(self) -> None:
        self.stream: AsyncGenerator[ServerSentEvent, None] | None = None


async def stream_guard() -> AsyncIterator[StreamGuard]:
    """Request-scoped: when the request ends, `aclose()` the stream it started. FastAPI may stop
    iterating an endpoint generator without closing it (the client went away while an event
    was being sent); closing it here runs `sse_events`' cleanup now, not at garbage collection.
    A stream that already ended is not affected."""
    guard = StreamGuard()
    try:
        yield guard
    finally:
        if guard.stream is not None:
            with anyio.CancelScope(shield=True):
                try:
                    await guard.stream.aclose()
                except RuntimeError:  # pragma: no cover - still running: it closes itself
                    log.warning("the SSE stream was still running at request teardown")


# ---------- errors ----------


def _log_failure(request: Request, status: int, code: str) -> None:
    path = request.url.path
    if path not in LOGGED_ENDPOINTS:
        return
    requestlog: RequestLog | None = getattr(request.app.state, "requestlog", None)
    if requestlog is None:
        return
    service = getattr(request.app.state, "service", None)
    requestlog.request(
        endpoint=path,
        status=status,
        request_id=request_id(request),
        req=getattr(request.state, "log_req", None),
        error_code=code,
        info=service.info if service is not None else None,
        auth=request_auth(request),
        log_query=code not in LIMIT_CODES,  # a limited flood must not fill the log with text
    )


def _error_response(request: Request, err: ServingError) -> JSONResponse:
    rid = request_id(request)
    _log_failure(request, err.status, err.code)
    body = ErrorResponse(error=error_body(err, rid))
    headers = {REQUEST_ID_HEADER: rid}
    retry_after = getattr(err, "retry_after", None)
    if isinstance(retry_after, int):
        headers["Retry-After"] = str(retry_after)
    return JSONResponse(body.model_dump(), status_code=err.status, headers=headers)


async def _on_serving_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ServingError)
    return _error_response(request, exc)


async def _on_validation_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    parts = [
        f"{'.'.join(str(x) for x in e.get('loc', ()))}: {e.get('msg', '')}" for e in exc.errors()
    ]
    message = "; ".join(parts)[:1000] or "invalid request"
    return _error_response(request, ServingError(422, "validation_error", message))


async def _on_unexpected(request: Request, exc: Exception) -> JSONResponse:
    log.error("internal error request_id=%s", request_id(request), exc_info=exc)
    return _error_response(request, Internal())


# ---------- the app ----------


def create_app(settings: Settings | None = None, service: ServingService | None = None) -> FastAPI:
    """The API. With `service` (tests) nothing is loaded; otherwise the lifespan loads it with
    `serving.loader.load_service(settings)` and closes it on shutdown."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned: Any = None
        if app.state.service is None:
            loader = importlib.import_module("paperpilot.serving.loader")
            owned = loader.load_service(settings)
            app.state.service = owned
        try:
            yield
        finally:
            if owned is not None:
                app.state.service = None
                close = getattr(owned, "close", None)
                if callable(close):
                    close()

    app = FastAPI(
        title="PaperPilot API",
        version=API_VERSION,
        description="RAG over AI research papers: search, cited answers (streamed), feedback.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.service = service
    app.state.requestlog = RequestLog.from_settings(settings)
    app.state.limiter = RateLimiter()
    install_log_redaction(secrets_of(settings))
    # Search limits count only unkeyed callers (public search, or an API without a key); the
    # answer limit counts keyed callers too.
    unkeyed_search = settings.serve_public_search or settings.serve_api_key is None
    per_client_limits = settings.serve_answers_per_client_hour > 0 or (
        unkeyed_search and any(r.per_client for r in search_rules(settings))
    )
    if per_client_limits and not settings.serve_client_ip_header:
        log.warning(
            "per-client limits but no serve_client_ip_header: behind a proxy (e.g. Cloud Run) "
            "every caller is the same client and shares one limit"
        )

    if settings.serve_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.serve_cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", API_KEY_HEADER, REQUEST_ID_HEADER],
            expose_headers=[REQUEST_ID_HEADER, "Retry-After"],
        )
    app.add_middleware(RequestIdMiddleware)
    app.add_exception_handler(ServingError, _on_serving_error)
    app.add_exception_handler(RequestValidationError, _on_validation_error)
    app.add_exception_handler(Exception, _on_unexpected)

    keyed = [Depends(require_api_key)]

    @app.get("/health", tags=["ops"])
    def health() -> HealthResponse:
        """Liveness: the process answers (never touches the index, models or LLM)."""
        return HealthResponse()

    @app.get("/ready", tags=["ops"], responses={503: {"model": ReadyResponse}})
    def ready(request: Request) -> JSONResponse:
        """Readiness: 200 when the index and models are loaded and the guards passed, else 503
        with the problems."""
        svc: ServingService | None = request.app.state.service
        body = (
            svc.ready()
            if svc is not None
            else ReadyResponse(ready=False, problems=["the service is not loaded"])
        )
        return JSONResponse(body.model_dump(), status_code=200 if body.ready else 503)

    @app.get("/v1/models", tags=["info"], responses=_errors(503))
    def models(svc: ServiceDep) -> ModelsResponse:
        """The retriever, reranker and LLM in use, with digests and labels."""
        return svc.models().model_copy(update={"public_search": settings.serve_public_search})

    @app.get("/v1/papers", tags=["info"], dependencies=keyed, responses=_errors(401, 422, 503))
    def papers(
        svc: ServiceDep,
        q: Annotated[str | None, Query(max_length=200)] = None,
        limit: Annotated[int, Query(ge=1, le=10000)] = 50,
    ) -> PapersResponse:
        """The paper catalog, filtered by id, title or author (case-insensitive). Needs
        `X-API-Key` when the API has a key (the catalog is private data)."""
        return svc.papers(q, limit)

    @app.post(
        "/v1/search",
        tags=["query"],
        dependencies=[Depends(search_api_key)],
        responses=_errors(401, 404, 422, 429, 500, 503),
    )
    def search(
        req: SearchRequest, request: Request, svc: ServiceDep, requestlog: RequestLogDep
    ) -> SearchResponse:
        """Retrieval (and optional reranking) only. Needs `X-API-Key` when the API has a key,
        unless search is public (`/v1/models` `public_search`): then a caller without a key gets
        k capped at the service's maximum and per-client and global limits (429)."""
        request.state.log_req = req
        rid = request_id(request)
        public = not is_keyed(request)
        if public:
            svc.validate(req)  # a request that fails validation uses no search quota
            admit(request, search_rules(settings))
        resp = svc.search(req, rid, cap_k=public and settings.serve_public_search)
        requestlog.request(
            endpoint="/v1/search", status=200, request_id=rid, req=req, response=resp,
            info=svc.info, auth=request_auth(request),
        )  # fmt: skip
        return resp

    @app.post(
        "/v1/ask",
        tags=["query"],
        dependencies=keyed,
        responses=_errors(401, 404, 422, 429, 500, 502, 503, 504),
    )
    def ask(
        req: AskRequest, request: Request, svc: ServiceDep, requestlog: RequestLogDep
    ) -> AskResponse:
        """Retrieval + generation, one JSON reply with citations."""
        request.state.log_req = req
        rid = request_id(request)
        svc.validate(req)  # a request that fails validation uses no answer quota
        admit_answer(request)
        try:
            resp = svc.ask(req, rid)
        except Busy:
            refund_answer(request)  # nothing was generated
            raise
        requestlog.request(
            endpoint="/v1/ask", status=200, request_id=rid, req=req, response=resp,
            info=svc.info, auth=request_auth(request),
        )  # fmt: skip
        return resp

    @app.post(
        "/v1/ask/stream",
        tags=["query"],
        dependencies=keyed,
        response_class=EventSourceResponse,
        responses=_errors(401, 404, 422, 429, 500, 503, stream=True),
    )
    async def ask_stream(
        req: Annotated[AskRequest, Depends(validated_ask)],
        request: Request,
        svc: ServiceDep,
        requestlog: RequestLogDep,
        guard: Annotated[StreamGuard, Depends(stream_guard)],
    ) -> AsyncIterator[ServerSentEvent]:
        """`/v1/ask` as server-sent events: `meta`, `passages`, `token`*, then `answer`, or an
        `error` event (with status and code) if generation fails after the stream opened."""
        guard.stream = stream = sse_events(
            svc,
            req,
            request_id(request),
            requestlog,
            request_auth(request),
            on_busy=lambda: refund_answer(request),
        )
        async for event in stream:
            yield event

    @app.post(
        "/v1/feedback",
        tags=["query"],
        status_code=202,
        dependencies=keyed,
        responses=_errors(401, 422),
    )
    def feedback(
        req: FeedbackRequest, request: Request, requestlog: RequestLogDep
    ) -> FeedbackResponse:
        """A thumbs up/down (and comment) on an answer, appended to the feedback log."""
        rid = request_id(request)
        return FeedbackResponse(request_id=rid, stored=requestlog.feedback(req, rid))

    if (UI_DIR / "index.html").is_file():
        app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")
    return app


# ---------- entry points for the CLI ----------


def run_api(
    settings: Settings | None = None,
    host: str | None = None,
    port: int | None = None,
    reload: bool = False,
) -> None:
    """Serve the API with uvicorn (one worker: the models and locks live in this process).

    With `reload`, uvicorn imports the app factory itself, so settings come from the
    environment (`PAPERPILOT_*` / .env) rather than from `settings`."""
    import uvicorn

    settings = settings or get_settings()
    host = host or settings.serve_host
    port = port or settings.serve_port
    if reload:
        uvicorn.run(
            "paperpilot.serving.app:create_app",
            factory=True,
            host=host,
            port=port,
            reload=True,
            workers=1,
        )
    else:
        uvicorn.run(create_app(settings), host=host, port=port, workers=1)


def openapi_json() -> str:
    """The OpenAPI schema as stable JSON (sorted keys); nothing is loaded."""
    schema = create_app(
        Settings(  # type: ignore[call-arg]
            _env_file=None, serve_cors_origins=[], serve_log_dir=None, serve_public_search=False
        )
    ).openapi()
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def print_openapi() -> None:
    print(openapi_json(), end="")
