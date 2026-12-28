"""The HTTP API (FastAPI): `create_app` builds it, `run_api` serves it with uvicorn.

Endpoints are sync `def`s, so FastAPI runs them in its threadpool; `ServingService` does the
work (with its own retrieval lock and generation semaphore). `POST /v1/ask/stream` streams
server-sent events over POST with `fastapi.sse.EventSourceResponse` (keep-alive comment every
15 s, `Cache-Control: no-cache`, `X-Accel-Buffering: no`). The request is validated in a
dependency, before the stream opens, so an unknown paper or mode still gets a 404 / 422 status;
later failures arrive as an `error` event.

Every response carries `X-Request-ID` (the client's, if well formed, else a new one) and every
error body is an `ErrorResponse` with a stable code. With `serve_api_key` set, the query and
feedback endpoints need `X-API-Key`; `/health`, `/ready` and `/v1/models` stay open.
"""

import hmac
import importlib
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.sse import EventSourceResponse, ServerSentEvent
from starlette.datastructures import Headers, MutableHeaders
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from paperpilot.config import Settings, get_settings
from paperpilot.serving.errors import Internal, NotReady, ServingError, Unauthorized
from paperpilot.serving.requestlog import RequestLog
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
from paperpilot.serving.service import AnswerEvent, ErrorEvent, ServingService, error_body

log = logging.getLogger(__name__)

API_VERSION = "1.0.0"  # the HTTP contract (tests/fixtures/openapi_v1.json), not the package
UI_DIR = Path(__file__).parent / "ui"
REQUEST_ID_HEADER = "X-Request-ID"
API_KEY_HEADER = "X-API-Key"
_REQUEST_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")
LOGGED_ENDPOINTS = frozenset({"/v1/search", "/v1/ask", "/v1/ask/stream"})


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


def require_api_key(request: Request, key: Annotated[str | None, Depends(_api_key)]) -> None:
    expected = request.app.state.settings.serve_api_key
    if expected is None:
        return
    if key is None or not hmac.compare_digest(key.encode(), expected.get_secret_value().encode()):
        raise Unauthorized()


ServiceDep = Annotated[ServingService, Depends(get_service)]
RequestLogDep = Annotated[RequestLog, Depends(get_requestlog)]


def validated_ask(req: AskRequest, request: Request, service: ServiceDep) -> AskRequest:
    """The streamed request, validated before the stream opens (real 404 / 422 statuses)."""
    request.state.log_req = req
    service.validate(req)
    return req


# ---------- SSE ----------


def sse_events(
    service: ServingService, req: AskRequest, rid: str, requestlog: RequestLog
) -> Iterator[ServerSentEvent]:
    """The service's ask events as SSE events. On exit (end, or the client went away) the
    service stream is closed, which frees its generation slot, and the request is logged."""
    events = service.ask_events(req, rid)
    status, code = 200, None
    response: AskResponse | None = None
    finished = False
    try:
        for event in events:
            if isinstance(event, ErrorEvent):
                status, code = event.status, event.error.code
            elif isinstance(event, AnswerEvent):
                response = event.response
            yield ServerSentEvent(event=event.EVENT, data=event)
        finished = True
    finally:
        close = getattr(events, "close", None)
        if close is not None:
            close()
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
        )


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
    )


def _error_response(request: Request, err: ServingError) -> JSONResponse:
    rid = request_id(request)
    _log_failure(request, err.status, err.code)
    body = ErrorResponse(error=error_body(err, rid))
    return JSONResponse(body.model_dump(), status_code=err.status, headers={REQUEST_ID_HEADER: rid})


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

    if settings.serve_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.serve_cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", API_KEY_HEADER, REQUEST_ID_HEADER],
            expose_headers=[REQUEST_ID_HEADER],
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
        return svc.models()

    @app.get("/v1/papers", tags=["info"], responses=_errors(422, 503))
    def papers(
        svc: ServiceDep,
        q: Annotated[str | None, Query(max_length=200)] = None,
        limit: Annotated[int, Query(ge=1, le=10000)] = 50,
    ) -> PapersResponse:
        """The paper catalog, filtered by id, title or author (case-insensitive)."""
        return svc.papers(q, limit)

    @app.post(
        "/v1/search",
        tags=["query"],
        dependencies=keyed,
        responses=_errors(401, 404, 422, 500, 503),
    )
    def search(
        req: SearchRequest, request: Request, svc: ServiceDep, requestlog: RequestLogDep
    ) -> SearchResponse:
        """Retrieval (and optional reranking) only."""
        request.state.log_req = req
        rid = request_id(request)
        resp = svc.search(req, rid)
        requestlog.request(
            endpoint="/v1/search", status=200, request_id=rid, req=req, response=resp,
            info=svc.info,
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
        resp = svc.ask(req, rid)
        requestlog.request(
            endpoint="/v1/ask", status=200, request_id=rid, req=req, response=resp,
            info=svc.info,
        )  # fmt: skip
        return resp

    @app.post(
        "/v1/ask/stream",
        tags=["query"],
        dependencies=keyed,
        response_class=EventSourceResponse,
        responses=_errors(401, 404, 422, 500, 503, stream=True),
    )
    def ask_stream(
        req: Annotated[AskRequest, Depends(validated_ask)],
        request: Request,
        svc: ServiceDep,
        requestlog: RequestLogDep,
    ) -> Iterator[ServerSentEvent]:
        """`/v1/ask` as server-sent events: `meta`, `passages`, `token`*, then `answer`, or an
        `error` event (with status and code) if generation fails after the stream opened."""
        yield from sse_events(svc, req, request_id(request), requestlog)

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
    schema = create_app(Settings(serve_cors_origins=[], serve_log_dir=None)).openapi()
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def print_openapi() -> None:
    print(openapi_json(), end="")
