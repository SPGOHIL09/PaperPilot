"""The API's logic, without a web framework: search, ask (one reply or streamed events), models.

`ServingService` takes the retriever, the reranker, the LLM clients, the answer cache, the paper
catalog and the `/v1/models` info as arguments, so tests pass fakes. It runs the same code as the
CLI and the evals: `Retriever.search`, `RerankingSearcher` and `RagPipeline`
(`answer_from` / `stream_from`). Per request, the retriever and the reranker are wrapped in
timing proxies, which also record the stage-1 ranking (`stage1_rank`) without a second copy of
the ranking logic.

Concurrency: one lock around retrieval (encode + search + rerank share one model each), and
generation outside it, limited by a non-blocking semaphore: when every slot is taken the request
fails with `Busy` (429) instead of waiting in an unbounded queue.

Resources the loader opened (the Qdrant client) are released by `close()`, through the
`closers` the loader registers; `close()` is idempotent.

Paper-scoped questions are retrieved **and** answered with the suffixed question
(`retrieval_query`), as Part 4 generated them; the response still echoes the user's question.
Answers are cached only in process (`LRUAnswerCache`, keyed by `rag.pipeline.answer_key` of that
effective question); serving never writes `data/rag/llm_cache`.
"""

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from pydantic import BaseModel

from paperpilot.config import Settings
from paperpilot.evaluation.llm import LLMClient, LLMRequest
from paperpilot.evaluation.qasper import paper_suffix
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Hit, SearchMode
from paperpilot.rag.pipeline import (
    AnswerCache,
    ContextTooLongError,
    EmptyReplyError,
    Final,
    RagPipeline,
    StreamingLLM,
    Token,
)
from paperpilot.rag.prompt import ABSTAIN
from paperpilot.rag.schema import RagAnswer
from paperpilot.reranking.model import Reranker
from paperpilot.reranking.search import InnerSearcher, RerankingSearcher
from paperpilot.serving.errors import (
    Busy,
    ContextTooLong,
    Internal,
    LLMBadReply,
    ModeUnavailable,
    ServingError,
    UnknownPaper,
)
from paperpilot.serving.llm import llm_options, map_error
from paperpilot.serving.redact import secrets_of
from paperpilot.serving.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    ErrorBody,
    LLMInfo,
    ModelsResponse,
    ModelsUsed,
    PaperInfo,
    PapersResponse,
    Passage,
    ReadyResponse,
    ScoreKind,
    SearchInfo,
    SearchRequest,
    SearchResponse,
    Timings,
    arxiv_url,
)

log = logging.getLogger(__name__)

SCORE_KIND: dict[str, ScoreKind] = {"dense": "cosine", "bm25": "bm25", "hybrid": "rrf"}


# ---------- answer cache ----------


class LRUAnswerCache:
    """Thread-safe in-memory `AnswerCache` keeping the `size` most recently used answers;
    `size <= 0` disables it (nothing is stored)."""

    def __init__(self, size: int) -> None:
        self.size = max(0, size)
        self._data: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            text = self._data.get(key)
            if text is not None:
                self._data.move_to_end(key)
            return text

    def put(self, key: str, model: str, text: str) -> None:
        if self.size == 0:
            return
        with self._lock:
            self._data[key] = text
            self._data.move_to_end(key)
            while len(self._data) > self.size:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


# ---------- info helpers (no secrets: only `*_set` booleans) ----------


def llm_info(settings: Settings, ollama_digest: str | None = None) -> LLMInfo:
    return LLMInfo(
        model=settings.llm_model,
        prompt_version=settings.rag_prompt_version,
        max_tokens=settings.rag_max_tokens,
        num_ctx=llm_options(settings).get("num_ctx"),
        api_base_set=bool(settings.llm_api_base),
        ollama_digest=ollama_digest,
    )


def search_info(settings: Settings, available_modes: Sequence[SearchMode]) -> SearchInfo:
    return SearchInfo(
        default_mode=settings.rag_search_mode,
        available_modes=list(available_modes),
        top_k=settings.top_k,
        candidates=settings.search_candidates,
        rrf_k=settings.rrf_k,
    )


# ---------- events of `ask_events` ----------


class MetaEvent(BaseModel):
    EVENT: ClassVar[str] = "meta"
    request_id: str
    query: str
    retrieval_query: str
    mode: SearchMode
    reranked: bool
    models: ModelsUsed


class PassagesEvent(BaseModel):
    """The context, sent before generation starts."""

    EVENT: ClassVar[str] = "passages"
    passages: list[Passage]


class TokenEvent(BaseModel):
    EVENT: ClassVar[str] = "token"
    text: str


class AnswerEvent(BaseModel):
    EVENT: ClassVar[str] = "answer"
    response: AskResponse


class ErrorEvent(BaseModel):
    EVENT: ClassVar[str] = "error"
    status: int
    error: ErrorBody


AskEvent = MetaEvent | PassagesEvent | TokenEvent | AnswerEvent | ErrorEvent


def as_serving_error(exc: Exception) -> ServingError:
    """The `ServingError` for an exception raised while answering (unknown ones: internal)."""
    if isinstance(exc, ServingError):
        return exc
    if isinstance(exc, ContextTooLongError):
        return ContextTooLong(str(exc))
    if isinstance(exc, EmptyReplyError):
        return LLMBadReply(str(exc))
    return Internal()


def error_body(err: ServingError, request_id: str) -> ErrorBody:
    return ErrorBody(code=err.code, message=err.message, request_id=request_id)


# ---------- per-request proxies ----------


class _TimedSearcher:
    """Times the retriever's `search` and keeps its hits (the stage-1 ranking)."""

    def __init__(self, inner: InnerSearcher, clock: Callable[[], float]) -> None:
        self.inner = inner
        self.clock = clock
        self.ms = 0.0
        self.hits: list[Hit] = []

    def search(self, query: str, k: int = 5, mode: SearchMode = "dense") -> list[Hit]:
        start = self.clock()
        self.hits = self.inner.search(query, k=k, mode=mode)
        self.ms += (self.clock() - start) * 1000
        return self.hits

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        return self.inner.get_chunks(chunk_ids)


class _TimedReranker:
    def __init__(self, inner: Reranker, clock: Callable[[], float]) -> None:
        self.inner = inner
        self.clock = clock
        self.ms = 0.0

    def score(self, query: str, chunks: Sequence[Chunk]) -> np.ndarray:
        start = self.clock()
        scores = self.inner.score(query, chunks)
        self.ms += (self.clock() - start) * 1000
        return scores


class _MappedLLM:
    """Raises provider errors of the non-streaming client as (redacted) `ServingError`s."""

    def __init__(self, inner: LLMClient, secrets: Sequence[str]) -> None:
        self.inner = inner
        self.secrets = secrets

    def complete(self, req: LLMRequest) -> str:
        try:
            return self.inner.complete(req)
        except Exception as exc:
            raise map_error(exc, self.secrets) from exc


class _MappedStream:
    def __init__(self, inner: StreamingLLM, secrets: Sequence[str]) -> None:
        self.inner = inner
        self.secrets = secrets

    def stream(self, req: LLMRequest) -> Iterator[str]:
        try:
            yield from self.inner.stream(req)
        except Exception as exc:
            raise map_error(exc, self.secrets) from exc


class _ClosingStream:
    """One request's view of the streaming client: `close()` closes every stream it opened
    (and so the provider's stream), without waiting for garbage collection."""

    def __init__(self, inner: StreamingLLM) -> None:
        self.inner = inner
        self.opened: list[Iterator[str]] = []

    def stream(self, req: LLMRequest) -> Iterator[str]:
        it = self.inner.stream(req)
        self.opened.append(it)
        return it

    def close(self) -> None:
        for it in self.opened:
            _close_iterator(it)


def _close_iterator(it: Iterator[object]) -> None:
    """`close()` a generator (runs its `finally` blocks now); other iterators are left alone."""
    close = getattr(it, "close", None)
    if callable(close):
        close()


@dataclass
class _Retrieval:
    retrieval_query: str
    mode: SearchMode
    reranked: bool
    passages: list[Passage]
    chunks: list[Chunk]  # the hits' chunks, in order (the LLM context)
    retrieve_ms: float
    rerank_ms: float | None


# ---------- the service ----------


class ServingService:
    def __init__(
        self,
        settings: Settings,
        retriever: InnerSearcher,
        reranker: Reranker | None,
        llm: LLMClient,
        streaming_llm: StreamingLLM,
        cache: AnswerCache,
        catalog: Mapping[str, PaperInfo],
        info: ModelsResponse,
        problems: Sequence[str] = (),
        clock: Callable[[], float] = time.perf_counter,
        closers: Sequence[Callable[[], object]] = (),
    ) -> None:
        if reranker is not None and info.reranker is None:
            raise ValueError("a reranker was given but info.reranker is None")
        self.retriever = retriever
        self.reranker = reranker
        self.catalog = catalog
        self.info = info
        self.problems = list(problems)
        self.max_k = settings.serve_max_k
        self._clock = clock
        self._closers = list(closers)
        self._closed = False
        self._close_lock = threading.Lock()
        secrets = secrets_of(settings)
        self._stream_llm = _MappedStream(streaming_llm, secrets)
        self._retrieval_lock = threading.Lock()
        self._answer_slots = threading.BoundedSemaphore(
            max(1, settings.serve_max_concurrent_answers)
        )
        self.pipeline = RagPipeline(
            searcher=retriever,  # unused: the service retrieves itself (timings, stage-1 ranks)
            llm=_MappedLLM(llm, secrets),
            model=info.llm.model,
            cache=cache,
            k=info.search.top_k,
            mode=info.search.default_mode,
            max_tokens=info.llm.max_tokens,
            options=llm_options(settings),
            prompt_version=info.llm.prompt_version,
        )

    # ----- lifecycle -----

    def close(self) -> None:
        """Release what the loader opened (in reverse order). Idempotent; a failing closer is
        logged and the others still run."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            closers, self._closers = self._closers, []
        for closer in reversed(closers):
            try:
                closer()
            except Exception:
                log.warning("closing a serving resource failed", exc_info=True)

    # ----- read-only endpoints -----

    def models(self) -> ModelsResponse:
        return self.info

    def ready(self) -> ReadyResponse:
        return ReadyResponse(ready=not self.problems, problems=self.problems)

    def papers(self, q: str | None = None, limit: int = 50) -> PapersResponse:
        """Papers whose id, title or an author contains `q` (case-insensitive), at most `limit`."""
        needle = (q or "").strip().lower()
        found = [
            p
            for p in self.catalog.values()
            if not needle
            or needle in p.paper_id.lower()
            or needle in p.title.lower()
            or any(needle in a.lower() for a in p.authors)
        ]
        return PapersResponse(total=len(found), papers=found[: max(0, limit)])

    # ----- search and ask -----

    def validate(self, req: SearchRequest) -> SearchMode:
        """The search mode for `req`; raises `ModeUnavailable` / `UnknownPaper`."""
        mode = req.mode or self.info.search.default_mode
        if mode not in self.info.search.available_modes:
            raise ModeUnavailable(
                f"mode {mode!r} is not available (the BM25 index is not loaded); "
                f"use one of {self.info.search.available_modes}"
            )
        if req.paper_id is not None and req.paper_id not in self.catalog:
            raise UnknownPaper(f"unknown paper {req.paper_id!r}")
        return mode

    def search(self, req: SearchRequest, request_id: str, cap_k: bool = False) -> SearchResponse:
        """Retrieval only. `cap_k`: cap k at serve_max_k as `ask` does (public callers)."""
        start = self._clock()
        mode = self.validate(req)
        k = self._ask_k(req) if cap_k else req.k or self.info.search.top_k
        r = self._retrieve(req, k, mode)
        return SearchResponse(
            request_id=request_id,
            query=req.query,
            retrieval_query=r.retrieval_query,
            mode=r.mode,
            reranked=r.reranked,
            passages=r.passages,
            timings=Timings(
                retrieve_ms=r.retrieve_ms, rerank_ms=r.rerank_ms, total_ms=self._ms(start)
            ),
            models=self._models_used(r.reranked, llm=False),
        )

    def ask(self, req: AskRequest, request_id: str) -> AskResponse:
        """Retrieve, then answer in one reply; raises `ServingError`s."""
        start = self._clock()
        mode = self.validate(req)
        r = self._retrieve(req, self._ask_k(req), mode)
        query = r.retrieval_query  # what Part 4 generated from (and the answer cache key)
        try:
            text = self._cached(query, r.chunks)
            generate_ms: float | None = None
            if text is not None:
                answer = self.pipeline.result(query, text, r.chunks)
            else:
                with self._answer_slot():
                    gen_start = self._clock()
                    answer = self.pipeline.answer_from(query, r.chunks)
                    generate_ms = self._ms(gen_start)
        except (ContextTooLongError, EmptyReplyError) as exc:
            raise as_serving_error(exc) from exc
        cached = text is not None and bool(r.chunks)
        return self._ask_response(req, request_id, r, answer, cached, start, generate_ms, None)

    def ask_events(self, req: AskRequest, request_id: str) -> Generator[AskEvent, None, None]:
        """`ask` as events: meta, passages (the context, before generation), token*, answer.
        Any failure ends the stream with one error event."""
        start = self._clock()
        try:
            mode = self.validate(req)
            reranked = req.rerank and self.reranker is not None
            yield MetaEvent(
                request_id=request_id,
                query=req.query,
                retrieval_query=self._retrieval_query(req),
                mode=mode,
                reranked=reranked,
                models=self._models_used(reranked, llm=True),
            )
            r = self._retrieve(req, self._ask_k(req), mode)
            yield PassagesEvent(passages=r.passages)
            query = r.retrieval_query
            text = self._cached(query, r.chunks)
            first_token_ms: float | None = None
            generate_ms: float | None = None
            if text is not None:
                first_token_ms = self._ms(start)
                yield TokenEvent(text=text)
                answer = self.pipeline.result(query, text, r.chunks)
            else:
                with self._answer_slot():
                    gen_start = self._clock()
                    final: RagAnswer | None = None
                    llm = _ClosingStream(self._stream_llm)
                    events = self.pipeline.stream_from(query, r.chunks, llm)
                    try:
                        for event in events:
                            if isinstance(event, Token):
                                if first_token_ms is None:
                                    first_token_ms = self._ms(start)
                                yield TokenEvent(text=event.text)
                            elif isinstance(event, Final):
                                final = event.answer
                    finally:  # also when this generator is closed (the client went away)
                        _close_iterator(events)
                        llm.close()
                    generate_ms = self._ms(gen_start)
                if final is None:  # pragma: no cover - stream_from always ends with Final
                    raise Internal("the answer stream ended without a final answer")
                answer = final
            cached = text is not None and bool(r.chunks)
            yield AnswerEvent(
                response=self._ask_response(
                    req, request_id, r, answer, cached, start, generate_ms, first_token_ms
                )
            )
        except Exception as exc:
            err = as_serving_error(exc)
            if isinstance(err, Internal) and not isinstance(exc, ServingError):
                log.exception("request %s failed", request_id)
            yield ErrorEvent(status=err.status, error=error_body(err, request_id))

    # ----- internals -----

    def _ask_k(self, req: SearchRequest) -> int:
        return min(req.k or self.info.search.top_k, self.max_k)

    def _retrieval_query(self, req: SearchRequest) -> str:
        """The question, plus the measured ` (paper: "<title>")` suffix in paper-scoped mode."""
        if req.paper_id is None:
            return req.query
        return req.query + paper_suffix(self.catalog[req.paper_id].title)

    def _retrieve(self, req: SearchRequest, k: int, mode: SearchMode) -> _Retrieval:
        query = self._retrieval_query(req)
        timed = _TimedSearcher(self.retriever, self._clock)
        reranker: _TimedReranker | None = None
        searcher: InnerSearcher = timed
        if req.rerank and self.reranker is not None and self.info.reranker is not None:
            reranker = _TimedReranker(self.reranker, self._clock)
            searcher = RerankingSearcher(timed, reranker, self.info.reranker.candidates)
        with self._retrieval_lock:
            hits = searcher.search(query, k=k, mode=mode)
        stage1 = {h.chunk.chunk_id: rank for rank, h in enumerate(timed.hits, start=1)}
        kind: ScoreKind = "reranker" if reranker is not None else SCORE_KIND[mode]
        passages = [
            Passage(
                n=n,
                chunk_id=h.chunk.chunk_id,
                paper_id=h.chunk.paper_id,
                title=h.chunk.title,
                section=h.chunk.section,
                text=h.chunk.text,
                score=float(h.score),
                score_kind=kind,
                stage1_rank=stage1[h.chunk.chunk_id],
                url=arxiv_url(h.chunk.paper_id),
            )
            for n, h in enumerate(hits, start=1)
        ]
        return _Retrieval(
            retrieval_query=query,
            mode=mode,
            reranked=reranker is not None,
            passages=passages,
            chunks=[h.chunk for h in hits],
            retrieve_ms=timed.ms,
            rerank_ms=reranker.ms if reranker is not None else None,
        )

    def _cached(self, query: str, chunks: list[Chunk]) -> str | None:
        """The answer without generation: the cached one, or the abstention for no context.
        Raises `ContextTooLongError` for an overflowing prompt."""
        if not chunks:
            return ABSTAIN
        return self.pipeline.cached(self.pipeline.request(query, chunks))

    @contextmanager
    def _answer_slot(self) -> Iterator[None]:
        if not self._answer_slots.acquire(blocking=False):
            raise Busy()
        try:
            yield
        finally:
            self._answer_slots.release()

    def _models_used(self, reranked: bool, llm: bool) -> ModelsUsed:
        rr = self.info.reranker if reranked else None
        return ModelsUsed(
            retriever=self.info.retriever.name,
            reranker=rr.name if rr is not None else None,
            llm=self.info.llm.model if llm else None,
            prompt_version=self.info.llm.prompt_version if llm else None,
            candidate=not self.info.retriever.is_default or (rr is not None and not rr.is_default),
            release_id=self.info.release.id if self.info.release is not None else None,
        )

    def _ask_response(
        self,
        req: AskRequest,
        request_id: str,
        r: _Retrieval,
        answer: RagAnswer,
        cached: bool,
        start: float,
        generate_ms: float | None,
        first_token_ms: float | None,
    ) -> AskResponse:
        cited = {c.n for c in answer.citations}
        return AskResponse(
            request_id=request_id,
            query=req.query,
            answer=answer.answer,
            abstained=answer.abstained,
            citations=[
                CitationOut(**c.model_dump(), url=arxiv_url(c.paper_id)) for c in answer.citations
            ],
            invalid_citations=answer.invalid_citations,
            passages=[p.model_copy(update={"cited": p.n in cited}) for p in r.passages],
            cached=cached,
            models=self._models_used(r.reranked, llm=True),
            timings=Timings(
                retrieve_ms=r.retrieve_ms,
                rerank_ms=r.rerank_ms,
                generate_ms=generate_ms,
                first_token_ms=first_token_ms,
                total_ms=self._ms(start),
            ),
        )

    def _ms(self, start: float) -> float:
        return max(0.0, (self._clock() - start) * 1000)
