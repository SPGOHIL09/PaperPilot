from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from paperpilot.config import Settings
from paperpilot.indexing.search import Hit
from paperpilot.rag.pipeline import answer_key
from paperpilot.reranking.search import RerankingSearcher
from paperpilot.serving.errors import (
    Busy,
    ContextTooLong,
    LLMUnavailable,
    ModeUnavailable,
    UnknownPaper,
)
from paperpilot.serving.schemas import AskRequest, SearchRequest
from paperpilot.serving.service import (
    AnswerEvent,
    ErrorEvent,
    LRUAnswerCache,
    MetaEvent,
    PassagesEvent,
    TokenEvent,
)
from serving_fakes import (
    CATALOG,
    FakeLLM,
    FakeReranker,
    FakeStreamLLM,
    make_retriever,
    make_service,
    make_settings,
)

QUERY = "which model freezes pretrained weights with low-rank adapters"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


def _triples(hits: list[Hit]) -> list[tuple[str, float]]:
    return [(h.chunk.chunk_id, h.score) for h in hits]


def _events(service: Any, req: AskRequest) -> list[Any]:
    return list(service.ask_events(req, "rid"))


# ---------- requests ----------


def test_request_validation() -> None:
    assert SearchRequest(query="  lora  ").query == "lora"
    for bad in [{"query": "   "}, {"query": "x" * 1001}, {"query": "q", "k": 0}]:
        with pytest.raises(ValidationError):
            SearchRequest(**bad)
    with pytest.raises(ValidationError):
        AskRequest(query="q", k=51)
    with pytest.raises(ValidationError):
        AskRequest(query="q", mode="sparse")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SearchRequest(query="q", unknown=1)  # type: ignore[call-arg]


# ---------- search parity with the CLI / eval code ----------


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_search_matches_retriever(settings: Settings, mode: Any) -> None:
    service = make_service(settings)
    reference = make_retriever().search(QUERY, k=4, mode=mode)
    res = service.search(SearchRequest(query=QUERY, k=4, mode=mode), "rid")
    assert [(p.chunk_id, p.score) for p in res.passages] == _triples(reference)
    assert [p.n for p in res.passages] == [p.stage1_rank for p in res.passages] == [1, 2, 3, 4]
    kind = {"dense": "cosine", "bm25": "bm25", "hybrid": "rrf"}[mode]
    assert {p.score_kind for p in res.passages} == {kind}
    assert res.mode == mode and not res.reranked and res.request_id == "rid"
    assert res.models.reranker is None and res.models.llm is None


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_search_with_reranker_matches_reranking_searcher(settings: Settings, mode: Any) -> None:
    service = make_service(settings, reranker=FakeReranker())
    reference = RerankingSearcher(
        make_retriever(), FakeReranker(), settings.rerank_candidates
    ).search(QUERY, k=3, mode=mode)
    res = service.search(SearchRequest(query=QUERY, k=3, mode=mode), "rid")
    assert [(p.chunk_id, p.score) for p in res.passages] == _triples(reference)
    assert res.reranked and {p.score_kind for p in res.passages} == {"reranker"}


def test_rerank_toggle_and_stage1_rank(settings: Settings) -> None:
    reranker = FakeReranker()
    service = make_service(settings, reranker=reranker)
    stage1 = make_retriever().search(QUERY, k=settings.rerank_candidates, mode="dense")

    on = service.search(SearchRequest(query=QUERY, k=3, mode="dense"), "rid")
    assert reranker.calls == 1
    # the fake reverses the stage-1 order: the last candidate comes first
    assert [p.stage1_rank for p in on.passages] == [len(stage1), len(stage1) - 1, len(stage1) - 2]
    assert [p.chunk_id for p in on.passages] == [h.chunk.chunk_id for h in stage1[::-1][:3]]
    assert on.timings.rerank_ms is not None and on.timings.rerank_ms >= 0
    assert on.models.reranker == "ft-minilm" and on.models.candidate

    off = service.search(SearchRequest(query=QUERY, k=3, mode="dense", rerank=False), "rid")
    assert reranker.calls == 1  # not called again
    assert not off.reranked and off.timings.rerank_ms is None
    assert [p.chunk_id for p in off.passages] == [h.chunk.chunk_id for h in stage1[:3]]
    assert [p.stage1_rank for p in off.passages] == [1, 2, 3]
    assert not off.models.candidate

    none_loaded = make_service(settings).search(SearchRequest(query=QUERY, rerank=True), "rid")
    assert not none_loaded.reranked


def test_search_default_k_and_mode(settings: Settings) -> None:
    res = make_service(settings).search(SearchRequest(query=QUERY), "rid")
    assert res.mode == settings.rag_search_mode
    assert len(res.passages) == settings.top_k


def test_mode_unavailable(settings: Settings) -> None:
    service = make_service(settings, modes=["dense"])
    for mode in ("bm25", "hybrid"):
        with pytest.raises(ModeUnavailable):
            service.search(SearchRequest(query=QUERY, mode=mode), "rid")  # type: ignore[arg-type]
    (event,) = _events(service, AskRequest(query=QUERY, mode="bm25"))
    assert isinstance(event, ErrorEvent)
    assert (event.status, event.error.code) == (422, "mode_unavailable")


# ---------- paper-scoped questions ----------


def test_paper_suffix_goes_to_retrieval_and_generation(settings: Settings) -> None:
    llm = FakeLLM()
    service = make_service(settings, llm=llm)
    q = "What does it freeze?"
    suffixed = q + ' (paper: "LoRA")'
    res = service.search(SearchRequest(query=q, paper_id="2106.09685"), "rid")
    assert res.retrieval_query == suffixed
    assert len({p.paper_id for p in res.passages}) > 1  # the title steers; no hard filter

    # Part 4 generated from the suffixed question: the served LLM sees the same text.
    scoped = service.ask(AskRequest(query=q, paper_id="2106.09685"), "rid")
    assert scoped.query == q  # the response echoes the user's question
    req = llm.requests[0]
    assert req.messages[-1]["content"].endswith(f"Question: {suffixed}")
    context = [p.chunk_id for p in scoped.passages]
    assert req.key == answer_key(settings.llm_model, suffixed, context, "rag-v1")

    # The answer cache is keyed by the effective (suffixed) question: the same question
    # without the paper scope and the same context is a different entry.
    again = service.ask(AskRequest(query=q, paper_id="2106.09685"), "rid")
    assert again.cached and len(llm.requests) == 1
    (event,) = [
        e
        for e in _events(service, AskRequest(query=q, paper_id="2106.09685"))
        if isinstance(e, AnswerEvent)
    ]
    assert event.response.cached  # the stream shares the cache entry
    assert service.pipeline.cache is not None
    assert service.pipeline.cache.get(answer_key(settings.llm_model, q, context, "rag-v1")) is None


def test_unknown_paper(settings: Settings) -> None:
    service = make_service(settings)
    with pytest.raises(UnknownPaper):
        service.search(SearchRequest(query=QUERY, paper_id="9999.99999"), "rid")
    with pytest.raises(UnknownPaper):
        service.ask(AskRequest(query=QUERY, paper_id="9999.99999"), "rid")
    (event,) = _events(service, AskRequest(query=QUERY, paper_id="9999.99999"))
    assert isinstance(event, ErrorEvent)
    assert (event.status, event.error.code, event.error.request_id) == (404, "unknown_paper", "rid")


# ---------- ask ----------


def test_citation_mapping(settings: Settings) -> None:
    llm = FakeLLM("Low-rank updates [2] on frozen weights [1][2], see [7].")
    res = make_service(settings, llm=llm).ask(AskRequest(query=QUERY, k=3), "rid")
    by_n = {p.n: p for p in res.passages}
    assert [c.n for c in res.citations] == [2, 1]
    for c in res.citations:
        assert c.chunk_id == by_n[c.n].chunk_id
        assert c.url == f"https://arxiv.org/abs/{c.paper_id}"
    assert res.invalid_citations == [7]
    assert [p.cited for p in res.passages] == [True, True, False]
    assert not res.abstained and not res.cached
    assert res.models.llm == settings.llm_model
    # the LLM saw the passages in the order of `n`
    assert llm.requests[0].key and "[3] " in llm.requests[0].messages[-1]["content"]


def test_cache_hit_skips_the_llm(settings: Settings) -> None:
    llm, stream = FakeLLM(), FakeStreamLLM()
    service = make_service(settings, llm=llm, streaming_llm=stream)
    req = AskRequest(query=QUERY, k=3)
    first = service.ask(req, "a")
    second = service.ask(req, "b")
    assert not first.cached and second.cached
    assert len(llm.requests) == 1
    assert second.answer == first.answer and second.timings.generate_ms is None

    events = _events(service, req)  # same key: streamed from the cache
    assert stream.requests == []
    answer = events[-1]
    assert isinstance(answer, AnswerEvent) and answer.response.cached
    assert [e.text for e in events if isinstance(e, TokenEvent)] == [first.answer]


def test_cache_size_zero_disables_it(settings: Settings) -> None:
    llm = FakeLLM()
    service = make_service(settings, llm=llm, cache_size=0)
    req = AskRequest(query=QUERY, k=3)
    assert not service.ask(req, "a").cached
    assert not service.ask(req, "b").cached
    assert len(llm.requests) == 2


def test_lru_answer_cache() -> None:
    cache = LRUAnswerCache(2)
    cache.put("a", "m", "A")
    cache.put("b", "m", "B")
    assert cache.get("a") == "A"  # "a" is now the most recent
    cache.put("c", "m", "C")
    assert cache.get("b") is None and cache.get("a") == "A" and cache.get("c") == "C"
    assert len(cache) == 2
    off = LRUAnswerCache(0)
    off.put("a", "m", "A")
    assert off.get("a") is None and len(off) == 0


def test_ask_k_is_capped(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, serve_max_k=2)
    res = make_service(settings).ask(AskRequest(query=QUERY, k=5), "rid")
    assert len(res.passages) == 2


def test_busy_when_the_generation_slot_is_taken(settings: Settings) -> None:
    service = make_service(settings)  # serve_max_concurrent_answers=1
    held = service.ask_events(AskRequest(query=QUERY, k=3), "a")
    while not isinstance(next(held), TokenEvent):  # now generating: the slot is held
        pass
    with pytest.raises(Busy) as exc:
        service.ask(AskRequest(query="what is attention", k=3), "b")
    assert exc.value.status == 429
    events = _events(service, AskRequest(query="what is BERT", k=3))
    assert [type(e) for e in events] == [MetaEvent, PassagesEvent, ErrorEvent]
    assert events[-1].status == 429 and events[-1].error.code == "busy"
    # retrieval-only requests do not need a slot
    assert service.search(SearchRequest(query=QUERY), "c").passages

    rest = list(held)  # the first answer finishes and frees the slot
    assert isinstance(rest[-1], AnswerEvent)
    assert not service.ask(AskRequest(query="what is attention", k=3), "d").cached


def test_closing_a_stream_frees_the_slot(settings: Settings) -> None:
    service = make_service(settings)
    held = service.ask_events(AskRequest(query=QUERY, k=3), "a")
    while not isinstance(next(held), TokenEvent):
        pass
    held.close()  # e.g. the client disconnected
    assert service.ask(AskRequest(query="what is attention", k=3), "b").answer


def test_timings_are_non_negative(settings: Settings) -> None:
    service = make_service(settings, reranker=FakeReranker())
    res = service.ask(AskRequest(query=QUERY, k=3), "rid")
    for name, value in res.timings.model_dump().items():
        assert value is None or value >= 0, name
    assert res.timings.generate_ms is not None and res.timings.rerank_ms is not None
    assert res.timings.total_ms >= res.timings.retrieve_ms


# ---------- streamed events ----------


def test_event_order(settings: Settings) -> None:
    stream = FakeStreamLLM(pieces=["LoRA freezes ", "the weights ", "[1]."])
    service = make_service(settings, streaming_llm=stream)
    events = _events(service, AskRequest(query=QUERY, k=3, paper_id="2106.09685"))
    kinds = [type(e) for e in events]
    assert kinds == [MetaEvent, PassagesEvent, TokenEvent, TokenEvent, TokenEvent, AnswerEvent]
    meta, passages, answer = events[0], events[1], events[-1]
    assert meta.retrieval_query == QUERY + ' (paper: "LoRA")' and meta.mode == "dense"
    assert [p.n for p in passages.passages] == [1, 2, 3]
    res = answer.response
    assert res.answer == "LoRA freezes the weights [1]."
    assert [c.chunk_id for c in res.citations] == [passages.passages[0].chunk_id]
    assert res.passages[0].cited and not res.cached
    assert res.timings.first_token_ms is not None and res.timings.first_token_ms >= 0
    suffixed = QUERY + ' (paper: "LoRA")'
    assert stream.requests[0].messages[-1]["content"].endswith(f"Question: {suffixed}")
    assert {e.EVENT for e in events} == {"meta", "passages", "token", "answer"}


@pytest.mark.parametrize(
    ("stream", "status", "code"),
    [
        (FakeStreamLLM(error=TimeoutError("slow")), 504, "llm_timeout"),
        (FakeStreamLLM(error=ConnectionError("down")), 503, "llm_unavailable"),
        (FakeStreamLLM(pieces=["  "]), 502, "llm_bad_reply"),
    ],
)
def test_error_events(settings: Settings, stream: FakeStreamLLM, status: int, code: str) -> None:
    events = _events(make_service(settings, streaming_llm=stream), AskRequest(query=QUERY, k=3))
    assert isinstance(events[0], MetaEvent) and isinstance(events[1], PassagesEvent)
    error = events[-1]
    assert isinstance(error, ErrorEvent) and error.EVENT == "error"
    assert (error.status, error.error.code, error.error.request_id) == (status, code, "rid")
    assert not any(isinstance(e, AnswerEvent) for e in events)


def test_context_too_long(tmp_path: Path) -> None:
    service = make_service(make_settings(tmp_path, llm_num_ctx=50))
    with pytest.raises(ContextTooLong):
        service.ask(AskRequest(query=QUERY, k=3), "rid")
    error = _events(service, AskRequest(query=QUERY, k=3))[-1]
    assert isinstance(error, ErrorEvent) and (error.status, error.error.code) == (
        422,
        "context_too_long",
    )


def test_llm_errors_in_ask_are_mapped(settings: Settings) -> None:
    service = make_service(settings, llm=FakeLLM(error=ConnectionError("refused")))
    with pytest.raises(LLMUnavailable):
        service.ask(AskRequest(query=QUERY, k=3), "rid")
    # the slot was released despite the error: the streamed answer gets it
    assert isinstance(_events(service, AskRequest(query=QUERY, k=3))[-1], AnswerEvent)


def test_unexpected_error_is_internal(settings: Settings) -> None:
    class Broken:
        def search(self, query: str, k: int = 5, mode: Any = "dense") -> list[Hit]:
            raise KeyError("boom")

        def get_chunks(self, chunk_ids: list[str]) -> dict[str, Any]:
            return {}

    events = _events(make_service(settings, retriever=Broken()), AskRequest(query=QUERY))
    assert isinstance(events[-1], ErrorEvent)
    assert (events[-1].status, events[-1].error.code) == (500, "internal_error")
    assert "boom" not in events[-1].error.message


# ---------- models, ready, papers ----------


def test_models_never_leak_secrets(settings: Settings) -> None:
    info = make_service(settings, reranker=FakeReranker()).models()
    dumped = info.model_dump_json()
    for secret in ("sk-secret-llm", "sk-secret-judge", "sk-secret-serve", "sk-secret-qdrant"):
        assert secret not in dumped
    assert "hunter2" not in dumped and "11434" not in dumped  # api base not echoed
    assert info.llm.api_base_set and info.llm.num_ctx == settings.llm_num_ctx
    assert info.retriever.label == "default" and info.reranker is not None
    assert '"label":"candidate"' in dumped


def test_ready_and_papers(settings: Settings) -> None:
    service = make_service(settings)
    assert service.ready().ready
    service.problems = ["selfcheck failed"]
    assert service.ready().model_dump() == {"ready": False, "problems": ["selfcheck failed"]}

    assert service.papers().total == len(CATALOG)
    found = service.papers("lora")
    assert [p.paper_id for p in found.papers] == ["2106.09685", "2305.14314"]
    assert service.papers("dettmers").papers[0].title == "QLoRA"
    limited = service.papers(None, limit=1)
    assert limited.total == len(CATALOG) and len(limited.papers) == 1
    assert limited.model_dump()["papers"][0]["url"].startswith("https://arxiv.org/abs/")


# ---------- secrets in provider errors, close ----------


class AuthenticationError(Exception):
    pass


def _leaky_error(settings: Settings) -> Exception:
    """A provider error quoting every configured key and the credentialed api_base."""
    assert settings.llm_api_key is not None and settings.qdrant_api_key is not None
    assert settings.serve_api_key is not None and settings.llm_api_base is not None
    return AuthenticationError(
        f"bad key {settings.llm_api_key.get_secret_value()} "
        f"(qdrant {settings.qdrant_api_key.get_secret_value()}, "
        f"serve {settings.serve_api_key.get_secret_value()}) calling {settings.llm_api_base}"
    )


def _assert_no_secrets(message: str) -> None:
    for leak in ("sk-secret-llm", "sk-secret-qdrant", "sk-secret-serve", "hunter2"):
        assert leak not in message, message
    assert len(message) <= 300


def test_provider_errors_never_leak_secrets(settings: Settings) -> None:
    error = _leaky_error(settings)
    service = make_service(settings, llm=FakeLLM(error=error))
    with pytest.raises(LLMUnavailable) as info:
        service.ask(AskRequest(query=QUERY, k=3), "rid")
    _assert_no_secrets(info.value.message)

    streamed = make_service(settings, streaming_llm=FakeStreamLLM(pieces=[], error=error))
    event = _events(streamed, AskRequest(query=QUERY, k=3))[-1]
    assert isinstance(event, ErrorEvent) and event.error.code == "llm_unavailable"
    _assert_no_secrets(event.error.message)


def test_close_runs_closers_once_in_reverse_order(settings: Settings) -> None:
    calls: list[str] = []

    def broken() -> None:
        calls.append("broken")
        raise RuntimeError("already closed")

    service = make_service(settings)
    service = type(service)(
        settings=settings,
        retriever=service.retriever,
        reranker=None,
        llm=FakeLLM(),
        streaming_llm=FakeStreamLLM(),
        cache=LRUAnswerCache(4),
        catalog=CATALOG,
        info=service.info,
        closers=[lambda: calls.append("first"), broken],
    )
    service.close()
    service.close()  # idempotent
    assert calls == ["broken", "first"]  # a failing closer does not stop the others
    make_service(settings).close()  # nothing to close
