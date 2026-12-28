from collections.abc import Iterator
from pathlib import Path

import pytest

from paperpilot.evaluation.llm import JsonlCache, LLMRequest
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Hit
from paperpilot.rag.pipeline import (
    AnswerCache,
    ContextTooLongError,
    EmptyReplyError,
    Final,
    RagPipeline,
    Token,
    answer_key,
)
from paperpilot.rag.prompt import ABSTAIN

QUERY = "What does LoRA freeze?"


def _chunk(i: int) -> Chunk:
    return Chunk(
        chunk_id=f"2106.0968{i}#000{i}",
        paper_id=f"2106.0968{i}",
        title=f"Paper {i}",
        section=f"Method > Part {i}",
        text="LoRA freezes the weights and trains low-rank updates.",
    )


CHUNKS = [_chunk(1), _chunk(2), _chunk(3)]


class FakeSearcher:
    def search(self, query: str, k: int = 5, mode: str = "dense") -> list[Hit]:
        return [Hit(c, 1.0) for c in CHUNKS[:k]]


class FakeLLM:
    """Both a complete() client (for answer_from) and a stream() client (for stream_from)."""

    def __init__(self, pieces: list[str]) -> None:
        self.pieces = pieces
        self.requests: list[LLMRequest] = []

    def complete(self, req: LLMRequest) -> str:
        self.requests.append(req)
        return "".join(self.pieces)

    def stream(self, req: LLMRequest) -> Iterator[str]:
        self.requests.append(req)
        yield from self.pieces


class DictCache:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def put(self, key: str, model: str, text: str) -> None:
        self.data[key] = text


def _rag(llm: FakeLLM, cache: AnswerCache | None = None, **kwargs: object) -> RagPipeline:
    return RagPipeline(FakeSearcher(), llm, "ollama/fake", cache=cache, **kwargs)  # type: ignore[arg-type]


PIECES = [" LoRA freezes", " the pretrained weights [1]", " and trains updates [2][9]. "]


def test_stream_yields_tokens_then_final() -> None:
    llm = FakeLLM(PIECES)
    events = list(_rag(llm).stream_from(QUERY, CHUNKS, llm))
    assert [type(e) for e in events] == [Token, Token, Token, Final]
    assert [e.text for e in events[:-1] if isinstance(e, Token)] == PIECES
    final = events[-1]
    assert isinstance(final, Final)
    assert final.answer.answer == "".join(PIECES).strip()
    assert [c.n for c in final.answer.citations] == [1, 2]
    assert final.answer.context_chunk_ids == [c.chunk_id for c in CHUNKS]


def test_stream_final_matches_answer_from() -> None:
    llm = FakeLLM(PIECES)
    rag = _rag(llm)
    expected = rag.answer_from(QUERY, CHUNKS)
    final = list(rag.stream_from(QUERY, CHUNKS, llm))[-1]
    assert isinstance(final, Final)
    assert final.answer == expected
    assert llm.requests[0] == llm.requests[1]  # same request either way


def test_stream_no_chunks_abstains_without_llm_call() -> None:
    llm = FakeLLM(PIECES)
    events = list(_rag(llm).stream_from(QUERY, [], llm))
    assert llm.requests == []
    final = events[-1]
    assert isinstance(final, Final)
    assert final.answer.abstained
    assert final.answer.answer == ABSTAIN
    assert final.answer == _rag(llm).answer_from(QUERY, [])


def test_stream_cache_hit_is_one_token(tmp_path: Path) -> None:
    cache = JsonlCache(tmp_path, "rag")
    first = FakeLLM(PIECES)
    list(_rag(first, cache).stream_from(QUERY, CHUNKS, first))  # fills the cache
    second = FakeLLM(["never used"])
    events = list(_rag(second, cache).stream_from(QUERY, CHUNKS, second))
    assert second.requests == []
    assert events[0] == Token("".join(PIECES).strip())
    assert isinstance(events[1], Final)
    assert len(events) == 2
    # answer_from reads the same cache entry
    assert _rag(second, cache).answer_from(QUERY, CHUNKS) == events[1].answer


def test_stream_empty_reply_raises_and_is_not_cached() -> None:
    cache = DictCache()
    llm = FakeLLM(["  ", "\n"])
    with pytest.raises(EmptyReplyError):
        list(_rag(llm, cache).stream_from(QUERY, CHUNKS, llm))
    assert cache.data == {}


def test_stream_context_too_long_raises_before_any_event() -> None:
    llm = FakeLLM(PIECES)
    gen = _rag(llm, options={"num_ctx": 50}).stream_from(QUERY, CHUNKS, llm)
    with pytest.raises(ContextTooLongError):
        next(gen)
    assert llm.requests == []


def test_answer_cache_key_is_unchanged() -> None:
    # Fixed digest: changing how keys are built would silently miss every cached answer.
    ids = ["2106.09681#0001", "2106.09682#0002"]
    expected = "1617647bee20de676b2520ec4bfee0b403e26c4b3ca367410f0d9afbe3c54fc2"
    assert answer_key("ollama/fake", QUERY, ids, "rag-v1") == expected
    llm = FakeLLM(PIECES)
    req = _rag(llm, prompt_version="rag-v1").request(QUERY, CHUNKS[:2])
    assert req.key == expected
