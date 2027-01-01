"""Shared fakes for the serving tests: an in-memory Qdrant + BM25 retriever with a hashing
encoder, a reranker, LLM clients, and a `ServingService` built from them (no network, no GPU)."""

import threading
import zlib
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from paperpilot.config import Settings
from paperpilot.evaluation.llm import LLMRequest
from paperpilot.indexing.bm25 import BM25Index
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Retriever, SearchMode
from paperpilot.indexing.store import open_qdrant, recreate_collection, upsert_chunks
from paperpilot.serving.schemas import (
    AppInfo,
    ModelsResponse,
    PaperInfo,
    RerankerInfo,
    RetrieverInfo,
)
from paperpilot.serving.service import LRUAnswerCache, ServingService, llm_info, search_info

TEXTS = {
    "2106.09685#0000": ("LoRA", "LoRA freezes the pretrained weights and trains low-rank updates."),
    "2106.09685#0001": ("LoRA", "Low-rank adapters reduce trainable parameters by 10000 times."),
    "2305.14314#0000": ("QLoRA", "QLoRA quantizes the frozen model to 4-bit NF4 with adapters."),
    "2305.14314#0001": ("QLoRA", "Paged optimizers avoid memory spikes during QLoRA training."),
    "1706.03762#0000": ("Attention", "The Transformer uses only attention, no recurrence."),
    "1706.03762#0001": ("Attention", "Multi-head attention attends to several subspaces at once."),
    "1810.04805#0000": ("BERT", "BERT pretrains a bidirectional encoder with masked tokens."),
    "1810.04805#0001": ("BERT", "BERT is fine-tuned on GLUE tasks with one extra layer."),
}
CATALOG = {
    "2106.09685": PaperInfo(paper_id="2106.09685", title="LoRA", authors=["Edward Hu"]),
    "2305.14314": PaperInfo(paper_id="2305.14314", title="QLoRA", authors=["Tim Dettmers"]),
    "1706.03762": PaperInfo(paper_id="1706.03762", title="Attention", authors=["Ashish Vaswani"]),
    "1810.04805": PaperInfo(paper_id="1810.04805", title="BERT", authors=["Jacob Devlin"]),
}
ALL_MODES: list[SearchMode] = ["dense", "bm25", "hybrid"]


def make_chunks() -> list[Chunk]:
    return [
        Chunk(chunk_id=cid, paper_id=cid.split("#")[0], title=title, section="Method", text=text)
        for cid, (title, text) in TEXTS.items()
    ]


class HashEncoder:
    """Fake embedding model: hashed bag of words, so texts sharing words are close."""

    dim = 64

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._embed(t) for t in texts])

    def encode_query(self, text: str) -> np.ndarray:
        return self._embed(text)

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for word in text.lower().replace(".", " ").split():
            vector[zlib.crc32(word.encode()) % self.dim] += 1
        return vector / (np.linalg.norm(vector) or 1.0)


def make_retriever(candidates: int = 50) -> Retriever:
    chunks = make_chunks()
    encoder = HashEncoder()
    client = open_qdrant(":memory:")
    recreate_collection(client, "test", encoder.dim)
    upsert_chunks(client, "test", chunks, encoder.encode_documents([c.text for c in chunks]))
    bm25 = BM25Index.build([c.chunk_id for c in chunks], [c.text for c in chunks])
    return Retriever(encoder, client, "test", bm25, candidates=candidates)


class FakeReranker:
    """Score = position from the end, so the stage-1 order is reversed."""

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, chunks: Sequence[Chunk]) -> np.ndarray:
        self.calls += 1
        return np.arange(len(chunks), dtype=np.float32)


class FakeLLM:
    """A non-streaming client returning `reply` (or raising `error`)."""

    def __init__(
        self, reply: str = "LoRA freezes the weights [1].", error: Exception | None = None
    ):
        self.reply = reply
        self.error = error
        self.requests: list[LLMRequest] = []

    def complete(self, req: LLMRequest) -> str:
        self.requests.append(req)
        if self.error is not None:
            raise self.error
        return self.reply


class FakeStreamLLM:
    """A streaming client yielding `pieces` (then raising `error`, if set). With `gate`, it
    waits for the event before its first piece (to hold a generation slot in a test)."""

    def __init__(
        self,
        pieces: Sequence[str] = ("LoRA freezes ", "the weights ", "[1]."),
        error: Exception | None = None,
        gate: threading.Event | None = None,
    ) -> None:
        self.pieces = list(pieces)
        self.error = error
        self.gate = gate
        self.requests: list[LLMRequest] = []

    def stream(self, req: LLMRequest) -> Iterator[str]:
        self.requests.append(req)
        if self.gate is not None:
            self.gate.wait(5)
        yield from self.pieces
        if self.error is not None:
            raise self.error


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "llm_model": "ollama_chat/fake",
        "llm_api_key": "sk-secret-llm",
        "judge_api_key": "sk-secret-judge",
        "serve_api_key": "sk-secret-serve",
        "qdrant_api_key": "sk-secret-qdrant",
        "llm_api_base": "http://user:hunter2@host:11434",
        "serve_max_concurrent_answers": 1,
        "release_file": None,  # hermetic: not the repo's configs/release.json
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # hermetic: a local .env is not read


def make_info(
    settings: Settings, reranker: bool = False, modes: Sequence[SearchMode] = ALL_MODES
) -> ModelsResponse:
    return ModelsResponse(
        app=AppInfo(version="0.1.0", git_commit="abc123", started_at="2026-12-27T00:00:00Z"),
        device="cpu",
        retriever=RetrieverInfo(
            name="base",
            is_default=True,
            embedding_model=settings.embedding_model,
            dim=HashEncoder.dim,
            collection="test",
            points=len(TEXTS),
            qdrant="embedded",
            manifest_source="file",
        ),
        reranker=(
            RerankerInfo(
                name="ft-minilm",
                is_default=False,
                candidates=settings.rerank_candidates,
                max_length=settings.rerank_max_length,
            )
            if reranker
            else None
        ),
        llm=llm_info(settings),
        search=search_info(settings, modes),
    )


def make_service(
    settings: Settings,
    *,
    retriever: Any = None,
    reranker: FakeReranker | None = None,
    llm: FakeLLM | None = None,
    streaming_llm: FakeStreamLLM | None = None,
    cache_size: int = 16,
    modes: Sequence[SearchMode] = ALL_MODES,
) -> ServingService:
    return ServingService(
        settings=settings,
        retriever=retriever if retriever is not None else make_retriever(),
        reranker=reranker,
        llm=llm if llm is not None else FakeLLM(),
        streaming_llm=streaming_llm if streaming_llm is not None else FakeStreamLLM(),
        cache=LRUAnswerCache(cache_size),
        catalog=CATALOG,
        info=make_info(settings, reranker=reranker is not None, modes=modes),
    )
