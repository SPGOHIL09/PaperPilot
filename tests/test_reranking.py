"""Part 6 reranking on fakes: names, ordering, the two-stage searcher and the RAG wire-in."""

import re
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.config import Settings
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Hit
from paperpilot.rag import pipeline as rag_pipeline
from paperpilot.rag.pipeline import RagPipeline, answer_key
from paperpilot.reranking import model as rr_model
from paperpilot.reranking import names
from paperpilot.reranking.schema import CandidateRow, RerankExample
from paperpilot.reranking.search import RerankingSearcher, rerank_order


def chunk(i: int) -> Chunk:
    return Chunk(chunk_id=f"P#{i:04d}", paper_id="P", title="T", section="S", text=f"text {i}")


CHUNKS = [chunk(i) for i in range(10)]


class FakeInner:
    """Returns CHUNKS in order; records the k it was asked for."""

    def __init__(self) -> None:
        self.asked: list[int] = []

    def search(self, query: str, k: int = 5, mode: Any = "dense") -> list[Hit]:
        self.asked.append(k)
        return [Hit(c, 1.0 - i / 100) for i, c in enumerate(CHUNKS[:k])]

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in CHUNKS if c.chunk_id in chunk_ids}


class FakeReranker:
    """Score = position from the end, so the stage-1 order is reversed."""

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self.scores = scores

    def score(self, query: str, chunks: Sequence[Chunk]) -> np.ndarray:
        if self.scores is not None:
            return np.array([self.scores.get(c.chunk_id, 0.0) for c in chunks])
        return np.arange(len(chunks), dtype=np.float32)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, models_dir=tmp_path / "models", data_dir=tmp_path / "data")


# ---------- names ----------


def test_check_name() -> None:
    for ok in ("none", "ms-minilm", "bge-rr-base", "ft-minilm", "ft-minilm-s2"):
        assert names.check_name(ok) == ok
    for bad in ("", "Not Valid", "-x", "ft_minilm", "../x"):
        with pytest.raises(ValueError, match="invalid reranker name"):
            names.check_name(bad)


def test_hub_rerankers_are_pinned() -> None:
    assert set(names.HUB_RERANKERS) == {"ms-minilm", "bge-rr-base"}
    assert names.HUB_RERANKERS["ms-minilm"][0] == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert names.HUB_RERANKERS["bge-rr-base"][0] == "BAAI/bge-reranker-base"
    for _, revision in names.HUB_RERANKERS.values():
        assert re.fullmatch(r"[0-9a-f]{40}", revision)  # a commit sha, not a branch


def test_model_dir_source_and_digest(settings: Settings) -> None:
    assert names.model_dir(settings, "ft-minilm") == settings.models_dir / "reranker" / "ft-minilm"
    assert names.reranker_digest(settings, "none") is None
    hub, rev = names.HUB_RERANKERS["ms-minilm"]
    assert names.model_source(settings, "ms-minilm") == (hub, rev)  # not fetched: the hub pin
    assert names.reranker_digest(settings, "ms-minilm") == f"{hub}@{rev}"
    with pytest.raises(FileNotFoundError, match="ft-minilm"):
        names.reranker_digest(settings, "ft-minilm")
    with pytest.raises(ValueError, match="no model"):
        names.model_source(settings, "none")

    local = names.model_dir(settings, "ms-minilm")  # fetched copy: used and hashed
    local.mkdir(parents=True)
    (local / "model.safetensors").write_bytes(b"weights")
    assert names.model_source(settings, "ms-minilm") == (str(local), None)
    digest = names.reranker_digest(settings, "ms-minilm")
    assert digest is not None and "@" not in digest and len(digest) == 64


# ---------- ordering ----------


def test_rerank_order_by_score_desc() -> None:
    assert rerank_order([0.1, 0.9, 0.5], [0, 1, 2]) == [1, 2, 0]
    assert rerank_order(np.array([-3.0, -1.0, -2.0]), [0, 1, 2]) == [1, 2, 0]  # raw logits


def test_rerank_order_ties_keep_stage1_rank() -> None:
    assert rerank_order([1.0, 2.0, 1.0, 2.0], [0, 1, 2, 3]) == [1, 3, 0, 2]
    assert rerank_order([1.0, 1.0, 1.0], [2, 0, 1]) == [1, 2, 0]  # stage-1 rank decides
    with pytest.raises(ValueError):
        rerank_order([1.0], [0, 1])


def test_searcher_reorders_the_candidates_and_returns_top_k() -> None:
    inner = FakeInner()
    searcher = RerankingSearcher(inner, FakeReranker(), candidates=8)
    hits = searcher.search("q", k=3, mode="dense")
    assert inner.asked == [8]  # max(candidates, k)
    assert [h.chunk.chunk_id for h in hits] == ["P#0007", "P#0006", "P#0005"]
    assert [h.score for h in hits] == [7.0, 6.0, 5.0]  # the reranker's score
    searcher.search("q", k=9)
    assert inner.asked[-1] == 9


def test_searcher_ties_and_empty() -> None:
    tied = RerankingSearcher(FakeInner(), FakeReranker({"P#0003": 5.0, "P#0001": 5.0}), 5)
    assert [h.chunk.chunk_id for h in tied.search("q", k=3)] == ["P#0001", "P#0003", "P#0000"]

    class Empty(FakeInner):
        def search(self, query: str, k: int = 5, mode: Any = "dense") -> list[Hit]:
            return []

    assert RerankingSearcher(Empty(), FakeReranker(), 5).search("q") == []
    with pytest.raises(ValueError):
        RerankingSearcher(FakeInner(), FakeReranker(), 0)


def test_searcher_get_chunks_delegates() -> None:
    searcher = RerankingSearcher(FakeInner(), FakeReranker(), 5)
    assert list(searcher.get_chunks(["P#0002", "X#0"])) == ["P#0002"]


# ---------- schema ----------


def test_schemas_round_trip() -> None:
    ex = RerankExample(
        query_id="qasper:1", source="qasper", paper_id="P", query="q (paper: \"T\")",
        positive_ids=["P#0001"], positives=[CHUNKS[1].embedding_text()],
        negative_ids=["P#0004"], negatives=[CHUNKS[4].embedding_text()], negative_ranks=[3],
    )  # fmt: skip
    assert RerankExample.model_validate_json(ex.model_dump_json()) == ex
    row = CandidateRow(query_id="qasper:1", candidate_ids=["P#0001"], scores=[0.5])
    assert CandidateRow.model_validate_json(row.model_dump_json()) == row


# ---------- cross-encoder (fake sentence-transformers) ----------


def test_cross_encoder_uses_embedding_text_identity_and_counts_truncation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}

    class Identity:
        pass

    class FakeCrossEncoder:
        def __init__(self, model: str, **kw: Any) -> None:
            seen["init"] = (model, kw)

        def tokenizer(self, queries: list[str], texts: list[str]) -> dict[str, Any]:
            return {
                "input_ids": [[0] * (len(q) + len(t)) for q, t in zip(queries, texts, strict=True)]
            }

        def predict(self, pairs: list[tuple[str, str]], **kw: Any) -> np.ndarray:
            seen["pairs"], seen["predict"] = pairs, kw
            return np.array([-1.5, 2.0])

    torch = types.ModuleType("torch")
    torch.nn = types.SimpleNamespace(Identity=Identity)  # type: ignore[attr-defined]
    st = types.ModuleType("sentence_transformers")
    st.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "sentence_transformers", st)

    settings = Settings(
        _env_file=None,
        reranker="ms-minilm",
        device="cpu",
        rerank_max_length=20,
        models_dir=tmp_path / "models",  # not fetched: falls back to the pinned hub revision
    )
    reranker = rr_model.load_reranker(settings)
    model, kw = seen["init"]
    assert (model, kw["revision"]) == names.HUB_RERANKERS["ms-minilm"]
    assert kw["max_length"] == 20 and kw["device"] == "cpu"
    assert isinstance(kw["activation_fn"], Identity)

    long = chunk(1).model_copy(update={"text": "x" * 50})
    scores = reranker.score("q", [CHUNKS[0], long])
    assert scores.tolist() == [-1.5, 2.0]  # raw logits
    assert seen["pairs"] == [("q", CHUNKS[0].embedding_text()), ("q", long.embedding_text())]
    assert isinstance(seen["predict"]["activation_fn"], Identity)
    assert seen["predict"]["batch_size"] == settings.rerank_batch_size
    assert (reranker.pairs, reranker.truncated) == (2, 1)
    assert reranker.score("q", []).shape == (0,)


# ---------- RAG wire-in and the answer cache key ----------


class FakeLLM:
    def complete(self, req: Any) -> str:
        return "ok [1]"


def _patch_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("paperpilot.indexing.pipeline.load_retriever", lambda s: FakeInner())
    monkeypatch.setattr(rr_model, "load_reranker", lambda s: FakeReranker())


def test_load_rag_wraps_only_with_a_reranker(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_loaders(monkeypatch)
    plain = rag_pipeline.load_rag(settings, use_cache=False)
    assert isinstance(plain.searcher, FakeInner)
    ranked = rag_pipeline.load_rag(
        settings.model_copy(update={"reranker": "ms-minilm", "rerank_candidates": 7}),
        use_cache=False,
    )
    assert isinstance(ranked.searcher, RerankingSearcher)
    assert ranked.searcher.candidates == 7


def test_answer_cache_key_changes_with_a_reranker_only(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_loaders(monkeypatch)
    model, query = settings.llm_model, "q"
    dense_ids = [c.chunk_id for c in CHUNKS[:5]]

    def key(rag: RagPipeline) -> str:
        return rag.request(query, rag.retrieve(query)).key

    none = rag_pipeline.load_rag(settings, use_cache=False)
    # "none" keeps the Part 4 key: the existing answer caches stay valid.
    assert key(none) == answer_key(model, query, dense_ids, settings.rag_prompt_version)
    ranked = rag_pipeline.load_rag(
        settings.model_copy(update={"reranker": "ms-minilm"}), use_cache=False
    )
    assert ranked.retrieve(query) != none.retrieve(query)
    assert key(ranked) != key(none)  # another context: another key, no stale cache hit


# ---------- CLI ----------


@pytest.mark.parametrize(
    "args",
    [
        ["search", "q", "--reranker", "Not Valid"],
        ["ask", "q", "--reranker", "Not Valid"],
        ["eval", "answers", "--reranker", "Not Valid"],
    ],
)
def test_cli_refuses_bad_reranker_names(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    loaded: list[str] = []
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    monkeypatch.setattr(
        "paperpilot.indexing.pipeline.load_retriever", lambda s: loaded.append("r") or FakeInner()
    )
    monkeypatch.setattr(rag_pipeline, "load_rag", lambda *a, **kw: loaded.append("rag"))
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and not loaded  # usage error; text is colour-wrapped on CI


def test_search_cli_with_reranker(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_loaders(monkeypatch)
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    result = CliRunner().invoke(app, ["search", "q", "-k", "2", "--reranker", "ms-minilm"])
    assert result.exit_code == 0, result.output
    # 50 candidates asked, the fake has 10; the fake reranker reverses them.
    assert "1. [9.0000] P#0009" in result.stdout and "2. [8.0000] P#0008" in result.stdout
