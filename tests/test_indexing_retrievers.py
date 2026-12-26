"""Part 5 plumbing: named retrievers, index manifests and the checks that use them."""

import json
import zlib
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.config import Settings
from paperpilot.evaluation import pipeline as eval_pipeline
from paperpilot.indexing import pipeline, retrievers
from paperpilot.indexing.schema import Chunk
from paperpilot.utils.hashing import sha256_files


class HashEncoder:
    """Deterministic fake encoder (no model download)."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim)
        for word in text.lower().split():
            v[zlib.crc32(word.encode()) % self.dim] += 1.0
        return v / (np.linalg.norm(v) or 1.0)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, text: str) -> np.ndarray:
        return self._vec(text)


CHUNKS = [
    Chunk(chunk_id="q#0", paper_id="q", title="QLoRA", section="Method", text="NF4 adapters"),
    Chunk(chunk_id="r#0", paper_id="r", title="RoPE", section="Intro", text="rotary positions"),
]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        metrics_dir=tmp_path / "metrics",
        models_dir=tmp_path / "models",
        qdrant_location=str(tmp_path / "data" / "index" / "qdrant"),
        device="cpu",
    )
    s.processed_dir.mkdir(parents=True)
    s.chunks_path.write_text("".join(c.model_dump_json() + "\n" for c in CHUNKS))
    return s


def fine_tuned(settings: Settings, name: str = "ft-v1", weights: bytes = b"w") -> Settings:
    model_dir = settings.models_dir / "embedder" / name
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.safetensors").write_bytes(weights)
    return settings.model_copy(update={"retriever": name})


# ---------- resolution and identity ----------


def test_base_resolves_to_the_same_settings(settings: Settings) -> None:
    assert retrievers.resolve_retriever(settings) is settings


def test_named_retriever_gets_its_own_model_and_index(settings: Settings) -> None:
    named = settings.model_copy(update={"retriever": "ft-v1"})
    r = retrievers.resolve_retriever(named)
    assert r.embedding_model == str(settings.models_dir / "embedder" / "ft-v1")
    assert r.qdrant_location == str(settings.index_runs_dir / "ft-v1" / "qdrant")
    assert r.qdrant_collection == "papers-ft-v1"
    assert retrievers.resolve_retriever(r) == r  # idempotent
    assert settings.qdrant_collection == "papers"  # the original is untouched

    hub = retrievers.resolve_retriever(settings.model_copy(update={"retriever": "bge-base"}))
    assert hub.embedding_model == "BAAI/bge-base-en-v1.5"
    assert hub.qdrant_location == str(settings.index_runs_dir / "bge-base" / "qdrant")


@pytest.mark.parametrize("name", ["", "FT", "-ft", "ft_v1", "../x", "a b"])
def test_invalid_names_are_refused(settings: Settings, name: str) -> None:
    with pytest.raises(ValueError, match="invalid retriever name"):
        retrievers.resolve_retriever(settings.model_copy(update={"retriever": name}))


def test_model_digest(tmp_path: Path) -> None:
    model = tmp_path / "m"
    model.mkdir()
    with pytest.raises(FileNotFoundError, match=r"model\.safetensors"):
        retrievers.model_digest(str(model))
    (model / "model.safetensors").write_bytes(b"weights")
    assert retrievers.model_digest(str(model)) == sha256_files([model / "model.safetensors"])
    assert retrievers.model_digest("BAAI/bge-small-en-v1.5") == "BAAI/bge-small-en-v1.5@unpinned"
    assert retrievers.model_digest("BAAI/x", "abc123") == "BAAI/x@abc123"
    with pytest.raises(FileNotFoundError, match="train the embedder"):
        retrievers.model_digest(str(tmp_path / "models" / "embedder" / "missing"))


def test_manifest_path_only_for_folders(settings: Settings) -> None:
    assert retrievers.manifest_path(settings) == settings.data_dir / "index" / "manifest.json"
    for location in (":memory:", "http://localhost:6333"):
        moved = settings.model_copy(update={"qdrant_location": location})
        assert retrievers.manifest_path(moved) is None


# ---------- run_index / load_retriever ----------


def test_base_index_writes_manifest_and_dvc_metrics(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "_encoder", lambda s: HashEncoder())
    stats = pipeline.run_index(settings)
    manifest = retrievers.read_manifest(settings)
    assert manifest == {
        "retriever": "base",
        "embedding_model": settings.embedding_model,
        "model_digest": f"{settings.embedding_model}@unpinned",
        "chunks_digest": sha256_files([settings.chunks_path]),
        "dim": 16,
        "collection": "papers",
    }
    assert (settings.metrics_dir / "index.json").exists() and settings.bm25_dir.exists()
    assert stats["retriever"] == "base"


def test_fine_tuned_index_is_dense_only_and_isolated(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    ft = fine_tuned(settings)
    monkeypatch.setattr(pipeline, "_encoder", lambda s: HashEncoder())
    stats = pipeline.run_index(ft)
    assert not settings.bm25_dir.exists()  # the base BM25 is shared, never rebuilt
    assert not (settings.metrics_dir / "index.json").exists()  # the DVC metric is base-only
    assert (settings.metrics_dir / "embedder" / "index-ft-v1.json").exists()
    manifest = retrievers.read_manifest(ft)
    assert manifest is not None and manifest["collection"] == "papers-ft-v1"
    assert manifest["model_digest"] == stats["model_digest"] != ""
    assert (settings.index_runs_dir / "ft-v1" / "manifest.json").exists()


def test_fine_tuned_index_needs_the_model(settings: Settings) -> None:
    with pytest.raises(FileNotFoundError, match="train the embedder"):
        pipeline.run_index(settings.model_copy(update={"retriever": "ft-v1"}))


def test_load_retriever_checks_the_manifest(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "_encoder", lambda s: HashEncoder())
    pipeline.run_index(settings)  # base: Qdrant + BM25
    ft = fine_tuned(settings)
    with pytest.raises(FileNotFoundError, match="paperpilot index --retriever ft-v1"):
        pipeline.load_retriever(ft)
    pipeline.run_index(ft)

    searcher = pipeline.load_retriever(ft)
    for mode in ("dense", "bm25", "hybrid"):  # dense from ft-v1, BM25 shared with base
        hits = searcher.search("NF4 adapters", k=1, mode=mode)  # type: ignore[arg-type]
        assert hits[0].chunk.chunk_id == "q#0", mode
    searcher._qdrant.close()

    fine_tuned(settings, weights=b"retrained")  # same name, new weights: index is stale
    with pytest.raises(ValueError, match="model_digest"):
        pipeline.load_retriever(ft)

    fine_tuned(settings)  # back to the indexed weights, but another dimension
    monkeypatch.setattr(pipeline, "_encoder", lambda s: HashEncoder(dim=8))
    with pytest.raises(ValueError, match="dim"):
        pipeline.load_retriever(ft)


def test_legacy_base_index_without_manifest_loads(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "_encoder", lambda s: HashEncoder())
    pipeline.run_index(settings)
    (settings.data_dir / "index" / "manifest.json").unlink()
    searcher = pipeline.load_retriever(settings)
    assert searcher.search("rotary", k=1, mode="bm25")[0].chunk.chunk_id == "r#0"
    searcher._qdrant.close()


# ---------- chunks digest ----------


def write_labels_digest(settings: Settings) -> str:
    digest = sha256_files([settings.chunks_path])
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    (settings.metrics_dir / "eval_dataset.json").write_text(json.dumps({"chunks_digest": digest}))
    return digest


def test_check_chunks_digest_reads_the_manifest(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = write_labels_digest(settings)
    monkeypatch.setattr(pipeline, "_encoder", lambda s: HashEncoder())
    pipeline.run_index(settings)
    (settings.metrics_dir / "index.json").write_text(json.dumps({"chunks_digest": "stale"}))
    assert eval_pipeline.check_chunks_digest(settings) == digest  # manifest wins over index.json

    ft = fine_tuned(settings)
    with pytest.raises(FileNotFoundError, match="--retriever ft-v1"):
        eval_pipeline.check_chunks_digest(ft)
    pipeline.run_index(ft)
    assert eval_pipeline.check_chunks_digest(ft) == digest

    path = settings.index_runs_dir / "ft-v1" / "manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps(manifest | {"chunks_digest": "old"}))
    with pytest.raises(ValueError, match=r"'ft-v1' index .* --retriever ft-v1"):
        eval_pipeline.check_chunks_digest(ft)
    path.write_text(json.dumps(manifest))

    base_path = settings.data_dir / "index" / "manifest.json"  # the shared BM25 is stale
    base_path.write_text(json.dumps(json.loads(base_path.read_text()) | {"chunks_digest": "old"}))
    with pytest.raises(ValueError, match="'base' index"):
        eval_pipeline.check_chunks_digest(ft)


# ---------- CLI ----------


def test_cli_passes_the_retriever(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_run_index(s: Settings) -> dict[str, object]:
        seen.append(s.retriever)
        return {"chunks_indexed": 1, "device": "cpu", "embed_seconds": 0.1}

    monkeypatch.setattr("paperpilot.indexing.pipeline.run_index", fake_run_index)
    runner = CliRunner()
    assert runner.invoke(app, ["index"]).exit_code == 0
    assert runner.invoke(app, ["index", "--retriever", "ft-v1"]).exit_code == 0
    assert seen == ["base", "ft-v1"]
    bad = runner.invoke(app, ["index", "--retriever", "Bad_Name"])
    assert bad.exit_code != 0 and "invalid retriever name" in bad.output

    class FakeSearcher:
        def search(self, query: str, k: int, mode: str) -> list[object]:
            return []

    def fake_load(s: Settings) -> FakeSearcher:
        seen.append(s.retriever)
        return FakeSearcher()

    monkeypatch.setattr("paperpilot.indexing.pipeline.load_retriever", fake_load)
    assert runner.invoke(app, ["search", "x", "--retriever", "ft-v2"]).exit_code == 0
    assert seen[-1] == "ft-v2"
