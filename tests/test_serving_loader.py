"""`serving.loader.load_service`: guards, strict vs not, BM25, catalog, secrets, `serve check`.

The Qdrant server is an in-memory client and the models are fakes (no network, no GPU)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from qdrant_client import QdrantClient
from typer.testing import CliRunner

from paperpilot.config import Settings
from paperpilot.indexing import pipeline
from paperpilot.indexing.bm25 import BM25Index
from paperpilot.indexing.store import open_qdrant, recreate_collection, upsert_chunks
from paperpilot.reranking import names as reranker_names
from paperpilot.serving import cli as serving_cli
from paperpilot.serving import loader, qdrant
from paperpilot.serving.errors import ModeUnavailable, NotReady
from paperpilot.serving.schemas import SearchRequest
from serving_fakes import FakeReranker, HashEncoder, make_chunks, make_settings

URL = "http://qdrant:6333"
DIGEST = "BAAI/bge-small-en-v1.5@unpinned"  # model_digest of the default hub model
SECRETS = ("sk-secret", "hunter2")


class OtherEncoder(HashEncoder):
    """Same dimension, another vector space."""

    def _embed(self, text: str) -> np.ndarray:
        return super()._embed(" ".join(f"x{w}" for w in text.split()))


def make_index(collection: str = "papers", manifest: dict[str, Any] | None = None) -> QdrantClient:
    """An in-memory 'server' holding the fake chunks, with a server manifest unless `{}`."""
    chunks = make_chunks()
    encoder = HashEncoder()
    client = open_qdrant(":memory:")
    recreate_collection(client, collection, encoder.dim)
    vectors = encoder.encode_documents([c.embedding_text() for c in chunks])
    upsert_chunks(client, collection, chunks, vectors)
    full = {
        "retriever": "base",
        "model_digest": DIGEST,
        "chunks_digest": "c0ffee",
        "dim": encoder.dim,
        "collection": collection,
        **(manifest or {}),
    }
    if manifest != {}:
        qdrant.write_server_manifest(client, collection, full)
    return client


def write_bm25(settings: Settings) -> None:
    chunks = make_chunks()
    settings.bm25_dir.mkdir(parents=True)
    BM25Index.build([c.chunk_id for c in chunks], [c.embedding_text() for c in chunks]).save(
        settings.bm25_dir
    )


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Server-mode settings with BM25; the server, encoder and Ollama probe are fakes."""
    settings = make_settings(tmp_path, qdrant_location=URL, device="cpu")
    write_bm25(settings)
    state: dict[str, Any] = {"settings": settings, "client": make_index(), "encoder": HashEncoder()}
    monkeypatch.setattr(
        qdrant, "open_server", lambda url, api_key=None, timeout=10: state["client"]
    )
    monkeypatch.setattr(loader, "make_encoder", lambda s: state["encoder"])
    monkeypatch.setattr(loader, "probe_ollama", lambda s: (False, None))
    return state


def test_server_mode_loads_and_is_ready(env: dict[str, Any]) -> None:
    service = loader.load_service(env["settings"])
    assert service.ready().ready, service.problems
    info = service.models()
    assert info.retriever.qdrant == "server"
    assert info.retriever.manifest_source == "collection-metadata"
    assert info.retriever.collection == "papers"
    assert info.retriever.points == len(make_chunks())
    assert info.retriever.selfcheck is not None and info.retriever.selfcheck.min_cos > 0.999
    assert info.search.available_modes == ["dense", "bm25", "hybrid"]
    assert info.reranker is None
    assert info.llm.reachable is False
    assert {"retriever", "selfcheck", "llm", "catalog", "warmup"} <= set(info.app.startup_s)
    hits = service.search(SearchRequest(query="QLoRA 4-bit", mode="hybrid"), "r1")
    assert hits.passages


def test_candidate_retriever_uses_its_collection(env: dict[str, Any]) -> None:
    # The reference hub name "bge-base" needs no local weights to compute its digest.
    settings = env["settings"].model_copy(update={"retriever": "bge-base"})
    env["client"] = make_index(
        "papers-bge-base", {"model_digest": "BAAI/bge-base-en-v1.5@unpinned"}
    )
    service = loader.load_service(settings)
    assert service.ready().ready, service.problems
    assert service.models().retriever.collection == "papers-bge-base"
    assert service.models().retriever.label == "candidate"


def test_manifest_mismatch_raises(env: dict[str, Any]) -> None:
    env["client"] = make_index(manifest={"model_digest": "other@abc"})
    with pytest.raises(loader.StartupError, match="model_digest"):
        loader.load_service(env["settings"])


def test_dimension_mismatch_raises(env: dict[str, Any]) -> None:
    env["client"] = make_index(manifest={"dim": 384})
    with pytest.raises(loader.StartupError, match="dim"):
        loader.load_service(env["settings"])


def test_missing_server_manifest_raises(env: dict[str, Any]) -> None:
    env["client"] = make_index(manifest={})
    with pytest.raises(loader.StartupError, match="no manifest"):
        loader.load_service(env["settings"])


def test_missing_collection_raises(env: dict[str, Any]) -> None:
    env["client"] = make_index("elsewhere")
    with pytest.raises(loader.StartupError, match="does not exist"):
        loader.load_service(env["settings"])


def test_expected_embedder_digest(env: dict[str, Any]) -> None:
    ok = env["settings"].model_copy(update={"serve_expected_embedder_digest": DIGEST})
    assert loader.load_service(ok).ready().ready
    env["client"] = make_index()
    bad = env["settings"].model_copy(update={"serve_expected_embedder_digest": "sha-other"})
    with pytest.raises(loader.StartupError, match="embedder digest"):
        loader.load_service(bad)


def test_reranker_loaded_and_expected_digest(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[bool] = []

    def fake_load(settings: Settings, *, local_only: bool = False) -> FakeReranker:
        calls.append(local_only)
        return FakeReranker()

    monkeypatch.setattr(loader, "load_reranker", fake_load)
    monkeypatch.setattr(reranker_names, "local_digest", lambda s, name: "sha-rr")
    settings = env["settings"].model_copy(update={"reranker": "ft-minilm"})
    service = loader.load_service(settings)
    assert calls == [True]
    assert service.models().reranker is not None
    assert service.models().reranker.digest == "sha-rr"
    assert service.models().reranker.label == "candidate"

    env["client"] = make_index()
    bad = settings.model_copy(update={"serve_expected_reranker_digest": "sha-other"})
    with pytest.raises(loader.StartupError, match="reranker digest"):
        loader.load_service(bad)


def test_missing_reranker_not_strict(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(settings: Settings, *, local_only: bool = False) -> FakeReranker:
        raise FileNotFoundError("reranker model models/reranker/ft-minilm is missing")

    monkeypatch.setattr(loader, "load_reranker", missing)
    settings = env["settings"].model_copy(update={"reranker": "ft-minilm", "serve_strict": False})
    service = loader.load_service(settings)
    assert not service.ready().ready
    assert any(p.startswith("reranker:") for p in service.ready().problems)
    assert service.models().reranker is None


def test_selfcheck_failure_strict_and_not(env: dict[str, Any]) -> None:
    env["encoder"] = OtherEncoder()  # same dim, another vector space: the manifest passes
    with pytest.raises(loader.StartupError, match="self-check"):
        loader.load_service(env["settings"])

    env["client"] = make_index()
    lenient = env["settings"].model_copy(update={"serve_strict": False})
    service = loader.load_service(lenient)
    ready = service.ready()
    assert not ready.ready
    assert any(p.startswith("selfcheck:") for p in ready.problems)
    assert service.models().retriever.selfcheck is None


def test_not_strict_lists_problems(env: dict[str, Any]) -> None:
    env["client"] = make_index(manifest={})
    settings = env["settings"].model_copy(
        update={"serve_strict": False, "serve_expected_embedder_digest": "sha-other"}
    )
    service = loader.load_service(settings)
    ready = service.ready()
    assert not ready.ready
    assert any("no manifest" in p for p in ready.problems)
    # Nothing loaded: a minimal service whose searches are not ready.
    assert service.models().retriever.manifest_source == "none"
    with pytest.raises(NotReady):
        service.search(SearchRequest(query="LoRA"), "r1")


def test_invalid_names(env: dict[str, Any]) -> None:
    bad = env["settings"].model_copy(update={"retriever": "Bad Name"})
    with pytest.raises(loader.StartupError, match="invalid retriever name"):
        loader.load_service(bad)
    lenient = env["settings"].model_copy(update={"reranker": "Bad!", "serve_strict": False})
    assert not loader.load_service(lenient).ready().ready


def test_no_bm25_means_dense_only(env: dict[str, Any], tmp_path: Path) -> None:
    settings = env["settings"].model_copy(update={"data_dir": tmp_path / "nobm25"})
    service = loader.load_service(settings)
    assert service.ready().ready, service.problems
    assert service.models().search.available_modes == ["dense"]
    assert service.search(SearchRequest(query="LoRA", mode="dense"), "r1").passages
    for mode in ("bm25", "hybrid"):
        with pytest.raises(ModeUnavailable):
            service.search(SearchRequest(query="LoRA", mode=mode), "r2")  # type: ignore[arg-type]


def test_default_mode_needing_bm25_is_a_problem(env: dict[str, Any], tmp_path: Path) -> None:
    settings = env["settings"].model_copy(
        update={"data_dir": tmp_path / "nobm25", "rag_search_mode": "hybrid"}
    )
    with pytest.raises(loader.StartupError, match="default search mode"):
        loader.load_service(settings)


def test_embedded_mode_uses_the_cli_retriever(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = make_index()
    monkeypatch.setattr(pipeline, "open_qdrant", lambda location: client)
    monkeypatch.setattr(pipeline, "_encoder", lambda s: HashEncoder())
    settings = env["settings"].model_copy(update={"qdrant_location": ":memory:"})
    service = loader.load_service(settings)
    assert service.ready().ready, service.problems
    info = service.models().retriever
    assert info.qdrant == "embedded"
    assert info.manifest_source == "none"  # a base index without manifest.json (pre-Part 5)
    assert info.selfcheck is not None


def test_catalog_sources(env: dict[str, Any]) -> None:
    settings: Settings = env["settings"]
    assert loader.load_service(settings).papers().total == 0

    settings.papers_path.parent.mkdir(parents=True)
    row = {"paper_id": "2106.09685", "title": "LoRA", "authors": ["Edward Hu"], "abstract": "x"}
    settings.papers_path.write_text(json.dumps(row) + "\n")
    env["client"] = make_index()
    assert [p.title for p in loader.load_service(settings).papers().papers] == ["LoRA"]

    loader.catalog_path(settings).parent.mkdir(parents=True)
    loader.catalog_path(settings).write_text(
        json.dumps([{"paper_id": "1706.03762", "title": "Attention", "authors": []}])
    )
    env["client"] = make_index()
    assert [p.paper_id for p in loader.load_service(settings).papers().papers] == ["1706.03762"]


def test_no_secrets_in_models_or_problems(env: dict[str, Any]) -> None:
    env["client"] = make_index(manifest={})
    settings = env["settings"].model_copy(
        update={
            "serve_strict": False,
            "qdrant_location": "http://admin:hunter2@qdrant:6333",
            "serve_expected_embedder_digest": "sk-secret-llm",
        }
    )
    service = loader.load_service(settings)
    text = service.models().model_dump_json() + service.ready().model_dump_json()
    assert service.problems
    for secret in SECRETS:
        assert secret not in text


def test_probe_ollama_skips_other_models(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, llm_model="groq/llama-3.3-70b-versatile")
    assert loader.probe_ollama(settings) == (None, None)


def test_probe_ollama_unreachable_is_not_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise ConnectionRefusedError("no")

    monkeypatch.setattr(loader.urllib.request, "urlopen", refuse)
    assert loader.probe_ollama(make_settings(tmp_path)) == (False, None)


def test_probe_ollama_reads_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Resp:
        def __enter__(self) -> "Resp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"models": [{"name": "fake:latest", "digest": "d1"}]}).encode()

    monkeypatch.setattr(loader.urllib.request, "urlopen", lambda url, timeout: Resp())
    assert loader.probe_ollama(make_settings(tmp_path)) == (True, "d1")


def test_cli_check_exit_codes(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(serving_cli, "get_settings", lambda: env["settings"])
    runner = CliRunner()
    ok = runner.invoke(serving_cli.serve_app, ["check"])
    assert ok.exit_code == 0, ok.output
    assert json.loads(ok.stdout)["retriever"]["collection"] == "papers"
    for secret in SECRETS:
        assert secret not in ok.output

    env["client"] = make_index(manifest={"model_digest": "other@abc"})
    bad = runner.invoke(serving_cli.serve_app, ["check"])
    assert bad.exit_code == 1
    assert "FAILED retriever:" in bad.stderr
    assert json.loads(bad.stdout)["retriever"]["manifest_source"] == "none"


def test_redact_removes_keys_and_url_credentials(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    message = "failed: http://admin:hunter2@qdrant:6333 with key sk-secret-qdrant"
    redacted = loader._redact(message, settings)
    assert redacted == "failed: http://***@qdrant:6333 with key ***"


# ---------- closing what the loader opened ----------


def _embedded_index(path: Path) -> None:
    """A real embedded Qdrant folder holding the fake chunks (closed: unlocked)."""
    chunks = make_chunks()
    encoder = HashEncoder()
    client = open_qdrant(str(path))
    recreate_collection(client, "papers", encoder.dim)
    upsert_chunks(
        client, "papers", chunks, encoder.encode_documents([c.embedding_text() for c in chunks])
    )
    client.close()


def test_close_releases_the_embedded_qdrant_folder(
    env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "qdrant"
    _embedded_index(folder)
    monkeypatch.setattr(pipeline, "_encoder", lambda s: HashEncoder())
    settings = env["settings"].model_copy(update={"qdrant_location": str(folder)})
    service = loader.load_service(settings)
    assert service.ready().ready, service.problems
    with pytest.raises(RuntimeError, match="already accessed"):
        open_qdrant(str(folder))  # the service holds the folder lock
    service.close()
    service.close()  # idempotent
    open_qdrant(str(folder)).close()  # released


def test_api_lifespan_releases_the_embedded_qdrant_folder(
    env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from paperpilot.serving.app import create_app

    folder = tmp_path / "qdrant"
    _embedded_index(folder)
    monkeypatch.setattr(pipeline, "_encoder", lambda s: HashEncoder())
    settings = env["settings"].model_copy(
        update={"qdrant_location": str(folder), "serve_api_key": None, "serve_log_dir": None}
    )
    with TestClient(create_app(settings)) as c:
        assert c.get("/ready").status_code == 200
        assert c.post("/v1/search", json={"query": "QLoRA", "k": 2}).status_code == 200
    open_qdrant(str(folder)).close()  # the lifespan closed the service


def test_server_client_closed_by_service_and_on_strict_failure(env: dict[str, Any]) -> None:
    closed: list[bool] = []
    env["client"].close = lambda **kw: closed.append(True)
    service = loader.load_service(env["settings"])
    assert closed == []
    service.close()
    assert closed == [True]

    env["client"] = make_index()
    env["client"].close = lambda **kw: closed.append(True)
    env["encoder"] = OtherEncoder()  # the self-check fails after the client was opened
    with pytest.raises(loader.StartupError, match="self-check"):
        loader.load_service(env["settings"])
    assert closed == [True, True]


def test_one_rate_limiter_for_ask_and_stream(env: dict[str, Any]) -> None:
    from paperpilot.serving.llm import RateLimitedLLM, StreamingLiteLLM

    settings = env["settings"].model_copy(update={"serve_llm_rpm": 30})
    service = loader.load_service(settings)
    ask_llm = service.pipeline.llm.inner  # type: ignore[attr-defined]  # _MappedLLM -> limited
    streaming = service._stream_llm.inner
    assert isinstance(ask_llm, RateLimitedLLM) and isinstance(streaming, StreamingLiteLLM)
    assert ask_llm.limiter is streaming.limiter  # one budget for /v1/ask and the streams
    assert ask_llm.limiter.interval == pytest.approx(2.0)
    assert ask_llm.inner.min_interval == 0  # type: ignore[attr-defined]  # no second limiter
    service.close()


def test_git_commit_from_env_then_git_then_unknown(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    assert loader.app_git_commit() == "abc123"
    service = loader.load_service(env["settings"])
    assert service.models().app.git_commit == "abc123"
    service.close()
    monkeypatch.delenv("GIT_COMMIT")
    monkeypatch.setattr(loader, "git_commit", lambda: "f" * 40)
    assert loader.app_git_commit() == "f" * 40
    monkeypatch.setattr(loader, "git_commit", lambda: None)
    assert loader.app_git_commit() == "unknown"
