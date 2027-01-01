"""Serving's Qdrant pieces: push between in-memory clients, manifest, self-check, CLI exit codes."""

import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from qdrant_client import QdrantClient, models
from typer.testing import CliRunner

from paperpilot.config import Settings
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.store import open_qdrant, recreate_collection, upsert_chunks
from paperpilot.serving import cli as serving_cli
from paperpilot.serving import qdrant


class HashEncoder:
    """Fake embedding model (as in test_indexing): hashed bag of words."""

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


def make_chunks() -> list[Chunk]:
    texts = {
        "a#0": "LoRA adds low-rank adapter matrices.",
        "a#1": "We fine-tune GPT-3 with few parameters.",
        "b#0": "Tweets about the election were collected.",
        "c#0": "Dense retrieval with dual encoders.",
    }
    return [
        Chunk(chunk_id=cid, paper_id=cid.split("#")[0], title="T", section="S", text=text)
        for cid, text in texts.items()
    ]


class OtherEncoder(HashEncoder):
    """Same dimension, another vector space (words hashed with a salt)."""

    def _embed(self, text: str) -> np.ndarray:
        return super()._embed(" ".join(f"x{w}" for w in text.split()))


def make_source(client: QdrantClient, collection: str = "papers", n: int = 0) -> list[Chunk]:
    encoder = HashEncoder()
    chunks = make_chunks()
    chunks += [
        Chunk(chunk_id=f"p{i}#0", paper_id=f"p{i}", title="T", section="S", text=f"word{i} more")
        for i in range(n)
    ]
    recreate_collection(client, collection, encoder.dim)
    vectors = encoder.encode_documents([c.embedding_text() for c in chunks])
    upsert_chunks(client, collection, chunks, vectors)
    return chunks


def manifest(dim: int = HashEncoder.dim) -> dict[str, object]:
    return {"model_digest": "m@1", "dim": dim, "collection": "papers", "chunks_digest": "abc"}


def test_is_server() -> None:
    assert qdrant.is_server("http://localhost:6333")
    assert qdrant.is_server("https://x.cloud")
    assert not qdrant.is_server(":memory:")
    assert not qdrant.is_server("data/index/qdrant")
    with pytest.raises(ValueError, match="not a Qdrant server"):
        qdrant.open_server("data/index/qdrant")


def test_push_copies_points_and_writes_manifest() -> None:
    source, target = QdrantClient(location=":memory:"), QdrantClient(location=":memory:")
    chunks = make_source(source, n=50)  # more than one page and batch below
    assert qdrant.read_server_manifest(target, "papers-copy") is None

    stats = qdrant.push_collection(
        source, "papers", target, "papers-copy", manifest(), batch=7, page=20
    )

    assert stats == {
        "collection": "papers-copy",
        "points": len(chunks),
        "dim": HashEncoder.dim,
        "verified_sample": 32,
    }
    assert target.count("papers-copy", exact=True).count == len(chunks)
    a, _ = source.scroll("papers", limit=100, with_payload=True, with_vectors=True)
    b, _ = target.scroll("papers-copy", limit=100, with_payload=True, with_vectors=True)
    assert [p.id for p in a] == [p.id for p in b]
    assert [p.payload for p in a] == [p.payload for p in b]
    assert np.allclose([p.vector for p in a], [p.vector for p in b], atol=1e-6)  # type: ignore[misc]

    stored = qdrant.read_server_manifest(target, "papers-copy")
    assert stored is not None
    assert stored["schema"] == qdrant.MANIFEST_SCHEMA
    assert stored["points"] == len(chunks)
    assert stored["collection"] == "papers-copy"
    assert stored["model_digest"] == "m@1" and stored["chunks_digest"] == "abc"
    assert stored["pushed_from"] == "papers" and stored["pushed_at"]


def test_push_refuses_existing_target_unless_forced() -> None:
    source, target = QdrantClient(location=":memory:"), QdrantClient(location=":memory:")
    make_source(source)
    qdrant.push_collection(source, "papers", target, "papers", manifest())
    with pytest.raises(qdrant.PushError, match="already exists"):
        qdrant.push_collection(source, "papers", target, "papers", manifest())
    stats = qdrant.push_collection(source, "papers", target, "papers", manifest(), force=True)
    assert stats["points"] == len(make_chunks())


def test_push_refuses_dimension_mismatch() -> None:
    source, target = QdrantClient(location=":memory:"), QdrantClient(location=":memory:")
    make_source(source)
    with pytest.raises(qdrant.PushError, match="dimension mismatch"):
        qdrant.push_collection(source, "papers", target, "papers", manifest(dim=384))
    assert not target.collection_exists("papers")

    recreate_collection(target, "papers", 8)  # an existing target of another size
    with pytest.raises(qdrant.PushError, match="dimension mismatch"):
        qdrant.push_collection(source, "papers", target, "papers", manifest(), force=True)


def test_selfcheck_same_model_passes_other_model_fails() -> None:
    client = QdrantClient(location=":memory:")
    make_source(client)
    result = qdrant.selfcheck(client, "papers", HashEncoder())
    assert result["n"] == len(make_chunks())
    assert result["min_cos"] >= qdrant.SELFCHECK_MIN_COS
    with pytest.raises(qdrant.SelfCheckFailed, match="minimum cosine"):
        qdrant.selfcheck(client, "papers", OtherEncoder())


def test_selfcheck_empty_collection_fails() -> None:
    client = QdrantClient(location=":memory:")
    recreate_collection(client, "papers", HashEncoder.dim)
    with pytest.raises(qdrant.SelfCheckFailed, match="empty"):
        qdrant.selfcheck(client, "papers", HashEncoder())


# --- CLI ---------------------------------------------------------------------------------


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> QdrantClient:
    """An embedded base index in tmp_path, its metrics/index.json, and a fake 'server'."""
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        metrics_dir=tmp_path / "metrics",
        qdrant_location=str(tmp_path / "data" / "index" / "qdrant"),
        device="cpu",
    )
    embedded = open_qdrant(settings.qdrant_location)
    make_source(embedded, settings.qdrant_collection)
    embedded.close()
    settings.metrics_dir.mkdir()
    (settings.metrics_dir / "index.json").write_text(
        json.dumps({"embedding_dim": HashEncoder.dim, "chunks_digest": "abc"})
    )
    server = QdrantClient(location=":memory:")
    server.close = lambda **kwargs: None  # type: ignore[method-assign]  # keep it for asserts
    monkeypatch.setattr(serving_cli, "get_settings", lambda: settings)
    monkeypatch.setattr(qdrant, "open_server", lambda url, api_key=None, timeout=10: server)
    return server


def test_cli_push_index(cli_env: QdrantClient) -> None:
    runner = CliRunner()
    result = runner.invoke(serving_cli.serve_app, ["push-index", "--to", "http://qdrant:6333"])
    assert result.exit_code == 0, result.output
    stored = qdrant.read_server_manifest(cli_env, "papers")
    assert stored is not None
    assert stored["chunks_digest"] == "abc"
    assert stored["retriever"] == "base"
    assert stored["points"] == len(make_chunks())

    again = runner.invoke(serving_cli.serve_app, ["push-index", "--to", "http://qdrant:6333"])
    assert again.exit_code == 1  # existing collection without --force
    forced = runner.invoke(
        serving_cli.serve_app, ["push-index", "--to", "http://qdrant:6333", "--force"]
    )
    assert forced.exit_code == 0, forced.output


def test_cli_push_index_refuses_non_server_target(cli_env: QdrantClient) -> None:
    runner = CliRunner()
    assert runner.invoke(serving_cli.serve_app, ["push-index"]).exit_code == 2  # default: folder
    result = runner.invoke(serving_cli.serve_app, ["push-index", "--to", "/tmp/qdrant"])
    assert result.exit_code == 2


def test_cli_push_index_missing_retriever_index(cli_env: QdrantClient) -> None:
    result = CliRunner().invoke(
        serving_cli.serve_app, ["push-index", "--retriever", "ft-v1", "--to", "http://q:6333"]
    )
    assert result.exit_code == 1
    bad = CliRunner().invoke(
        serving_cli.serve_app, ["push-index", "--retriever", "Bad Name", "--to", "http://q:6333"]
    )
    assert bad.exit_code == 2


# --- wait for the index -----------------------------------------------------------------


class StatusClient:
    """A fake server whose `get_collection` reports the given statuses in turn (the last one
    repeats); an Exception in the list is raised instead. Records `update_collection` calls."""

    def __init__(self, statuses: list[object], optimizer: object = "ok") -> None:
        self.statuses = statuses
        self.optimizer = optimizer
        self.calls = 0
        self.updates: list[tuple[str, object]] = []

    def get_collection(self, name: str) -> object:
        from types import SimpleNamespace

        status = self.statuses[min(self.calls, len(self.statuses) - 1)]
        self.calls += 1
        if isinstance(status, Exception):
            raise status
        return SimpleNamespace(
            status=models.CollectionStatus(status),
            optimizer_status=self.optimizer,
            points_count=10,
            indexed_vectors_count=8 if status == "green" else 0,
        )

    def update_collection(self, name: str, optimizers_config: object = None) -> bool:
        self.updates.append((name, optimizers_config))
        return True


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def wait(client: StatusClient, timeout_s: float = 100, interval_s: float = 5) -> dict[str, Any]:
    clock = FakeClock()
    return qdrant.wait_indexed(
        client,  # type: ignore[arg-type]
        "papers", timeout_s=timeout_s, interval_s=interval_s, clock=clock, sleep=clock.sleep,
    )  # fmt: skip


def test_wait_indexed_polls_until_green() -> None:
    client = StatusClient(["yellow", "yellow", "green"])
    assert wait(client) == {
        "status": "green", "optimizer_status": "ok", "optimizer_error": None, "points": 10,
        "indexed_vectors": 8, "waited_s": 10.0, "polls": 3, "transient_errors": 0,
        "nudged": False,
    }  # fmt: skip
    assert client.updates == []


def test_wait_indexed_times_out_and_reports_the_state() -> None:
    client = StatusClient(["yellow"])
    with pytest.raises(qdrant.IndexWaitTimeout, match=r"not indexed after 30\.0 s.*'yellow'"):
        wait(client, timeout_s=30, interval_s=10)
    assert client.calls == 4  # t = 0, 10, 20, 30


def test_wait_indexed_nudges_a_grey_collection_once() -> None:
    client = StatusClient(["grey", "grey", "yellow", "green"])
    state = wait(client)
    assert state["nudged"] and state["status"] == "green"
    assert len(client.updates) == 1
    name, config = client.updates[0]
    assert name == "papers" and isinstance(config, models.OptimizersConfigDiff)


def test_wait_indexed_retries_transient_errors() -> None:
    import httpx
    from qdrant_client.http.exceptions import ResponseHandlingException

    client = StatusClient(
        [httpx.ConnectError("refused"), ResponseHandlingException(Exception("x")), "green"]
    )
    state = wait(client)
    assert state["transient_errors"] == 2 and state["polls"] == 3

    down = StatusClient([httpx.ReadTimeout("slow")])
    with pytest.raises(qdrant.IndexWaitTimeout, match="2 transient errors, last: ReadTimeout"):
        wait(down, timeout_s=5)


def test_wait_indexed_reports_the_optimizer_error_and_fails_on_red() -> None:
    broken = models.OptimizersStatusOneOf1(error="disk full")
    with pytest.raises(qdrant.IndexWaitTimeout, match="'optimizer_error': 'disk full'"):
        wait(StatusClient(["green"], optimizer=broken), timeout_s=1, interval_s=1)
    with pytest.raises(qdrant.PushError, match="red"):
        wait(StatusClient(["red"]))


def test_wait_indexed_on_a_real_client() -> None:
    client = QdrantClient(location=":memory:")
    make_source(client)
    state = qdrant.wait_indexed(client, "papers", timeout_s=1)
    assert state["status"] == "green" and state["points"] == len(make_chunks())
    assert state["optimizer_status"] == "ok"


def fake_state(**kw: Any) -> dict[str, Any]:
    return {"status": "green", "points": 4, "indexed_vectors": 4, "waited_s": 1.5,
            "transient_errors": 0, "nudged": False} | kw  # fmt: skip


def test_cli_push_index_wait_indexed(
    cli_env: QdrantClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[tuple[str, float]] = []
    closed: list[str] = []
    real_open = serving_cli_open_qdrant()

    def tracking_open(location: str) -> QdrantClient:
        client = real_open(location)
        real_close = client.close

        def close(**kwargs: Any) -> None:
            closed.append(location)
            real_close(**kwargs)

        client.close = close  # type: ignore[method-assign]
        return client

    def fake_wait(client: object, collection: str, timeout_s: float) -> dict[str, Any]:
        assert closed, "the embedded source must be closed before waiting"
        seen.append((collection, timeout_s))
        return fake_state(nudged=True)

    monkeypatch.setattr("paperpilot.indexing.store.open_qdrant", tracking_open)
    monkeypatch.setattr(qdrant, "wait_indexed", fake_wait)
    args = ["push-index", "--to", "http://q:6333", "--wait-indexed", "--wait-timeout", "60"]
    result = CliRunner().invoke(serving_cli.serve_app, args)
    assert result.exit_code == 0, result.output
    assert seen == [("papers", 60.0)]
    assert "Indexed: status green, 4 of 4 vectors" in result.output
    assert "optimizers triggered" in result.output

    def timeout(*args: object, **kwargs: object) -> None:
        raise qdrant.IndexWaitTimeout("not indexed after 60 s")

    monkeypatch.setattr(qdrant, "wait_indexed", timeout)
    result = CliRunner().invoke(serving_cli.serve_app, [*args, "--force"])
    assert result.exit_code == 1
    assert "Pushed" in result.output
    assert "pushed, but not indexed: not indexed after 60 s" in result.output
    assert "--wait-only" in result.output


def serving_cli_open_qdrant() -> Any:
    from paperpilot.indexing import store

    return store.open_qdrant


def test_cli_push_index_wait_only_skips_the_push(
    cli_env: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_push(*args: object, **kwargs: object) -> None:
        raise AssertionError("pushed with --wait-only")

    def no_source(*args: object, **kwargs: object) -> None:
        raise AssertionError("opened the embedded source with --wait-only")

    monkeypatch.setattr(qdrant, "push_collection", no_push)
    monkeypatch.setattr("paperpilot.indexing.store.open_qdrant", no_source)
    monkeypatch.setattr(qdrant, "wait_indexed", lambda c, name, timeout_s: fake_state())
    result = CliRunner().invoke(
        serving_cli.serve_app, ["push-index", "--to", "http://q:6333", "--wait-only"]
    )
    assert result.exit_code == 0, result.output
    assert "Pushed" not in result.output and "Indexed: status green" in result.output

    def timeout(*args: object, **kwargs: object) -> None:
        raise qdrant.IndexWaitTimeout("not indexed after 1 s")

    monkeypatch.setattr(qdrant, "wait_indexed", timeout)
    result = CliRunner().invoke(
        serving_cli.serve_app, ["push-index", "--to", "http://q:6333", "--wait-only"]
    )
    assert result.exit_code == 1
    assert "not indexed: not indexed after 1 s" in result.output
    assert "pushed, but" not in result.output


def test_cli_push_index_does_not_wait_by_default(
    cli_env: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("waited without --wait-indexed")

    monkeypatch.setattr(qdrant, "wait_indexed", never)
    result = CliRunner().invoke(serving_cli.serve_app, ["push-index", "--to", "http://q:6333"])
    assert result.exit_code == 0, result.output


# --- clean CLI errors ---------------------------------------------------------------------


def test_cli_push_index_unreachable_server(
    cli_env: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    def unreachable(*args: object, **kwargs: object) -> None:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(qdrant, "push_collection", unreachable)
    result = CliRunner().invoke(serving_cli.serve_app, ["push-index", "--to", "http://q:6333"])
    assert result.exit_code == 1
    assert "cannot reach the Qdrant server" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


@pytest.mark.parametrize("command", ["bench", "parity"])
def test_cli_bench_parity_unreachable_api(
    command: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import httpx

    from paperpilot.serving import bench, parity

    def unreachable(*args: object, **kwargs: object) -> None:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(bench, "run_bench", unreachable)
    monkeypatch.setattr(parity, "run_parity", unreachable)
    monkeypatch.setattr(serving_cli, "get_settings", lambda: Settings(_env_file=None))
    result = CliRunner().invoke(serving_cli.serve_app, [command, "--profile", "x"])
    assert result.exit_code == 1, result.output
    assert "cannot reach the API" in result.output
    assert isinstance(result.exception, SystemExit)


def test_cli_bundle_not_a_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    from paperpilot.serving import bundle

    def broken(*args: object, **kwargs: object) -> None:
        raise NotADirectoryError("build/serving is a file")

    monkeypatch.setattr(bundle, "run_bundle", broken)
    monkeypatch.setattr(serving_cli, "get_settings", lambda: Settings(_env_file=None))
    result = CliRunner().invoke(serving_cli.serve_app, ["bundle"])
    assert result.exit_code == 1
    assert "bundle failed: build/serving is a file" in result.output
    assert isinstance(result.exception, SystemExit)


def test_cli_bundle_help_mentions_index_size() -> None:
    # Inspect the option's help string: the rendered --help is colour-wrapped on CI.
    import typer.main

    command = typer.main.get_command(serving_cli.serve_app)
    params = {p.name: p for p in command.commands["bundle"].params}  # type: ignore[attr-defined]
    assert "1.1 GB" in (params["with_index"].help or "")
