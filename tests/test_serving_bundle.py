"""`serving.bundle.run_bundle` and `serving.fetch.run_fetch` on a fake repo in a tmp dir.

No network: the https download goes through a monkeypatched `fetch.open_url`."""

import hashlib
import io
import json
import logging
import tarfile
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from paperpilot.config import Settings
from paperpilot.serving import bundle, fetch
from paperpilot.serving.fetch import BundleError

HUB_ID = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
CHUNKS_DIGEST = "c0ffee"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_model(path: Path, weights: bytes) -> None:
    path.mkdir(parents=True)
    (path / "model.safetensors").write_bytes(weights)
    (path / "config.json").write_text("{}")
    (path / "1_Pooling").mkdir()
    (path / "1_Pooling" / "config.json").write_text('{"pooling": "cls"}')


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Settings, Path]:
    """Settings for a fake repo (models, index, papers, metrics) and a fake HF hub cache."""
    root = tmp_path / "repo"
    settings = Settings(
        data_dir=root / "data",
        models_dir=root / "models",
        metrics_dir=root / "metrics",
        qdrant_location=str(root / "data" / "index" / "qdrant"),
        serve_bundle_dir=root / "build" / "serving",
        serve_bundle_url=None,
        embedding_model=HUB_ID,
        retriever="base",
        reranker="none",
    )
    # HF cache: blobs + snapshot of symlinks + refs/main, as huggingface_hub lays it out.
    cache = tmp_path / "hf" / "hub"
    hub_repo = cache / bundle.hf_repo_dirname(HUB_ID)
    (hub_repo / "blobs").mkdir(parents=True)
    (hub_repo / "blobs" / "w").write_bytes(b"base-weights")
    (hub_repo / "blobs" / "c").write_text("{}")
    snap = hub_repo / "snapshots" / REVISION
    snap.mkdir(parents=True)
    (snap / "model.safetensors").symlink_to("../../blobs/w")
    (snap / "config.json").symlink_to("../../blobs/c")
    (hub_repo / "refs").mkdir()
    (hub_repo / "refs" / "main").write_text(REVISION)

    write_model(settings.models_dir / "embedder" / "qtr-hn", b"qtr-weights")
    write_model(settings.models_dir / "reranker" / "ft-minilm", b"rr-weights")
    (settings.models_dir / "reranker" / "ft-minilm" / ".cache").mkdir()
    (settings.models_dir / "reranker" / "ft-minilm" / ".cache" / "x.lock").write_text("")
    run = settings.index_runs_dir / "qtr-hn"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(
        json.dumps({"model_digest": sha(b"qtr-weights"), "chunks_digest": CHUNKS_DIGEST})
    )
    settings.bm25_dir.mkdir(parents=True)
    (settings.bm25_dir / "chunk_ids.json").write_text('["p1#0"]')
    (settings.bm25_dir / "params.index.json").write_text("{}")
    settings.metrics_dir.mkdir(parents=True)
    (settings.metrics_dir / "index.json").write_text(
        json.dumps({"embedding_model": HUB_ID, "chunks_digest": CHUNKS_DIGEST})
    )
    (settings.metrics_dir / "reranker_selection.json").write_text(
        json.dumps({"rerankers": {"ft-minilm": {"model_digest": sha(b"rr-weights")}}})
    )
    settings.processed_dir.mkdir(parents=True)
    papers = [
        {
            "paper_id": f"2101.0000{i}",
            "title": f"Paper {i}",
            "authors": ["A. Author"],
            "abstract": "x" * 1000,
            "categories": ["cs.CL"],
            "published": "2021-01-01",
            "sections": [{"heading": "Intro", "text": "full text that must not ship"}],
            "text_source": "ar5iv",
        }
        for i in range(3)
    ]
    settings.papers_path.write_text("".join(json.dumps(p) + "\n" for p in papers))
    return settings, cache


def build(repo: tuple[Settings, Path], **kwargs: Any) -> dict[str, Any]:
    settings, cache = repo
    args: dict[str, Any] = {
        "include_reranker": ["ft-minilm"],
        "include_embedder": ["base", "qtr-hn"],
        "no_bm25": False,
    }
    args.update(kwargs)
    return bundle.run_bundle(settings, None, hf_cache=cache, **args)


# ---------- bundle ----------


def test_bundle_files_and_manifest(repo: tuple[Settings, Path]) -> None:
    settings, _ = repo
    stats = build(repo)
    out = settings.serve_bundle_dir
    snap = out / "hf/hub/models--BAAI--bge-small-en-v1.5/snapshots" / REVISION
    weights = snap / "model.safetensors"
    assert weights.is_file() and not weights.is_symlink()
    assert weights.read_bytes() == b"base-weights"
    assert (out / "hf/hub/models--BAAI--bge-small-en-v1.5/refs/main").read_text() == REVISION
    assert (out / "models/embedder/qtr-hn/1_Pooling/config.json").is_file()
    assert (out / "models/reranker/ft-minilm/model.safetensors").is_file()
    assert not (out / "models/reranker/ft-minilm/.cache").exists()
    assert (out / "data/index/bm25/chunk_ids.json").is_file()
    assert not (out / "data/index/qdrant").exists()

    manifest = json.loads((out / "bundle.json").read_text())
    assert manifest["schema"] == "serve-bundle-v1"
    assert manifest["chunks_digest"] == CHUNKS_DIGEST
    assert manifest["base_model"]["hub_id"] == HUB_ID
    assert manifest["base_model"]["revision"] == REVISION
    assert manifest["base_model"]["weights_sha256"] == sha(b"base-weights")
    assert manifest["embedders"]["qtr-hn"]["digest"] == sha(b"qtr-weights")
    assert manifest["rerankers"]["ft-minilm"]["digest"] == sha(b"rr-weights")
    assert manifest["qdrant"]["included"] is False
    assert "push-index" in manifest["qdrant"]["note"]
    assert "bundle.json" not in manifest["files"]
    on_disk = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} - {
        "bundle.json"
    }
    assert set(manifest["files"]) == on_disk
    entry = manifest["files"]["models/embedder/qtr-hn/model.safetensors"]
    assert entry == {"sha256": sha(b"qtr-weights"), "size": len(b"qtr-weights")}
    assert stats["files"] == len(on_disk)
    assert stats["embedders"] == ["qtr-hn"] and stats["rerankers"] == ["ft-minilm"]


def test_catalog_shape(repo: tuple[Settings, Path]) -> None:
    settings, _ = repo
    build(repo)
    catalog = json.loads((settings.serve_bundle_dir / "data/catalog/papers.json").read_text())
    assert len(catalog) == 3
    assert set(catalog[0]) == {
        "paper_id", "title", "authors", "abstract", "categories", "published"
    }  # fmt: skip
    assert len(catalog[0]["abstract"]) == bundle.ABSTRACT_MAX_CHARS


def test_no_bm25(repo: tuple[Settings, Path]) -> None:
    settings, _ = repo
    build(repo, no_bm25=True)
    assert not (settings.serve_bundle_dir / "data/index/bm25").exists()
    assert json.loads((settings.serve_bundle_dir / "bundle.json").read_text())["bm25"] is None


@pytest.mark.parametrize(
    "kwargs", [{"include_reranker": ["ms-minilm"]}, {"include_embedder": ["syn-hn"]}]
)
def test_missing_model_refused(repo: tuple[Settings, Path], kwargs: dict[str, Any]) -> None:
    settings, _ = repo
    with pytest.raises(FileNotFoundError, match="missing"):
        build(repo, **kwargs)
    assert not settings.serve_bundle_dir.exists()
    assert not list(settings.serve_bundle_dir.parent.glob(".*building"))


def test_missing_hf_cache_refused(repo: tuple[Settings, Path], tmp_path: Path) -> None:
    settings, _ = repo
    with pytest.raises(FileNotFoundError, match="Hugging Face cache"):
        bundle.run_bundle(settings, None, (), (), False, hf_cache=tmp_path / "empty")


def test_reranker_digest_mismatch_warns(
    repo: tuple[Settings, Path], caplog: pytest.LogCaptureFixture
) -> None:
    settings, _ = repo
    (settings.metrics_dir / "reranker_selection.json").write_text(
        json.dumps({"rerankers": {"ft-minilm": {"model_digest": "other"}}})
    )
    with caplog.at_level(logging.WARNING):
        build(repo)
    assert "reranker_selection.json" in caplog.text


def test_archive_and_sidecar(repo: tuple[Settings, Path]) -> None:
    stats = build(repo, archive=True)
    tar_path = Path(stats["archive"])
    assert tar_path.name == "serving.tar"
    sidecar = Path(stats["sidecar"]).read_text()
    assert sidecar == f"{sha(tar_path.read_bytes())}  serving.tar\n"
    with tarfile.open(tar_path) as tar:
        assert "serving/bundle.json" in tar.getnames()


def test_out_not_a_bundle_refused(repo: tuple[Settings, Path], tmp_path: Path) -> None:
    other = tmp_path / "precious"
    other.mkdir()
    (other / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        bundle.run_bundle(repo[0], other, (), (), False, hf_cache=repo[1])
    assert (other / "keep.txt").is_file()


# ---------- fetch ----------


def built(repo: tuple[Settings, Path]) -> dict[str, Any]:
    return build(repo, archive=True)


def test_fetch_from_dir(repo: tuple[Settings, Path], tmp_path: Path) -> None:
    settings, _ = repo
    build(repo)
    dest = tmp_path / "elsewhere" / "bundle"
    stats = fetch.run_fetch(settings, str(settings.serve_bundle_dir), dest)
    assert (dest / "bundle.json").is_file()
    assert stats["sidecar"] == "n/a"
    assert stats["base_model"] == f"{HUB_ID}@{REVISION}"
    assert stats["rerankers"] == ["ft-minilm"]


def test_fetch_from_tar_and_file_url(repo: tuple[Settings, Path], tmp_path: Path) -> None:
    settings, _ = repo
    tar_path = Path(built(repo)["archive"])
    stats = fetch.run_fetch(settings, str(tar_path), tmp_path / "a")
    assert stats["sidecar"] == "verified"
    assert (tmp_path / "a" / "models/reranker/ft-minilm/model.safetensors").is_file()
    stats = fetch.run_fetch(settings, tar_path.as_uri(), tmp_path / "b")
    assert stats["sidecar"] == "verified"
    assert stats["files"] == len(json.loads((tmp_path / "b/bundle.json").read_text())["files"])


def test_fetch_uses_settings_url(repo: tuple[Settings, Path], tmp_path: Path) -> None:
    settings, _ = repo
    tar_path = Path(built(repo)["archive"])
    configured = settings.model_copy(
        update={"serve_bundle_url": tar_path.as_uri(), "serve_bundle_dir": tmp_path / "dest"}
    )
    fetch.run_fetch(configured)
    assert (tmp_path / "dest" / "bundle.json").is_file()


def test_fetch_detects_tampered_file(repo: tuple[Settings, Path], tmp_path: Path) -> None:
    settings, _ = repo
    build(repo)
    (settings.serve_bundle_dir / "data/catalog/papers.json").write_text("[]")
    dest = tmp_path / "dest"
    with pytest.raises(BundleError, match="sha256 mismatch"):
        fetch.run_fetch(settings, str(settings.serve_bundle_dir), dest)
    assert not dest.exists()


def test_fetch_detects_extra_file(repo: tuple[Settings, Path], tmp_path: Path) -> None:
    settings, _ = repo
    build(repo)
    (settings.serve_bundle_dir / "models/evil.py").write_text("print('hi')")
    with pytest.raises(BundleError, match="extra"):
        fetch.run_fetch(settings, str(settings.serve_bundle_dir), tmp_path / "dest")


def test_fetch_detects_bad_sidecar(repo: tuple[Settings, Path], tmp_path: Path) -> None:
    settings, _ = repo
    stats = built(repo)
    Path(stats["sidecar"]).write_text(f"{'0' * 64}  serving.tar\n")
    with pytest.raises(BundleError, match="sidecar"):
        fetch.run_fetch(settings, stats["archive"], tmp_path / "dest")
    assert not (tmp_path / "dest").exists()


def make_tar(path: Path, members: list[tarfile.TarInfo]) -> Path:
    with tarfile.open(path, "w") as tar:
        for info in members:
            data = b"x" if info.isfile() else None
            if data is not None:
                info.size = len(data)
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    return path


@pytest.mark.parametrize("name", ["../escape.txt", "/abs.txt", "ok/../../escape.txt"])
def test_fetch_rejects_path_traversal(tmp_path: Path, name: str) -> None:
    settings = Settings(serve_bundle_dir=tmp_path / "dest", serve_bundle_url=None)
    tar_path = make_tar(tmp_path / "evil.tar", [tarfile.TarInfo(name)])
    with pytest.raises(BundleError, match="unsafe path"):
        fetch.run_fetch(settings, str(tar_path))
    assert not (tmp_path / "escape.txt").exists()


def test_fetch_rejects_symlink_member(tmp_path: Path) -> None:
    settings = Settings(serve_bundle_dir=tmp_path / "dest", serve_bundle_url=None)
    link = tarfile.TarInfo("b/link")
    link.type = tarfile.SYMTYPE
    link.linkname = "/etc/passwd"
    tar_path = make_tar(tmp_path / "evil.tar", [link])
    with pytest.raises(BundleError, match="link"):
        fetch.run_fetch(settings, str(tar_path))


def test_existing_bundle_needs_force(repo: tuple[Settings, Path], tmp_path: Path) -> None:
    settings, _ = repo
    build(repo)
    dest = tmp_path / "dest"
    fetch.run_fetch(settings, str(settings.serve_bundle_dir), dest)
    # The same bundle again is fine.
    assert fetch.run_fetch(settings, str(settings.serve_bundle_dir), dest)["replaced_same_bundle"]
    # A different bundle (rebuilt without BM25) needs force.
    build(repo, no_bm25=True)
    with pytest.raises(FileExistsError, match="--force"):
        fetch.run_fetch(settings, str(settings.serve_bundle_dir), dest)
    assert (dest / "data/index/bm25").is_dir()
    fetch.run_fetch(settings, str(settings.serve_bundle_dir), dest, force=True)
    assert not (dest / "data/index/bm25").exists()


def test_dest_not_a_bundle_needs_force(repo: tuple[Settings, Path], tmp_path: Path) -> None:
    settings, _ = repo
    build(repo)
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "other.txt").write_text("x")
    with pytest.raises(FileExistsError):
        fetch.run_fetch(settings, str(settings.serve_bundle_dir), dest)


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}


def test_https_download(
    repo: tuple[Settings, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, _ = repo
    stats = built(repo)
    files = {
        "/b/serving.tar": Path(stats["archive"]).read_bytes(),
        "/b/serving.tar.sha256": Path(stats["sidecar"]).read_bytes(),
    }
    opened: list[str] = []

    def fake_open(url: str, timeout: float = 60.0) -> FakeResponse:
        opened.append(url)
        path = url.split("example.com", 1)[1].split("?", 1)[0]
        if path not in files:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]
        return FakeResponse(files[path])

    monkeypatch.setattr(fetch, "open_url", fake_open)
    seen: list[tuple[int, int | None]] = []
    url = "https://alice:s3cret@example.com/b/serving.tar?token=abc123"
    with caplog.at_level(logging.INFO):
        result = fetch.run_fetch(
            settings, url, tmp_path / "dest", progress=lambda d, t: seen.append((d, t))
        )
    assert result["sidecar"] == "verified"
    assert (tmp_path / "dest" / "bundle.json").is_file()
    assert seen and seen[-1][0] == seen[-1][1] == len(files["/b/serving.tar"])
    assert opened[1].split("?")[0].endswith("serving.tar.sha256")
    for text in (result["source"], caplog.text):
        assert "s3cret" not in text and "abc123" not in text and "alice" not in text
    assert result["source"] == "https://***@example.com/b/serving.tar?token=***"


def test_https_without_sidecar(
    repo: tuple[Settings, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, _ = repo
    data = Path(built(repo)["archive"]).read_bytes()

    def fake_open(url: str, timeout: float = 60.0) -> FakeResponse:
        if url.endswith(".sha256"):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]
        return FakeResponse(data)

    monkeypatch.setattr(fetch, "open_url", fake_open)
    result = fetch.run_fetch(settings, "https://example.com/serving.tar", tmp_path / "dest")
    assert result["sidecar"] == "absent"


def test_plain_http_refused_unless_localhost(tmp_path: Path) -> None:
    settings = Settings(serve_bundle_dir=tmp_path / "dest", serve_bundle_url=None)
    with pytest.raises(ValueError, match="plain http") as err:
        fetch.run_fetch(settings, "http://bob:pw@example.com/b.tar")
    assert "pw" not in str(err.value)


def test_no_source(tmp_path: Path) -> None:
    settings = Settings(serve_bundle_dir=tmp_path / "dest", serve_bundle_url=None)
    with pytest.raises(ValueError, match="no bundle source"):
        fetch.run_fetch(settings)


def test_mask_url() -> None:
    assert fetch.mask_url("https://u:p@h.io:8443/x.tar?sig=1&a=2#f") == (
        "https://***@h.io:8443/x.tar?sig=***&a=***"
    )
    assert fetch.mask_url("https://h.io/x.tar") == "https://h.io/x.tar"
    assert fetch.mask_url("/local/path.tar") == "/local/path.tar"
