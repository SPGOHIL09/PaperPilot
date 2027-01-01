"""`paperpilot serve bundle`: build the private serving bundle another computer runs from.

`run_bundle` writes `settings.serve_bundle_dir` (default `build/serving`, git-ignored):

    bundle.json                                   schema "serve-bundle-v1" (below)
    hf/hub/models--<org>--<name>/                 the base embedder, copied from the local HF cache
        refs/main, snapshots/<revision>/...       (symlinks dereferenced; use HF_HOME=<bundle>/hf)
    models/embedder/<name>/                       each requested non-base retriever
    models/reranker/<name>/                       each requested reranker
    data/index/bm25/                              the BM25 index (unless `no_bm25`)
    data/index/qdrant/, data/index/manifest.json  only with `with_index`: the embedded base
                                                  index (~1.1 GB) and its manifest
    data/catalog/papers.json                      the paper catalog (no full text)
    release.json                                  only with `release_file` (`--from-release`):
                                                  the release file, read by the loader (Part 8)

`bundle.json` records the names and digests of the models, the chunks digest, the base hub id
and snapshot revision, a sha256 and size for every other file, the git commit and the creation
time (and, with a release file, `release: {id, path, sha256}`). By default the Qdrant vectors
are **not** in the bundle: they are copied into a Qdrant server from the embedded index with
`paperpilot serve push-index`. `with_index=True` ships the embedded base index folder too, so a
machine without the repo data can seed a Qdrant server with
`paperpilot serve push-index --from <bundle>/data/index/qdrant`. Its manifest is written next to
the folder (`data/index/manifest.json`, where `indexing.retrievers.manifest_path` looks), built
from `metrics/index.json` when the base index predates manifests.

The bundle holds arXiv paper metadata and models trained on paper text: it is private.
`archive=True` also writes `<out>.tar` (uncompressed: weights do not compress) and a sidecar
`<out>.tar.sha256` (`<hex>  <file name>`, the `sha256sum` format).
"""

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tarfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from paperpilot.config import Settings
from paperpilot.indexing import retrievers
from paperpilot.release.runtime import production_release
from paperpilot.release.schema import Release, load_release_file
from paperpilot.reranking import names as reranker_names

log = logging.getLogger(__name__)

SCHEMA = "serve-bundle-v1"
BUNDLE_JSON = "bundle.json"
BUNDLE_RELEASE = "release.json"  # the release file, at the top of the bundle
CATALOG = Path("data/catalog/papers.json")
BM25 = Path("data/index/bm25")
ABSTRACT_MAX_CHARS = 400
SKIP_DIRS = {".cache", "__pycache__"}  # huggingface_hub download state, never needed to load
INDEX = Path("data/index/qdrant")
INDEX_MANIFEST = INDEX.parent / retrievers.MANIFEST
INDEX_SIZE = "~1.1 GB"  # the embedded base index of this project
QDRANT_NOTE = (
    "Qdrant vectors are not in the bundle: push them into a Qdrant server from an embedded "
    "index folder with `paperpilot serve push-index` (or rebuild the bundle with --with-index)."
)
QDRANT_INCLUDED_NOTE = (
    f"The embedded base index ({INDEX.as_posix()}, {INDEX_SIZE}) is in the bundle: push it into "
    f"a Qdrant server with `paperpilot serve push-index --from <bundle>/{INDEX.as_posix()}`."
)


# ---------- shared helpers (also used by serving.fetch) ----------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hf_hub_cache() -> Path:
    """The local Hugging Face hub cache: $HF_HUB_CACHE, else $HF_HOME/hub, else the default."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def hf_repo_dirname(hub_id: str) -> str:
    """`BAAI/bge-small-en-v1.5` -> `models--BAAI--bge-small-en-v1.5` (the hub cache layout)."""
    return "models--" + hub_id.replace("/", "--")


def file_table(root: Path) -> dict[str, dict[str, Any]]:
    """{posix path relative to `root`: {sha256, size}} for every file but bundle.json."""
    table: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"{path} is a symlink; a bundle holds regular files only")
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel == BUNDLE_JSON:
            continue
        table[rel] = {"sha256": sha256_file(path), "size": path.stat().st_size}
    return table


# ---------- pieces of the bundle ----------


def git_commit() -> str | None:
    """`git rev-parse HEAD` of the working directory; None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _copy_tree(src: Path, dst: Path) -> None:
    """Copy `src` to `dst` with symlinks dereferenced, skipping download caches."""
    shutil.copytree(
        src,
        dst,
        symlinks=False,
        ignore=lambda _dir, names: [n for n in names if n in SKIP_DIRS],
    )


def _base_index_manifest(settings: Settings) -> dict[str, Any]:
    """The base index manifest, else what metrics/index.json says (older base indexes)."""
    manifest = retrievers.read_manifest(settings.model_copy(update={"retriever": retrievers.BASE}))
    if manifest is not None:
        return manifest
    metrics_path = settings.metrics_dir / "index.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
    return {
        "embedding_model": metrics.get("embedding_model", settings.embedding_model),
        "model_digest": None,
        "chunks_digest": metrics.get("chunks_digest"),
    }


def index_manifest(resolved: Settings) -> dict[str, Any]:
    """The manifest of the embedded index of `resolved` (a resolved retriever).

    The base index may predate manifests: then it is built from metrics/index.json."""
    manifest = retrievers.read_manifest(resolved)
    if manifest is not None:
        return manifest
    if resolved.retriever != retrievers.BASE:
        raise FileNotFoundError(
            f"no index manifest for retriever {resolved.retriever!r} "
            f"({retrievers.manifest_path(resolved)}); "
            f"run `paperpilot index --retriever {resolved.retriever}`"
        )
    metrics_path = resolved.metrics_dir / "index.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"{metrics_path} is missing; run `uv run dvc repro index`")
    metrics = json.loads(metrics_path.read_text())
    return {
        "retriever": resolved.retriever,
        "embedding_model": resolved.embedding_model,
        "model_digest": retrievers.model_digest(resolved.embedding_model),
        "chunks_digest": metrics["chunks_digest"],
        "dim": metrics["embedding_dim"],
        "collection": resolved.qdrant_collection,
    }


def folder_manifest(folder: Path) -> dict[str, Any]:
    """The manifest of an embedded index folder given by path (`<folder>/../manifest.json`, as
    `serve bundle --with-index` writes it). FileNotFoundError / NotADirectoryError when the
    folder or its manifest is missing, ValueError when the manifest lacks a field push needs."""
    if not folder.exists():
        raise FileNotFoundError(f"index folder {folder} does not exist")
    if not folder.is_dir():
        raise NotADirectoryError(f"{folder} is not an embedded index folder")
    path = folder.parent / retrievers.MANIFEST
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: the index manifest sits next to the index folder "
            "(`serve bundle --with-index` writes it)"
        )
    manifest = json.loads(path.read_text())
    missing = [
        k
        for k in ("collection", "dim", "model_digest")
        if not isinstance(manifest, dict) or k not in manifest
    ]
    if missing:
        raise ValueError(f"{path} lacks {missing}")
    return cast(dict[str, Any], manifest)


def _add_index(settings: Settings, staging: Path) -> dict[str, Any]:
    """Copy the embedded base index folder into `data/index/qdrant` and write its manifest
    next to it; the bundle.json `qdrant` entry."""
    base = retrievers.resolve_retriever(settings.model_copy(update={"retriever": retrievers.BASE}))
    location = base.qdrant_location
    if location == ":memory:" or location.startswith(("http://", "https://")):
        raise ValueError(
            f"--with-index needs the embedded base index folder; qdrant_location is {location!r}"
        )
    if not Path(location).is_dir():
        raise FileNotFoundError(
            f"the base index {location} is missing; run `uv run dvc repro index` "
            "(or bundle without --with-index)"
        )
    manifest = index_manifest(base)
    _copy_tree(Path(location), staging / INDEX)
    (staging / INDEX_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "included": True,
        "path": INDEX.as_posix(),
        "manifest": INDEX_MANIFEST.as_posix(),
        "collection": manifest.get("collection", base.qdrant_collection),
        "note": QDRANT_INCLUDED_NOTE,
    }


def _snapshot_revision(repo: Path, wanted: str | None) -> str:
    """The snapshot of a cached hub repo to ship: `wanted` if the index pinned one, else the
    revision `refs/main` points at, else the only snapshot. FileNotFoundError otherwise."""
    snapshots = repo / "snapshots"
    if wanted:
        if not (snapshots / wanted).is_dir():
            raise FileNotFoundError(
                f"the index was built with revision {wanted}, which is not in {snapshots}"
            )
        return wanted
    ref = repo / "refs" / "main"
    if ref.is_file():
        revision = ref.read_text().strip()
        if (snapshots / revision).is_dir():
            return revision
    found = sorted(p.name for p in snapshots.iterdir() if p.is_dir()) if snapshots.is_dir() else []
    if len(found) == 1:
        return found[0]
    raise FileNotFoundError(
        f"cannot tell which snapshot of {repo} the index used (refs/main missing and "
        f"{len(found)} snapshots)"
    )


def _add_base_model(
    settings: Settings, staging: Path, base_manifest: dict[str, Any], hf_cache: Path
) -> dict[str, Any]:
    """Copy the base embedder's snapshot from the HF cache into `hf/hub/`; its bundle entry."""
    hub_id = str(base_manifest.get("embedding_model") or settings.embedding_model)
    if hub_id.count("/") != 1 or hub_id.startswith((".", "/", "~")):
        raise ValueError(f"the base embedder {hub_id!r} is not a hub model id (org/name)")
    pinned = None
    digest = base_manifest.get("model_digest")
    if isinstance(digest, str) and "@" in digest:
        revision = digest.rsplit("@", 1)[1]
        pinned = None if revision == "unpinned" else revision
    repo = hf_cache / hf_repo_dirname(hub_id)
    if not repo.is_dir():
        raise FileNotFoundError(
            f"{hub_id} is not in the Hugging Face cache ({repo}); load it once on this machine "
            "(e.g. `paperpilot search ...`) or set HF_HOME to the cache that has it"
        )
    revision = _snapshot_revision(repo, pinned)
    snapshot = repo / "snapshots" / revision
    weights = snapshot / retrievers.WEIGHTS
    if not weights.is_file():
        raise FileNotFoundError(f"{weights} is missing (an incomplete download?)")
    target = staging / "hf" / "hub" / hf_repo_dirname(hub_id)
    _copy_tree(snapshot, target / "snapshots" / revision)
    (target / "refs").mkdir(parents=True)
    (target / "refs" / "main").write_text(revision)
    return {
        "hub_id": hub_id,
        "revision": revision,
        "path": f"hf/hub/{hf_repo_dirname(hub_id)}/snapshots/{revision}",
        "weights_sha256": sha256_file(weights),
        "index_model_digest": digest,
    }


def _add_embedder(settings: Settings, staging: Path, name: str) -> dict[str, Any]:
    retrievers.check_name(name)
    if name in retrievers.HUB_MODELS:
        raise ValueError(f"retriever {name!r} is a hub reference model with no local copy")
    src = settings.models_dir / "embedder" / name
    if not src.is_dir():
        raise FileNotFoundError(f"embedder model {src} is missing; train it first")
    digest = retrievers.model_digest(str(src))
    resolved = retrievers.resolve_retriever(settings.model_copy(update={"retriever": name}))
    manifest = retrievers.read_manifest(resolved)
    if manifest is None:
        log.warning("retriever %r has no index manifest; its index may not exist", name)
    elif manifest.get("model_digest") != digest:
        log.warning(
            "embedder %r: weights digest %s differs from its index manifest (%s); "
            "the index was built with other weights",
            name,
            digest,
            manifest.get("model_digest"),
        )
    rel = f"models/embedder/{name}"
    _copy_tree(src, staging / rel)
    return {
        "path": rel,
        "digest": digest,
        "chunks_digest": (manifest or {}).get("chunks_digest"),
        "collection": f"papers-{name}",
    }


def _selected_reranker_digest(settings: Settings, name: str) -> str | None:
    path = settings.metrics_dir / "reranker_selection.json"
    if not path.is_file():
        return None
    entry = json.loads(path.read_text()).get("rerankers", {}).get(name)
    return entry.get("model_digest") if isinstance(entry, dict) else None


def _add_reranker(settings: Settings, staging: Path, name: str) -> dict[str, Any]:
    if reranker_names.check_name(name) == reranker_names.NONE:
        raise ValueError("reranker 'none' has no model to bundle")
    digest = reranker_names.local_digest(settings, name)  # FileNotFoundError when missing
    selected = _selected_reranker_digest(settings, name)
    if selected is not None and selected != digest:
        log.warning(
            "reranker %r: weights digest %s differs from metrics/reranker_selection.json (%s)",
            name,
            digest,
            selected,
        )
    rel = f"models/reranker/{name}"
    _copy_tree(reranker_names.model_dir(settings, name), staging / rel)
    return {"path": rel, "digest": digest, "selection_digest": selected}


def _check_release_digests(
    release_id: str,
    release: Release,
    embedders: dict[str, dict[str, Any]],
    rerankers: dict[str, dict[str, Any]],
) -> None:
    """ValueError when a bundled model's weights are not the ones the release names. The base
    retriever is a stock hub model (its release digest is the hub id): it is not checked."""
    named = [("reranker", release.reranker, rerankers)]
    if release.retriever.name != retrievers.BASE:
        named.append(("retriever", release.retriever, embedders))
    for kind, ref, entries in named:
        if ref is None:
            continue
        local = entries[ref.name]["digest"]
        if local != ref.model_digest:
            raise ValueError(
                f"release {release_id!r} names {kind} {ref.name!r} with digest "
                f"{ref.model_digest}, but the local weights have {local}"
            )


def build_catalog(papers_path: Path) -> list[dict[str, Any]]:
    """The serving catalog from papers.jsonl: metadata and a truncated abstract, no sections."""
    if not papers_path.is_file():
        raise FileNotFoundError(f"{papers_path} is missing; run `uv run dvc repro ingest`")
    catalog = []
    with papers_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            catalog.append(
                {
                    "paper_id": row["paper_id"],
                    "title": row["title"],
                    "authors": row.get("authors", []),
                    "abstract": (row.get("abstract") or "")[:ABSTRACT_MAX_CHARS],
                    "categories": row.get("categories", []),
                    "published": row.get("published"),
                }
            )
    return catalog


def write_archive(root: Path) -> tuple[Path, Path, str]:
    """`<root>.tar` holding `<root name>/...` and its sidecar `<root>.tar.sha256`."""
    tar_path = root.with_name(root.name + ".tar")
    with tarfile.open(tar_path, "w") as tar:
        tar.add(root, arcname=root.name)
    digest = sha256_file(tar_path)
    sidecar = tar_path.with_name(tar_path.name + ".sha256")
    sidecar.write_text(f"{digest}  {tar_path.name}\n")
    return tar_path, sidecar, digest


# ---------- entry point ----------


def run_bundle(
    settings: Settings,
    out: Path | None = None,
    include_reranker: Sequence[str] = (),
    include_embedder: Sequence[str] = (),
    no_bm25: bool = False,
    *,
    archive: bool = False,
    hf_cache: Path | None = None,
    with_index: bool = False,
    release_file: Path | None = None,
) -> dict[str, Any]:
    """Build the bundle in `out` (default `settings.serve_bundle_dir`); return its stats.

    `include_embedder` names non-base retrievers to ship ("base" is always shipped and skipped
    here); `include_reranker` names rerankers ("none" is skipped). A missing model, papers.jsonl
    or (unless `no_bm25`) BM25 index raises FileNotFoundError. The bundle is built next to
    `out` and swapped in at the end; an existing `out` is replaced only if it is a bundle or
    empty. `hf_cache` overrides the Hugging Face hub cache (tests). `with_index` also ships
    the embedded base index (~1.1 GB) and its manifest.

    `release_file` (`--from-release`) also ships the models of its production release, refuses
    (ValueError) weights whose digest differs from the release's, and copies the file to
    `release.json` (so `serve fetch` verifies it like any other file). An invalid release file
    raises `release.schema.ReleaseError`.
    """
    out = Path(out or settings.serve_bundle_dir)
    if out.exists() and any(out.iterdir()) and not (out / BUNDLE_JSON).is_file():
        raise FileExistsError(f"{out} exists and is not a bundle; choose another --out")
    release_id: str | None = None
    release: Release | None = None
    if release_file is not None:
        rf = load_release_file(release_file)
        release_id, release = rf.production, production_release(rf)
        include_embedder = [*include_embedder, release.retriever.name]
        if release.reranker is not None:
            include_reranker = [*include_reranker, release.reranker.name]
    embedders = [n for n in dict.fromkeys(include_embedder) if n != retrievers.BASE]
    rerankers = [n for n in dict.fromkeys(include_reranker) if n != reranker_names.NONE]

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.with_name(f".{out.name}.building")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        base_manifest = _base_index_manifest(settings)
        base = _add_base_model(settings, staging, base_manifest, hf_cache or hf_hub_cache())
        embedder_entries = {n: _add_embedder(settings, staging, n) for n in embedders}
        reranker_entries = {n: _add_reranker(settings, staging, n) for n in rerankers}
        release_entry: dict[str, Any] | None = None
        if release_file is not None and release is not None and release_id is not None:
            _check_release_digests(release_id, release, embedder_entries, reranker_entries)
            shutil.copyfile(release_file, staging / BUNDLE_RELEASE)
            release_entry = {
                "id": release_id,
                "path": BUNDLE_RELEASE,
                "sha256": sha256_file(staging / BUNDLE_RELEASE),
            }
        if not no_bm25:
            if not settings.bm25_dir.is_dir():
                raise FileNotFoundError(
                    f"BM25 index {settings.bm25_dir} is missing; run `uv run dvc repro index` "
                    "or bundle with --no-bm25 (dense search only)"
                )
            _copy_tree(settings.bm25_dir, staging / BM25)
        qdrant_entry: dict[str, Any] = (
            _add_index(settings, staging)
            if with_index
            else {"included": False, "note": QDRANT_NOTE}
        )
        catalog = build_catalog(settings.papers_path)
        (staging / CATALOG).parent.mkdir(parents=True, exist_ok=True)
        (staging / CATALOG).write_text(json.dumps(catalog, ensure_ascii=False) + "\n")

        files = file_table(staging)
        manifest: dict[str, Any] = {
            "schema": SCHEMA,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "chunks_digest": base_manifest.get("chunks_digest"),
            "base_model": base,
            "embedders": embedder_entries,
            "rerankers": reranker_entries,
            "bm25": None if no_bm25 else BM25.as_posix(),
            "catalog": {"path": CATALOG.as_posix(), "papers": len(catalog)},
            "qdrant": qdrant_entry,
            "release": release_entry,
            "private": True,
            "files": files,
        }
        (staging / BUNDLE_JSON).write_text(json.dumps(manifest, indent=2) + "\n")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    if out.exists():
        shutil.rmtree(out)
    staging.rename(out)
    stats: dict[str, Any] = {
        "out": str(out),
        "files": len(files),
        "bytes": sum(f["size"] for f in files.values()),
        "base_model": f"{base['hub_id']}@{base['revision']}",
        "embedders": embedders,
        "rerankers": rerankers,
        "bm25": not no_bm25,
        "papers": len(catalog),
        "git_commit": manifest["git_commit"],
        "release": release_id,
        # sha256 of bundle.json (the manifest), reported as /v1/models bundle_sha256
        "bundle_sha256": sha256_file(out / BUNDLE_JSON),
    }
    if with_index:
        prefix = INDEX.as_posix() + "/"
        stats["index"] = INDEX.as_posix()
        stats["index_bytes"] = sum(f["size"] for rel, f in files.items() if rel.startswith(prefix))
    if archive:
        tar_path, sidecar, digest = write_archive(out)
        stats.update(archive=str(tar_path), archive_sha256=digest, sidecar=str(sidecar))
    log.info("bundle written to %s (%d files, %d bytes)", out, stats["files"], stats["bytes"])
    return stats
