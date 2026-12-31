"""Build the `ServingService` the API runs: load the index, models and catalog, run the guards.

`load_service(settings)` loads, in order (seconds per step in `ModelsResponse.app.startup_s`):

0. **release and threads** (Part 8): the release file (`release_path`) decides the retriever and
   reranker with `release.runtime.effective_models` (explicit env > the release's production
   entry > the Settings defaults). A missing file at the default path is ignored (Part 7
   behaviour); an explicitly set one that is missing, or an invalid one, always raises
   `StartupError`, strict or not. A bundle's release.json that differs from the image's
   configs/release.json raises with `serve_strict` (else a warning). When the served name is
   the release's and no expected digest is set, the release's sha256 digest becomes the
   expected digest (a stock hub retriever has none). `serve_torch_threads` caps torch's
   threads before any model loads, and no thread count (set or torch's default) exceeds the
   container's CPU count (`utils.cpus.container_cpus`, Part 9; `cpus` in /v1/models). The
   sha256 of the bundle's `bundle.json` (the manifest) is read once (`bundle_sha256`); the
   files are verified by `serve fetch`, not here: with `serve_strict`, startup only checks
   that each listed file exists with its listed size (`check_bundle_files`).
   `is_default` (label "default") means the released model; "candidate" an env override.
1. **retriever**: embedded Qdrant (a folder) uses `indexing.pipeline.load_retriever`, the same
   object the CLI uses. A Qdrant server URL keeps the URL and the collection `papers` (base) or
   `papers-<name>`; the manifest is read from the collection metadata (none = an unfinished
   push) and checked like an embedded one (model digest, collection, dimension).
   Without the BM25 index only `dense` search is available.
2. **selfcheck**: re-embed stored points with the configured model (`serving.qdrant.selfcheck`).
3. **reranker** (`settings.reranker != "none"`): from `models/reranker/<name>` only.
4. **llm**: the clients are built, no LLM call; a best-effort Ollama `/api/tags` probe records
   reachability and the model digest and never fails startup.
5. **catalog**: `data/catalog/papers.json` (bundle), else derived from `papers.jsonl`, else empty.
6. **warmup**: one search, so the first request does not pay for lazy initialisation.

Guards (manifest, self-check, expected digests, ...): with `serve_strict` a failure raises
`StartupError` (after closing the Qdrant client it opened); otherwise the service is built
with whatever loaded and lists the failures in `problems`, so `/ready` answers 503.
Problem messages never contain configured secrets.
`ServingService.close()` (called by the API on shutdown) closes the Qdrant client.
"""

import importlib.metadata
import importlib.util
import json
import logging
import os
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import bm25s
from qdrant_client import QdrantClient

import paperpilot
from paperpilot.config import Settings
from paperpilot.evaluation.llm import LiteLLMClient
from paperpilot.indexing import pipeline, retrievers
from paperpilot.indexing.bm25 import BM25Index
from paperpilot.indexing.embed import Encoder
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Hit, Retriever, SearchMode
from paperpilot.indexing.store import open_qdrant
from paperpilot.release.runtime import EffectiveModels, effective_models, production_release
from paperpilot.release.schema import SHA256_HEX, ReleaseError, file_sha256, load_release_file
from paperpilot.reranking import names as reranker_names
from paperpilot.reranking.model import Reranker, load_reranker
from paperpilot.serving import qdrant
from paperpilot.serving.bundle import BUNDLE_JSON, BUNDLE_RELEASE, git_commit, sha256_file
from paperpilot.serving.errors import NotReady
from paperpilot.serving.llm import RateLimitedLLM, RateLimiter, StreamingLiteLLM
from paperpilot.serving.redact import redact, secrets_of
from paperpilot.serving.schemas import (
    AppInfo,
    ModelsResponse,
    PaperInfo,
    ReleaseInfo,
    RerankerInfo,
    RetrieverInfo,
    SearchRequest,
    SelfCheck,
)
from paperpilot.serving.service import LRUAnswerCache, ServingService, llm_info, search_info
from paperpilot.utils.cpus import container_cpus
from paperpilot.utils.device import resolve_device

log = logging.getLogger(__name__)

OLLAMA_DEFAULT_BASE = "http://localhost:11434"
OLLAMA_PROBE_TIMEOUT = 2.0  # seconds
WARMUP_QUERY = "What is low-rank adaptation?"
DEFAULT_RETRIEVER = Settings.model_fields["retriever"].default
DEFAULT_RERANKER = Settings.model_fields["reranker"].default
ManifestSource = Literal["file", "collection-metadata", "none"]


class StartupError(RuntimeError):
    """A startup guard failed with `serve_strict` set."""


class MissingManifest(RuntimeError):
    """A server collection without a manifest (an unfinished push) or no collection at all."""


def catalog_path(settings: Settings) -> Path:
    """The paper catalog shipped in the bundle."""
    return settings.data_dir / "catalog" / "papers.json"


# ---------- heavy pieces (tests replace them) ----------


def make_encoder(settings: Settings) -> Encoder:
    """The embedding model of resolved `settings` (needs the `ml` extra)."""
    from paperpilot.indexing.embed import SentenceEncoder

    return SentenceEncoder(
        settings.embedding_model,
        resolve_device(settings.device),
        settings.embedding_query_prefix,
        settings.embedding_batch_size,
    )


def probe_ollama(settings: Settings) -> tuple[bool | None, str | None]:
    """(reachable, digest of the configured model) from Ollama's `/api/tags`.

    (None, None) for a non-Ollama model. Best effort: any failure gives (False, None) and is
    logged without the URL (it may hold credentials)."""
    if not settings.llm_model.startswith(("ollama_chat/", "ollama/")):
        return None, None
    name = settings.llm_model.split("/", 1)[1]
    wanted = {name, name if ":" in name else f"{name}:latest"}
    base = (settings.llm_api_base or OLLAMA_DEFAULT_BASE).rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=OLLAMA_PROBE_TIMEOUT) as resp:
            tags = json.loads(resp.read())
    except Exception as exc:
        log.warning(
            "Ollama is not reachable (%s); answers will fail until it is", type(exc).__name__
        )
        return False, None
    for m in tags.get("models", []) if isinstance(tags, dict) else []:
        if isinstance(m, dict) and (m.get("name") in wanted or m.get("model") in wanted):
            digest = m.get("digest")
            return True, str(digest) if digest else None
    log.warning("Ollama is reachable but has no model %r; run `ollama pull %s`", name, name)
    return True, None


def _import_torch() -> Any | None:
    """torch, or None without the `ml` extra."""
    if importlib.util.find_spec("torch") is None:
        return None
    return importlib.import_module("torch")


def apply_torch_threads(threads: int | None, cpus: int | None = None) -> int | None:
    """Cap torch's intra-op threads at `threads` (None: torch's default), and either at `cpus`
    (the container's CPU count; None: no cap); the effective count, or None when torch is not
    installed."""
    torch = _import_torch()
    if torch is None:
        if threads is not None:
            log.warning("serve_torch_threads=%d ignored: torch is not installed", threads)
        return None
    wanted = threads if threads is not None else int(torch.get_num_threads())
    if cpus is not None and wanted > cpus:
        log.warning(
            "torch threads capped at the container's %d CPUs (%s %d)",
            cpus,
            "serve_torch_threads" if threads is not None else "torch default",
            wanted,
        )
        wanted = cpus
    if threads is not None or wanted != torch.get_num_threads():
        torch.set_num_threads(wanted)
    return int(torch.get_num_threads())


# ---------- release (Part 8) ----------


def release_path(settings: Settings) -> Path | None:
    """The release file to read: `<bundle>/release.json` when serving from a bundle (the data
    folder sits in a folder holding `bundle.json`) and `release_file` was not set explicitly,
    else `settings.release_file` (None: releases are ignored)."""
    if "release_file" not in settings.model_fields_set:
        root = settings.data_dir.parent
        if (root / BUNDLE_JSON).is_file() and (root / BUNDLE_RELEASE).is_file():
            return root / BUNDLE_RELEASE
    return settings.release_file


def served_bundle_sha256(settings: Settings) -> str | None:
    """The sha256 of the bundle's `bundle.json` (the manifest) when serving from a bundle (the
    data folder sits in a folder holding it), else None. The manifest lists every file's sha256
    and size, so its digest names the bundle (`serve bundle` and `serve fetch` print it as
    `bundle_sha256`); the files themselves are verified against it by `serve fetch`, not at
    startup (startup checks only that they exist with the listed sizes, `check_bundle_files`)."""
    path = settings.data_dir.parent / BUNDLE_JSON
    if not path.is_file():
        return None
    try:
        return sha256_file(path)
    except OSError as exc:
        log.warning("cannot hash %s: %s", path, exc)
        return None


def check_bundle_files(settings: Settings) -> list[str]:
    """Problems with the served bundle's files: each file `bundle.json` lists must exist with
    the listed size (cheap: no hashing; `serve fetch` verified the sha256s). [] when not serving
    from a bundle."""
    path = settings.data_dir.parent / BUNDLE_JSON
    if not path.is_file():
        return []
    try:
        manifest = json.loads(path.read_text())
        files = manifest["files"]
        if not isinstance(files, dict):
            raise TypeError("files is not an object")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"{path} is unreadable: {exc}"]
    root = path.parent
    missing: list[str] = []
    wrong: list[str] = []
    for rel, entry in files.items():
        file = root / rel
        size = entry.get("size") if isinstance(entry, dict) else None
        if ".." in Path(rel).parts or Path(rel).is_absolute() or not file.is_file():
            missing.append(rel)
        elif file.stat().st_size != size:
            wrong.append(rel)
    problems = []
    if missing:
        problems.append(f"{len(missing)} files listed in {BUNDLE_JSON} are missing: {missing[:5]}")
    if wrong:
        problems.append(f"{len(wrong)} files differ in size from {BUNDLE_JSON}: {wrong[:5]}")
    return problems


@dataclass(frozen=True)
class _Release:
    models: EffectiveModels
    released: EffectiveModels  # what the release (or, without one, the Settings defaults) names
    info: ReleaseInfo | None
    expected_embedder: str | None  # sha256 digests from the release, None: no check added
    expected_reranker: str | None


def _production_of(path: Path) -> str:
    try:
        return repr(load_release_file(path).production)
    except ReleaseError:
        return "none (invalid)"


def _check_image_release(settings: Settings, bundle_release: Path, bundle_sha: str) -> None:
    """Serving from a bundle with the default `release_file` (the image's configs/release.json)
    also present: the two must be the same file. A difference (another `production` or other
    bytes) raises StartupError with `serve_strict`, else is logged; the bundle's is served."""
    image = settings.release_file
    if image is None or not image.is_file():
        return
    try:
        if file_sha256(image) == bundle_sha:
            return
    except OSError as exc:
        raise StartupError(_redact(f"release: {exc}", settings)) from exc
    message = _redact(
        f"release: the bundle's {bundle_release} (production {_production_of(bundle_release)}) "
        f"differs from {image} (production {_production_of(image)}): serving the bundle's; "
        "rebuild the bundle from this release or set PAPERPILOT_RELEASE_FILE explicitly",
        settings,
    )
    if settings.serve_strict:
        raise StartupError(message)
    log.warning("%s", message)


def resolve_release(settings: Settings) -> _Release:
    """Effective models, released models and expected digests for `settings`.

    StartupError (strict or not) for an unreadable or invalid release file, or an explicitly
    set `release_file` that does not exist (only the default path may be missing). Serving
    from a bundle, see `_check_image_release`."""
    path = release_path(settings)
    rf = None
    sha = ""
    if path is not None and path.exists():
        try:
            rf = load_release_file(path)
            sha = file_sha256(path)
        except (ReleaseError, OSError) as exc:
            raise StartupError(_redact(f"release: {exc}", settings)) from exc
        if path != settings.release_file:  # the bundle's release.json (see `release_path`)
            _check_image_release(settings, path, sha)
    elif path is not None and "release_file" in settings.model_fields_set:
        raise StartupError(
            _redact(f"release: PAPERPILOT_RELEASE_FILE is set but {path} does not exist", settings)
        )
    elif path is not None:
        log.warning("no release file at %s: serving the Settings models", path)
    models = effective_models(settings.model_fields_set, settings.retriever, settings.reranker, rf)
    if rf is None:
        released = EffectiveModels(DEFAULT_RETRIEVER, DEFAULT_RERANKER, "default")
        return _Release(models, released, None, None, None)
    prod = production_release(rf)
    released = effective_models(frozenset(), DEFAULT_RETRIEVER, DEFAULT_RERANKER, rf)
    overrides: list[Literal["retriever", "reranker"]] = []
    if models.retriever != released.retriever:
        overrides.append("retriever")
    if models.reranker != released.reranker:
        overrides.append("reranker")

    def expected(served: str, ref_name: str | None, digest: str | None) -> str | None:
        ok = served == ref_name and digest is not None and SHA256_HEX.match(digest)
        return digest if ok else None

    rr = prod.reranker
    return _Release(
        models,
        released,
        ReleaseInfo(id=rf.production, file_sha256=sha, overrides=overrides),
        expected(models.retriever, prod.retriever.name, prod.retriever.model_digest),
        expected(models.reranker, rr.name if rr else None, rr.model_digest if rr else None),
    )


# ---------- small helpers ----------


def _redact(message: str, settings: Settings) -> str:
    """`message` without configured secrets, URL credentials or token-like strings."""
    return redact(message, secrets_of(settings))


def _app_version() -> str:
    try:
        return importlib.metadata.version("paperpilot")
    except importlib.metadata.PackageNotFoundError:
        return paperpilot.__version__


def app_git_commit() -> str:
    """The commit being served: $GIT_COMMIT (the Docker image), else `git rev-parse HEAD`
    (a native checkout), else "unknown"."""
    return os.environ.get("GIT_COMMIT") or git_commit() or "unknown"


def _empty_bm25() -> BM25Index:
    """A BM25 index with no documents: the dense-only retriever needs one, and the service
    refuses `bm25` / `hybrid` before it is ever searched."""
    return BM25Index(bm25s.BM25(), [])


def _read_catalog(settings: Settings) -> dict[str, PaperInfo]:
    """The bundle's `papers.json` (a list of papers or `{"papers": [...]}`), else the papers of
    `papers.jsonl`, else empty."""
    path = catalog_path(settings)
    if path.is_file():
        data = json.loads(path.read_text())
        rows = data["papers"] if isinstance(data, dict) else data
        papers = [PaperInfo.model_validate(r) for r in rows]
    elif settings.papers_path.is_file():
        papers = []
        with settings.papers_path.open() as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    papers.append(
                        PaperInfo(
                            paper_id=row["paper_id"],
                            title=row["title"],
                            authors=row.get("authors", []),
                        )
                    )
    else:
        log.warning("no paper catalog (%s or %s): /v1/papers is empty", path, settings.papers_path)
        papers = []
    return {p.paper_id: p for p in papers}


class _NoRetriever:
    """Stands in for a retriever that failed to load: every search is `NotReady`."""

    def search(self, query: str, k: int = 5, mode: SearchMode = "dense") -> list[Hit]:
        raise NotReady("the retriever did not load; see /ready")

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        raise NotReady("the retriever did not load; see /ready")


@dataclass
class _LoadedRetriever:
    retriever: Retriever
    client: QdrantClient
    encoder: Encoder
    info: RetrieverInfo


class _Startup:
    """Times the steps and collects (strict: raises) guard failures."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.strict = settings.serve_strict
        self.problems: list[str] = []
        self.seconds: dict[str, float] = {}

    def fail(self, step: str, exc: BaseException | str) -> None:
        message = _redact(f"{step}: {exc}", self.settings)
        if self.strict:
            raise StartupError(message) from (exc if isinstance(exc, BaseException) else None)
        log.error("startup guard failed: %s", message)
        self.problems.append(message)

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = round(time.perf_counter() - start, 3)

    def attempt(self, name: str, fn: Callable[[], Any]) -> Any:
        """`fn()` timed as step `name`; None (and a problem) if it raises."""
        with self.step(name):
            try:
                return fn()
            except Exception as exc:
                self.fail(name, exc)
                return None


# ---------- retriever ----------


def _resolved(settings: Settings) -> Settings:
    """The retriever's model and collection; a server URL is kept (no embedded-folder path)."""
    resolved = retrievers.resolve_retriever(settings)
    if qdrant.is_server(settings.qdrant_location):
        resolved = resolved.model_copy(update={"qdrant_location": settings.qdrant_location})
    return resolved


def _from_pieces(settings: Settings, resolved: Settings, server: bool) -> _LoadedRetriever:
    """A retriever built from its parts: a Qdrant server, or an embedded index without BM25."""
    digest = retrievers.model_digest(resolved.embedding_model)
    collection = resolved.qdrant_collection
    if server:
        client = qdrant.open_server(resolved.qdrant_location, settings.qdrant_api_key)
        manifest = qdrant.read_server_manifest(client, collection)
        if manifest is None:
            exists = client.collection_exists(collection)
            client.close()
            raise MissingManifest(
                f"collection {collection!r} on the Qdrant server "
                + (
                    "has no manifest: the push did not finish; rerun `paperpilot serve "
                    "push-index --force`"
                    if exists
                    else "does not exist; run `paperpilot serve push-index`"
                )
            )
        source: ManifestSource = "collection-metadata"
    else:
        manifest = retrievers.read_manifest(resolved)
        if manifest is None and resolved.retriever != retrievers.BASE:
            raise FileNotFoundError(
                f"no index manifest for retriever {resolved.retriever!r}; "
                f"run `paperpilot index --retriever {resolved.retriever}`"
            )
        client = open_qdrant(resolved.qdrant_location)
        source = "file" if manifest is not None else "none"
    try:
        if manifest is not None:
            retrievers.check_manifest(manifest, resolved, digest)  # before loading the model
        encoder = make_encoder(resolved)
        if manifest is not None:
            retrievers.check_manifest(manifest, resolved, digest, encoder.dim)
    except Exception:
        client.close()
        raise
    bm25 = BM25Index.load(resolved.bm25_dir) if resolved.bm25_dir.is_dir() else _empty_bm25()
    retriever = Retriever(
        encoder,
        client,
        collection,
        bm25,
        candidates=settings.search_candidates,
        rrf_k=settings.rrf_k,
    )
    return _LoadedRetriever(
        retriever, client, encoder, _retriever_info(resolved, client, manifest, digest, source)
    )


def _embedded(settings: Settings, resolved: Settings) -> _LoadedRetriever:
    """The CLI's retriever (`indexing.pipeline.load_retriever`), with its manifest for the info."""
    retriever = pipeline.load_retriever(settings)
    manifest = retrievers.read_manifest(resolved)
    # load_retriever checked the manifest digest against the model: reuse it (no second hash).
    digest = (
        str(manifest["model_digest"])
        if manifest is not None
        else retrievers.model_digest(resolved.embedding_model)
    )
    client, encoder = retriever._qdrant, retriever._encoder  # the CLI's objects, not reopened
    source: ManifestSource = "file" if manifest is not None else "none"
    return _LoadedRetriever(
        retriever, client, encoder, _retriever_info(resolved, client, manifest, digest, source)
    )


def _retriever_info(
    resolved: Settings,
    client: QdrantClient,
    manifest: dict[str, Any] | None,
    digest: str,
    source: ManifestSource,
) -> RetrieverInfo:
    collection = resolved.qdrant_collection
    return RetrieverInfo(
        name=resolved.retriever,
        is_default=resolved.retriever == DEFAULT_RETRIEVER,
        embedding_model=resolved.embedding_model,
        model_digest=digest,
        weights_sha256=digest if Path(resolved.embedding_model).is_dir() else None,
        dim=(manifest or {}).get("dim"),
        collection=collection,
        points=client.count(collection, exact=True).count,
        chunks_digest=(manifest or {}).get("chunks_digest"),
        qdrant="server" if qdrant.is_server(resolved.qdrant_location) else "embedded",
        manifest_source=source,
    )


def _load_retriever(settings: Settings, resolved: Settings, has_bm25: bool) -> _LoadedRetriever:
    if qdrant.is_server(settings.qdrant_location):
        return _from_pieces(settings, resolved, server=True)
    if has_bm25:
        return _embedded(settings, resolved)
    return _from_pieces(settings, resolved, server=False)


# ---------- the service ----------


def _close_all(closers: list[Callable[[], object]]) -> None:
    for closer in reversed(closers):
        try:
            closer()
        except Exception:
            log.warning("closing a serving resource failed", exc_info=True)


def load_service(settings: Settings) -> ServingService:
    """The service for `settings`, with the startup guards run (see the module docstring)."""
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    # 0. the release (an invalid file always fails) and the torch thread cap, before any model
    rel = resolve_release(settings)
    settings = settings.model_copy(
        update={
            "retriever": rel.models.retriever,
            "reranker": rel.models.reranker,
            "serve_expected_embedder_digest": settings.serve_expected_embedder_digest
            or rel.expected_embedder,
            "serve_expected_reranker_digest": settings.serve_expected_reranker_digest
            or rel.expected_reranker,
        }
    )
    cpus = container_cpus()
    torch_threads = apply_torch_threads(settings.serve_torch_threads, cpus)
    bundle_sha = served_bundle_sha256(settings)
    s = _Startup(settings)
    if settings.serve_strict:
        with s.step("bundle"):
            for problem in check_bundle_files(settings):
                s.fail("bundle", problem)
    server = qdrant.is_server(settings.qdrant_location)

    # 1. names and paths
    resolved: Settings | None = None
    try:
        retrievers.check_name(settings.retriever)
        reranker_names.check_name(settings.reranker)
        resolved = _resolved(settings)
    except ValueError as exc:
        s.fail("config", exc)
    has_bm25 = resolved is not None and resolved.bm25_dir.is_dir()
    modes: list[SearchMode] = ["dense", "bm25", "hybrid"] if has_bm25 else ["dense"]
    if not has_bm25:
        log.warning("no BM25 index at %s: only dense search is available", settings.bm25_dir)
    if settings.rag_search_mode not in modes:
        s.fail(
            "config",
            f"the default search mode {settings.rag_search_mode!r} needs the BM25 index "
            f"({settings.bm25_dir}); available: {modes}",
        )

    # 2. retriever (+ manifest check) and the expected embedder digest
    loaded: _LoadedRetriever | None = None
    if resolved is not None:
        r = resolved
        loaded = s.attempt("retriever", lambda: _load_retriever(settings, r, has_bm25))
        if loaded is not None:
            loaded.info.is_default = loaded.info.name == rel.released.retriever

    # Released by `service.close()`; closed here if startup fails (strict) before that exists.
    closers: list[Callable[[], object]] = [loaded.client.close] if loaded is not None else []
    try:
        expected = settings.serve_expected_embedder_digest
        if loaded is not None and expected and loaded.info.model_digest != expected:
            s.fail(
                "embedder digest",
                f"expected {expected!r}, the loaded model has {loaded.info.model_digest!r}",
            )

        # 3. vector-space self-check
        if loaded is not None:
            lr = loaded
            check = s.attempt(
                "selfcheck",
                lambda: qdrant.selfcheck(lr.client, lr.info.collection, lr.encoder),
            )
            if check is not None:
                loaded.info.selfcheck = SelfCheck(**check)

        # 4. reranker
        reranker: Reranker | None = None
        reranker_info: RerankerInfo | None = None
        if resolved is not None and settings.reranker != reranker_names.NONE:
            loaded_rr = s.attempt(
                "reranker",
                lambda: (
                    load_reranker(settings, local_only=True),
                    reranker_names.local_digest(settings, settings.reranker),
                ),
            )
            if loaded_rr is not None:
                reranker, rr_digest = loaded_rr
                reranker_info = RerankerInfo(
                    name=settings.reranker,
                    is_default=settings.reranker == rel.released.reranker,
                    digest=rr_digest,
                    candidates=settings.rerank_candidates,
                    max_length=settings.rerank_max_length,
                )
                want = settings.serve_expected_reranker_digest
                if want and rr_digest != want:
                    s.fail(
                        "reranker digest", f"expected {want!r}, the loaded model has {rr_digest!r}"
                    )

        # 5. LLM clients (no call) and the Ollama probe (never fails startup)
        with s.step("llm"):
            api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
            limiter = RateLimiter(settings.serve_llm_rpm)  # one budget for /v1/ask and streams
            llm = RateLimitedLLM(
                LiteLLMClient(
                    settings.llm_model,
                    rpm=0,  # limited by the shared limiter instead
                    api_key=api_key,
                    max_retries=settings.serve_llm_retries,
                ),
                limiter,
            )
            streaming_llm = StreamingLiteLLM.from_settings(settings, limiter=limiter)
            try:
                reachable, ollama_digest = probe_ollama(settings)
            except Exception:  # pragma: no cover - probe_ollama already catches
                reachable, ollama_digest = False, None
        info_llm = llm_info(settings, ollama_digest).model_copy(update={"reachable": reachable})

        # 6. catalog
        catalog = s.attempt("catalog", lambda: _read_catalog(settings)) or {}

        # 7. the service
        retriever_info = (
            loaded.info
            if loaded is not None
            else RetrieverInfo(
                name=settings.retriever,
                is_default=settings.retriever == rel.released.retriever,
                embedding_model=(resolved or settings).embedding_model,
                collection=(resolved or settings).qdrant_collection,
                qdrant="server" if server else "embedded",
                manifest_source="none",
            )
        )
        info = ModelsResponse(
            app=AppInfo(
                version=_app_version(),
                git_commit=app_git_commit(),
                started_at=started_at,
                startup_s=s.seconds,
            ),
            device=resolve_device(settings.device),
            retriever=retriever_info,
            reranker=reranker_info,
            llm=info_llm,
            search=search_info(settings, modes),
            release=rel.info,
            torch_threads=torch_threads,
            # applied: set, and torch installed (without torch the setting is ignored)
            torch_threads_set=None not in (torch_threads, settings.serve_torch_threads),
            cpus=cpus,
            bundle_sha256=bundle_sha,
        )
        service = ServingService(
            settings=settings,
            retriever=loaded.retriever if loaded is not None else _NoRetriever(),
            reranker=reranker,
            llm=llm,
            streaming_llm=streaming_llm,
            cache=LRUAnswerCache(settings.serve_answer_cache_size),
            catalog=catalog,
            info=info,
            problems=s.problems,
            closers=closers,
        )

        # 8. warm-up: one search through the whole retrieval path
        if loaded is not None:
            s.attempt(
                "warmup",
                lambda: service.search(
                    SearchRequest(query=WARMUP_QUERY, mode="dense", rerank=True), "warmup"
                ),
            )
            service.problems = list(s.problems)  # a failed warm-up makes the service not ready
    except BaseException:
        _close_all(closers)
        raise
    service.info.app.startup_s = dict(s.seconds)
    log.info("startup seconds by step: %s", s.seconds)
    return service
