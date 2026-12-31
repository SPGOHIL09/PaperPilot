"""Qdrant server pieces for serving: connect, copy an embedded index into a server, check it.

The embedded index (`data/index/qdrant`, `data/index_runs/<name>/qdrant`) is a folder that one
process can open at a time; containers use a Qdrant server instead. `push_collection` copies the
stored vectors (no re-embedding) and writes a manifest into the collection metadata, the server
equivalent of the `manifest.json` next to an embedded index (see `indexing.retrievers`).
`selfcheck` re-embeds a few stored points to catch a model that does not match the index.
`wait_indexed` polls a pushed collection until Qdrant reports the HNSW build finished.
"""

import random
import time
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, cast

import httpx
import numpy as np
from pydantic import SecretStr
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from paperpilot.indexing.embed import Encoder
from paperpilot.indexing.schema import Chunk

MANIFEST_KEY = "paperpilot_manifest"  # key of the manifest in the collection metadata
MANIFEST_SCHEMA = "server-manifest-v1"
DEFAULT_TIMEOUT = 10  # seconds per request to the server
VERIFY_SAMPLE = 32  # points compared between source and target after a push
SELFCHECK_N = 16  # stored points re-embedded by `selfcheck`
SELFCHECK_MIN_COS = 0.999  # the lowest cosine accepted between a stored and a re-embedded vector
# `push-index --wait-indexed`: how long to poll for the HNSW build (a bound, not a rule; the
# free Qdrant Cloud cluster's build time is unknown) and how often.
WAIT_INDEXED_TIMEOUT_S = 3600.0
WAIT_INDEXED_INTERVAL_S = 10.0


# HNSW build settings of the served collection. Qdrant's defaults (m=16, ef_construct=100) missed
# the pre-registered parity threshold P2 (96.4% same top-5 set vs exact search); the search-time
# effort defaults to ef_construct, so a higher value costs build time and a little latency.
HNSW_M = 32
HNSW_EF_CONSTRUCT = 512


class PushError(RuntimeError):
    """A push that was refused or whose copy does not match the source."""


class SelfCheckFailed(RuntimeError):
    """The configured model does not reproduce the stored vectors."""


def is_server(location: str) -> bool:
    """True for a Qdrant server URL ('http(s)://...'); False for a folder or ':memory:'."""
    return location.startswith(("http://", "https://"))


def open_server(
    url: str, api_key: SecretStr | None = None, timeout: int = DEFAULT_TIMEOUT
) -> QdrantClient:
    """A client for the Qdrant server at `url` (the key is only needed for a hosted server)."""
    if not is_server(url):
        raise ValueError(f"{url!r} is not a Qdrant server URL (http:// or https://)")
    key = api_key.get_secret_value() if api_key is not None else None
    return QdrantClient(url=url, api_key=key, timeout=timeout)


def read_server_manifest(client: QdrantClient, collection: str) -> dict[str, Any] | None:
    """The manifest stored in the collection metadata; None if the collection or it is missing.

    A collection without a manifest is an incomplete push: it is written only after the copy
    was verified."""
    if not client.collection_exists(collection):
        return None
    metadata = client.get_collection(collection).config.metadata or {}
    manifest = metadata.get(MANIFEST_KEY)
    return cast(dict[str, Any], manifest) if isinstance(manifest, dict) else None


def write_server_manifest(client: QdrantClient, collection: str, manifest: dict[str, Any]) -> None:
    client.update_collection(collection, metadata={MANIFEST_KEY: manifest})


def _dim(client: QdrantClient, collection: str) -> int:
    vectors = client.get_collection(collection).config.params.vectors
    if not isinstance(vectors, models.VectorParams):  # named vectors: not what indexing builds
        raise PushError(f"collection {collection!r} does not have a single unnamed vector")
    return vectors.size


def _count(client: QdrantClient, collection: str) -> int:
    return client.count(collection, exact=True).count


def push_collection(
    source_client: QdrantClient,
    source_collection: str,
    target_client: QdrantClient,
    target_collection: str,
    manifest: dict[str, Any],
    force: bool = False,
    batch: int = 512,
    page: int = 1000,
) -> dict[str, Any]:
    """Copy every point (id, vector, payload) of the source collection into a new target one.

    Refuses an existing target unless `force` (then it is replaced), and a vector size that
    differs from `manifest["dim"]` or from an existing target. After the copy, checks the point
    count and `VERIFY_SAMPLE` sampled points, then writes the manifest (with `points`,
    `pushed_from`, `pushed_at`, `schema`) into the target's metadata. Returns statistics.
    """
    dim = _dim(source_client, source_collection)
    if manifest.get("dim") != dim:
        raise PushError(
            f"dimension mismatch: source collection {source_collection!r} has {dim}, "
            f"its manifest says {manifest.get('dim')!r}"
        )
    if target_client.collection_exists(target_collection):
        target_dim = _dim(target_client, target_collection)
        if target_dim != dim:
            raise PushError(
                f"dimension mismatch: target collection {target_collection!r} has {target_dim}, "
                f"the source has {dim}; delete it on the server first"
            )
        if not force:
            raise PushError(
                f"target collection {target_collection!r} already exists; use --force to replace it"
            )
        target_client.delete_collection(target_collection)

    target_client.create_collection(
        target_collection,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        on_disk_payload=True,
        hnsw_config=models.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF_CONSTRUCT),
    )
    with warnings.catch_warnings():  # embedded/in-memory Qdrant warns that it ignores the index
        warnings.simplefilter("ignore", UserWarning)
        target_client.create_payload_index(
            target_collection, "paper_id", models.PayloadSchemaType.KEYWORD
        )

    ids: list[models.ExtendedPointId] = []
    offset = None
    while True:
        points, offset = source_client.scroll(
            source_collection, limit=page, offset=offset, with_payload=True, with_vectors=True
        )
        for start in range(0, len(points), batch):
            target_client.upsert(
                target_collection,
                points=[
                    models.PointStruct(id=p.id, vector=p.vector, payload=p.payload)  # type: ignore[arg-type]
                    for p in points[start : start + batch]
                ],
                wait=True,
            )
        ids += [p.id for p in points]
        if offset is None:
            break

    source_points = _count(source_client, source_collection)
    target_points = _count(target_client, target_collection)
    if not source_points == target_points == len(ids):
        raise PushError(
            f"point count mismatch: source {source_points}, copied {len(ids)}, "
            f"target {target_points}"
        )
    sample = random.Random(0).sample(ids, min(VERIFY_SAMPLE, len(ids)))
    _verify_sample(source_client, source_collection, target_client, target_collection, sample)

    full = {
        **manifest,
        "collection": target_collection,
        "dim": dim,
        "points": target_points,
        "pushed_from": manifest.get("pushed_from", source_collection),
        "pushed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "schema": MANIFEST_SCHEMA,
    }
    write_server_manifest(target_client, target_collection, full)
    return {
        "collection": target_collection,
        "points": target_points,
        "dim": dim,
        "verified_sample": len(sample),
    }


class IndexWaitTimeout(PushError):
    """The collection did not report itself indexed before the wait's timeout."""


# Errors of a server that is briefly unreachable or answers badly: `wait_indexed` retries them.
TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    ApiException,
    httpx.HTTPError,
    ConnectionError,
    TimeoutError,
)


def collection_state(client: QdrantClient, collection: str) -> dict[str, Any]:
    """{status, optimizer_status, optimizer_error, points, indexed_vectors} of a collection as
    Qdrant reports it (statuses as their string values; `optimizer_error` is Qdrant's error
    text, None when the optimizer is ok)."""
    info = client.get_collection(collection)
    optimizer = info.optimizer_status
    error = getattr(optimizer, "error", None)
    return {
        "status": str(getattr(info.status, "value", info.status)),
        "optimizer_status": "error"
        if error is not None
        else str(getattr(optimizer, "value", optimizer)),
        "optimizer_error": None if error is None else str(error),
        "points": info.points_count,
        "indexed_vectors": info.indexed_vectors_count,
    }


def wait_indexed(
    client: QdrantClient,
    collection: str,
    timeout_s: float = WAIT_INDEXED_TIMEOUT_S,
    interval_s: float = WAIT_INDEXED_INTERVAL_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Poll the collection until Qdrant reports it indexed: status `green` (no optimisation
    running or pending, so the HNSW build is done) with the optimizer `ok`. Returns the last
    state plus `waited_s`, `polls`, `transient_errors` (failed polls, retried) and `nudged`.

    `grey` means optimisations wait for the next update (e.g. after a server restart): the first
    time it is seen, an empty `update_collection(optimizers_config=OptimizersConfigDiff())`
    triggers them (`nudged`), then polling goes on. A transient error (`TRANSIENT_ERRORS`) is
    retried until the timeout. IndexWaitTimeout after `timeout_s` (with the last state or
    error), PushError for status `red`.

    `indexed_vectors` is reported, not required to equal `points`: Qdrant builds no HNSW graph
    for segments below its indexing threshold, so the two may legitimately differ."""
    start = clock()
    polls = transient = 0
    nudged = False
    state: dict[str, Any] | None = None
    last_error = ""
    while True:
        polls += 1
        try:
            state = collection_state(client, collection)
            if state["status"] == "grey" and not nudged:
                client.update_collection(
                    collection, optimizers_config=models.OptimizersConfigDiff()
                )
                nudged = True
        except TRANSIENT_ERRORS as e:
            transient += 1
            last_error = f"{type(e).__name__}: {e}"
        waited = round(clock() - start, 3)
        if state is not None and state["status"] == "red":
            raise PushError(f"collection {collection!r} is red (failed): {state}")
        if state is not None and state["status"] == "green" and state["optimizer_status"] == "ok":
            return {
                **state, "waited_s": waited, "polls": polls, "transient_errors": transient,
                "nudged": nudged,
            }  # fmt: skip
        if waited >= timeout_s:
            raise IndexWaitTimeout(
                f"collection {collection!r} not indexed after {waited} s ({polls} polls, "
                f"{transient} transient errors{', last: ' + last_error if last_error else ''}): "
                f"{state}"
            )
        sleep(interval_s)


def _verify_sample(
    source_client: QdrantClient,
    source_collection: str,
    target_client: QdrantClient,
    target_collection: str,
    sample: list[models.ExtendedPointId],
) -> None:
    def fetch(client: QdrantClient, collection: str) -> dict[str, models.Record]:
        records = client.retrieve(collection, ids=sample, with_payload=True, with_vectors=True)
        return {str(r.id): r for r in records}

    source = fetch(source_client, source_collection)
    target = fetch(target_client, target_collection)
    for point in map(str, sample):
        if point not in target:
            raise PushError(f"point {point} is missing in the target")
        a, b = source[point], target[point]
        if a.payload != b.payload:
            raise PushError(f"point {point}: payload differs between source and target")
        va = np.asarray(a.vector, dtype=np.float32)
        vb = np.asarray(b.vector, dtype=np.float32)
        if va.shape != vb.shape or not np.allclose(va, vb, atol=1e-5):
            raise PushError(f"point {point}: vector differs between source and target")


def selfcheck(
    client: QdrantClient,
    collection: str,
    encoder: Encoder,
    n: int = SELFCHECK_N,
    min_cos: float = SELFCHECK_MIN_COS,
) -> dict[str, Any]:
    """Re-embed the first `n` stored chunks with `encoder`; the lowest cosine similarity to the
    stored vectors must be >= `min_cos`. Returns {n, min_cos}; raises SelfCheckFailed otherwise.

    The text embedded is `Chunk.embedding_text()` of the payload (the payload is the Chunk, as
    `indexing.store.upsert_chunks` writes it), the same text indexing embedded."""
    points, _ = client.scroll(collection, limit=n, with_payload=True, with_vectors=True)
    if not points:
        raise SelfCheckFailed(f"collection {collection!r} is empty: nothing to self-check")
    chunks = [Chunk.model_validate(p.payload) for p in points]
    stored = np.asarray([p.vector for p in points], dtype=np.float32)
    fresh = np.asarray(encoder.encode_documents([c.embedding_text() for c in chunks]), np.float32)
    if fresh.shape != stored.shape:
        raise SelfCheckFailed(
            f"the model gives {fresh.shape[-1]}-dim vectors, the index holds {stored.shape[-1]}"
        )

    def unit(m: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, m / np.linalg.norm(m, axis=1, keepdims=True).clip(min=1e-12))

    cosines = (unit(stored) * unit(fresh)).sum(axis=1)
    worst = float(cosines.min())
    if worst < min_cos:
        raise SelfCheckFailed(
            f"vector-space self-check failed on {collection!r}: minimum cosine {worst:.4f} "
            f"< {min_cos} over {len(chunks)} points (worst chunk "
            f"{chunks[int(cosines.argmin())].chunk_id}); the configured embedding model is not "
            "the one that built this index"
        )
    return {"n": len(chunks), "min_cos": round(worst, 6)}
