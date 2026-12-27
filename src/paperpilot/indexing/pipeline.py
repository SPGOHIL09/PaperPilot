"""Part 2 pipeline: papers.jsonl -> chunks.jsonl -> dense index (Qdrant) + keyword index (BM25).

`build_chunks` and `build_index` hold the logic and take plain inputs (a token counter, an
encoder), so tests run them with fakes. The `run_*` functions wire them to real models and paths.
"""

import json
import logging
import statistics
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rich.progress import track

from paperpilot.config import Settings
from paperpilot.indexing import retrievers
from paperpilot.indexing.bm25 import BM25Index
from paperpilot.indexing.chunker import CountTokens, chunk_paper
from paperpilot.indexing.embed import Encoder
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Retriever
from paperpilot.indexing.store import open_qdrant, recreate_collection, upsert_chunks
from paperpilot.ingest.schema import Paper
from paperpilot.utils.device import resolve_device
from paperpilot.utils.hashing import sha256_files

log = logging.getLogger(__name__)

MODEL_MAX_TOKENS = 512  # bge-small reads at most 512 tokens; anything longer is cut off


def read_jsonl_papers(path: Path) -> Iterator[Paper]:
    with path.open() as f:
        for line in f:
            yield Paper.model_validate_json(line)


def read_chunks(path: Path) -> list[Chunk]:
    with path.open() as f:
        return [Chunk.model_validate_json(line) for line in f]


def build_chunks(
    papers: Iterator[Paper], count: CountTokens, out_path: Path, max_tokens: int, overlap: int
) -> dict[str, Any]:
    """Write every paper's chunks to `out_path` (one JSON per line) and return statistics."""
    n_papers = 0
    body_tokens: list[int] = []
    full_tokens: list[int] = []

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.tmp")  # same atomic write as Part 1
    with tmp_path.open("w") as f:
        for paper in track(papers, description="Chunking papers"):
            chunks = chunk_paper(paper, count, max_tokens, overlap)
            n_papers += 1
            body_tokens += count([c.text for c in chunks])
            full_tokens += count([c.embedding_text() for c in chunks])
            f.writelines(c.model_dump_json() + "\n" for c in chunks)
    tmp_path.replace(out_path)

    def quantile(values: list[int], q: float) -> int:
        return int(statistics.quantiles(values, n=100)[int(q * 100) - 1]) if len(values) > 1 else 0

    return {
        "papers": n_papers,
        "chunks": len(body_tokens),
        "avg_chunks_per_paper": round(len(body_tokens) / n_papers, 1) if n_papers else 0.0,
        "chunk_max_tokens": max_tokens,
        "chunk_overlap_tokens": overlap,
        "tokens_mean": round(statistics.fmean(body_tokens)) if body_tokens else 0,
        "tokens_p05": quantile(body_tokens, 0.05),
        "tokens_p50": quantile(body_tokens, 0.50),
        "tokens_p95": quantile(body_tokens, 0.95),
        "tokens_max": max(body_tokens, default=0),
        # With the title and heading prefixed: must stay under the model's 512-token limit.
        "embedding_tokens_max": max(full_tokens, default=0),
        "embedding_over_limit": sum(n > MODEL_MAX_TOKENS for n in full_tokens),
    }


def build_index(
    chunks: list[Chunk],
    encoder: Encoder,
    qdrant_location: str,
    collection: str,
    bm25_dir: Path | None,
) -> dict[str, Any]:
    """Embed every chunk into Qdrant and build the BM25 index; return statistics.

    `bm25_dir=None` builds the dense index only (fine-tuned retrievers share the base BM25)."""
    texts = [c.embedding_text() for c in chunks]

    start = time.perf_counter()
    vectors = encoder.encode_documents(texts)
    embed_seconds = time.perf_counter() - start

    client = open_qdrant(qdrant_location)
    try:
        recreate_collection(client, collection, encoder.dim)
        upsert_chunks(client, collection, chunks, vectors)
        n_points = client.count(collection).count
    finally:
        client.close()  # embedded Qdrant locks its folder until closed

    if bm25_dir is not None:
        bm25_dir.mkdir(parents=True, exist_ok=True)
        BM25Index.build([c.chunk_id for c in chunks], texts).save(bm25_dir)
    return {
        "chunks_indexed": n_points,
        "embedding_dim": encoder.dim,
        "embed_seconds": round(embed_seconds, 1),
        "chunks_per_second": round(len(chunks) / embed_seconds) if embed_seconds else 0,
        "total_seconds": round(time.perf_counter() - start, 1),
    }


def _write_metrics(settings: Settings, name: str, stats: dict[str, Any]) -> None:
    path = settings.metrics_dir / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2) + "\n")


def run_chunk(settings: Settings) -> dict[str, Any]:
    from paperpilot.indexing.embed import load_token_counter

    stats = build_chunks(
        read_jsonl_papers(settings.papers_path),
        load_token_counter(settings.embedding_model),
        settings.chunks_path,
        settings.chunk_max_tokens,
        settings.chunk_overlap_tokens,
    )
    _write_metrics(settings, "chunk", stats)
    return stats


def _encoder(settings: Settings) -> Encoder:
    from paperpilot.indexing.embed import SentenceEncoder

    return SentenceEncoder(
        settings.embedding_model,
        resolve_device(settings.device),
        settings.embedding_query_prefix,
        settings.embedding_batch_size,
    )


def run_index(settings: Settings) -> dict[str, Any]:
    """Index the chunks with `settings.retriever`'s model and write the index manifest.

    "base" builds Qdrant + BM25 under data/index and writes metrics/index.json (the DVC stage);
    other retrievers build a dense-only index under data/index_runs/<name>/ (the base BM25 is
    shared) and write metrics/embedder/index-<name>.json.
    """
    settings = retrievers.resolve_retriever(settings)
    base = settings.retriever == retrievers.BASE
    digest = retrievers.model_digest(settings.embedding_model)  # fails early on a missing model
    chunks_digest = sha256_files([settings.chunks_path])
    encoder = _encoder(settings)
    stats = {
        "retriever": settings.retriever,
        "embedding_model": settings.embedding_model,
        "model_digest": digest,
        "device": resolve_device(settings.device),
        **build_index(
            read_chunks(settings.chunks_path),
            encoder,
            settings.qdrant_location,
            settings.qdrant_collection,
            settings.bm25_dir if base else None,
        ),
        # Which chunks.jsonl the index holds: `eval retrieval` checks it (chunk ids are positions).
        "chunks_digest": chunks_digest,
    }
    retrievers.write_manifest(
        settings, retrievers.build_manifest(settings, digest, chunks_digest, encoder.dim)
    )
    _write_metrics(settings, "index" if base else f"embedder/index-{settings.retriever}", stats)
    return stats


def load_retriever(settings: Settings) -> Retriever:
    """The Retriever of `settings.retriever`, checked against its index manifest.

    A base index built before manifests existed has none: it is loaded unchecked (its chunks
    digest is in metrics/index.json). Non-base retrievers are dense indexes plus the shared
    base BM25 index, so all three search modes work (see `indexing.retrievers`).
    """
    settings = retrievers.resolve_retriever(settings)
    manifest = retrievers.read_manifest(settings)
    if manifest is None and settings.retriever != retrievers.BASE:
        raise FileNotFoundError(
            f"no index for retriever {settings.retriever!r} "
            f"({retrievers.manifest_path(settings)} is missing); "
            f"run `paperpilot index --retriever {settings.retriever}`"
        )
    digest = retrievers.model_digest(settings.embedding_model) if manifest else ""
    if manifest is not None:
        retrievers.check_manifest(manifest, settings, digest)  # before loading the model
    if not settings.bm25_dir.exists():
        raise FileNotFoundError(
            f"{settings.bm25_dir} is missing; run `paperpilot index --retriever base` (dvc repro)"
        )
    encoder = _encoder(settings)
    if manifest is not None:
        retrievers.check_manifest(manifest, settings, digest, encoder.dim)
    return Retriever(
        encoder,
        open_qdrant(settings.qdrant_location),
        settings.qdrant_collection,
        BM25Index.load(settings.bm25_dir),
        candidates=settings.search_candidates,
        rrf_k=settings.rrf_k,
    )
