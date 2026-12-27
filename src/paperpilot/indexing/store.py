"""Vector search: chunk embeddings and their text in a Qdrant collection.

Qdrant runs embedded (inside Python, saved under data/index/qdrant) or as a server; the
`qdrant_location` setting decides. The code is the same either way.
"""

import uuid
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from paperpilot.indexing.schema import Chunk


def open_qdrant(location: str) -> QdrantClient:
    """'http(s)://...' is a server, ':memory:' is a throwaway in-memory store, else a folder."""
    if location.startswith(("http://", "https://")):
        return QdrantClient(url=location)
    if location == ":memory:":
        return QdrantClient(location=":memory:")
    Path(location).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=location)


def point_id(chunk_id: str) -> str:
    """Qdrant ids must be integers or UUIDs; derive a stable UUID from the chunk id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def recreate_collection(client: QdrantClient, name: str, dim: int) -> None:
    if client.collection_exists(name):
        client.delete_collection(name)
    # Cosine distance: vectors are compared by direction, not length.
    client.create_collection(
        name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
    )


def upsert_chunks(
    client: QdrantClient,
    name: str,
    chunks: Sequence[Chunk],
    vectors: np.ndarray,
    batch_size: int = 512,
) -> None:
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        client.upsert(
            name,
            points=[
                models.PointStruct(
                    id=point_id(chunk.chunk_id), vector=vector.tolist(), payload=chunk.model_dump()
                )
                for chunk, vector in zip(batch, vectors[start : start + batch_size], strict=True)
            ],
        )


def search_vectors(
    client: QdrantClient, name: str, vector: np.ndarray, limit: int
) -> list[tuple[Chunk, float]]:
    """The `limit` chunks whose vectors are closest to `vector`, with cosine similarities."""
    result = client.query_points(name, query=vector.tolist(), limit=limit, with_payload=True)
    return [(Chunk.model_validate(p.payload), p.score) for p in result.points]


def paper_points(client: QdrantClient, name: str, paper_id: str) -> tuple[list[Chunk], np.ndarray]:
    """Every chunk of one paper with its unit-length vector (rows of the matrix), by payload
    filter. Empty list and a (0, 0) matrix if the paper is not indexed."""
    condition = models.FieldCondition(key="paper_id", match=models.MatchValue(value=paper_id))
    chunks: list[Chunk] = []
    vectors: list[list[float]] = []
    offset = None
    while True:
        points, offset = client.scroll(
            name,
            scroll_filter=models.Filter(must=[condition]),
            limit=1000,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        for p in points:
            chunks.append(Chunk.model_validate(p.payload))
            vectors.append(list(p.vector))  # type: ignore[arg-type]  # one unnamed vector
        if offset is None:
            break
    if not chunks:
        return [], np.zeros((0, 0), dtype=np.float32)
    matrix = np.asarray(vectors, dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True).clip(min=1e-12)  # cosine = dot
    return chunks, matrix


def get_chunks(client: QdrantClient, name: str, chunk_ids: list[str]) -> dict[str, Chunk]:
    points = client.retrieve(name, ids=[point_id(c) for c in chunk_ids], with_payload=True)
    chunks = (Chunk.model_validate(p.payload) for p in points)
    return {chunk.chunk_id: chunk for chunk in chunks}
