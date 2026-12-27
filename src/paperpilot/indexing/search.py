"""Hybrid search: dense (Qdrant) and keyword (BM25) results merged with Reciprocal Rank Fusion.

Part 4 (RAG) and Part 7 (the API) call `Retriever.search`; Part 3's metrics compare its modes.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
from qdrant_client import QdrantClient

from paperpilot.indexing.bm25 import BM25Index
from paperpilot.indexing.embed import Encoder
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.store import get_chunks, paper_points, search_vectors

SearchMode = Literal["dense", "bm25", "hybrid"]
PAPER_CACHE = 256  # papers whose vectors `Retriever.search_paper` keeps


@dataclass
class Hit:
    chunk: Chunk
    score: float  # cosine similarity (dense), BM25 score (bm25) or RRF score (hybrid)


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: each list gives an item 1 / (k + rank); the sums decide the order.

    Only ranks are used, so a cosine similarity and a BM25 score (different scales) never have
    to be compared. k = 60 (from the original paper) keeps one top rank from dominating.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


class Retriever:
    def __init__(
        self,
        encoder: Encoder,
        qdrant: QdrantClient,
        collection: str,
        bm25: BM25Index,
        candidates: int = 50,
        rrf_k: int = 60,
    ) -> None:
        self._encoder = encoder
        self._qdrant = qdrant
        self._collection = collection
        self._bm25 = bm25
        self._candidates = candidates  # how many each retriever contributes before fusion
        self._rrf_k = rrf_k
        self._papers: dict[str, tuple[list[Chunk], np.ndarray]] = {}  # search_paper cache

    def search(self, query: str, k: int = 5, mode: SearchMode = "hybrid") -> list[Hit]:
        if mode == "dense":
            return [Hit(c, s) for c, s in self._dense(query, k)]
        if mode == "bm25":
            ranked = self._bm25.search(query, k)
            chunks = get_chunks(self._qdrant, self._collection, [cid for cid, _ in ranked])
            return [Hit(chunks[cid], score) for cid, score in ranked]

        dense = self._dense(query, self._candidates)
        keyword = self._bm25.search(query, self._candidates)
        fused = rrf([[c.chunk_id for c, _ in dense], [cid for cid, _ in keyword]], self._rrf_k)
        top = fused[:k]
        known = {c.chunk_id: c for c, _ in dense}
        missing = [cid for cid, _ in top if cid not in known]  # found by BM25 only
        known |= get_chunks(self._qdrant, self._collection, missing)
        return [Hit(known[cid], score) for cid, score in top]

    def search_paper(self, query: str, paper_id: str, k: int = 5) -> list[Hit]:
        """Dense search within one paper's chunks (cosine similarity, best first).

        Each paper's vectors are fetched once by a payload filter and cached (up to
        PAPER_CACHE papers): a filtered pass over a large embedded collection is slow.
        """
        if paper_id not in self._papers:
            if len(self._papers) >= PAPER_CACHE:
                self._papers.pop(next(iter(self._papers)))  # oldest first
            self._papers[paper_id] = paper_points(self._qdrant, self._collection, paper_id)
        chunks, matrix = self._papers[paper_id]
        if not chunks:
            return []
        scores = matrix @ self._encoder.encode_query(query).astype(np.float32)
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(chunks[i], float(scores[i])) for i in order]

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        """The indexed chunks with these ids; ids not in the index are left out."""
        return get_chunks(self._qdrant, self._collection, chunk_ids)

    def _dense(self, query: str, limit: int) -> list[tuple[Chunk, float]]:
        vector = self._encoder.encode_query(query)
        return search_vectors(self._qdrant, self._collection, vector, limit)
