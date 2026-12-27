"""Two-stage search: the retriever's top candidates, reordered by a cross-encoder.

Only the reranker's score orders the candidates (no fusion with the stage-1 score); ties keep
the stage-1 order. `RerankingSearcher` has the retriever's `search` / `get_chunks`, so the RAG
pipeline and the answer eval take it in place of the retriever.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Hit, SearchMode
from paperpilot.reranking.model import Reranker


class InnerSearcher(Protocol):
    def search(self, query: str, k: int = ..., mode: SearchMode = ...) -> list[Hit]: ...

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]: ...


def rerank_order(scores: Sequence[float] | np.ndarray, stage1_ranks: Sequence[int]) -> list[int]:
    """Indices of the candidates by reranker score (best first), ties by stage-1 rank (lower
    first)."""
    if len(scores) != len(stage1_ranks):
        raise ValueError(f"{len(scores)} scores for {len(stage1_ranks)} candidates")
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), stage1_ranks[i]))


class RerankingSearcher:
    def __init__(self, inner: InnerSearcher, reranker: Reranker, candidates: int = 50) -> None:
        if candidates < 1:
            raise ValueError("candidates must be >= 1")
        self.inner = inner
        self.reranker = reranker
        self.candidates = candidates

    def search(self, query: str, k: int = 5, mode: SearchMode = "dense") -> list[Hit]:
        """The top `k` of the inner searcher's top max(candidates, k), reranked; each hit's
        score is the reranker's."""
        hits = self.inner.search(query, k=max(self.candidates, k), mode=mode)
        if not hits:
            return []
        scores = self.reranker.score(query, [h.chunk for h in hits])
        order = rerank_order(scores, list(range(len(hits))))
        return [Hit(hits[i].chunk, float(scores[i])) for i in order[:k]]

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        return self.inner.get_chunks(chunk_ids)
