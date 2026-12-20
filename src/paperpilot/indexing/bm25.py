"""Keyword search: a BM25 index over the chunks, built with `bm25s` and saved to disk.

Text is lower-cased, English stopwords are removed and words are stemmed ("adapters" and
"adapter" both become "adapt"), so small spelling variants still match.
"""

import json
from pathlib import Path

import bm25s
import Stemmer


class BM25Index:
    def __init__(self, retriever: bm25s.BM25, chunk_ids: list[str]) -> None:
        self._retriever = retriever
        self._chunk_ids = chunk_ids
        self._stemmer = Stemmer.Stemmer("english")

    @classmethod
    def build(cls, chunk_ids: list[str], texts: list[str]) -> "BM25Index":
        stemmer = Stemmer.Stemmer("english")
        tokens = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False)
        retriever = bm25s.BM25()  # Okapi BM25 with the usual k1 = 1.5, b = 0.75
        retriever.index(tokens, show_progress=False)
        return cls(retriever, chunk_ids)

    def save(self, directory: Path) -> None:
        self._retriever.save(str(directory))
        (directory / "chunk_ids.json").write_text(json.dumps(self._chunk_ids))

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        chunk_ids = json.loads((directory / "chunk_ids.json").read_text())
        return cls(bm25s.BM25.load(str(directory)), chunk_ids)

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        """(chunk_id, score) pairs, best first. Chunks with no query word are dropped."""
        tokens = bm25s.tokenize(
            [query], stopwords="en", stemmer=self._stemmer, return_ids=False, show_progress=False
        )
        k = min(limit, len(self._chunk_ids))
        if k == 0:
            return []
        docs, scores = self._retriever.retrieve(tokens, k=k, show_progress=False)
        return [
            (self._chunk_ids[int(doc)], float(score))
            for doc, score in zip(docs[0], scores[0], strict=True)
            if score > 0  # bm25s pads the result list with zero-score chunks
        ]
