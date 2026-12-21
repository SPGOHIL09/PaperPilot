"""Keyword search: a BM25 index over the chunks, built with `bm25s` and saved to disk.

Text is lower-cased, English stopwords are removed and words are stemmed ("adapters" and
"adapter" both become "adapt"), so small spelling variants still match. `tokenize_many` is the
one place these settings live; Part 3's lexical-overlap filter uses it too.
"""

import json
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import bm25s
import Stemmer


@cache
def _stemmer() -> Stemmer.Stemmer:
    return Stemmer.Stemmer("english")


def _tokenize(texts: Sequence[str], return_ids: bool) -> Any:
    return bm25s.tokenize(
        list(texts),
        stopwords="en",
        stemmer=_stemmer(),
        return_ids=return_ids,
        show_progress=False,
    )


def tokenize_many(texts: Sequence[str]) -> list[list[str]]:
    """Content tokens of each text: lower-cased, English stopwords removed, stemmed."""
    if not texts:
        return []
    return [list(tokens) for tokens in _tokenize(texts, return_ids=False)]


class BM25Index:
    def __init__(self, retriever: bm25s.BM25, chunk_ids: list[str]) -> None:
        self._retriever = retriever
        self._chunk_ids = chunk_ids

    @classmethod
    def build(cls, chunk_ids: list[str], texts: list[str]) -> "BM25Index":
        tokens = _tokenize(texts, return_ids=True)  # ids + vocabulary, what bm25s indexes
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
        tokens = tokenize_many([query])
        k = min(limit, len(self._chunk_ids))
        if k == 0:
            return []
        docs, scores = self._retriever.retrieve(tokens, k=k, show_progress=False)
        return [
            (self._chunk_ids[int(doc)], float(score))
            for doc, score in zip(docs[0], scores[0], strict=True)
            if score > 0  # bm25s pads the result list with zero-score chunks
        ]
