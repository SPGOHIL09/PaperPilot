"""Map evidence text to chunk ids: which of our chunks contain the sentences that answer a question.

The evidence (QASPER's S2ORC text, or a synthetic question's sentence) and our chunks (ar5iv or
PDF text) are not byte-identical: citations are `BIBREF3` in one and `[3]` in the other, LaTeX
differs, punctuation differs. So both sides are normalized to plain lowercase words and compared
by word 5-grams: an evidence item "is in" a chunk when most of its 5-grams appear there. Evidence
under 5 words must appear as an exact word sequence, and an item found in more than a few chunks
says nothing about where the answer is, so it is dropped as ambiguous.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from paperpilot.evaluation.schema import Question
from paperpilot.indexing.schema import Chunk

NGRAM = 5

_REF = re.compile(r"\b(?:BIB|TAB|FIG|SEC|EQ)REF\d+\b")  # S2ORC placeholders for refs
_LATEX_CMD = re.compile(r"\\[a-zA-Z]+\*?")  # \rightarrow, \mathbf, \cite ...
_WORD = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> list[str]:
    """Lowercase words of `text`, without reference placeholders, LaTeX commands or punctuation."""
    text = _REF.sub(" ", text)
    text = _LATEX_CMD.sub(" ", text)
    return _WORD.findall(text.lower())


def _ngrams(words: list[str], n: int = NGRAM) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


@dataclass(frozen=True)
class PaperChunks:
    """The chunks of one paper with their normalized words and 5-grams, computed once."""

    chunks: list[Chunk]
    joined: list[str]  # " w1 w2 ... " per chunk, for contiguous matches of short evidence
    grams: list[set[tuple[str, ...]]]

    @classmethod
    def build(cls, chunks: Sequence[Chunk]) -> "PaperChunks":
        texts = [normalize(c.text) for c in chunks]
        return cls(list(chunks), [_joined(t) for t in texts], [_ngrams(t) for t in texts])


def _joined(words: list[str]) -> str:
    return " " + " ".join(words) + " "


def coverage(evidence: str, chunk_text: str) -> float:
    """Share of the evidence's word 5-grams found in the chunk (0..1).

    Evidence shorter than 5 words must appear in the chunk as a contiguous word sequence
    (1.0) or not at all (0.0): a word-set match would let "the model" match almost every chunk.
    """
    chunk = normalize(chunk_text)
    return _score(normalize(evidence), _joined(chunk), _ngrams(chunk))


def _score(ev: list[str], chunk_joined: str, chunk_grams: set[tuple[str, ...]]) -> float:
    if not ev:
        return 0.0
    if len(ev) < NGRAM:
        return 1.0 if _joined(ev) in chunk_joined else 0.0
    ev_grams = _ngrams(ev)
    return len(ev_grams & chunk_grams) / len(ev_grams)


def match_evidence(
    question: Question,
    chunks_of_paper: Sequence[Chunk] | PaperChunks,
    min_cov: float,
    fallback_cov: float,
    max_hits: int = 3,
) -> list[list[str] | None]:
    """Per evidence item: its positive chunk ids in chunk order ([] = not found), or None when
    the item is ambiguous (it matches more than `max_hits` chunks).

    For each item: every chunk with coverage >= `min_cov` (a sentence in the overlap of two
    chunks gives both). If none reaches it (e.g. a paragraph split across chunks, or text that
    differs between sources), every chunk with coverage >= `fallback_cov` is kept (a sentence
    split 50/50 across two chunks gives both).
    """
    if isinstance(chunks_of_paper, PaperChunks):
        index = chunks_of_paper
    else:
        index = PaperChunks.build([c for c in chunks_of_paper if c.paper_id == question.paper_id])
    mine = [i for i, c in enumerate(index.chunks) if c.paper_id == question.paper_id]

    results: list[list[str] | None] = []
    for item in question.evidence:
        ev = normalize(item)
        scores = {i: _score(ev, index.joined[i], index.grams[i]) for i in mine}
        hits = [i for i in mine if scores[i] >= min_cov]
        if not hits:
            hits = [i for i in mine if scores[i] > 0 and scores[i] >= fallback_cov]
        if len(hits) > max_hits:
            results.append(None)
        else:
            results.append([index.chunks[i].chunk_id for i in hits])
    return results


def map_evidence(
    question: Question,
    chunks_of_paper: Sequence[Chunk] | PaperChunks,
    min_cov: float,
    fallback_cov: float,
    max_hits: int = 3,
) -> list[str]:
    """Positive chunk ids for `question`, in chunk order; [] when no evidence could be found.

    The union over the question's evidence items of `match_evidence` (ambiguous items count
    as not found). Only chunks of the question's paper are considered.
    """
    found = {
        cid
        for ids in match_evidence(question, chunks_of_paper, min_cov, fallback_cov, max_hits)
        for cid in ids or []
    }
    chunks = chunks_of_paper.chunks if isinstance(chunks_of_paper, PaperChunks) else chunks_of_paper
    return [c.chunk_id for c in chunks if c.chunk_id in found]
