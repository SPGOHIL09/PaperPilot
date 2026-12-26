"""Hard-negative selection (Part 5): pick retrieved chunks that are close to the query but are
not false negatives (chunks that also answer it).

Pure and deterministic: candidates are walked in the given rank order and every rejection is
counted under a stable reason key, so the mining stage can report why candidates were dropped.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from paperpilot.config import Settings
from paperpilot.evaluation.align import coverage
from paperpilot.indexing.schema import Chunk

REASONS = (
    "is_positive",
    "adjacent_to_positive",
    "evidence_coverage",
    "contains_short_answer",
    "too_similar",
)
_YES_NO = {"yes", "no"}


@dataclass(frozen=True)
class NegativeRules:
    margin: float = 0.95  # reject when score > margin * positive score
    max_rank: int = 100  # only the top max_rank candidates are considered
    skip_neighbours: int = 1  # chunks within this many positions of a positive are rejected
    answer_max_words: int = 6  # short answers found verbatim in a chunk reject it
    coverage_threshold: float = 0.3  # evidence coverage at or above this rejects a chunk

    @classmethod
    def from_settings(cls, settings: Settings) -> "NegativeRules":
        return cls(
            margin=settings.embedder_hn_margin,
            max_rank=settings.embedder_hn_max_rank,
            skip_neighbours=settings.embedder_hn_skip_neighbours,
            answer_max_words=settings.embedder_hn_answer_max_words,
            coverage_threshold=settings.label_fallback_coverage,
        )


def _position(chunk_id: str) -> tuple[str, int] | None:
    paper_id, sep, pos = chunk_id.rpartition("#")
    if not sep or not pos.isdigit():
        return None
    return paper_id, int(pos)


def _is_adjacent(chunk: Chunk, positives: Sequence[Chunk], skip: int) -> bool:
    here = _position(chunk.chunk_id)
    if here is None:
        return False
    for pos in positives:
        there = _position(pos.chunk_id)
        if there and there[0] == here[0] == chunk.paper_id and abs(there[1] - here[1]) <= skip:
            return True
    return False


def _short_answer(answer: str | None, max_words: int) -> str | None:
    if not answer:
        return None
    text = " ".join(answer.split()).lower()
    if not text or text.strip(".!") in _YES_NO or len(text.split()) > max_words:
        return None
    return text


def select_negatives(
    query_evidence: Sequence[str],
    positive_chunks: Sequence[Chunk],
    candidates: Sequence[tuple[Chunk, float]],
    pos_score: float,
    rules: NegativeRules,
    n: int = 1,
    answer: str | None = None,
) -> tuple[list[Chunk], Counter[str]]:
    """Up to `n` hard negatives from ranked `candidates` ((chunk, score), best first).

    Rules are checked in `REASONS` order and the first failing one is counted. May return fewer
    than `n`; the caller decides on fallbacks.
    """
    positive_ids = {c.chunk_id for c in positive_chunks}
    short = _short_answer(answer, rules.answer_max_words)
    chosen: list[Chunk] = []
    rejected: Counter[str] = Counter()
    for chunk, score in candidates[: rules.max_rank]:
        if len(chosen) >= n:
            break
        if chunk.chunk_id in positive_ids:
            rejected["is_positive"] += 1
        elif _is_adjacent(chunk, positive_chunks, rules.skip_neighbours):
            rejected["adjacent_to_positive"] += 1
        elif any(coverage(ev, chunk.text) >= rules.coverage_threshold for ev in query_evidence):
            rejected["evidence_coverage"] += 1
        elif short is not None and short in " ".join(chunk.text.split()).lower():
            rejected["contains_short_answer"] += 1
        elif score > rules.margin * pos_score:
            rejected["too_similar"] += 1
        else:
            chosen.append(chunk)
    return chosen, rejected
