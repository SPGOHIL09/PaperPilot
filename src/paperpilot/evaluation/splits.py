"""Split by paper, not by question: questions about one paper share wording and evidence, so a
paper in both train and test would leak the answer into training.

Each paper's split comes from a hash of its id alone, so it never changes when papers are added
or removed (a random shuffle of the whole list would reshuffle everything).
"""

import hashlib
from collections.abc import Iterable, Mapping

from paperpilot.evaluation.schema import Split

SPLITS: tuple[Split, Split, Split] = ("train", "val", "test")


def assign_split(paper_id: str, seed: int, ratios: tuple[float, float, float]) -> Split:
    """The split of `paper_id`: sha256(f"{seed}:{paper_id}") -> uniform [0, 1) -> bucket.

    `ratios` are (train, val, test) weights; they are normalized, so (7, 1.5, 1.5) works too.
    """
    total = sum(ratios)
    if total <= 0 or any(r < 0 for r in ratios):
        raise ValueError(f"invalid split ratios: {ratios}")
    digest = hashlib.sha256(f"{seed}:{paper_id}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    edge = 0.0
    for split, ratio in zip(SPLITS, ratios, strict=True):
        edge += ratio / total
        if u < edge:
            return split
    return SPLITS[-1]  # float rounding: u just below 1


def check_disjoint(paper_ids_by_split: Mapping[Split, Iterable[str]]) -> None:
    """Raise ValueError if any paper appears in more than one split, naming those papers."""
    seen: dict[str, Split] = {}
    overlaps: dict[str, set[Split]] = {}
    for split, ids in paper_ids_by_split.items():
        for pid in ids:
            first = seen.setdefault(pid, split)
            if first != split:
                overlaps.setdefault(pid, {first}).add(split)
    if overlaps:
        detail = ", ".join(f"{pid} ({'/'.join(sorted(s))})" for pid, s in sorted(overlaps.items()))
        raise ValueError(f"{len(overlaps)} paper(s) in more than one split: {detail}")
