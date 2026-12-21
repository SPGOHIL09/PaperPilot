from collections import Counter

import pytest

from paperpilot.evaluation.splits import assign_split, check_disjoint

RATIOS = (0.7, 0.15, 0.15)


def test_assign_split_is_deterministic_and_seeded():
    ids = [f"2401.{i:05d}" for i in range(200)]
    first = [assign_split(p, 13, RATIOS) for p in ids]
    assert first == [assign_split(p, 13, RATIOS) for p in ids]
    assert first != [assign_split(p, 14, RATIOS) for p in ids]


def test_assign_split_stable_when_papers_are_added():
    old = {p: assign_split(p, 13, RATIOS) for p in (f"2401.{i:05d}" for i in range(100))}
    more = [f"2402.{i:05d}" for i in range(100)]
    new = {p: assign_split(p, 13, RATIOS) for p in [*more, *old]}
    assert all(new[p] == s for p, s in old.items())


def test_assign_split_respects_ratios():
    counts = Counter(assign_split(f"id-{i}", 13, RATIOS) for i in range(10_000))
    assert counts["train"] / 10_000 == pytest.approx(0.70, abs=0.02)
    assert counts["val"] / 10_000 == pytest.approx(0.15, abs=0.02)
    assert counts["test"] / 10_000 == pytest.approx(0.15, abs=0.02)


def test_assign_split_extreme_ratios():
    assert {assign_split(f"id-{i}", 1, (0, 0, 1)) for i in range(100)} == {"test"}
    with pytest.raises(ValueError):
        assign_split("x", 1, (0, 0, 0))


def test_check_disjoint():
    check_disjoint({"train": ["a", "b"], "val": ["c"], "test": iter(["d"])})
    with pytest.raises(ValueError, match=r"1 paper\(s\) .*: b \(test/train\)$"):
        check_disjoint({"train": ["a", "b"], "val": ["c"], "test": ["b", "d"]})
