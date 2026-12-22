import math

import pytest

from paperpilot.evaluation.metrics import (
    bootstrap_ci,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap_diff,
    recall_at_k,
)

RANKED = ["c7", "c42", "c3", "c9", "c1"]


def test_concepts_example_single_positive() -> None:
    assert recall_at_k(RANKED, {"c42"}, 5) == 1.0
    assert mrr_at_k(RANKED, {"c42"}, 10) == 0.5
    assert ndcg_at_k(RANKED, {"c42"}, 10) == pytest.approx(1 / math.log2(3))
    assert round(ndcg_at_k(RANKED, {"c42"}, 10), 3) == 0.631


def test_concepts_example_two_positives() -> None:
    assert recall_at_k(RANKED, {"c42", "c9"}, 5) == 1.0
    assert mrr_at_k(RANKED, {"c42", "c9"}, 10) == 0.5
    assert round(ndcg_at_k(RANKED, {"c42", "c9"}, 10), 3) == 0.651


def test_recall_is_fraction_of_positives() -> None:
    assert recall_at_k(RANKED, {"c42", "c9"}, 3) == 0.5  # c9 is at rank 4
    assert recall_at_k(RANKED, {"c42", "zz"}, 5) == 0.5


def test_hit_is_any_positive_in_top_k() -> None:
    # The headline "Recall@5" is this hit rate: one of two positives found is a full hit.
    assert hit_at_k(RANKED, {"c42"}, 5) == 1.0
    assert hit_at_k(RANKED, {"c42", "zz"}, 5) == 1.0
    assert recall_at_k(RANKED, {"c42", "zz"}, 5) == 0.5
    assert hit_at_k(RANKED, {"c9"}, 3) == 0.0  # c9 is at rank 4
    assert hit_at_k(RANKED, set(), 5) == 0.0
    with pytest.raises(ValueError):
        hit_at_k(RANKED, {"c42"}, 0)


def test_no_positive_in_top_k() -> None:
    assert recall_at_k(RANKED, {"c9"}, 3) == 0.0
    assert mrr_at_k(RANKED, {"c9"}, 3) == 0.0
    assert ndcg_at_k(RANKED, {"c9"}, 3) == 0.0
    assert recall_at_k(RANKED, set(), 5) == 0.0
    assert ndcg_at_k([], {"c1"}, 10) == 0.0


def test_perfect_ranking_and_ideal_capped_at_k() -> None:
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 10) == pytest.approx(1.0)
    # 3 positives but k = 2: the ideal has only 2 hits, so 2 hits at the top is perfect.
    assert ndcg_at_k(["a", "b", "c"], {"a", "b", "c"}, 2) == pytest.approx(1.0)
    assert mrr_at_k(["a"], {"a"}, 1) == 1.0


def test_duplicate_ids_count_once() -> None:
    assert ndcg_at_k(["a", "a"], {"a", "b"}, 10) == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_k_must_be_positive() -> None:
    with pytest.raises(ValueError):
        recall_at_k(RANKED, {"c42"}, 0)


VALUES = [1.0, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 0.0, 1.0, 1.0]
GROUPS = ["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p5", "p5", "p6"]


def test_bootstrap_reproducible_and_contains_mean() -> None:
    first = bootstrap_ci(VALUES, GROUPS, n=500, seed=7)
    assert first == bootstrap_ci(VALUES, GROUPS, n=500, seed=7)
    mean, low, high = first
    assert mean == pytest.approx(sum(VALUES) / len(VALUES))
    assert low <= mean <= high
    assert low < high


def test_bootstrap_constant_values() -> None:
    assert bootstrap_ci([0.5] * 4, ["a", "a", "b", "c"]) == pytest.approx((0.5, 0.5, 0.5))


def test_bootstrap_resamples_whole_groups() -> None:
    # One paper with all the hits, one with none: per-paper resampling can only produce
    # means of 0, 0.5 or 1, never e.g. 0.25 as per-query resampling would.
    mean, low, high = bootstrap_ci([1, 1, 0, 0], ["a", "a", "b", "b"], n=2000, seed=1)
    assert mean == 0.5
    assert (low, high) == (0.0, 1.0)


def test_bootstrap_length_mismatch() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 0.0], ["a"])


def test_paired_diff_identical_systems_is_zero() -> None:
    assert paired_bootstrap_diff(VALUES, VALUES, GROUPS) == pytest.approx((0.0, 0.0, 0.0))


def test_paired_diff_detects_consistent_gain() -> None:
    better = [v + 0.2 for v in VALUES]
    mean, low, _ = paired_bootstrap_diff(better, VALUES, GROUPS, seed=3)
    assert mean == pytest.approx(0.2)
    assert low > 0
