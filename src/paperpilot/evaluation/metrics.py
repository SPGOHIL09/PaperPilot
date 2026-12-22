"""Retrieval metrics (Hit/Recall@k, MRR@k, nDCG@k) and paper-level bootstrap confidence intervals.

Each metric scores ONE query: the ranked list of ids the retriever returned and the set of ids
that are relevant ("positives"). Relevance is binary. Averaging over queries is the caller's job.

Several positives per query (e.g. a QASPER answer whose evidence spans two chunks):
- `hit_at_k` is 1.0 if ANY positive is in the top k. Its mean is the hit rate we report as the
  headline "Recall@5" (docs/concepts.md, README).
- `recall_at_k` is the FRACTION of positives found in the top k (2 positives, 1 found -> 0.5).
  With a single positive this is the same as "did a relevant chunk appear in the top k?".
- `mrr_at_k` only looks at the FIRST positive found.
- `ndcg_at_k` gives credit to every positive found, discounted by rank.

Worked examples (docs/concepts.md): ranked `[c7, c42, c3, c9, c1]`
- positives `{c42}`      -> Recall@5 = 1.0, MRR@10 = 0.5, nDCG@10 = 1/log2(3) ~ 0.631
- positives `{c42, c9}`  -> Recall@5 = 1.0, MRR@10 = 0.5,
  nDCG@10 = (1/log2(3) + 1/log2(5)) / (1 + 1/log2(3)) ~ 0.651

Queries are not independent: questions about the same paper share text and difficulty. So the
bootstrap resamples whole papers (groups), not single queries, which gives honest (wider) CIs.
"""

import math
from collections.abc import Collection, Hashable, Sequence

import numpy as np


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")


def hit_at_k(ranked_ids: Sequence[str], positive_ids: Collection[str], k: int) -> float:
    """1.0 if any positive appears in the top k, else 0.0 (also 0.0 if there are no positives)."""
    _check_k(k)
    positives = set(positive_ids)
    return 1.0 if positives.intersection(ranked_ids[:k]) else 0.0


def recall_at_k(ranked_ids: Sequence[str], positive_ids: Collection[str], k: int) -> float:
    """Fraction of the positives that appear in the top k. 0.0 if there are no positives."""
    _check_k(k)
    positives = set(positive_ids)
    if not positives:
        return 0.0
    found = positives.intersection(ranked_ids[:k])
    return len(found) / len(positives)


def mrr_at_k(ranked_ids: Sequence[str], positive_ids: Collection[str], k: int) -> float:
    """1 / rank of the first positive in the top k (ranks start at 1); 0.0 if none is there."""
    _check_k(k)
    positives = set(positive_ids)
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in positives:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], positive_ids: Collection[str], k: int) -> float:
    """Binary-relevance nDCG@k.

    DCG = sum over positives in the top k of 1 / log2(rank + 1). The ideal DCG puts all
    positives first: min(#positives, k) hits at ranks 1, 2, ... A duplicate id in the ranked
    list only earns credit the first time.
    """
    _check_k(k)
    positives = set(positive_ids)
    if not positives:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in positives and doc_id not in seen:
            seen.add(doc_id)
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(positives), k) + 1))
    return dcg / ideal


def _group_indices(groups: Sequence[Hashable], n_values: int) -> list[np.ndarray]:
    if len(groups) != n_values:
        raise ValueError(f"{n_values} values but {len(groups)} groups")
    if n_values == 0:
        raise ValueError("cannot bootstrap an empty list")
    by_group: dict[Hashable, list[int]] = {}
    for i, group in enumerate(groups):
        by_group.setdefault(group, []).append(i)
    return [np.array(idx) for idx in by_group.values()]


def _cluster_bootstrap(
    values: np.ndarray, groups: Sequence[Hashable], n: int, seed: int, alpha: float
) -> tuple[float, float, float]:
    """Mean of `values` and a percentile CI from resampling whole groups with replacement."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    members = _group_indices(groups, len(values))
    sums = np.array([values[idx].sum() for idx in members])
    sizes = np.array([len(idx) for idx in members])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(members), size=(n, len(members)))
    # Each resample's mean is over all queries of the picked papers (papers differ in size).
    means = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), float(low), float(high)


def bootstrap_ci(
    values: Sequence[float],
    groups: Sequence[Hashable],
    n: int = 1000,
    seed: int = 13,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """(mean, low, high): the mean of per-query `values` and its (1 - alpha) bootstrap CI.

    `groups[i]` is the paper of query i; resampling picks whole papers with replacement.
    The same seed gives the same interval.
    """
    return _cluster_bootstrap(np.asarray(values, dtype=float), groups, n, seed, alpha)


def paired_bootstrap_diff(
    values_a: Sequence[float],
    values_b: Sequence[float],
    groups: Sequence[Hashable],
    n: int = 1000,
    seed: int = 13,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """(mean diff, low, high) of system A minus system B, scored on the SAME queries.

    Pairing (resampling the per-query difference) removes the variance shared by both systems
    (some papers are just hard), so it detects smaller real gains than comparing two separate
    CIs. If the interval excludes 0, A and B differ at level alpha.
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"systems scored on different query counts: {len(a)} vs {len(b)}")
    return _cluster_bootstrap(a - b, groups, n, seed, alpha)
