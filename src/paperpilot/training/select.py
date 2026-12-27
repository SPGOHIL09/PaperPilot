"""Choosing the fine-tuned embedder on val: paired comparisons against base (pure, no I/O but
reading rankings files).

Pre-registered protocol (fixed before any fine-tuned model was scored; do not edit after seeing
results, add a new protocol instead):

- Inputs: the per-query val rankings (`data/eval/rankings/val-<name>.jsonl`) of base and of each
  config, paired by query_id. Every difference is candidate - base on the same queries, with a
  95% paired paper-level cluster bootstrap CI (10k resamples, `settings.eval_seed`).
- Primary metric: QASPER recall@5 (hit rate) in `dense` mode. `hybrid` is reported only.
- Guardrails (point differences, dense mode):
  synthetic recall@5 >= SYN_GUARD (-0.02); QASPER mrr@10 >= 0; QASPER recall_frac@5 >= 0.
- Eligible: QASPER dense recall@5 gain >= SHIP_MIN_GAIN (0.03) AND its CI lower bound > 0
  AND every guardrail passes.
- Winner: the eligible config with the highest QASPER dense recall@5 gain; any eligible config
  within TIE_BAND (0.01) of it wins instead if it is simpler (earlier in COMPLEXITY_ORDER).
  No eligible config: no winner, base stays.
- Reference models (e.g. bge-base) are reported, never eligible.
- The test split is never used here: it is scored once, for the winner, by `embedder final`.
"""

import json
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paperpilot.evaluation.metrics import paired_bootstrap_diff
from paperpilot.evaluation.pipeline import METRICS

SHIP_MIN_GAIN = 0.03
TIE_BAND = 0.01
SYN_GUARD = -0.02
N_RESAMPLES = 10_000
PRIMARY_MODE = "dense"
MODES = ("dense", "hybrid")  # dense decides; hybrid is informational
SOURCES = ("qasper", "synthetic")
PRIMARY_SOURCE = "qasper"
PRIMARY_METRIC = "recall@5"
# Simplest first: in-batch only < hard negatives < QASPER-train data < both data sources.
COMPLEXITY_ORDER = ("syn-inb", "syn-hn", "qtr-hn", "mix-hn")
_EPS = 1e-9  # float slack for threshold comparisons on rounded values


def read_rankings(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def pair_rankings(
    base: Sequence[dict[str, Any]], candidate: Sequence[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(base row, candidate row) by query_id; ValueError unless both scored the same queries."""
    by_id = {r["query_id"]: r for r in candidate}
    if set(by_id) != {r["query_id"] for r in base}:
        raise ValueError(
            "the two rankings files cover different queries: rerun both evals on the current "
            "val.jsonl"
        )
    return sorted(((r, by_id[r["query_id"]]) for r in base), key=lambda p: p[0]["query_id"])


def compare(
    base: Sequence[dict[str, Any]],
    candidate: Sequence[dict[str, Any]],
    seed: int,
    n_resamples: int = N_RESAMPLES,
    modes: Sequence[str] = MODES,
) -> dict[str, Any]:
    """`{mode: {source: {queries, papers, <metric>: {base, candidate, diff, ci_low, ci_high}}}}`.

    diff = candidate - base, CI from a paired bootstrap resampling whole papers.
    """
    pairs = pair_rankings(base, candidate)
    out: dict[str, Any] = {}
    for mode in modes:
        by_source: dict[str, Any] = {}
        for source in SOURCES:
            rows = [(b, c) for b, c in pairs if b["source"] == source]
            if not rows:
                continue
            papers = [b["paper_id"] for b, _ in rows]
            entry: dict[str, Any] = {"queries": len(rows), "papers": len(set(papers))}
            for metric in METRICS:
                vb = [float(b["modes"][mode]["scores"][metric]) for b, _ in rows]
                vc = [float(c["modes"][mode]["scores"][metric]) for _, c in rows]
                diff, low, high = paired_bootstrap_diff(vc, vb, papers, n=n_resamples, seed=seed)
                entry[metric] = {
                    "base": round(statistics.fmean(vb), 4),
                    "candidate": round(statistics.fmean(vc), 4),
                    "diff": round(diff, 4),
                    "ci_low": round(low, 4),
                    "ci_high": round(high, 4),
                }
            by_source[source] = entry
        out[mode] = by_source
    return out


def _diff(table: Mapping[str, Any], source: str, metric: str) -> float | None:
    entry = table.get(PRIMARY_MODE, {}).get(source, {}).get(metric)
    return None if entry is None else float(entry["diff"])


GUARDRAILS = (  # (name, source, metric, minimum point diff), dense mode
    ("synthetic_recall@5", "synthetic", "recall@5", SYN_GUARD),
    ("qasper_mrr@10", "qasper", "mrr@10", 0.0),
    ("qasper_recall_frac@5", "qasper", "recall_frac@5", 0.0),
)


def guardrails(table: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each guardrail: `{diff, min, passed}` (a metric with no queries fails)."""
    out: dict[str, dict[str, Any]] = {}
    for name, source, metric, minimum in GUARDRAILS:
        diff = _diff(table, source, metric)
        out[name] = {
            "diff": diff,
            "min": minimum,
            "passed": diff is not None and diff >= minimum - _EPS,
        }
    return out


def eligibility(table: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """(eligible, reasons it is not; empty when eligible)."""
    reasons: list[str] = []
    entry = table.get(PRIMARY_MODE, {}).get(PRIMARY_SOURCE, {}).get(PRIMARY_METRIC)
    if entry is None:
        reasons.append("no QASPER queries")
    else:
        if entry["diff"] < SHIP_MIN_GAIN - _EPS:
            reasons.append(
                f"QASPER dense recall@5 gain {entry['diff']:+.4f} < {SHIP_MIN_GAIN} required"
            )
        if entry["ci_low"] <= 0:
            reasons.append(f"QASPER dense recall@5 CI lower bound {entry['ci_low']:+.4f} <= 0")
    for name, check in guardrails(table).items():
        if not check["passed"]:
            reasons.append(f"guardrail {name}: diff {check['diff']} < {check['min']}")
    return not reasons, reasons


def primary_gain(table: Mapping[str, Any]) -> float | None:
    return _diff(table, PRIMARY_SOURCE, PRIMARY_METRIC)


def choose_winner(
    results: Mapping[str, Mapping[str, Any]], order: Sequence[str] = COMPLEXITY_ORDER
) -> tuple[str | None, str]:
    """(winner or None, reason). `results[name]` has `modes` (the `compare` table), `eligible`
    and optionally `reference` (reference rows never win)."""
    eligible = {
        name: gain
        for name, r in results.items()
        if r.get("eligible") and not r.get("reference")
        and (gain := primary_gain(r["modes"])) is not None
    }  # fmt: skip
    if not eligible:
        return None, "base stays: no config is eligible (see each config's reasons)"
    best = max(eligible, key=lambda n: eligible[n])
    rank = {name: i for i, name in enumerate(order)}
    tied = [n for n, g in eligible.items() if eligible[best] - g <= TIE_BAND + _EPS]
    winner = min(tied, key=lambda n: (rank.get(n, len(rank)), -eligible[n]))
    if winner == best:
        return winner, f"highest eligible QASPER dense recall@5 gain ({eligible[best]:+.4f})"
    return winner, (
        f"within {TIE_BAND} of the best ({best} {eligible[best]:+.4f}) with gain "
        f"{eligible[winner]:+.4f}, and simpler"
    )
