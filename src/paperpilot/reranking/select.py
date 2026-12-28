"""Choosing the reranker on val: the pre-registered ship rule (pure, no I/O).

Protocol: docs/parts/06-reranker.md, "Ship rule" (committed before any reranker touched val).
The thresholds are constants here, not `Settings`, so a config change cannot move the goalposts.

- Every comparison is `base` + reranker against `base` with no reranking (`none`) on the same
  stage-1 candidates, dense, paired by query with a paper-level bootstrap (`training.select.
  compare`, 10k resamples, `settings.eval_seed`).
- Eligible only if all hold: (1) QASPER recall@5 gain >= SHIP_MIN_GAIN and CI lower bound > 0;
  (2) synthetic recall@5 diff >= SYN_GUARD; (3) QASPER mrr@10 diff >= 0; (4) QASPER
  recall_frac@5 diff >= 0; (5) p95 latency <= LATENCY_P95_MAX_S per query at
  LATENCY_CANDIDATES candidates, measured on LATENCY_DEVICE (MPS). Rules 1 to 4 are Part 5's
  (`training.select.eligibility`, same values; a test checks they agree).
- Winner: the highest eligible QASPER recall@5 gain; any eligible reranker within TIE_BAND of it
  wins instead if it is cheaper (earlier in TIE_ORDER). Nothing eligible: a null result, `none`
  stays the default.
"""

from collections.abc import Mapping
from typing import Any

from paperpilot.reranking.configs import GRID
from paperpilot.training import select as part5

SHIP_MIN_GAIN = 0.03
TIE_BAND = 0.01
SYN_GUARD = -0.02
N_RESAMPLES = 10_000
LATENCY_P95_MAX_S = 1.0  # rule 5: seconds per query (reranker scoring only)
LATENCY_CANDIDATES = 50  # rule 5 is measured at this rerank depth
LATENCY_DEVICE = "mps"  # ... and on this device (the Mac the protocol was defined on)
TIE_ORDER = GRID  # cheapest first: ms-minilm < ft-minilm < bge-rr-base
MODES = ("dense",)
_EPS = 1e-9


def compare(
    none_rows: Any, reranked_rows: Any, seed: int, n_resamples: int = N_RESAMPLES
) -> dict[str, Any]:
    """`{"dense": {source: {queries, papers, <metric>: {base, candidate, diff, ci_*}}}}`;
    diff = reranker - none on the same queries."""
    return part5.compare(none_rows, reranked_rows, seed, n_resamples=n_resamples, modes=MODES)


def latency_check(latency: Mapping[str, Any], device: str | None) -> dict[str, Any]:
    """Rule 5 on an eval's `latency` block and recorded `device`: `{p95, max, candidates,
    passed}`. A missing p95, a run at another depth than LATENCY_CANDIDATES or on another
    device than LATENCY_DEVICE fails."""
    p95 = latency.get("p95")
    candidates = latency.get("candidates")
    passed = (
        p95 is not None
        and candidates == LATENCY_CANDIDATES
        and device == LATENCY_DEVICE
        and float(p95) <= LATENCY_P95_MAX_S + _EPS
    )
    return {"p95": p95, "max": LATENCY_P95_MAX_S, "candidates": candidates, "passed": passed}


def eligibility(
    table: Mapping[str, Any], latency: Mapping[str, Any], device: str | None
) -> tuple[bool, list[str]]:
    """(eligible, reasons it is not; empty when eligible): rules 1 to 4, then 5 (latency, on
    the eval's recorded `device`)."""
    _, reasons = part5.eligibility(table)
    check = latency_check(latency, device)
    if not check["passed"]:
        if device != LATENCY_DEVICE:
            reasons.append(
                f"latency measured on {device!r}, not {LATENCY_DEVICE!r} (rule 5 is defined on MPS)"
            )
        p95 = check["p95"]
        if check["candidates"] != LATENCY_CANDIDATES:
            reasons.append(
                f"latency measured at {check['candidates']} candidates, not {LATENCY_CANDIDATES}"
            )
        elif p95 is None or float(p95) > LATENCY_P95_MAX_S + _EPS:
            reasons.append(f"latency p95 {p95} s > {LATENCY_P95_MAX_S} s per query")
    return not reasons, reasons


def choose_winner(results: Mapping[str, Mapping[str, Any]]) -> tuple[str | None, str]:
    """(winner or None, reason). `results[name]` has `modes` (the `compare` table) and
    `eligible`."""
    winner, _ = part5.choose_winner(results, order=TIE_ORDER)
    if winner is None:
        return None, "none stays: no reranker is eligible (null result; see each one's reasons)"
    gains = {
        n: g
        for n, r in results.items()
        if r.get("eligible") and (g := part5.primary_gain(r["modes"])) is not None
    }
    best = max(gains, key=lambda n: gains[n])
    if winner == best:
        return winner, f"highest eligible QASPER dense recall@5 gain ({gains[best]:+.4f})"
    return winner, (
        f"within {TIE_BAND} of the best ({best} {gains[best]:+.4f}) with gain "
        f"{gains[winner]:+.4f}, and cheaper"
    )


def protocol() -> dict[str, Any]:
    return {
        "primary": "qasper dense recall@5 (reranker - none, same candidates)",
        "ship_min_gain": SHIP_MIN_GAIN,
        "tie_band": TIE_BAND,
        "syn_guard": SYN_GUARD,
        "n_resamples": N_RESAMPLES,
        "latency_p95_max_s": LATENCY_P95_MAX_S,
        "latency_candidates": LATENCY_CANDIDATES,
        "tie_order": list(TIE_ORDER),
    }
