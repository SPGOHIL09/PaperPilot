"""The four compare-answers guardrails (Part 4): limits and the pass / FAIL / n/a decision.

One function decides every guardrail from its recorded numbers, so `eval compare-answers`
(`answer_compare.compare_runs`) and the Part 8 release gate (rule R2) cannot disagree. Pure and
light (no model, index or MLflow import), so the gate can use it.
"""

from typing import Literal

MAX_UNSUPPORTED_INCREASE = 0.05  # upper CI of the B - A difference, strict <
MAX_WORDS_RATIO = 1.25
MAX_CITATION_DROP = 0.05
MAX_LATENCY_RATIO = 2.0

GuardrailStatus = Literal["pass", "FAIL", "n/a"]
GUARDRAILS = (
    "unsupported_answer",
    "answer_words_median",
    "citation_rate_answered",
    "latency_p95_s",
)


def guardrail_status(
    name: str, a: float | None, b: float | None, value: float | None
) -> GuardrailStatus:
    """`a` / `b`: the guardrail's A and B numbers; `value`: the unsupported-answer upper CI of
    B - A (only that guardrail reads it). n/a when an input is missing (latency: also when A's
    p95 is 0)."""
    ok: bool | None
    if name == "unsupported_answer":
        ok = None if value is None else value < MAX_UNSUPPORTED_INCREASE
    elif name == "answer_words_median":
        ok = None if a is None or b is None else b <= MAX_WORDS_RATIO * a
    elif name == "citation_rate_answered":
        ok = None if a is None or b is None else b >= a - MAX_CITATION_DROP
    elif name == "latency_p95_s":
        ok = None if not a or b is None else b <= MAX_LATENCY_RATIO * a
    else:
        raise ValueError(f"unknown guardrail {name!r}")
    return "n/a" if ok is None else ("pass" if ok else "FAIL")
