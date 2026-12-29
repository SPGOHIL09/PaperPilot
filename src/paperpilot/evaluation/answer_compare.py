"""Compare two answer-eval runs (A = reference, B = candidate) on the questions both answered.

- Primary: B - A on `correctness_strict`, paired per question, 95% CI from a paper-level
  bootstrap (10k resamples). B is better only if the whole interval is above 0.
- Guardrails, so a gain is not bought with worse answers:
  - unsupported answers: upper CI of B - A below +0.05;
  - length: median words of answered rows in B at most 1.25x A's;
  - citations: share of answered rows with a valid citation drops by at most 0.05;
  - latency: p95 of live generation calls in B at most 2x A's (n/a when either run was cached);
  - yes/no accuracy is reported, not gated (it is what a prompt change usually targets).
- Both runs must be judged alike: `check_comparable` reads each run's metrics (`metrics.json` in
  the run dir; `metrics/eval_answers.json` for the default run) and refuses runs whose judge
  model or judge prompt versions differ; a different generator model is only warned about.
  The retriever (Part 5) and reranker (Part 6) of each run are reported, not checked:
  comparing them is the point.
- `dump_blind_pairs` writes the questions whose answers differ with the two answers in random
  order and no run names, for a blind human audit; the key goes to a separate file.
"""

import json
import random
import re
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from paperpilot.config import Settings
from paperpilot.evaluation.answer_eval import DEFAULT_RUN, answers_path, run_dir, run_name
from paperpilot.evaluation.guardrails import (
    MAX_CITATION_DROP,
    MAX_LATENCY_RATIO,
    MAX_UNSUPPORTED_INCREASE,
    MAX_WORDS_RATIO,
    guardrail_status,
)
from paperpilot.evaluation.metrics import paired_bootstrap_diff
from paperpilot.evaluation.pipeline import _p95

PRIMARY = "correctness_strict"
N_RESAMPLES = 10_000


# `<split>-<set>-<prompt>-k<k>-<mode>`, then the suffixes of what differs from DEFAULT_RUN.
_RUN_NAME = re.compile(r"^(.+?-k\d+-(?:dense|bm25|hybrid))((?:-.+)?)$")


def legacy_run_name(name: str) -> str | None:
    """The name a run had when correct-v1 was the default judge (unsuffixed) and correct-v2 was
    suffixed: `...-dense-correct-v1...` -> `...-dense...` and `...-dense...` (no judge suffix)
    -> `...-dense-correct-v2...`. None if `name` does not parse or names another judge version.
    Run directories written before the switch keep their names; this finds them."""
    match = _RUN_NAME.match(name)
    if match is None:
        return None
    head, rest = match.groups()
    if rest == "-correct-v1" or rest.startswith("-correct-v1-"):
        return head + rest.removeprefix("-correct-v1")
    if rest.startswith("-correct-"):
        return None
    return f"{head}-correct-v2{rest}"


def resolve_run(settings: Settings, run: str) -> Path:
    """The answers file of `run`: a file, a run directory, a run name under
    `data/rag/runs/`, or "baseline" for the default run (`data/rag/answers_val.jsonl`). A run
    name not found as is is also looked up under its name from before correct-v2 became the
    default judge (`legacy_run_name`)."""
    path = Path(run)
    if path.is_file():
        return path
    if path.is_dir():
        return path / "answers.jsonl"
    # "baseline-rag-v1-k5-dense": the default run's name before run names had the split.
    if run in ("baseline", run_name(DEFAULT_RUN), "baseline-rag-v1-k5-dense"):
        return answers_path(settings, DEFAULT_RUN.split)
    candidate = run_dir(settings, run) / "answers.jsonl"
    if candidate.exists():
        return candidate
    legacy = legacy_run_name(run)
    if legacy is not None and (run_dir(settings, legacy) / "answers.jsonl").exists():
        return run_dir(settings, legacy) / "answers.jsonl"
    raise FileNotFoundError(f"no answers for run {run!r} (looked for {candidate})")


def metadata_path(settings: Settings, answers_file: Path) -> Path:
    """The metrics JSON written with `answers_file`: `metrics/eval_answers.json` for the default
    run's answers, else `metrics.json` next to the answers."""
    if answers_file.resolve() == answers_path(settings, DEFAULT_RUN.split).resolve():
        return settings.metrics_dir / "eval_answers.json"
    return answers_file.parent / "metrics.json"


def read_metadata(settings: Settings, answers_file: Path) -> dict[str, Any] | None:
    """The run's metrics JSON (its models and prompt versions); None if there is none."""
    path = metadata_path(settings, answers_file)
    if not path.is_file():
        return None
    return cast(dict[str, Any], json.loads(path.read_text()))


def _run_setup(meta: dict[str, Any]) -> dict[str, Any]:
    versions = meta.get("prompt_versions") or {}
    return {
        "judge_model": meta.get("judge_model"),
        "correct_prompt_version": versions.get("correct"),
        "faithful_prompt_version": versions.get("faithful"),
        "llm_model": meta.get("llm_model"),
    }


def run_retriever(meta: dict[str, Any] | None) -> str | None:
    """The retriever a run used; runs from before Part 5 had only the base one. None: unknown
    (no metrics file)."""
    if meta is None:
        return None
    return cast(str, meta.get("retriever", "base"))


def run_reranker(meta: dict[str, Any] | None) -> str | None:
    """The reranker a run used; runs from before Part 6 had none ("none"). None: unknown
    (no metrics file)."""
    if meta is None:
        return None
    return cast(str, meta.get("reranker", "none"))


JUDGE_FIELDS = ("judge_model", "correct_prompt_version", "faithful_prompt_version")
# What `compare-answers --out` records about each run (from its metrics JSON), so the Part 8
# gate can check how both runs were made.
RUN_FIELDS = (
    "subset",
    "sample",
    "seed",
    "llm_model",
    "judge_model",
    "prompt_versions",
    "k",
    "search_mode",
    "retriever",
    "model_digest",
    "reranker",
    "reranker_digest",
    "rerank_candidates",
    "chunks_digest",
    "cache_only",
)


def run_summary(meta: dict[str, Any] | None, context: str) -> dict[str, Any] | None:
    """`RUN_FIELDS` of a run's metrics (None where absent) plus `live_calls`, its live
    generation calls in `context`; None if the run has no metrics file."""
    if meta is None:
        return None
    summary = {name: meta.get(name) for name in RUN_FIELDS}
    latency = (meta.get("latency") or {}).get(context) or {}
    summary["live_calls"] = latency.get("live_calls")
    return summary


def check_comparable(
    meta_a: dict[str, Any] | None, meta_b: dict[str, Any] | None, allow_mismatch: bool = False
) -> list[str]:
    """Warnings about comparing runs A and B. Raises ValueError if they were judged differently
    (judge model, correctness or faithfulness prompt), unless `allow_mismatch`: their scores
    are then not comparable. A missing metrics file or a different generator is a warning."""
    if meta_a is None or meta_b is None:
        sides = " and ".join(side for side, m in (("A", meta_a), ("B", meta_b)) if m is None)
        return [f"run {sides}: no metrics file, cannot check that both runs used the same judge"]
    a, b = _run_setup(meta_a), _run_setup(meta_b)
    judged = [f"{f}: A={a[f]!r}, B={b[f]!r}" for f in JUDGE_FIELDS if a[f] != b[f]]
    warnings = []
    if judged:
        message = "the runs were judged differently (" + "; ".join(judged) + ")"
        if not allow_mismatch:
            raise ValueError(f"{message}: rerun one of them with the other's judge settings")
        warnings.append(f"{message}: score differences mix judge and answer changes")
    if a["llm_model"] != b["llm_model"]:
        warnings.append(
            f"the runs used different generators (llm_model: A={a['llm_model']!r}, "
            f"B={b['llm_model']!r})"
        )
    return warnings


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _ctx(row: dict[str, Any], context: str) -> dict[str, Any]:
    ctx = row["contexts"].get(context)
    if ctx is None:
        raise ValueError(f"{row['query_id']} has no {context!r} context")
    return cast(dict[str, Any], ctx)


def _score(row: dict[str, Any], context: str, name: str) -> float | None:
    value = _ctx(row, context)["scores"].get(name)
    return None if value is None else float(value)


def pair_rows(
    rows_a: Sequence[dict[str, Any]], rows_b: Sequence[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(A row, B row) for each question in both runs, by query_id."""
    by_id = {r["query_id"]: r for r in rows_b}
    pairs = [(r, by_id[r["query_id"]]) for r in rows_a if r["query_id"] in by_id]
    if not pairs:
        raise ValueError("the two runs have no question in common")
    return sorted(pairs, key=lambda p: p[0]["query_id"])


def _paired_diff(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    context: str,
    name: str,
    seed: int,
    n_resamples: int,
) -> dict[str, Any]:
    """Means of A and B and the B - A difference with its CI, on rows both scored."""
    scored = [
        (a, b, va, vb)
        for a, b in pairs
        if (va := _score(a, context, name)) is not None
        and (vb := _score(b, context, name)) is not None
    ]
    if not scored:
        return {"n": 0, "a": None, "b": None, "diff": None, "ci_low": None, "ci_high": None}
    values_a = [s[2] for s in scored]
    values_b = [s[3] for s in scored]
    mean, low, high = paired_bootstrap_diff(
        values_b, values_a, [s[0]["paper_id"] for s in scored], n=n_resamples, seed=seed
    )
    return {
        "n": len(scored),
        "a": round(statistics.fmean(values_a), 4),
        "b": round(statistics.fmean(values_b), 4),
        "diff": round(mean, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
    }


def _values(rows: Sequence[dict[str, Any]], context: str, name: str) -> list[float]:
    return [v for r in rows if (v := _score(r, context, name)) is not None]


def _latencies(rows: Sequence[dict[str, Any]], context: str) -> list[float]:
    return [v for r in rows if (v := _ctx(r, context).get("latency_s")) is not None]


def _mean(values: Sequence[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def compare_runs(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    context: str = "retrieved",
    seed: int = 13,
    n_resamples: int = N_RESAMPLES,
) -> dict[str, Any]:
    """Primary metric difference and guardrails of B against A; see the module docstring."""
    pairs = pair_rows(rows_a, rows_b)
    side_a = [a for a, _ in pairs]
    side_b = [b for _, b in pairs]
    papers = {a["paper_id"] for a in side_a}
    primary = _paired_diff(pairs, context, PRIMARY, seed, n_resamples)
    secondary = {
        name: _paired_diff(pairs, context, name, seed, n_resamples)
        for name in ("correctness", "abstained", "token_f1", "faithfulness")
    }

    unsupported = _paired_diff(pairs, context, "unsupported_answer", seed, n_resamples)
    words_a = _values(side_a, context, "answer_words")
    words_b = _values(side_b, context, "answer_words")
    median_a = statistics.median(words_a) if words_a else None
    median_b = statistics.median(words_b) if words_b else None
    cite_a = _mean(_values(side_a, context, "has_citation"))
    cite_b = _mean(_values(side_b, context, "has_citation"))
    p95_a = _p95(_latencies(side_a, context))
    p95_b = _p95(_latencies(side_b, context))

    words_ratio = round(median_b / median_a, 4) if median_a and median_b is not None else None
    cite_diff = None if cite_a is None or cite_b is None else round(cite_b - cite_a, 4)
    latency_ratio = round(p95_b / p95_a, 4) if p95_a and p95_b is not None else None
    # (a, b, value, rule); the status comes from guardrails.guardrail_status (shared with Part 8)
    recorded: dict[str, tuple[Any, Any, Any, str]] = {
        "unsupported_answer": (
            unsupported["a"],
            unsupported["b"],
            unsupported["ci_high"],
            f"upper CI of B - A < +{MAX_UNSUPPORTED_INCREASE}",
        ),
        "answer_words_median": (
            median_a,
            median_b,
            words_ratio,
            f"B <= {MAX_WORDS_RATIO}x A (answered rows)",
        ),
        "citation_rate_answered": (cite_a, cite_b, cite_diff, f"B - A >= -{MAX_CITATION_DROP}"),
        "latency_p95_s": (
            p95_a,
            p95_b,
            latency_ratio,
            f"B <= {MAX_LATENCY_RATIO}x A (live calls only)",
        ),
    }
    guardrails: dict[str, dict[str, Any]] = {
        name: {
            "a": a,
            "b": b,
            "value": value,
            "rule": rule,
            "status": guardrail_status(name, a, b, value if name == "unsupported_answer" else None),
        }
        for name, (a, b, value, rule) in recorded.items()
    }
    yes_no = {
        name: {
            "n_a": len(va := _values(side_a, context, name)),
            "a": _mean(va),
            "n_b": len(vb := _values(side_b, context, name)),
            "b": _mean(vb),
        }
        for name in ("yes_no", "yes_no_opens", "yes_no_accuracy")
    }
    return {
        "context": context,
        "questions": len(pairs),
        "papers": len(papers),
        "resamples": n_resamples,
        "primary": {PRIMARY: primary},
        "secondary": secondary,
        "guardrails": guardrails,
        "guardrails_passed": all(g["status"] != "FAIL" for g in guardrails.values()),
        "yes_no": yes_no,
    }


def dump_blind_pairs(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    out: Path,
    context: str = "retrieved",
    seed: int = 13,
) -> tuple[int, Path]:
    """Write the questions whose two answers differ to `out` (JSONL), each with `answer_1` and
    `answer_2` in random order and no run names; the key (which one is A) goes to
    `<out>.key.json`. Returns (pairs written, key path)."""
    rng = random.Random(seed)
    differing = []
    for a, b in pair_rows(rows_a, rows_b):
        ans_a, ans_b = _ctx(a, context).get("answer"), _ctx(b, context).get("answer")
        if ans_a is None or ans_b is None or ans_a.strip() == ans_b.strip():
            continue
        differing.append((a, ans_a, ans_b))
    rng.shuffle(differing)
    items: list[dict[str, Any]] = []
    key: dict[str, Any] = {}
    for i, (row, ans_a, ans_b) in enumerate(differing, start=1):
        a_first = rng.random() < 0.5
        first, second = (ans_a, ans_b) if a_first else (ans_b, ans_a)
        item = f"pair-{i:04d}"
        items.append(
            {
                "item": item,
                "query": row["query"],
                "reference": row["reference"],
                "answer_1": first,
                "answer_2": second,
            }
        )
        key[item] = {"query_id": row["query_id"], "answer_1": "A" if a_first else "B"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(item) + "\n" for item in items))
    key_path = out.with_name(out.name + ".key.json")
    key_path.write_text(json.dumps(key, indent=2) + "\n")
    return len(items), key_path
