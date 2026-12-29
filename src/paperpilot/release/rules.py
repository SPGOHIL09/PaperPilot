"""The Part 8 release rules: constants and one pure function per rule (no I/O, no git).

Protocol: docs/parts/08-promotion-ci.md, "Protocol (pre-registered)", committed before any
measurement. The thresholds are constants here, not `Settings` and not CLI options, so a config
change cannot move the goalposts. R2 uses Part 4's own guardrail decision
(`evaluation.guardrails.guardrail_status`), so the gate and `compare-answers` cannot disagree.

Each function reads one evidence document (`Doc`: its path, sha256 and parsed JSON) and returns a
`Check`. Fail closed: an absent document is `missing`; an unreadable one, a wrong type or a
non-finite number fails. There is no tolerance: comparisons of a recorded value with a limit are
exact, and differences of recorded (4-decimal) values are taken in `Decimal` (D1, T0); D1's rate is
integer arithmetic.

Evidence shapes (Part 8 files under metrics/release/<release id>/, written by the measurement):
- R0-R2: the `paperpilot eval compare-answers --out` JSON (A = r1 run, B = r2 run), with the
  `seed`, `allow_judge_mismatch`, `warnings` and `runs: {a, b}` fields.
- D1: a Part 7 parity JSON (`checks.<id>` with `reference`, `groups.qasper`, `served`).
- D2: `{"back_to_back": [<Part 7 bench JSON> + "load_average": [..]], ...}`, every run in the
  order it was made, errored runs included.
- T0: `{"sweep": {"default" | "2" | "4" | "8": {"threads", "latency_ms": {"p50"}}}}`.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import PurePosixPath
from statistics import median
from typing import Any, Literal

from paperpilot.evaluation.guardrails import (
    GUARDRAILS,
    MAX_CITATION_DROP,
    MAX_LATENCY_RATIO,
    MAX_UNSUPPORTED_INCREASE,
    MAX_WORDS_RATIO,
    guardrail_status,
)

Status = Literal["pass", "fail", "n_a", "missing"]

# ---------- the proposal ----------
BASE_RETRIEVER = "base"
NO_RERANKER = "none"
RERANK_CANDIDATES = 50  # r2 reranks the top-50 base dense candidates
UNPINNED = "@unpinned"  # suffix the service adds to a stock retriever id (weights not pinned)

# ---------- R0 / R1: answers on the confirm set ----------
CONFIRM_SUBSET = "confirm"
CONFIRM_QUESTIONS = 339
CONFIRM_PAPERS = 126
CONFIRM_CONTEXT = "retrieved"
CONFIRM_RUN = "val-confirm-rag-v1-k5-dense"  # the Part 4 run name prefix of a confirm run
CONFIRM_CONTEXT_SUFFIXES = ("", "retrieved")  # both contexts (default) or retrieved only
CONFIRM_PROMPTS = {"rag": "rag-v1", "correct": "correct-v2", "faithful": "faithful-v2"}
CONFIRM_K = 5
CONFIRM_MODE = "dense"
CONFIRM_GENERATOR = "ollama_chat/qwen2.5:7b"
R1_METRIC = "correctness_strict"
R1_MIN_DELTA = 0.03
R1_CI_LOW_ABOVE = 0.0  # strict: the lower bound must be > 0
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 13

# ---------- R2: the Part 4 compare-answers guardrails, unchanged (imported above) ----------
R2_GUARDRAILS = GUARDRAILS
LATENCY = "latency_p95_s"  # the only guardrail that may be n/a (a cached run)

# ---------- container rules ----------
CONTAINER_PROFILE_PREFIX = "docker-"
CONTAINER_DEVICE = "cpu"
CONTAINER_QDRANT = "server"
D1_QUERIES = 868  # all val QASPER questions
D1_MATCH = "same top-5 set"
D1_MIN_MATCH_RATE = 0.97
D1_MIN_MATCH_PERCENT = 97  # the same rate, as integers: 100 * matches >= 97 * queries
D1_MAX_RECALL_DIFF = 0.005
D2_P95_MAX_MS = 1500.0  # the median of the three p95 values
D2_RUNS = 3
D2_MAX_RERUNS = 2  # only runs with errors are rerun
D2_QUERIES = 200  # val QASPER questions 21-220
D2_WARMUP = 20  # questions 1-20
D2_CONCURRENCY = "1"
T0_SETTINGS = ("default", "2", "4", "8")
T0_TIE = 0.05  # within 5% of the lowest p50: take the fewer threads

# ---------- CI rules (checked by the CI docker job, not by the gate) ----------
C1_MAX_BYTES = 2_000_000_000  # 2.0 GB, as the Part 7 CI job measures it (du -sxb / 1e9)

# id -> (blind, blocking). C1 / C3 are CI job checks on the image of that run, not gate checks.
RULES: dict[str, tuple[bool, bool]] = {
    "M1": (False, True),
    "M2": (False, True),
    "R0": (True, True),
    "R1": (True, True),
    "R2": (True, True),
    "T0": (True, False),
    "D1": (True, True),
    "D2": (True, True),
    "C1": (False, True),
    "E1": (False, True),
    "E2": (False, True),
    "E3": (False, True),
    "E4": (False, True),
    "E5": (False, True),
    "E6": (False, True),
}


@dataclass(frozen=True)
class Proposal:
    """A pre-registered proposal: its components, its rerank depth and release A."""

    compare_with: str
    retriever: str
    reranker: str
    rerank_candidates: int = RERANK_CANDIDATES


PROPOSALS: dict[str, Proposal] = {
    "r2": Proposal(compare_with="r1", retriever=BASE_RETRIEVER, reranker="ft-minilm"),
}


@dataclass(frozen=True)
class Component:
    name: str
    digest: str


@dataclass(frozen=True)
class Target:
    """What the gate evaluates: a release id and its components (reranker None = "none")."""

    release_id: str
    retriever: Component
    reranker: Component | None

    @property
    def reranker_name(self) -> str:
        return self.reranker.name if self.reranker else NO_RERANKER


@dataclass(frozen=True)
class Doc:
    """An evidence file: repo-relative path, sha256 and parsed JSON. `data` None and `error`
    None: the file is absent; `error` set: it exists but cannot be used (fails)."""

    path: str
    sha256: str | None = None
    data: Mapping[str, Any] | None = None
    error: str | None = None


@dataclass(frozen=True)
class Check:
    id: str
    blind: bool
    blocking: bool
    value: Any
    limit: Any
    status: Status
    source: str | None
    source_sha256: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_check(
    rule: str,
    status: Status,
    detail: str,
    value: Any = None,
    limit: Any = None,
    doc: Doc | None = None,
) -> Check:
    blind, blocking = RULES[rule]
    return Check(
        id=rule,
        blind=blind,
        blocking=blocking,
        value=value,
        limit=limit,
        status=status,
        source=doc.path if doc else None,
        source_sha256=doc.sha256 if doc else None,
        detail=detail,
    )


def missing(rule: str, doc: Doc, limit: Any = None) -> Check:
    """`missing` for an absent file; `fail` for a file that exists but cannot be used."""
    if doc.error is not None:
        return make_check(rule, "fail", doc.error, limit=limit, doc=doc)
    return make_check(rule, "missing", f"{doc.path} not found", limit=limit, doc=doc)


def verdict_of(problems: Sequence[str]) -> Status:
    return "fail" if problems else "pass"


def get(data: Any, *keys: str) -> Any:
    """`data[k1][k2]...`, or None as soon as a level is missing or not a mapping."""
    for key in keys:
        if not isinstance(data, Mapping):
            return None
        data = data.get(key)
    return data


def num(value: Any) -> float | None:
    """A finite number as float; None for anything else (bool, str, NaN, inf, None)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def integer(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _dec(value: float) -> Decimal:
    """The recorded decimal (shortest repr) of a float, for exact differences and ratios."""
    return Decimal(repr(value))


# ---------- M1 / M2 (known before the protocol) ----------


def check_m1(component: Component, selection: Doc) -> Check:
    """M1: the component is the eligible winner of its Part 6 selection, same digest."""
    limit = "eligible winner of the selection, same digest"
    if selection.data is None:
        return missing("M1", selection, limit)
    winner = selection.data.get("winner")
    entry = get(selection.data, "rerankers", component.name) or {}
    problems = []
    if winner != component.name:
        problems.append(f"the selection winner is {winner!r}, not {component.name!r}")
    if get(entry, "eligible") is not True:
        problems.append(f"{component.name} is not eligible in the selection")
    if get(entry, "model_digest") != component.digest:
        problems.append(f"selection digest {get(entry, 'model_digest')!r} != {component.digest!r}")
    detail = "; ".join(problems) or f"{component.name} is the eligible winner, same digest"
    return make_check("M1", verdict_of(problems), detail, winner, limit, selection)


def check_m2(component: Component, final: Doc) -> Check:
    """M2: one final test run of the component (split test, not reopened), same digest,
    primary (qasper dense recall@5) CI lower bound > 0."""
    limit = "> 0 (qasper dense recall@5 CI lower bound)"
    if final.data is None:
        return missing("M2", final, limit)
    entry = get(final.data, "rerankers", component.name) or {}
    ci_low = num(get(entry, "comparison", "qasper", "recall@5", "ci_low"))
    problems = []
    if final.data.get("split") != "test":
        problems.append(f"split {final.data.get('split')!r} is not 'test'")
    if final.data.get("reopened") is not False:
        problems.append(f"reopened is {final.data.get('reopened')!r}, not false")
    if final.data.get("candidate") != component.name or get(entry, "role") != "winner":
        problems.append(f"the final test run is not of {component.name!r} as the winner")
    if get(entry, "model_digest") != component.digest:
        problems.append(f"final test digest {get(entry, 'model_digest')!r} != {component.digest!r}")
    if ci_low is None or not ci_low > 0.0:
        problems.append(f"CI lower bound {ci_low} is not > 0")
    detail = "; ".join(problems) or f"final test CI lower bound {ci_low} > 0, same digest"
    return make_check("M2", verdict_of(problems), detail, ci_low, limit, final)


# ---------- R0 / R1 / R2 (answers on the confirm set) ----------


def expected_run_name(retriever: str, reranker: str, contexts: str = "") -> str:
    """The Part 4 run name of a confirm-set run with the protocol's settings."""
    parts = [CONFIRM_RUN]
    if contexts:
        parts.append(contexts)
    if retriever != BASE_RETRIEVER:
        parts.append(f"ret_{retriever}")
    if reranker != NO_RERANKER:
        parts.append(f"rr_{reranker}")
    return "-".join(parts)


def _run_dir_name(path: Any) -> str | None:
    return PurePosixPath(path).parent.name if isinstance(path, str) else None


def proposal_problems(
    proposal: Proposal | None, target: Target, evaluated_with: Mapping[str, Any] | None
) -> list[str]:
    """A release in the manifest that claims a proposal id must be that proposal."""
    if proposal is None:
        return []
    problems = []
    if (target.retriever.name, target.reranker_name) != (proposal.retriever, proposal.reranker):
        problems.append(
            f"{target.release_id} names {target.retriever.name} + {target.reranker_name}, the "
            f"proposal is {proposal.retriever} + {proposal.reranker}"
        )
    depth = get(evaluated_with, "rerank_candidates")
    if depth != proposal.rerank_candidates:
        problems.append(
            f"evaluated_with.rerank_candidates {depth!r} != {proposal.rerank_candidates}"
        )
    return problems


def _run_problems(side: str, run: Any, rel: Target) -> list[str]:
    """How one confirm run was made (`runs.<side>` of the compare-answers JSON)."""
    if not isinstance(run, Mapping):
        return [f"run {side.upper()}: how it was made is not recorded"]
    depth = RERANK_CANDIDATES if rel.reranker else None
    want: dict[str, Any] = {
        "subset": CONFIRM_SUBSET,
        "sample": CONFIRM_QUESTIONS,
        "prompt_versions": CONFIRM_PROMPTS,
        "k": CONFIRM_K,
        "search_mode": CONFIRM_MODE,
        "llm_model": CONFIRM_GENERATOR,
        "retriever": rel.retriever.name,
        "reranker": rel.reranker_name,
        "rerank_candidates": depth,
    }
    problems = [
        f"run {side.upper()}: {k}={run.get(k)!r}, want {v!r}"
        for k, v in want.items()
        if run.get(k) != v or isinstance(run.get(k), bool)
    ]
    if not isinstance(run.get("judge_model"), str):
        problems.append(f"run {side.upper()}: judge_model not recorded")
    return problems


def check_r0(
    target: Target, reference: Target | None, cmp: Doc, release_problems: Sequence[str] = ()
) -> Check:
    """R0: A = reference release, B = target, on the 339 confirm questions, same judges, the
    protocol's prompt, k, mode and generator."""
    limit: dict[str, Any] = {
        "questions": CONFIRM_QUESTIONS,
        "papers": CONFIRM_PAPERS,
        "a": reference.release_id if reference else None,
        "b": target.release_id,
    }
    if cmp.data is None:
        return missing("R0", cmp, limit)
    data = cmp.data
    problems = list(release_problems)
    if reference is None:
        problems.append(f"{target.release_id} is not a pre-registered proposal with a release A")
    else:
        for side, rel in (("a", reference), ("b", target)):
            got = (get(data, "retriever", side), get(data, "reranker", side))
            want = (rel.retriever.name, rel.reranker_name)
            if got != want:
                problems.append(f"{side.upper()} ran {got}, {rel.release_id} is {want}")
            problems += _run_problems(side, get(data, "runs", side), rel)
        names = (_run_dir_name(data.get("run_a")), _run_dir_name(data.get("run_b")))
        allowed = {
            (
                expected_run_name(reference.retriever.name, reference.reranker_name, ctx_a),
                expected_run_name(target.retriever.name, target.reranker_name, ctx_b),
            )
            for ctx_a in CONFIRM_CONTEXT_SUFFIXES
            for ctx_b in CONFIRM_CONTEXT_SUFFIXES
        }
        if names not in allowed:
            problems.append(f"run names {names} are not the protocol's confirm runs")
    judges = (get(data, "runs", "a", "judge_model"), get(data, "runs", "b", "judge_model"))
    if judges[0] != judges[1]:
        problems.append(f"judge models differ: A={judges[0]!r}, B={judges[1]!r}")
    if data.get("allow_judge_mismatch") is not False:
        problems.append(f"allow_judge_mismatch is {data.get('allow_judge_mismatch')!r}, not false")
    if data.get("warnings") != []:
        problems.append(f"compare-answers warnings: {data.get('warnings')!r}")
    if data.get("context") != CONFIRM_CONTEXT:
        problems.append(f"context {data.get('context')!r} is not {CONFIRM_CONTEXT!r}")
    if integer(data.get("questions")) != CONFIRM_QUESTIONS:
        problems.append(f"{data.get('questions')} paired questions, not {CONFIRM_QUESTIONS}")
    if integer(data.get("papers")) != CONFIRM_PAPERS:
        problems.append(f"{data.get('papers')} papers, not {CONFIRM_PAPERS}")
    detail = "; ".join(problems) or (
        "A and B are the two releases on the same 339 confirm questions, same judges"
    )
    return make_check("R0", verdict_of(problems), detail, data.get("questions"), limit, cmp)


def check_r1(cmp: Doc) -> Check:
    """R1: correctness_strict B - A >= +0.03 and its paper-level bootstrap CI lower bound > 0,
    on 339 paired questions, 10,000 resamples, seed 13."""
    limit = {
        "min_delta": R1_MIN_DELTA,
        "ci_low_above": R1_CI_LOW_ABOVE,
        "resamples": BOOTSTRAP_RESAMPLES,
        "seed": BOOTSTRAP_SEED,
        "n": CONFIRM_QUESTIONS,
    }
    if cmp.data is None:
        return missing("R1", cmp, limit)
    data = cmp.data
    primary = get(data, "primary", R1_METRIC) or {}
    diff, ci_low = num(get(primary, "diff")), num(get(primary, "ci_low"))
    problems = []
    if integer(data.get("resamples")) != BOOTSTRAP_RESAMPLES:
        problems.append(f"{data.get('resamples')} resamples, not {BOOTSTRAP_RESAMPLES}")
    seeds = (data.get("seed"), get(data, "runs", "a", "seed"), get(data, "runs", "b", "seed"))
    if any(integer(s) != BOOTSTRAP_SEED for s in seeds):
        problems.append(f"seeds (compare, A, B) {seeds}, want {BOOTSTRAP_SEED}")
    if integer(get(primary, "n")) != CONFIRM_QUESTIONS:
        problems.append(f"{get(primary, 'n')} scored pairs, not {CONFIRM_QUESTIONS}")
    if diff is None or not diff >= R1_MIN_DELTA:
        problems.append(f"B - A = {diff} < +{R1_MIN_DELTA}")
    if ci_low is None or not ci_low > R1_CI_LOW_ABOVE:
        problems.append(f"CI lower bound {ci_low} is not > {R1_CI_LOW_ABOVE}")
    value = {"diff": diff, "ci_low": ci_low, "ci_high": num(get(primary, "ci_high"))}
    passed = f"B - A {diff} >= +{R1_MIN_DELTA}, CI lower bound {ci_low} > {R1_CI_LOW_ABOVE}"
    note = "diff is the 4-decimal value compare-answers recorded"
    detail = "; ".join([*(problems or [passed]), note])
    return make_check("R1", verdict_of(problems), detail, value, limit, cmp)


def _cached(run: Any) -> bool:
    """A run whose generations all came from the cache (latency may then be n/a)."""
    return get(run, "cache_only") is True or integer(get(run, "live_calls")) == 0


def check_r2(cmp: Doc) -> Check:
    """R2: every compare-answers guardrail passes, decided by Part 4's own function on the
    recorded numbers and equal to the recorded status; only latency may be n/a, and only when
    one run was cached (cache_only, or no live call)."""
    limit = {
        "unsupported_ci_high_below": MAX_UNSUPPORTED_INCREASE,
        "words_ratio_max": MAX_WORDS_RATIO,
        "citation_drop_max": MAX_CITATION_DROP,
        "latency_ratio_max": MAX_LATENCY_RATIO,
    }
    if cmp.data is None:
        return missing("R2", cmp, limit)
    guardrails = cmp.data.get("guardrails") or {}
    cached = _cached(get(cmp.data, "runs", "a")) or _cached(get(cmp.data, "runs", "b"))
    value: dict[str, Status] = {}
    notes = []
    for name in R2_GUARDRAILS:
        g = guardrails.get(name) if isinstance(guardrails, Mapping) else None
        if not isinstance(g, Mapping):
            value[name] = "fail"
            notes.append(f"{name} fail: not recorded")
            continue
        a, b, v = num(g.get("a")), num(g.get("b")), num(g.get("value"))
        decided = guardrail_status(name, a, b, v if name == "unsupported_answer" else None)
        status: Status = {"pass": "pass", "FAIL": "fail", "n/a": "n_a"}[decided]  # type: ignore[assignment]
        note = f"a={a}, b={b}, value={v} -> {decided}"
        if status == "n_a" and not (name == LATENCY and cached):
            status = "fail"
            note += " (n/a is not allowed here)"
        if g.get("status") != decided:
            status = "fail"
            note += f"; recorded status {g.get('status')!r} differs"
        value[name] = status
        notes.append(f"{name} {status}: {note}")
    overall: Status = "fail" if "fail" in value.values() else "pass"
    return make_check("R2", overall, "; ".join(notes), value, limit, cmp)


# ---------- T0 / D1 / D2 (container) ----------


def choose_threads(p50_ms: Mapping[str, float], threads: Mapping[str, int | None]) -> str:
    """T0: the setting with the lowest p50; any within T0_TIE of it with fewer threads wins
    instead (fewest threads first, then lowest p50). Unknown thread counts sort last."""
    best = min(_dec(p) for p in p50_ms.values())
    band = best * (1 + _dec(T0_TIE))
    close = [s for s, p in p50_ms.items() if _dec(p) <= band]

    def key(setting: str) -> tuple[float, float, str]:
        n = threads.get(setting)
        return (float("inf") if n is None else float(n), p50_ms[setting], setting)

    return min(close, key=key)


def check_t0(diag: Doc) -> Check:
    """T0 (report-only): the thread setting for the compose default."""
    limit = {"settings": list(T0_SETTINGS), "tie": T0_TIE}
    if diag.data is None:
        return missing("T0", diag, limit)
    sweep = diag.data.get("sweep")
    p50 = {s: num(get(sweep, s, "latency_ms", "p50")) for s in T0_SETTINGS}
    absent = [s for s, v in p50.items() if v is None]
    if absent:
        detail = f"incomplete sweep: no finite p50 for {absent}"
        return make_check("T0", "missing", detail, None, limit, diag)
    threads = {s: integer(get(sweep, s, "threads")) for s in T0_SETTINGS}
    choice = choose_threads({s: v for s, v in p50.items() if v is not None}, threads)
    detail = f"report-only: compose default serve_torch_threads = {choice} (p50 ms {p50})"
    return make_check("T0", "pass", detail, choice, limit, diag)


def served_problems(served: Any, profile: Any, target: Target) -> list[str]:
    """The container ran the release config: CPU, Qdrant server, the target's components."""
    want = {
        "device": CONTAINER_DEVICE,
        "qdrant": CONTAINER_QDRANT,
        "retriever": target.retriever.name,
        "reranker": target.reranker_name,
        "reranker_candidates": RERANK_CANDIDATES,
    }
    problems = [
        f"served {k}={get(served, k)!r}, want {v!r}" for k, v in want.items() if get(served, k) != v
    ]
    if not (isinstance(profile, str) and profile.startswith(CONTAINER_PROFILE_PREFIX)):
        problems.append(f"profile {profile!r} is not a container profile")
    return problems


def d1_reference(target: Target) -> str:
    return f"data/rerank/val/{target.retriever.name}/{target.reranker_name}.jsonl"


def parity_check(parity: Any, reference: str) -> Mapping[str, Any] | None:
    """The parity check of `parity` that compared against `reference` (Part 7 shape)."""
    checks = get(parity, "checks")
    if not isinstance(checks, Mapping):
        return None
    found = [
        c for c in checks.values() if isinstance(c, Mapping) and c.get("reference") == reference
    ]
    return found[0] if found else None


def check_d1(target: Target, parity: Doc) -> Check:
    """D1: same top-5 set on >= 97% of all 868 val QASPER questions, |dRecall@5| <= 0.005."""
    limit = {
        "queries": D1_QUERIES,
        "min_match_rate": D1_MIN_MATCH_RATE,
        "max_abs_recall_diff": D1_MAX_RECALL_DIFF,
    }
    if parity.data is None:
        return missing("D1", parity, limit)
    reference = d1_reference(target)
    check = parity_check(parity.data, reference)
    if check is None:
        return make_check("D1", "fail", f"no parity check against {reference}", None, limit, parity)
    problems = served_problems(check.get("served"), parity.data.get("profile"), target)
    if get(check, "rule", "match") != D1_MATCH:
        problems.append(f"match rule {get(check, 'rule', 'match')!r} is not {D1_MATCH!r}")
    group = get(check, "groups", "qasper")
    queries, matches = integer(get(group, "queries")), integer(get(group, "matches"))
    served = num(get(group, "recall@5", "served"))
    ref = num(get(group, "recall@5", "reference"))
    rate = round(matches / queries, 4) if matches is not None and queries else None
    diff = abs(_dec(served) - _dec(ref)) if served is not None and ref is not None else None
    if queries != D1_QUERIES:
        problems.append(f"{get(group, 'queries')} QASPER questions, not {D1_QUERIES}")
    if matches is None or queries is None or not 100 * matches >= D1_MIN_MATCH_PERCENT * queries:
        problems.append(f"top-5 set match rate {rate} < {D1_MIN_MATCH_RATE}")
    if diff is None or not diff <= _dec(D1_MAX_RECALL_DIFF):
        problems.append(f"|delta recall@5| {diff} > {D1_MAX_RECALL_DIFF}")
    diff_value = None if diff is None else float(diff)
    value = {"queries": queries, "match_rate": rate, "abs_recall_diff": diff_value}
    detail = "; ".join(problems) or f"match rate {rate}, |delta recall@5| {diff_value}"
    return make_check("D1", verdict_of(problems), detail, value, limit, parity)


def bench_served(run: Any) -> Any:
    return get(run, "runs", "search", "served") or get(run, "served")


def bench_errors(run: Any) -> int | None:
    errors = integer(get(run, "runs", "search", "levels", D2_CONCURRENCY, "errors"))
    return errors if errors is not None and errors >= 0 else None


def _bench_run(run: Any, target: Target) -> tuple[float | None, list[str]]:
    """(p95 ms, protocol problems) of one D2 run (a Part 7 bench JSON)."""
    search = get(run, "runs", "search")
    p95 = num(get(search, "levels", D2_CONCURRENCY, "latency_ms", "p95"))
    problems = served_problems(bench_served(run), get(run, "profile"), target)
    for key, want in (("n", D2_QUERIES), ("warmup", D2_WARMUP), ("path", "/v1/search")):
        if get(search, key) != want or isinstance(get(search, key), bool):
            problems.append(f"{key}={get(search, key)!r}, want {want!r}")
    load = get(run, "load_average")
    if not (isinstance(load, list) and load and all(num(x) is not None for x in load)):
        problems.append("load average not recorded")
    if p95 is None:
        problems.append("no finite p95 at concurrency 1")
    return p95, problems


def check_d2(target: Target, bench: Doc) -> Check:
    """D2: median of three back-to-back p95 values <= 1,500 ms; at most 2 reruns, errors only."""
    limit = {
        "median_p95_ms_max": D2_P95_MAX_MS,
        "runs": D2_RUNS,
        "max_reruns": D2_MAX_RERUNS,
        "queries": D2_QUERIES,
        "warmup": D2_WARMUP,
    }
    if bench.data is None:
        return missing("D2", bench, limit)
    runs = bench.data.get("back_to_back")
    if not isinstance(runs, list) or not runs:
        return make_check("D2", "fail", "no back_to_back runs recorded", None, limit, bench)
    problems: list[str] = []
    kept: list[float] = []
    reruns = 0
    for i, run in enumerate(runs, start=1):
        errors = bench_errors(run)
        if errors is None:
            problems.append(f"run {i}: error count not recorded")
            continue
        if errors > 0:
            reruns += 1
            continue
        p95, run_problems = _bench_run(run, target)
        problems += [f"run {i}: {p}" for p in run_problems]
        if p95 is not None:
            kept.append(p95)
    if reruns > D2_MAX_RERUNS:
        problems.append(f"{reruns} runs with errors, at most {D2_MAX_RERUNS} reruns allowed")
    if len(kept) != D2_RUNS:
        problems.append(f"{len(kept)} usable runs without errors, need exactly {D2_RUNS}")
    mid = median(kept) if len(kept) == D2_RUNS else None
    if mid is not None and not mid <= D2_P95_MAX_MS:
        problems.append(f"median p95 {mid} ms > {D2_P95_MAX_MS} ms")
    value = {"median_p95_ms": mid, "p95_ms": kept, "reruns": reruns}
    detail = "; ".join(problems) or f"median p95 {mid} ms of {kept}"
    return make_check("D2", verdict_of(problems), detail, value, limit, bench)


# ---------- E2 (digest chain) and C1 (CI) ----------


@dataclass(frozen=True)
class Chain:
    """Digests that must all be equal: to `expected` if set, else to each other."""

    name: str
    expected: str | None
    links: tuple[tuple[str, str | None], ...]


def check_e2(chains: Sequence[Chain], note: str = "") -> Check:
    """E2: every link of every chain records the same digest (release = selection = final
    test = confirm B = served in D1 and D2; chunks equal across confirm A/B, D1 and D2)."""
    limit = "one digest per chain"
    if not chains:
        return make_check("E2", "missing", "no non-baseline component to chain", None, limit)
    absent = [f"{c.name}: {label}" for c in chains for label, d in c.links if d is None]
    wrong = []
    for c in chains:
        digests = {d for _, d in c.links if d is not None}
        want = c.expected if c.expected is not None else next(iter(sorted(digests)), None)
        wrong += [f"{c.name}: {label}={d}" for label, d in c.links if d is not None and d != want]
    value = {c.name: c.expected for c in chains}
    tail = f"; {note}" if note else ""
    if wrong:
        return make_check("E2", "fail", f"digests differ: {wrong}{tail}", value, limit)
    if absent:
        return make_check("E2", "missing", f"no digest recorded in {absent}{tail}", value, limit)
    links = sum(len(c.links) for c in chains)
    return make_check(
        "E2", "pass", f"{len(chains)} chains, {links} links agree{tail}", value, limit
    )


def check_c1(size_bytes: int, uid: int) -> Check:
    """C1 (CI docker job): image size <= 2.0 GB and a non-root user."""
    problems = []
    if size_bytes > C1_MAX_BYTES:
        problems.append(f"image is {size_bytes / 1e9:.2f} GB > 2.0 GB")
    if uid == 0:
        problems.append("the image runs as root")
    detail = "; ".join(problems) or f"{size_bytes / 1e9:.2f} GB, uid {uid}"
    return make_check("C1", verdict_of(problems), detail, size_bytes, C1_MAX_BYTES)
