"""The Part 8 release rules: constants and one pure function per rule (no I/O, no git).

Protocol: docs/parts/08-promotion-ci.md, "Protocol (pre-registered)", committed before any
measurement. The thresholds are constants here, not `Settings` and not CLI options, so a config
change cannot move the goalposts; a test checks the R2 limits equal Part 4's `answer_compare`.

Each function reads one evidence document (`Doc`: its path, sha256 and parsed JSON) and returns a
`Check`. A missing document gives status `missing`; numbers are recomputed from the recorded
values, never taken from a recorded status. Inclusive limits (`>=`, `<=`) allow `EPS` for the
4-decimal rounding of the recorded values; strict ones (`<`, `> 0`) do not.

Evidence shapes (Part 8 files under metrics/release/, written by the measurement step):
- R0-R2: the `paperpilot eval compare-answers --out` JSON (A = r1 run, B = r2 run).
- D1: a Part 7 parity JSON (`checks.<id>` with `reference`, `groups.qasper`, `served`).
- D2: `{"back_to_back": [<Part 7 bench JSON> + "load_average": [..]], ...}`, every run in the
  order it was made, errored runs included.
- T0: `{"sweep": {"default" | "2" | "4" | "8": {"threads", "latency_ms": {"p50"}}}}`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from statistics import median
from typing import Any, Literal

Status = Literal["pass", "fail", "n_a", "missing"]
EPS = 1e-9

# ---------- the proposal ----------
BASE_RETRIEVER = "base"
NO_RERANKER = "none"
RERANK_CANDIDATES = 50  # r2 reranks the top-50 base dense candidates

# ---------- R0 / R1: answers on the confirm set ----------
CONFIRM_QUESTIONS = 339
CONFIRM_PAPERS = 126
CONFIRM_CONTEXT = "retrieved"
# `<split>-<set>-<prompt>-k<k>-<mode>`; Part 4 run names only add suffixes for what differs from
# the default run (rag-v1, k5, dense, correct-v2 / faithful-v2 judges, qwen2.5:7b generator), so
# no judge / generator / sample suffix means those defaults were used.
CONFIRM_RUN = "val-confirm-rag-v1-k5-dense"
CONFIRM_CONTEXT_SUFFIXES = ("", "retrieved")  # both contexts (default) or retrieved only
R1_METRIC = "correctness_strict"
R1_MIN_DELTA = 0.03
R1_CI_LOW_ABOVE = 0.0  # strict: the lower bound must be > 0
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 13  # paper-level paired bootstrap; not in the compare-answers JSON (see R1)

# ---------- R2: the Part 4 compare-answers guardrails, unchanged ----------
MAX_UNSUPPORTED_INCREASE = 0.05  # upper CI of B - A, strict <
MAX_WORDS_RATIO = 1.25
MAX_CITATION_DROP = 0.05
MAX_LATENCY_RATIO = 2.0  # the only guardrail that may be n/a

# ---------- container rules ----------
CONTAINER_PROFILE_PREFIX = "docker-"
CONTAINER_DEVICE = "cpu"
CONTAINER_QDRANT = "server"
D1_QUERIES = 868  # all val QASPER questions
D1_MATCH = "same top-5 set"
D1_MIN_MATCH_RATE = 0.97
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
    """A pre-registered proposal: its components and the release it is compared with (A)."""

    compare_with: str
    retriever: str
    reranker: str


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
    """An evidence file: repo-relative path, sha256 and parsed JSON (None if absent/invalid)."""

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
    return make_check(rule, "missing", doc.error or f"{doc.path} not found", limit=limit, doc=doc)


def verdict_of(problems: Sequence[str]) -> Status:
    return "fail" if problems else "pass"


def _pf(ok: bool) -> Status:
    return "pass" if ok else "fail"


def get(data: Any, *keys: str) -> Any:
    """`data[k1][k2]...`, or None as soon as a level is missing or not a mapping."""
    for key in keys:
        if not isinstance(data, Mapping):
            return None
        data = data.get(key)
    return data


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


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
    if entry.get("eligible") is not True:
        problems.append(f"{component.name} is not eligible in the selection")
    if entry.get("model_digest") != component.digest:
        problems.append(f"selection digest {entry.get('model_digest')!r} != {component.digest!r}")
    detail = "; ".join(problems) or f"{component.name} is the eligible winner, same digest"
    return make_check("M1", verdict_of(problems), detail, winner, limit, selection)


def check_m2(component: Component, final: Doc) -> Check:
    """M2: a final test run of the component, same digest, primary CI lower bound > 0."""
    limit = "> 0 (qasper dense recall@5 CI lower bound)"
    if final.data is None:
        return missing("M2", final, limit)
    entry = get(final.data, "rerankers", component.name) or {}
    ci_low = _num(get(entry, "comparison", "qasper", "recall@5", "ci_low"))
    problems = []
    if final.data.get("candidate") != component.name or entry.get("role") != "winner":
        problems.append(f"the final test run is not of {component.name!r} as the winner")
    if entry.get("model_digest") != component.digest:
        problems.append(f"final test digest {entry.get('model_digest')!r} != {component.digest!r}")
    if ci_low is None or ci_low <= 0.0:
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


def check_r0(target: Target, reference: Target | None, cmp: Doc) -> Check:
    """R0: the comparison is A = reference release, B = target, on the confirm set."""
    limit: dict[str, Any] = {
        "questions": CONFIRM_QUESTIONS,
        "papers": CONFIRM_PAPERS,
        "a": None,
        "b": None,
    }
    if reference is not None:
        limit["a"] = reference.release_id
        limit["b"] = target.release_id
    if cmp.data is None:
        return missing("R0", cmp, limit)
    data = cmp.data
    problems = []
    if reference is None:
        problems.append(f"{target.release_id} is not a pre-registered proposal with a release A")
    else:
        for side, rel in (("a", reference), ("b", target)):
            got = (get(data, "retriever", side), get(data, "reranker", side))
            want = (rel.retriever.name, rel.reranker_name)
            if got != want:
                problems.append(f"{side.upper()} ran {got}, {rel.release_id} is {want}")
        names = (_run_dir_name(data.get("run_a")), _run_dir_name(data.get("run_b")))
        allowed = [
            (
                expected_run_name(reference.retriever.name, reference.reranker_name, ctx),
                expected_run_name(target.retriever.name, target.reranker_name, ctx),
            )
            for ctx in CONFIRM_CONTEXT_SUFFIXES
        ]
        if names not in allowed:
            problems.append(f"run names {names} are not the protocol's confirm runs {allowed[0]}")
    if data.get("context") != CONFIRM_CONTEXT:
        problems.append(f"context {data.get('context')!r} is not {CONFIRM_CONTEXT!r}")
    if data.get("questions") != CONFIRM_QUESTIONS:
        problems.append(f"{data.get('questions')} paired questions, not {CONFIRM_QUESTIONS}")
    if data.get("papers") != CONFIRM_PAPERS:
        problems.append(f"{data.get('papers')} papers, not {CONFIRM_PAPERS}")
    detail = "; ".join(problems) or (
        "A and B are the two releases on the same 339 confirm questions, default judges"
    )
    return make_check("R0", verdict_of(problems), detail, data.get("questions"), limit, cmp)


def check_r1(cmp: Doc) -> Check:
    """R1: correctness_strict B - A >= +0.03 and its paper-level bootstrap CI lower bound > 0."""
    limit = {
        "min_delta": R1_MIN_DELTA,
        "ci_low_above": R1_CI_LOW_ABOVE,
        "resamples": BOOTSTRAP_RESAMPLES,
        "seed": BOOTSTRAP_SEED,
    }
    if cmp.data is None:
        return missing("R1", cmp, limit)
    primary = get(cmp.data, "primary", R1_METRIC) or {}
    diff, ci_low = _num(primary.get("diff")), _num(primary.get("ci_low"))
    problems = []
    if cmp.data.get("resamples") != BOOTSTRAP_RESAMPLES:
        problems.append(f"{cmp.data.get('resamples')} resamples, not {BOOTSTRAP_RESAMPLES}")
    if diff is None or diff < R1_MIN_DELTA - EPS:
        problems.append(f"B - A = {diff} < +{R1_MIN_DELTA}")
    if ci_low is None or ci_low <= R1_CI_LOW_ABOVE:
        problems.append(f"CI lower bound {ci_low} is not > {R1_CI_LOW_ABOVE}")
    value = {"diff": diff, "ci_low": ci_low, "ci_high": _num(primary.get("ci_high"))}
    seed_note = f"seed {BOOTSTRAP_SEED} is not recorded in the compare-answers JSON"
    passed = f"B - A {diff} >= +{R1_MIN_DELTA}, CI lower bound {ci_low} > {R1_CI_LOW_ABOVE}"
    detail = "; ".join([*(problems or [passed]), seed_note])
    return make_check("R1", verdict_of(problems), detail, value, limit, cmp)


def _guardrail(name: str, g: Mapping[str, Any]) -> tuple[Status, str]:
    """One compare-answers guardrail recomputed from its recorded A / B / value."""
    a, b, value = _num(g.get("a")), _num(g.get("b")), _num(g.get("value"))
    if name == "unsupported_answer":
        if value is None:
            return "fail", "unsupported-answer upper CI is n/a (not allowed)"
        ok = value < MAX_UNSUPPORTED_INCREASE
        return _pf(ok), f"upper CI {value} vs < {MAX_UNSUPPORTED_INCREASE}"
    if name == "latency_p95_s" and (not a or b is None):
        return "n_a", "latency n/a (a run was cached)"
    if a is None or b is None:
        return "fail", f"{name} is n/a (not allowed)"
    if name == "answer_words_median":
        ok = b <= MAX_WORDS_RATIO * a + EPS
        return _pf(ok), f"median words B {b} vs <= {MAX_WORDS_RATIO}x A {a}"
    if name == "citation_rate_answered":
        ok = b - a >= -MAX_CITATION_DROP - EPS
        return _pf(ok), f"citation B - A {b - a:+.4f} vs >= -0.05"
    ok = b <= MAX_LATENCY_RATIO * a + EPS
    return _pf(ok), f"p95 latency B {b} vs <= {MAX_LATENCY_RATIO}x A {a}"


R2_GUARDRAILS = (
    "unsupported_answer",
    "answer_words_median",
    "citation_rate_answered",
    "latency_p95_s",
)


def check_r2(cmp: Doc) -> Check:
    """R2: every compare-answers guardrail passes; only latency may be n/a."""
    limit = {
        "unsupported_ci_high_below": MAX_UNSUPPORTED_INCREASE,
        "words_ratio_max": MAX_WORDS_RATIO,
        "citation_drop_max": MAX_CITATION_DROP,
        "latency_ratio_max": MAX_LATENCY_RATIO,
    }
    if cmp.data is None:
        return missing("R2", cmp, limit)
    guardrails = cmp.data.get("guardrails") or {}
    value: dict[str, Status] = {}
    notes = []
    for name in R2_GUARDRAILS:
        g = guardrails.get(name)
        one: tuple[Status, str] = ("fail", "not recorded") if g is None else _guardrail(name, g)
        value[name] = one[0]
        notes.append(f"{name} {one[0]}: {one[1]}")
    status: Status = "fail" if "fail" in value.values() else "pass"
    return make_check("R2", status, "; ".join(notes), value, limit, cmp)


# ---------- T0 / D1 / D2 (container) ----------


def choose_threads(p50_ms: Mapping[str, float], threads: Mapping[str, int | None]) -> str:
    """T0: the setting with the lowest p50; any within T0_TIE of it with fewer threads wins
    instead (fewest threads first, then lowest p50). Unknown thread counts sort last."""
    best = min(p50_ms.values())
    close = [s for s, p in p50_ms.items() if p <= best * (1 + T0_TIE) + EPS]

    def key(setting: str) -> tuple[float, float, str]:
        n = threads.get(setting)
        return (float("inf") if n is None else float(n), p50_ms[setting], setting)

    return min(close, key=key)


def check_t0(diag: Doc) -> Check:
    """T0 (report-only): the thread setting for the compose default."""
    limit = {"settings": list(T0_SETTINGS), "tie": T0_TIE}
    if diag.data is None:
        return missing("T0", diag, limit)
    sweep = diag.data.get("sweep") or {}
    p50 = {s: _num(get(sweep, s, "latency_ms", "p50")) for s in T0_SETTINGS}
    absent = [s for s, v in p50.items() if v is None]
    if absent:
        return make_check("T0", "fail", f"sweep lacks p50 for {absent}", None, limit, diag)
    threads = {s: get(sweep, s, "threads") for s in T0_SETTINGS}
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


def parity_check(parity: Mapping[str, Any], reference: str) -> Mapping[str, Any] | None:
    """The parity check of `parity` that compared against `reference` (Part 7 shape)."""
    checks = parity.get("checks") or {}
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
    group = get(check, "groups", "qasper") or {}
    queries, matches = group.get("queries"), _num(group.get("matches"))
    served = _num(get(group, "recall@5", "served"))
    ref = _num(get(group, "recall@5", "reference"))
    rate = round(matches / queries, 4) if matches is not None and queries else None
    diff = round(abs(served - ref), 4) if served is not None and ref is not None else None
    if queries != D1_QUERIES:
        problems.append(f"{queries} QASPER questions, not {D1_QUERIES}")
    if (
        rate is None
        or matches is None
        or queries is None
        or matches < D1_MIN_MATCH_RATE * queries - EPS
    ):
        problems.append(f"top-5 set match rate {rate} < {D1_MIN_MATCH_RATE}")
    if diff is None or diff > D1_MAX_RECALL_DIFF + EPS:
        problems.append(f"|delta recall@5| {diff} > {D1_MAX_RECALL_DIFF}")
    value = {"queries": queries, "match_rate": rate, "abs_recall_diff": diff}
    detail = "; ".join(problems) or f"match rate {rate}, |delta recall@5| {diff}"
    return make_check("D1", verdict_of(problems), detail, value, limit, parity)


def _bench_run(run: Any, target: Target) -> tuple[int | None, float | None, list[str]]:
    """(errors, p95 ms, protocol problems) of one D2 run (a Part 7 bench JSON)."""
    search = get(run, "runs", "search")
    level = get(search, "levels", D2_CONCURRENCY)
    errors = get(level, "errors")
    p95 = _num(get(level, "latency_ms", "p95"))
    served = get(search, "served") or get(run, "served")
    problems = served_problems(served, get(run, "profile"), target)
    for key, want in (("n", D2_QUERIES), ("warmup", D2_WARMUP), ("path", "/v1/search")):
        if get(search, key) != want:
            problems.append(f"{key}={get(search, key)!r}, want {want!r}")
    load = get(run, "load_average")
    if not (isinstance(load, list) and load and all(_num(x) is not None for x in load)):
        problems.append("load average not recorded")
    if p95 is None:
        problems.append("no p95 at concurrency 1")
    return (errors if isinstance(errors, int) else None), p95, problems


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
        errors, p95, run_problems = _bench_run(run, target)
        if errors is None:
            problems.append(f"run {i}: error count not recorded")
        elif errors > 0:
            reruns += 1
            continue
        problems += [f"run {i}: {p}" for p in run_problems]
        if p95 is not None:
            kept.append(p95)
    if reruns > D2_MAX_RERUNS:
        problems.append(f"{reruns} runs with errors, at most {D2_MAX_RERUNS} reruns allowed")
    if len(kept) != D2_RUNS:
        problems.append(f"{len(kept)} runs without errors, need exactly {D2_RUNS}")
    mid = median(kept) if len(kept) == D2_RUNS else None
    if mid is not None and mid > D2_P95_MAX_MS + EPS:
        problems.append(f"median p95 {mid} ms > {D2_P95_MAX_MS} ms")
    value = {"median_p95_ms": mid, "p95_ms": kept, "reruns": reruns}
    detail = "; ".join(problems) or f"median p95 {mid} ms of {kept}"
    return make_check("D2", verdict_of(problems), detail, value, limit, bench)


# ---------- E2 (digest chain) and C1 (CI) ----------


def check_e2(component: Component | None, links: Sequence[tuple[str, str | None]]) -> Check:
    """E2: the release digest equals every recorded digest of the component in the chain
    (selection, final test, the digest the service reported in D1 and each D2 run)."""
    limit = "release = selection = final test = D1 = D2 digest"
    if component is None:
        return make_check("E2", "missing", "no non-baseline component to chain", None, limit)
    absent = [label for label, digest in links if digest is None]
    if absent:
        return make_check("E2", "missing", f"no digest recorded in {absent}", None, limit)
    wrong = [f"{label}={digest}" for label, digest in links if digest != component.digest]
    detail = (
        f"differs from {component.digest}: {wrong}"
        if wrong
        else f"{component.name} digest matches {len(links)} links"
    )
    return make_check("E2", verdict_of(wrong), detail, component.digest, limit)


def check_c1(size_bytes: int, uid: int) -> Check:
    """C1 (CI docker job): image size <= 2.0 GB and a non-root user."""
    problems = []
    if size_bytes > C1_MAX_BYTES:
        problems.append(f"image is {size_bytes / 1e9:.2f} GB > 2.0 GB")
    if uid == 0:
        problems.append("the image runs as root")
    detail = "; ".join(problems) or f"{size_bytes / 1e9:.2f} GB, uid {uid}"
    return make_check("C1", verdict_of(problems), detail, size_bytes, C1_MAX_BYTES)
