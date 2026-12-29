"""Part 8 release rules (pure functions) at their boundaries, on fixture evidence."""

import copy
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from paperpilot.evaluation import answer_compare, answer_eval
from paperpilot.release import rules
from paperpilot.release.rules import Component, Doc, Target

FIX = Path(__file__).parent / "fixtures" / "release"
D = "d" * 64
R1 = Target("r1", Component("base", "BAAI/bge-small-en-v1.5"), None)
R2 = Target("r2", Component("base", "BAAI/bge-small-en-v1.5"), Component("ft-minilm", D))


def load(name: str) -> dict[str, Any]:
    return dict(json.loads((FIX / name).read_text()))


def doc(data: dict[str, Any] | None, path: str = "x.json") -> Doc:
    return Doc(path, "f" * 64 if data is not None else None, data)


def cmp(**over: Any) -> dict[str, Any]:
    data = load("confirm_answers.json")
    data.update(over)
    return data


# ---------- constants agree with the protocol and the code they reuse ----------


def test_constants_match_protocol() -> None:
    assert rules.R1_MIN_DELTA == 0.03 and rules.R1_CI_LOW_ABOVE == 0.0
    assert (rules.BOOTSTRAP_RESAMPLES, rules.BOOTSTRAP_SEED) == (10_000, 13)
    assert (rules.CONFIRM_QUESTIONS, rules.CONFIRM_PAPERS) == (339, 126)
    assert (rules.D1_QUERIES, rules.D1_MIN_MATCH_RATE, rules.D1_MAX_RECALL_DIFF) == (
        868,
        0.97,
        0.005,
    )
    assert (rules.D2_P95_MAX_MS, rules.D2_RUNS, rules.D2_MAX_RERUNS) == (1500.0, 3, 2)
    assert (rules.D2_QUERIES, rules.D2_WARMUP) == (200, 20)
    assert rules.T0_SETTINGS == ("default", "2", "4", "8") and rules.T0_TIE == 0.05
    assert rules.C1_MAX_BYTES == 2_000_000_000
    assert rules.RERANK_CANDIDATES == 50
    assert rules.PROPOSALS["r2"] == rules.Proposal("r1", "base", "ft-minilm")
    assert list(rules.PROPOSALS) == ["r2"]
    assert rules.RULES["T0"] == (True, False)  # report-only
    assert all(blocking for rid, (_, blocking) in rules.RULES.items() if rid != "T0")


def test_r2_limits_are_part4_guardrails_unchanged() -> None:
    assert rules.MAX_UNSUPPORTED_INCREASE == answer_compare.MAX_UNSUPPORTED_INCREASE == 0.05
    assert rules.MAX_WORDS_RATIO == answer_compare.MAX_WORDS_RATIO == 1.25
    assert rules.MAX_CITATION_DROP == answer_compare.MAX_CITATION_DROP == 0.05
    assert rules.MAX_LATENCY_RATIO == answer_compare.MAX_LATENCY_RATIO == 2.0
    assert rules.R1_METRIC == answer_compare.PRIMARY
    assert rules.BOOTSTRAP_RESAMPLES == answer_compare.N_RESAMPLES
    source = inspect.getsource(answer_compare.compare_runs)
    assert all(f'"{name}": {{' in source for name in rules.R2_GUARDRAILS)


def test_confirm_run_names_encode_the_protocol_settings() -> None:
    """No suffix = rag-v1, k5, dense, correct-v2 / faithful-v2, qwen2.5:7b (Part 4 defaults)."""
    default = answer_eval.DEFAULT_RUN
    assert default.prompt_version == "rag-v1" and default.k == 5 and default.mode == "dense"
    assert (default.correct_version, default.faithful_version) == ("correct-v2", "faithful-v2")
    assert default.llm_model == "ollama_chat/qwen2.5:7b"
    a = answer_eval.RunConfig(question_set="confirm", sample=None)
    b = answer_eval.RunConfig(question_set="confirm", sample=None, reranker="ft-minilm")
    assert answer_eval.run_name(a) == rules.expected_run_name("base", "none")
    assert answer_eval.run_name(b) == rules.expected_run_name("base", "ft-minilm")
    retrieved = answer_eval.RunConfig(question_set="confirm", sample=None, contexts=("retrieved",))
    assert answer_eval.run_name(retrieved) == rules.expected_run_name("base", "none", "retrieved")
    assert rules.expected_run_name("qtr-hn", "none").endswith("-ret_qtr-hn")


def test_check_dict_and_get() -> None:
    c = rules.make_check("R1", "pass", "ok", 1, 2, doc({}))
    assert c.to_dict()["source_sha256"] == "f" * 64 and c.blind and c.blocking
    assert rules.get({"a": {"b": 1}}, "a", "b") == 1
    assert rules.get({"a": 1}, "a", "b") is None
    assert R1.reranker_name == "none" and R2.reranker_name == "ft-minilm"


# ---------- M1 / M2 ----------


def test_m1() -> None:
    sel = load("reranker_selection.json")
    assert rules.check_m1(R2.reranker, doc(sel)).status == "pass"  # type: ignore[arg-type]
    bad = copy.deepcopy(sel)
    bad["winner"] = "ms-minilm"
    bad["rerankers"]["ft-minilm"]["eligible"] = False
    c = rules.check_m1(Component("ft-minilm", "0" * 64), doc(bad))
    assert c.status == "fail" and "winner" in c.detail and "eligible" in c.detail
    assert "digest" in c.detail
    assert rules.check_m1(Component("ft-minilm", D), doc(None)).status == "missing"


def test_m2() -> None:
    final = load("final_test.json")
    comp = Component("ft-minilm", D)
    assert rules.check_m2(comp, doc(final)).value == 0.26
    final["rerankers"]["ft-minilm"]["comparison"]["qasper"]["recall@5"]["ci_low"] = 0.0
    assert rules.check_m2(comp, doc(final)).status == "fail"
    final["candidate"] = "ms-minilm"
    assert "winner" in rules.check_m2(Component("ft-minilm", "0" * 64), doc(final)).detail
    assert rules.check_m2(comp, doc(None)).status == "missing"


# ---------- R0 ----------


def test_r0_pass_and_contexts_suffix() -> None:
    assert rules.check_r0(R2, R1, doc(cmp())).status == "pass"
    ctx = cmp(
        run_a="data/rag/runs/val-confirm-rag-v1-k5-dense-retrieved/answers.jsonl",
        run_b="data/rag/runs/val-confirm-rag-v1-k5-dense-retrieved-rr_ft-minilm/answers.jsonl",
    )
    assert rules.check_r0(R2, R1, doc(ctx)).status == "pass"


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"reranker": {"a": "none", "b": "none"}}, "B ran"),
        ({"reranker": {"a": "ft-minilm", "b": "none"}}, "A ran"),
        ({"questions": 338}, "338 paired"),
        ({"papers": 125}, "125 papers"),
        ({"context": "oracle"}, "context"),
        (
            {"run_b": "data/rag/runs/val-confirm-rag-v1-k5-dense-correct-v1-rr_ft-minilm/a.jsonl"},
            "run names",
        ),
        ({"run_a": "data/rag/answers_val.jsonl"}, "run names"),
        ({"run_a": None}, "run names"),
    ],
)
def test_r0_rejects_other_pairings(over: dict[str, Any], needle: str) -> None:
    c = rules.check_r0(R2, R1, doc(cmp(**over)))
    assert c.status == "fail" and needle in c.detail


def test_r0_needs_a_reference_and_evidence() -> None:
    c = rules.check_r0(R2, None, doc(cmp()))
    assert c.status == "fail" and "pre-registered" in c.detail
    assert rules.check_r0(R2, R1, doc(None)).status == "missing"


# ---------- R1 ----------


@pytest.mark.parametrize(
    ("diff", "ci_low", "status"),
    [
        (0.03, 0.001, "pass"),  # the bar itself passes
        (0.0299, 0.001, "fail"),
        (0.05, 0.0, "fail"),  # strict: lower bound must be > 0
        (0.05, 0.0001, "pass"),
        (None, 0.01, "fail"),
        (0.05, None, "fail"),
    ],
)
def test_r1_boundaries(diff: float | None, ci_low: float | None, status: str) -> None:
    data = cmp()
    data["primary"]["correctness_strict"].update(diff=diff, ci_low=ci_low)
    c = rules.check_r1(doc(data))
    assert c.status == status
    assert "seed 13" in c.detail and c.limit["seed"] == 13


def test_r1_resamples_and_missing() -> None:
    assert rules.check_r1(doc(cmp(resamples=1000))).status == "fail"
    assert rules.check_r1(doc(None)).status == "missing"


# ---------- R2 ----------


def r2_with(name: str, **fields: Any) -> str:
    data = cmp()
    data["guardrails"][name].update(fields)
    c = rules.check_r2(doc(data))
    assert c.value[name] in ("pass", "fail", "n_a")
    return str(c.value[name]) + "/" + c.status


@pytest.mark.parametrize(
    ("name", "fields", "want"),
    [
        ("unsupported_answer", {"value": 0.0499}, "pass/pass"),
        ("unsupported_answer", {"value": 0.05}, "fail/fail"),  # strict <
        ("unsupported_answer", {"value": None}, "fail/fail"),
        ("answer_words_median", {"a": 40, "b": 50}, "pass/pass"),  # exactly 1.25x
        ("answer_words_median", {"a": 40, "b": 50.5}, "fail/fail"),
        ("answer_words_median", {"a": None}, "fail/fail"),  # n/a not allowed
        ("citation_rate_answered", {"a": 0.9, "b": 0.85}, "pass/pass"),  # drop exactly 0.05
        ("citation_rate_answered", {"a": 0.9, "b": 0.8499}, "fail/fail"),
        ("citation_rate_answered", {"b": None}, "fail/fail"),
        ("latency_p95_s", {"a": 2.0, "b": 4.0}, "pass/pass"),  # exactly 2x
        ("latency_p95_s", {"a": 2.0, "b": 4.01}, "fail/fail"),
        ("latency_p95_s", {"a": None, "b": 4.0}, "n_a/pass"),  # cached run: n/a allowed
        ("latency_p95_s", {"a": 2.0, "b": None}, "n_a/pass"),
    ],
)
def test_r2_guardrail_boundaries(name: str, fields: dict[str, Any], want: str) -> None:
    assert r2_with(name, **fields) == want


def test_r2_recomputes_instead_of_trusting_status_and_needs_all() -> None:
    data = cmp()
    data["guardrails"]["answer_words_median"].update(b=60, status="pass")
    assert rules.check_r2(doc(data)).status == "fail"
    del data["guardrails"]["unsupported_answer"]
    assert "not recorded" in rules.check_r2(doc(data)).detail
    assert rules.check_r2(doc(None)).status == "missing"


# ---------- T0 ----------


def test_t0_choice_and_tie() -> None:
    threads = {"default": 8, "2": 2, "4": 4, "8": 8}
    # 930 is within 5% of 900: the fewer threads (4) win over default and 8
    assert rules.choose_threads({"default": 900, "2": 1000, "4": 930, "8": 905}, threads) == "4"
    # exactly 5% above the best is still within the band
    assert rules.choose_threads({"default": 1000, "2": 1050, "4": 2000, "8": 1000}, threads) == "2"
    # just outside the band: the lowest p50 wins
    assert rules.choose_threads({"default": 1000, "2": 1051, "4": 2000, "8": 1000}, threads) == "8"
    # unknown default thread count sorts after any known count
    assert rules.choose_threads({"default": 900, "8": 900}, {"default": None, "8": 8}) == "8"


def test_t0_check() -> None:
    c = rules.check_t0(doc(load("diag-threads.json")))
    assert (c.status, c.value, c.blocking) == ("pass", "4", False)
    partial = load("diag-threads.json")
    del partial["sweep"]["2"]
    assert rules.check_t0(doc(partial)).status == "fail"
    assert rules.check_t0(doc(None)).status == "missing"


# ---------- D1 ----------


def parity(**group: Any) -> dict[str, Any]:
    data = load("parity-docker-cpu-release.json")
    data["checks"]["P3"]["groups"]["qasper"].update(group)
    return data


@pytest.mark.parametrize(
    ("group", "status"),
    [
        ({"matches": 842}, "pass"),  # 842 / 868 = 0.9700...
        ({"matches": 841}, "fail"),  # 0.9689
        ({"recall@5": {"served": 0.823, "reference": 0.818}}, "pass"),  # |diff| = 0.005
        ({"recall@5": {"served": 0.8231, "reference": 0.818}}, "fail"),
        ({"recall@5": {"served": 0.8129, "reference": 0.818}}, "fail"),
        ({"recall@5": {}}, "fail"),
        ({"queries": 867}, "fail"),
        ({"matches": None}, "fail"),
    ],
)
def test_d1_boundaries(group: dict[str, Any], status: str) -> None:
    assert rules.check_d1(R2, doc(parity(**group))).status == status


def test_d1_config_and_reference() -> None:
    data = parity()
    data["checks"]["P3"]["served"]["device"] = "mps"
    data["checks"]["P3"]["rule"]["match"] = "same top-5 list"
    data["profile"] = "native-cpu"
    c = rules.check_d1(R2, doc(data))
    assert c.status == "fail"
    assert "device" in c.detail and "match rule" in c.detail and "container" in c.detail
    data = parity()
    data["checks"]["P3"]["reference"] = "data/rerank/val/base/ms-minilm.jsonl"
    assert "no parity check" in rules.check_d1(R2, doc(data)).detail
    assert rules.check_d1(R2, doc(None)).status == "missing"
    assert rules.d1_reference(R2) == "data/rerank/val/base/ft-minilm.jsonl"


# ---------- D2 ----------


def bench(p95s: list[float], errors: list[int] | None = None) -> dict[str, Any]:
    data = load("bench-docker-cpu-release.json")
    template = data["back_to_back"][0]
    runs = []
    for i, p95 in enumerate(p95s):
        run = copy.deepcopy(template)
        level = run["runs"]["search"]["levels"]["1"]
        level["latency_ms"]["p95"] = p95
        level["errors"] = (errors or [0] * len(p95s))[i]
        runs.append(run)
    return {"back_to_back": runs}


@pytest.mark.parametrize(
    ("p95s", "errors", "status", "median"),
    [
        ([1400.0, 1450.0, 5000.0], None, "pass", 1450.0),  # one outlier: the median holds
        ([1400.0, 1500.0, 9000.0], None, "pass", 1500.0),  # the limit itself passes
        ([1400.0, 1501.0, 1700.0], None, "fail", 1501.0),
        ([9.0, 1200.0, 1300.0, 1250.0], [3, 0, 0, 0], "pass", 1250.0),  # one rerun
        ([9.0, 9.0, 1200.0, 1300.0, 1250.0], [1, 1, 0, 0, 0], "pass", 1250.0),  # two reruns
        ([9.0, 9.0, 9.0, 1200.0, 1300.0, 1250.0], [1, 1, 1, 0, 0, 0], "fail", 1250.0),
        ([1200.0, 1300.0], None, "fail", None),  # only two runs
        ([1200.0, 1300.0, 1250.0, 1100.0], None, "fail", None),  # four kept runs
    ],
)
def test_d2_median_of_three(
    p95s: list[float], errors: list[int] | None, status: str, median: float | None
) -> None:
    c = rules.check_d2(R2, doc(bench(p95s, errors)))
    assert c.status == status
    assert c.value["median_p95_ms"] == median


def test_d2_protocol_conformance() -> None:
    data = bench([1200.0, 1300.0, 1250.0])
    del data["back_to_back"][0]["load_average"]
    data["back_to_back"][1]["runs"]["search"]["n"] = 199
    data["back_to_back"][2]["runs"]["search"]["levels"]["1"]["latency_ms"].pop("p95")
    c = rules.check_d2(R2, doc(data))
    assert c.status == "fail"
    assert "load average" in c.detail and "n=199" in c.detail and "no p95" in c.detail
    data = bench([1200.0, 1300.0, 1250.0])
    data["back_to_back"][0]["runs"]["search"]["levels"]["1"].pop("errors")
    assert "error count" in rules.check_d2(R2, doc(data)).detail
    assert rules.check_d2(R2, doc({"back_to_back": []})).status == "fail"
    assert rules.check_d2(R2, doc(None)).status == "missing"


# ---------- E2 / C1 ----------


def test_e2_digest_chain() -> None:
    comp = Component("ft-minilm", D)
    assert rules.check_e2(comp, [("release", D), ("D1", D)]).status == "pass"
    c = rules.check_e2(comp, [("release", D), ("D1", "0" * 64)])
    assert c.status == "fail" and "D1=" in c.detail
    assert rules.check_e2(comp, [("release", D), ("D2", None)]).status == "missing"
    assert rules.check_e2(None, []).status == "missing"


@pytest.mark.parametrize(
    ("size", "uid", "status"),
    [(2_000_000_000, 10001, "pass"), (2_000_000_001, 10001, "fail"), (1, 0, "fail")],
)
def test_c1(size: int, uid: int, status: str) -> None:
    assert rules.check_c1(size, uid).status == status
