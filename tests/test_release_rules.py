"""Part 8 release rules (pure functions) at their boundaries, on fixture and real evidence."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from paperpilot.evaluation import answer_compare, answer_eval, guardrails
from paperpilot.release import rules
from paperpilot.release.evidence import read_doc
from paperpilot.release.rules import Chain, Component, Doc, Target

REPO = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures" / "release"
D = "d" * 64
REAL_FT_MINILM = "32ca15db9e5a11837697782757fa9af46fa1c270867c018d94c8e66a7beee009"
NAN = float("nan")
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


def real(path: str) -> Doc:
    if not (REPO / path).is_file():
        pytest.skip(f"{path} is not in this checkout")
    return read_doc(REPO, path)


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
    assert round(100 * rules.D1_MIN_MATCH_RATE) == rules.D1_MIN_MATCH_PERCENT
    assert (rules.D2_P95_MAX_MS, rules.D2_RUNS, rules.D2_MAX_RERUNS) == (1500.0, 3, 2)
    assert (rules.D2_QUERIES, rules.D2_WARMUP) == (200, 20)
    assert rules.T0_SETTINGS == ("default", "2", "4", "8") and rules.T0_TIE == 0.05
    assert rules.C1_MAX_BYTES == 2_000_000_000
    assert rules.RERANK_CANDIDATES == 50
    assert rules.PROPOSALS["r2"] == rules.Proposal("r1", "base", "ft-minilm", 50)
    assert list(rules.PROPOSALS) == ["r2"]
    assert rules.RULES["T0"] == (True, False)  # report-only
    assert all(blocking for rid, (_, blocking) in rules.RULES.items() if rid != "T0")
    assert not hasattr(rules, "EPS")  # no tolerance on any limit


def test_r2_uses_part4_guardrails_unchanged() -> None:
    assert guardrails.MAX_UNSUPPORTED_INCREASE == answer_compare.MAX_UNSUPPORTED_INCREASE == 0.05
    assert guardrails.MAX_WORDS_RATIO == answer_compare.MAX_WORDS_RATIO == 1.25
    assert guardrails.MAX_CITATION_DROP == answer_compare.MAX_CITATION_DROP == 0.05
    assert guardrails.MAX_LATENCY_RATIO == answer_compare.MAX_LATENCY_RATIO == 2.0
    assert rules.guardrail_status is answer_compare.guardrail_status  # one decision function
    assert rules.R1_METRIC == answer_compare.PRIMARY
    assert rules.BOOTSTRAP_RESAMPLES == answer_compare.N_RESAMPLES


def test_confirm_settings_are_part4_defaults() -> None:
    default = answer_eval.DEFAULT_RUN
    assert {
        "rag": default.prompt_version,
        "correct": default.correct_version,
        "faithful": default.faithful_version,
    } == rules.CONFIRM_PROMPTS
    assert (default.k, default.mode) == (rules.CONFIRM_K, rules.CONFIRM_MODE)
    assert rules.CONFIRM_GENERATOR == default.llm_model == "ollama_chat/qwen2.5:7b"
    a = answer_eval.RunConfig(question_set="confirm", sample=None)
    b = answer_eval.RunConfig(question_set="confirm", sample=None, reranker="ft-minilm")
    assert answer_eval.run_name(a) == rules.expected_run_name("base", "none")
    assert answer_eval.run_name(b) == rules.expected_run_name("base", "ft-minilm")
    retrieved = answer_eval.RunConfig(question_set="confirm", sample=None, contexts=("retrieved",))
    assert answer_eval.run_name(retrieved) == rules.expected_run_name("base", "none", "retrieved")
    assert rules.expected_run_name("qtr-hn", "none").endswith("-ret_qtr-hn")


def test_check_dict_get_and_numbers() -> None:
    c = rules.make_check("R1", "pass", "ok", 1, 2, doc({}))
    assert c.to_dict()["source_sha256"] == "f" * 64 and c.blind and c.blocking
    assert rules.get({"a": {"b": 1}}, "a", "b") == 1
    assert rules.get({"a": 1}, "a", "b") is None
    assert R1.reranker_name == "none" and R2.reranker_name == "ft-minilm"
    assert [rules.num(x) for x in (1, 0.5, True, "1", NAN, float("inf"), None)] == [
        1.0,
        0.5,
        None,
        None,
        None,
        None,
        None,
    ]
    assert [rules.integer(x) for x in (3, 3.0, True)] == [3, None, None]
    unreadable = rules.missing("D1", Doc("x.json", "f" * 64, None, "x.json is not valid JSON"))
    assert unreadable.status == "fail"  # present but unusable is not "missing"
    assert rules.missing("D1", Doc("x.json")).status == "missing"


# ---------- M1 / M2 ----------


def test_m1() -> None:
    sel = load("reranker_selection.json")
    assert rules.check_m1(Component("ft-minilm", D), doc(sel)).status == "pass"
    bad = copy.deepcopy(sel)
    bad["winner"] = "ms-minilm"
    bad["rerankers"]["ft-minilm"]["eligible"] = False
    c = rules.check_m1(Component("ft-minilm", "0" * 64), doc(bad))
    assert c.status == "fail" and "winner" in c.detail and "eligible" in c.detail
    assert "digest" in c.detail
    assert rules.check_m1(Component("ft-minilm", D), doc(None)).status == "missing"


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        ({"ci_low": 0.0}, "not > 0"),
        ({"ci_low": NAN}, "not > 0"),
        ({"split": "val"}, "split"),
        ({"reopened": True}, "reopened"),
        ({"reopened": None}, "reopened"),
        ({"candidate": "ms-minilm"}, "winner"),
    ],
)
def test_m2(change: dict[str, Any], needle: str) -> None:
    final = load("final_test.json")
    comp = Component("ft-minilm", D)
    assert rules.check_m2(comp, doc(final)).value == 0.26
    if "ci_low" in change:
        final["rerankers"]["ft-minilm"]["comparison"]["qasper"]["recall@5"].update(change)
    else:
        final.update(change)
    c = rules.check_m2(comp, doc(final))
    assert c.status == "fail" and needle in c.detail
    assert rules.check_m2(comp, doc(None)).status == "missing"


# ---------- R0 ----------


@pytest.mark.parametrize(("ctx_a", "ctx_b"), [("", ""), ("", "-retrieved"), ("-retrieved", "")])
def test_r0_pass_with_any_context_pair(ctx_a: str, ctx_b: str) -> None:
    data = cmp(
        run_a=f"data/rag/runs/val-confirm-rag-v1-k5-dense{ctx_a}/answers.jsonl",
        run_b=f"data/rag/runs/val-confirm-rag-v1-k5-dense{ctx_b}-rr_ft-minilm/answers.jsonl",
    )
    assert rules.check_r0(R2, R1, doc(data)).status == "pass"


def run_change(side: str, **fields: Any) -> dict[str, Any]:
    data = cmp()
    data["runs"][side].update(fields)
    return data


@pytest.mark.parametrize(
    ("data", "needle"),
    [
        (cmp(reranker={"a": "none", "b": "none"}), "B ran"),
        (cmp(reranker={"a": "ft-minilm", "b": "ft-minilm"}), "A ran"),
        (cmp(questions=338), "338 paired"),
        (cmp(papers=125), "125 papers"),
        (cmp(context="oracle"), "context"),
        (cmp(run_b="data/rag/runs/val-confirm-rag-v1-k5-dense-correct-v1-rr_ft-minilm/a"), "names"),
        (cmp(run_a="data/rag/answers_val.jsonl"), "run names"),
        (cmp(run_a=None), "run names"),
        (cmp(allow_judge_mismatch=True), "allow_judge_mismatch"),
        (cmp(allow_judge_mismatch=None), "allow_judge_mismatch"),
        (cmp(warnings=["the runs used different generators"]), "warnings"),
        (cmp(warnings=None), "warnings"),
        (cmp(runs={"a": None, "b": None}), "not recorded"),
        (run_change("b", judge_model="groq/x"), "judge models differ"),
        (run_change("a", judge_model=None), "judge_model not recorded"),
        (run_change("a", subset="tune"), "subset"),
        (run_change("b", sample=338), "sample"),
        (run_change("a", prompt_versions={"rag": "rag-v2"}), "prompt_versions"),
        (run_change("b", k=8), "k="),
        (run_change("b", search_mode="hybrid"), "search_mode"),
        (run_change("a", llm_model="groq/llama"), "llm_model"),
        (run_change("b", rerank_candidates=20), "rerank_candidates"),
        (run_change("b", rerank_candidates=None), "rerank_candidates"),
        (run_change("a", rerank_candidates=50), "rerank_candidates"),
        (run_change("b", reranker="ms-minilm"), "reranker="),
    ],
)
def test_r0_rejects_other_comparisons(data: dict[str, Any], needle: str) -> None:
    c = rules.check_r0(R2, R1, doc(data))
    assert c.status == "fail" and needle in c.detail


def test_r0_needs_a_reference_evidence_and_the_proposal() -> None:
    c = rules.check_r0(R2, None, doc(cmp()))
    assert c.status == "fail" and "pre-registered" in c.detail
    assert rules.check_r0(R2, R1, doc(None)).status == "missing"
    c = rules.check_r0(R2, R1, doc(cmp()), ["r2 is not the proposal"])
    assert c.status == "fail" and "not the proposal" in c.detail


def test_proposal_problems() -> None:
    p = rules.PROPOSALS["r2"]
    assert rules.proposal_problems(p, R2, {"rerank_candidates": 50}) == []
    assert rules.proposal_problems(None, R2, None) == []
    assert "rerank_candidates" in rules.proposal_problems(p, R2, {"k": 5})[0]
    wrong = Target("r2", R2.retriever, Component("ms-minilm", D))
    assert "proposal is base + ft-minilm" in rules.proposal_problems(p, wrong, None)[0]


# ---------- R1 ----------


@pytest.mark.parametrize(
    ("diff", "ci_low", "status"),
    [
        (0.03, 0.001, "pass"),  # the bar itself passes (exact, no tolerance)
        (0.0299, 0.001, "fail"),
        (0.05, 0.0, "fail"),  # strict: lower bound must be > 0
        (0.05, 0.0001, "pass"),
        (None, 0.01, "fail"),
        (0.05, None, "fail"),
        (NAN, 0.01, "fail"),
        (0.05, NAN, "fail"),
        ("0.05", 0.01, "fail"),
    ],
)
def test_r1_boundaries(diff: Any, ci_low: Any, status: str) -> None:
    data = cmp()
    data["primary"]["correctness_strict"].update(diff=diff, ci_low=ci_low)
    c = rules.check_r1(doc(data))
    assert c.status == status
    assert "4-decimal" in c.detail and c.limit["seed"] == 13


@pytest.mark.parametrize(
    ("data", "needle"),
    [
        (cmp(resamples=1000), "resamples"),
        (cmp(seed=14), "seeds"),
        (cmp(seed=None), "seeds"),
        (run_change("b", seed=7), "seeds"),
    ],
)
def test_r1_bootstrap_settings(data: dict[str, Any], needle: str) -> None:
    c = rules.check_r1(doc(data))
    assert c.status == "fail" and needle in c.detail


def test_r1_needs_339_pairs_and_evidence() -> None:
    data = cmp()
    data["primary"]["correctness_strict"]["n"] = 330
    assert "330 scored pairs" in rules.check_r1(doc(data)).detail
    assert rules.check_r1(doc(None)).status == "missing"


# ---------- R2 ----------


def r2(name: str, runs: dict[str, Any] | None = None, **fields: Any) -> tuple[str, str]:
    data = cmp()
    data["guardrails"][name].update(fields)
    for side, change in (runs or {}).items():
        data["runs"][side].update(change)
    c = rules.check_r2(doc(data))
    return c.value[name], c.status


@pytest.mark.parametrize(
    ("name", "fields", "want"),
    [
        ("unsupported_answer", {"value": 0.0499, "status": "pass"}, ("pass", "pass")),
        ("unsupported_answer", {"value": 0.05, "status": "FAIL"}, ("fail", "fail")),  # strict <
        ("unsupported_answer", {"value": None, "status": "n/a"}, ("fail", "fail")),
        ("unsupported_answer", {"value": NAN, "status": "pass"}, ("fail", "fail")),
        ("answer_words_median", {"a": 40, "b": 50, "status": "pass"}, ("pass", "pass")),
        ("answer_words_median", {"a": 40, "b": 50.5, "status": "FAIL"}, ("fail", "fail")),
        ("answer_words_median", {"a": None, "status": "n/a"}, ("fail", "fail")),
        ("answer_words_median", {"b": NAN, "status": "pass"}, ("fail", "fail")),
        # 0.5006 -> 0.4506 drops exactly 0.05 in decimals but not in floats: FAIL, as in Part 4
        ("citation_rate_answered", {"a": 0.5006, "b": 0.4506, "status": "FAIL"}, ("fail", "fail")),
        ("citation_rate_answered", {"a": 0.5006, "b": 0.4506, "status": "pass"}, ("fail", "fail")),
        ("citation_rate_answered", {"a": 0.9, "b": 0.8499, "status": "FAIL"}, ("fail", "fail")),
        ("latency_p95_s", {"a": 2.0, "b": 4.0, "status": "pass"}, ("pass", "pass")),  # 2x
        ("latency_p95_s", {"a": 2.0, "b": 4.01, "status": "FAIL"}, ("fail", "fail")),
        ("latency_p95_s", {"a": 2.0, "b": 3.0, "status": "FAIL"}, ("fail", "fail")),  # differs
    ],
)
def test_r2_guardrail_boundaries(name: str, fields: dict[str, Any], want: tuple[str, str]) -> None:
    assert r2(name, **fields) == want


def test_r2_citation_boundary_agrees_with_compare_answers() -> None:
    decided = answer_compare.guardrail_status("citation_rate_answered", 0.5006, 0.4506, None)
    assert decided == "FAIL"
    assert r2("citation_rate_answered", a=0.5006, b=0.4506, status=decided)[0] == "fail"


@pytest.mark.parametrize(
    ("runs", "want"),
    [
        ({"a": {"cache_only": True}}, ("n_a", "pass")),
        ({"b": {"live_calls": 0}}, ("n_a", "pass")),
        ({}, ("fail", "fail")),  # both runs live: n/a is not explained
        ({"a": {"cache_only": None, "live_calls": None}}, ("fail", "fail")),
    ],
)
def test_r2_latency_na_only_for_a_cached_run(runs: dict[str, Any], want: tuple[str, str]) -> None:
    assert r2("latency_p95_s", runs, a=None, b=3.0, status="n/a") == want


def test_r2_needs_every_guardrail() -> None:
    data = cmp()
    del data["guardrails"]["unsupported_answer"]
    c = rules.check_r2(doc(data))
    assert c.status == "fail" and "not recorded" in c.detail
    assert rules.check_r2(doc(cmp(guardrails=None))).status == "fail"
    assert rules.check_r2(doc(None)).status == "missing"


# ---------- T0 ----------


def test_t0_choice_and_tie() -> None:
    threads: dict[str, int | None] = {"default": 8, "2": 2, "4": 4, "8": 8}
    # 930 is within 5% of 900: the fewer threads (4) win over default and 8
    assert rules.choose_threads({"default": 900, "2": 1000, "4": 930, "8": 905}, threads) == "4"
    # exactly 5% above the best is within the band (Decimal: 1000 * 1.05 = 1050 exactly)
    assert rules.choose_threads({"default": 1000, "2": 1050, "4": 2000, "8": 1000}, threads) == "2"
    assert (
        rules.choose_threads({"default": 900.1, "2": 945.105, "4": 2e3, "8": 9e3}, threads) == "2"
    )
    # just outside the band: the lowest p50 wins
    assert rules.choose_threads({"default": 1000, "2": 1051, "4": 2000, "8": 1000}, threads) == "8"
    # unknown default thread count sorts after any known count
    assert rules.choose_threads({"default": 900, "8": 900}, {"default": None, "8": 8}) == "8"


def test_t0_check() -> None:
    c = rules.check_t0(doc(load("diag-threads.json")))
    assert (c.status, c.value, c.blocking) == ("pass", "4", False)
    partial = load("diag-threads.json")
    del partial["sweep"]["2"]
    assert rules.check_t0(doc(partial)).status == "missing"  # an incomplete sweep
    nan = load("diag-threads.json")
    nan["sweep"]["4"]["latency_ms"]["p50"] = NAN
    assert rules.check_t0(doc(nan)).status == "missing"
    assert rules.check_t0(doc(None)).status == "missing"


# ---------- D1 ----------


def parity(**group: Any) -> dict[str, Any]:
    data = load("parity-docker-cpu-release.json")
    data["checks"]["P3"]["groups"]["qasper"].update(group)
    return data


@pytest.mark.parametrize(
    ("group", "status"),
    [
        ({"matches": 842}, "pass"),  # 100 * 842 >= 97 * 868
        ({"matches": 841}, "fail"),
        ({"queries": 868, "matches": 867}, "pass"),
        ({"recall@5": {"served": 0.823, "reference": 0.818}}, "pass"),  # |diff| = 0.005 exactly
        ({"recall@5": {"served": 0.8231, "reference": 0.818}}, "fail"),
        ({"recall@5": {"served": 0.813, "reference": 0.818}}, "pass"),
        ({"recall@5": {"served": 0.8129, "reference": 0.818}}, "fail"),
        ({"recall@5": {"served": NAN, "reference": 0.818}}, "fail"),
        ({"recall@5": {}}, "fail"),
        ({"queries": 867}, "fail"),
        ({"matches": None}, "fail"),
        ({"matches": 860.0}, "fail"),  # not an integer
        ({"matches": NAN}, "fail"),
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
    assert rules.check_d1(R2, doc({"checks": []})).status == "fail"
    assert rules.check_d1(R2, doc(None)).status == "missing"
    assert rules.d1_reference(R2) == "data/rerank/val/base/ft-minilm.jsonl"


# ---------- D2 ----------


def bench(p95s: list[Any], errors: list[Any] | None = None) -> dict[str, Any]:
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
        ([1400.0, 1500.0001, 1700.0], None, "fail", 1500.0001),
        ([9.0, 1200.0, 1300.0, 1250.0], [3, 0, 0, 0], "pass", 1250.0),  # one rerun
        ([9.0, 9.0, 1200.0, 1300.0, 1250.0], [1, 1, 0, 0, 0], "pass", 1250.0),  # two reruns
        ([9.0, 9.0, 9.0, 1200.0, 1300.0, 1250.0], [1, 1, 1, 0, 0, 0], "fail", 1250.0),
        ([1200.0, 1300.0], None, "fail", None),  # only two runs
        ([1200.0, 1300.0, 1250.0, 1100.0], None, "fail", None),  # four kept runs
        ([1200.0, NAN, 1250.0], None, "fail", None),
        ([1200.0, 1300.0, 1250.0], [0, -1, 0], "fail", None),
        ([1200.0, 1300.0, 1250.0], [0, 0.0, 0], "fail", None),
    ],
)
def test_d2_median_of_three(
    p95s: list[Any], errors: list[Any] | None, status: str, median: float | None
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
    assert "load average" in c.detail and "n=199" in c.detail and "no finite p95" in c.detail
    data = bench([1200.0, 1300.0, 1250.0])
    data["back_to_back"][0]["load_average"] = [NAN]
    assert "load average" in rules.check_d2(R2, doc(data)).detail
    data = bench([1200.0, 1300.0, 1250.0])
    data["back_to_back"][0]["runs"]["search"]["levels"]["1"].pop("errors")
    assert "error count" in rules.check_d2(R2, doc(data)).detail
    assert rules.check_d2(R2, doc({"back_to_back": []})).status == "fail"
    assert rules.check_d2(R2, doc(None)).status == "missing"


# ---------- E2 / C1 ----------


def test_e2_digest_chains() -> None:
    ok = Chain("reranker", D, (("release", D), ("D1", D)))
    chunks = Chain("chunks", None, (("A", "c"), ("B", "c")))
    c = rules.check_e2([ok, chunks], "note")
    assert c.status == "pass" and c.detail.endswith("; note") and c.value["reranker"] == D
    c = rules.check_e2([Chain("reranker", D, (("release", D), ("D1", "0" * 64)))])
    assert c.status == "fail" and "D1=" in c.detail
    c = rules.check_e2([Chain("chunks", None, (("A", "c"), ("B", "e")))])
    assert c.status == "fail"
    gap = Chain("reranker", D, (("release", D), ("D2", None)))
    assert rules.check_e2([gap]).status == "missing"
    assert rules.check_e2([gap, Chain("x", D, (("y", "z"),))]).status == "fail"  # fail first
    assert rules.check_e2([]).status == "missing"


@pytest.mark.parametrize(
    ("size", "uid", "status"),
    [(2_000_000_000, 10001, "pass"), (2_000_000_001, 10001, "fail"), (1, 0, "fail")],
)
def test_c1(size: int, uid: int, status: str) -> None:
    assert rules.check_c1(size, uid).status == status


# ---------- the real committed files (skipped if absent) ----------


def test_real_part6_files_pass_m1_m2() -> None:
    comp = Component("ft-minilm", REAL_FT_MINILM)
    assert rules.check_m1(comp, real("metrics/reranker_selection.json")).status == "pass"
    m2 = rules.check_m2(comp, real("metrics/reranker/final_test.json"))
    assert m2.status == "pass" and m2.value == 0.2619


def test_real_part7_parity_fails_only_on_device_and_profile() -> None:
    target = Target("r2", R2.retriever, Component("ft-minilm", REAL_FT_MINILM))
    c = rules.check_d1(target, real("metrics/serving/parity-native-mps-server-rerank.json"))
    assert c.status == "fail"
    assert c.detail.split("; ") == [
        "served device='mps', want 'cpu'",
        "profile 'native-mps-server-rerank' is not a container profile",
    ]
    assert c.value == {"queries": 868, "match_rate": 0.9988, "abs_recall_diff": 0.0}


def test_real_part7_bench_wrapped_three_times_parses() -> None:
    one = real("metrics/serving/bench-native-cpu-server-rerank.json").data
    assert one is not None
    run = dict(one) | {"load_average": [1.0, 1.0, 1.0]}
    target = Target("r2", R2.retriever, Component("ft-minilm", REAL_FT_MINILM))
    c = rules.check_d2(target, doc({"back_to_back": [run, run, run]}))
    assert c.value["median_p95_ms"] == 1018.9061 and c.value["reruns"] == 0
    assert {p.split(": ", 1)[1] for p in c.detail.split("; ")} == {
        "profile 'native-cpu-server-rerank' is not a container profile"
    }


def test_real_part6_answers_fail_r2_like_the_recorded_status() -> None:
    c = rules.check_r2(real("metrics/reranker/answers_val.json"))
    assert c.status == "fail"
    assert c.value == {
        "unsupported_answer": "fail",
        "answer_words_median": "pass",
        "citation_rate_answered": "pass",
        "latency_p95_s": "pass",
    }
    assert "value=0.0725 -> FAIL" in c.detail and "differs" not in c.detail


def test_m2_digest_mismatch() -> None:
    c = rules.check_m2(Component("ft-minilm", "0" * 64), doc(load("final_test.json")))
    assert c.status == "fail" and "final test digest" in c.detail
