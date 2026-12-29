"""Comparing two answer-eval runs: paired difference, guardrails and the blind dump."""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.config import Settings
from paperpilot.evaluation import answer_compare


def row(i: int, strict: float, answer: str, **scores: Any) -> dict[str, Any]:
    latency = scores.pop("latency_s", 1.0)
    base = {
        "correctness_strict": strict,
        "unsupported_answer": 0.0,
        "answer_words": 10.0,
        "has_citation": 1.0,
        "yes_no": None,
        "yes_no_opens": None,
        "yes_no_accuracy": None,
    }
    return {
        "query_id": f"qasper:{i:03d}",
        "paper_id": f"P{i % 10}",
        "query": f"question {i}",
        "reference": f"reference {i}",
        "contexts": {
            "retrieved": {
                "status": "ok",
                "answer": answer,
                "latency_s": latency,
                "scores": base | scores,
            }
        },
    }


def runs(n: int = 40) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    a = [row(i, 0.0 if i % 2 else 1.0, f"A answer {i}") for i in range(n)]
    b = [row(i, 1.0, f"A answer {i}" if i % 2 == 0 else f"B answer {i}") for i in range(n)]
    return a, b


def test_compare_runs_better_and_guardrails_pass() -> None:
    a, b = runs()
    result = answer_compare.compare_runs(a, b, n_resamples=500)
    primary = result["primary"]["correctness_strict"]
    assert (primary["n"], primary["a"], primary["b"], primary["diff"]) == (40, 0.5, 1.0, 0.5)
    assert primary["ci_low"] > 0
    assert result["questions"] == 40 and result["papers"] == 10
    assert result["guardrails_passed"]
    assert {g["status"] for g in result["guardrails"].values()} == {"pass"}


def test_guardrails_fail() -> None:
    a, _ = runs()
    b = [
        row(i, 1.0, "long", unsupported_answer=1.0, answer_words=30.0, has_citation=0.5,
            latency_s=5.0)
        for i in range(40)
    ]  # fmt: skip
    result = answer_compare.compare_runs(a, b, n_resamples=500)
    status = {name: g["status"] for name, g in result["guardrails"].items()}
    assert status == dict.fromkeys(status, "FAIL")
    assert not result["guardrails_passed"]


def test_cached_runs_have_no_latency_check() -> None:
    a, b = runs()
    for r in a:
        r["contexts"]["retrieved"]["latency_s"] = None
    result = answer_compare.compare_runs(a, b, n_resamples=200)
    assert result["guardrails"]["latency_p95_s"]["status"] == "n/a"
    assert result["guardrails_passed"]


def test_pairs_only_common_questions() -> None:
    a, b = runs()
    result = answer_compare.compare_runs(a[:30], b[10:], n_resamples=200)
    assert result["questions"] == 20
    with pytest.raises(ValueError, match="in common"):
        answer_compare.compare_runs(a[:10], b[20:])


def test_yes_no_is_reported() -> None:
    a, b = runs(4)
    a[0]["contexts"]["retrieved"]["scores"] |= {"yes_no": 0.0, "yes_no_opens": 0.0}
    b[0]["contexts"]["retrieved"]["scores"] |= {"yes_no": 1.0, "yes_no_opens": 1.0}
    b[0]["contexts"]["retrieved"]["scores"]["yes_no_accuracy"] = 1.0
    yes_no = answer_compare.compare_runs(a, b, n_resamples=100)["yes_no"]
    assert yes_no["yes_no"] == {"n_a": 1, "a": 0.0, "n_b": 1, "b": 1.0}
    assert yes_no["yes_no_accuracy"] == {"n_a": 0, "a": None, "n_b": 1, "b": 1.0}


def test_dump_blind_pairs(tmp_path: Path) -> None:
    a, b = runs()
    out = tmp_path / "blind.jsonl"
    n, key_path = answer_compare.dump_blind_pairs(a, b, out)
    assert n == 20  # only the odd questions differ
    items = [json.loads(line) for line in out.open()]
    key = json.loads(key_path.read_text())
    assert set(items[0]) == {"item", "query", "reference", "answer_1", "answer_2"}
    assert set(key) == {item["item"] for item in items}
    sides = [key[item["item"]]["answer_1"] for item in items]
    assert {"A", "B"} == set(sides)  # the order is shuffled
    for item in items:
        k = key[item["item"]]
        first = item["answer_1"] if k["answer_1"] == "A" else item["answer_2"]
        assert first.startswith("A answer")  # the key recovers A
    # The question order is shuffled too, not by query_id.
    assert [key[i["item"]]["query_id"] for i in items] != sorted(
        v["query_id"] for v in key.values()
    )


def test_resolve_run(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, rag_dir=tmp_path / "rag")
    assert answer_compare.resolve_run(settings, "baseline") == tmp_path / "rag/answers_val.jsonl"
    for name in ("val-baseline-rag-v1-k5-dense", "baseline-rag-v1-k5-dense"):  # new, old name
        assert answer_compare.resolve_run(settings, name) == tmp_path / "rag/answers_val.jsonl"
    run = tmp_path / "rag" / "runs" / "tune-rag-v2-k5-dense"
    run.mkdir(parents=True)
    (run / "answers.jsonl").write_text("")
    assert answer_compare.resolve_run(settings, run.name) == run / "answers.jsonl"
    assert answer_compare.resolve_run(settings, str(run)) == run / "answers.jsonl"
    with pytest.raises(FileNotFoundError):
        answer_compare.resolve_run(settings, "tune-rag-v3-k5-dense")


def test_legacy_run_name() -> None:
    legacy = answer_compare.legacy_run_name
    retrieved = "val-tune-rag-v1-k5-dense-correct-v2-retrieved"
    assert legacy("val-tune-rag-v1-k5-dense-retrieved") == retrieved
    assert legacy("tune-rag-v2-k10-dense") == "tune-rag-v2-k10-dense-correct-v2"
    assert legacy("val-tune-rag-v1-k5-bm25-correct-v1") == "val-tune-rag-v1-k5-bm25"
    assert legacy("val-tune-rag-v1-k5-hybrid-correct-v1-n50") == "val-tune-rag-v1-k5-hybrid-n50"
    assert legacy("val-tune-rag-v1-k5-dense-correct-v9") is None
    assert legacy("nope") is None


def test_resolve_run_finds_dirs_named_before_the_judge_switch(tmp_path: Path) -> None:
    # Before correct-v2 became the default, v2 runs were suffixed and v1 runs were not.
    settings = Settings(_env_file=None, rag_dir=tmp_path / "rag")
    dirs = {}
    for name in ("val-tune-rag-v1-k5-dense-correct-v2-retrieved", "val-tune-rag-v2-k5-dense"):
        dirs[name] = tmp_path / "rag" / "runs" / name
        dirs[name].mkdir(parents=True)
        (dirs[name] / "answers.jsonl").write_text("")
    v2 = answer_compare.resolve_run(settings, "val-tune-rag-v1-k5-dense-retrieved")
    assert v2 == dirs["val-tune-rag-v1-k5-dense-correct-v2-retrieved"] / "answers.jsonl"
    v1 = answer_compare.resolve_run(settings, "val-tune-rag-v2-k5-dense-correct-v1")
    assert v1 == dirs["val-tune-rag-v2-k5-dense"] / "answers.jsonl"
    # Names as on disk still resolve directly.
    for name, path in dirs.items():
        assert answer_compare.resolve_run(settings, name) == path / "answers.jsonl"


def test_compare_answers_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = runs()
    for name, rows in (("a.jsonl", a), ("b.jsonl", b)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    settings = Settings(_env_file=None, rag_dir=tmp_path / "rag")
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    blind = tmp_path / "blind.jsonl"
    result = CliRunner().invoke(
        app,
        [
            "eval", "compare-answers", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"),
            "--dump-pairs", str(blind),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "correctness_strict" in result.stdout and "guardrails passed: True" in result.stdout
    assert len(blind.read_text().splitlines()) == 20
    missing = CliRunner().invoke(app, ["eval", "compare-answers", "baseline", "nope"])
    assert missing.exit_code != 0
    # No metrics.json next to the answers: compared, with a loud warning.
    assert "WARNING" in result.stderr and "no metrics file" in result.stderr


def meta(**change: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "llm_model": "ollama_chat/qwen2.5:7b",
        "judge_model": "ollama_chat/llama3.1:8b",
        "prompt_versions": {"rag": "rag-v1", "correct": "correct-v2", "faithful": "faithful-v2"},
    }
    versions = {k: change.pop(k) for k in ("correct", "faithful") if k in change}
    base["prompt_versions"] |= versions
    return base | change


def test_check_comparable() -> None:
    assert answer_compare.check_comparable(meta(), meta()) == []
    for different in (
        meta(judge_model="groq/x"),
        meta(correct="correct-v1"),
        meta(faithful="faithful-v1"),
    ):
        with pytest.raises(ValueError, match="judged differently"):
            answer_compare.check_comparable(meta(), different)
        (warning,) = answer_compare.check_comparable(meta(), different, allow_mismatch=True)
        assert "judged differently" in warning
    (warning,) = answer_compare.check_comparable(meta(), meta(llm_model="groq/x"))
    assert "different generators" in warning
    (warning,) = answer_compare.check_comparable(None, None)
    assert "A and B" in warning


def test_metadata_path(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, rag_dir=tmp_path / "rag", metrics_dir=tmp_path / "m")
    default = answer_compare.resolve_run(settings, "baseline")
    assert answer_compare.metadata_path(settings, default) == tmp_path / "m/eval_answers.json"
    run = tmp_path / "rag/runs/x/answers.jsonl"
    assert answer_compare.metadata_path(settings, run) == run.parent / "metrics.json"
    assert answer_compare.read_metadata(settings, run) is None


def test_compare_answers_cli_refuses_different_judges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = runs()
    for name, rows, metrics in (("a", a, meta()), ("b", b, meta(faithful="faithful-v1"))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (tmp_path / name / "metrics.json").write_text(json.dumps(metrics))
    settings = Settings(_env_file=None, rag_dir=tmp_path / "rag")
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    args = ["eval", "compare-answers", str(tmp_path / "a"), str(tmp_path / "b")]
    refused = CliRunner().invoke(app, args)
    assert refused.exit_code == 1 and "judged differently" in refused.stderr
    assert "Traceback" not in refused.output
    allowed = CliRunner().invoke(app, [*args, "--allow-judge-mismatch"])
    assert allowed.exit_code == 0, allowed.output
    assert "WARNING" in allowed.stderr and "faithful_prompt_version" in allowed.stderr


def test_compare_answers_reports_retrievers_and_writes_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = runs()
    for name, rows, metrics in (
        ("a", a, meta()),
        ("b", b, meta(retriever="ft-v1", reranker="ms-minilm")),
    ):
        (tmp_path / name).mkdir()
        (tmp_path / name / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (tmp_path / name / "metrics.json").write_text(json.dumps(metrics))
    settings = Settings(_env_file=None, rag_dir=tmp_path / "rag")
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    out = tmp_path / "cmp" / "result.json"
    args = ["eval", "compare-answers", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "retriever: A=base, B=ft-v1" in result.stdout  # A predates Part 5: base
    assert "reranker: A=none, B=ms-minilm" in result.stdout  # A predates Part 6: none
    saved = json.loads(out.read_text())
    assert saved["retriever"] == {"a": "base", "b": "ft-v1"}
    assert saved["reranker"] == {"a": "none", "b": "ms-minilm"}
    assert "correctness_strict" in saved["primary"] and "guardrails" in saved
    # Part 8: how each run was made, for the release gate (additive fields)
    assert saved["seed"] == settings.eval_seed == 13
    assert saved["allow_judge_mismatch"] is False and saved["warnings"] == []
    assert set(saved["runs"]["a"]) == {*answer_compare.RUN_FIELDS, "live_calls"}
    assert saved["runs"]["b"]["reranker"] == "ms-minilm"
    assert saved["runs"]["a"]["llm_model"] == "ollama_chat/qwen2.5:7b"


def test_compare_answers_cli_reports_value_errors_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = runs()
    (tmp_path / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in a[:10]))
    (tmp_path / "b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in b[20:]))
    settings = Settings(_env_file=None, rag_dir=tmp_path / "rag")
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    args = ["eval", "compare-answers", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1 and "no question in common" in result.stderr
    same = str(tmp_path / "a.jsonl")
    oracle = CliRunner().invoke(app, [*args[:2], same, same, "--context", "oracle"])
    assert oracle.exit_code == 1 and "has no 'oracle' context" in oracle.stderr


def test_run_summary() -> None:
    full = meta(cache_only=False, rerank_candidates=50, latency={"retrieved": {"live_calls": 7}})
    summary = answer_compare.run_summary(full, "retrieved")
    assert summary is not None
    assert summary["live_calls"] == 7 and summary["rerank_candidates"] == 50
    assert summary["subset"] is None  # absent fields are None, not dropped
    assert answer_compare.run_summary(meta(), "oracle")["live_calls"] is None  # type: ignore[index]
    assert answer_compare.run_summary(None, "retrieved") is None


@pytest.mark.parametrize(
    ("a", "b", "status"),
    [
        (0.9, 0.85, "pass"),
        (0.5006, 0.4506, "FAIL"),  # a drop of exactly 0.05 in decimals, not in floats
        (0.9, 0.8499, "FAIL"),
    ],
)
def test_citation_guardrail_matches_the_shared_decision(a: float, b: float, status: str) -> None:
    from paperpilot.evaluation.guardrails import guardrail_status

    assert guardrail_status("citation_rate_answered", a, b, None) == status


def test_guardrail_status_unknown_and_na() -> None:
    from paperpilot.evaluation.guardrails import guardrail_status

    assert guardrail_status("latency_p95_s", 0.0, 1.0, None) == "n/a"
    assert guardrail_status("unsupported_answer", None, None, None) == "n/a"
    assert guardrail_status("answer_words_median", 10.0, None, None) == "n/a"
    with pytest.raises(ValueError, match="unknown"):
        guardrail_status("nope", 1.0, 1.0, None)
