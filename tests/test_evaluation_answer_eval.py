"""Part 4 answer eval on fakes: a fixed searcher, a fake generator and a fake judge."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.config import Settings
from paperpilot.evaluation import answer_eval, pipeline
from paperpilot.evaluation.answers import CORRECT_PROMPTS, FAITHFUL_PROMPTS
from paperpilot.evaluation.llm import JsonlCache, LLMRequest
from paperpilot.evaluation.schema import EvalQuery
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Hit
from paperpilot.rag.pipeline import KIND, RagPipeline

EVIDENCE = "low rank adapters"
ROOT = Path(__file__).resolve().parents[1]


def chunk(chunk_id: str, text: str = f"We train {EVIDENCE} only.") -> Chunk:
    return Chunk(
        chunk_id=chunk_id, paper_id=chunk_id.split("#")[0], title="t", section="s", text=text
    )


CHUNKS = {
    "A#1": chunk("A#1"),
    "B#0": chunk("B#0", "Unrelated text about tokenizers."),
    "B#1": chunk("B#1"),
}


class FakeSearcher:
    """q1 retrieves its positive (hit); q2 does not (miss)."""

    RANKINGS: ClassVar[dict[str, list[str]]] = {"q1": ["A#1"], "q2": ["B#0"]}

    def search(self, query: str, k: int = 5, mode: Any = "dense") -> list[Hit]:
        return [Hit(CHUNKS[cid], 1.0) for cid in self.RANKINGS[query][:k]]

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        return {cid: CHUNKS[cid] for cid in chunk_ids if cid in CHUNKS}


class FakeGenerator:
    """Answers (citing [1]) when the passages hold the evidence, else abstains."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, req: LLMRequest) -> str:
        self.calls += 1
        return (
            "Yes, low rank adapters [1]."
            if EVIDENCE in req.messages[1]["content"]
            else ("I don't know.")
        )


class FakeJudge:
    def __init__(self, faithful: str = '{"supported": true}') -> None:
        self.faithful = faithful
        self.calls = 0
        self.correct_calls = 0

    def complete(self, req: LLMRequest) -> str:
        self.calls += 1
        if req.messages[0]["content"] in CORRECT_PROMPTS.values():
            self.correct_calls += 1
            return '{"score": 1}'
        return self.faithful


class NoCalls:
    def complete(self, req: LLMRequest) -> str:
        raise AssertionError("no LLM call expected")


def query(qid: str, text: str, paper: str, positive: str, answer: str | None, **kw: Any) -> str:
    return EvalQuery(
        query_id=qid,
        query=text,
        positive_chunk_ids=[positive],
        answer=answer,
        source=kw.get("source", "qasper"),
        paper_id=paper,
        evidence=[EVIDENCE],
    ).model_dump_json()


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    s = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        metrics_dir=tmp_path / "metrics",
        rag_dir=tmp_path / "data" / "rag",
        qdrant_location=str(tmp_path / "data" / "index" / "qdrant"),  # not the repo's index
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
    )
    rows = [
        query("qasper:1", "q1", "A", "A#1", "low rank adapters"),
        query("qasper:2", "q2", "B", "B#1", "Yes"),
        query("synth:3", "q1", "C", "A#1", "x", source="synthetic"),  # not QASPER
        query("qasper:4", "q1", "D", "A#1", None),  # no reference answer
        query("qasper:5", "q1", "E", "A#1", "BIBREF1; BIBREF2"),  # only placeholders
    ]
    s.eval_dir.mkdir(parents=True)
    pipeline.split_path(s, "val").write_text("\n".join(rows) + "\n")
    s.processed_dir.mkdir(parents=True)
    s.chunks_path.write_text("".join(c.model_dump_json() + "\n" for c in CHUNKS.values()))
    s.metrics_dir.mkdir(parents=True)
    digest = pipeline._sha256([s.chunks_path])
    (s.metrics_dir / "eval_dataset.json").write_text(json.dumps({"chunks_digest": digest}))
    return s


@pytest.fixture
def fake_mlflow(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    logged: dict[str, Any] = {"artifacts": []}

    class Fake:
        def log_params(self, params: dict[str, Any]) -> None:
            logged["params"] = params

        def log_metrics(self, metrics: dict[str, float]) -> None:
            logged["metrics"] = metrics

        def set_tag(self, key: str, value: str) -> None:
            logged[key] = value

        def log_artifact(self, path: str) -> None:
            logged["artifacts"].append(path)

    @contextmanager
    def run(settings: Settings, experiment: str, run_name: str) -> Iterator[Fake]:
        logged["experiment"] = experiment
        yield Fake()

    monkeypatch.setattr(answer_eval, "mlflow_run", run)
    return logged


def rag(
    settings: Settings,
    llm: Any = None,
    searcher: Any = None,
    model: str = answer_eval.DEFAULT_LLM_MODEL,  # a string only: the generator is fake
    **kwargs: Any,
) -> RagPipeline:
    cache = JsonlCache(settings.rag_dir / "llm_cache", KIND)
    return RagPipeline(
        searcher or FakeSearcher(), llm or FakeGenerator(), model, cache=cache, **kwargs
    )


def test_metrics_shape_and_hit_miss_split(settings: Settings, fake_mlflow: dict[str, Any]) -> None:
    stats = answer_eval.run_answer_eval(settings, "val", rag=rag(settings), judge_llm=FakeJudge())
    assert stats["sample"] == 2  # only the two eligible QASPER questions
    assert stats["retrieval_hit_rate"] == 0.5
    for key in ("llm_model", "judge_model", "prompt_versions", "chunks_digest", "unparseable"):
        assert key in stats
    for mode in ("retrieved", "oracle"):
        assert set(stats["contexts"][mode]) == {"all", "retrieval_hit", "retrieval_miss"}
        for name in answer_eval.METRICS:
            assert {"n", "mean", "ci_low", "ci_high"} <= set(stats["contexts"][mode]["all"][name])

    retrieved = stats["contexts"]["retrieved"]
    assert retrieved["retrieval_hit"]["queries"] == 1
    assert retrieved["retrieval_hit"]["abstained"]["mean"] == 0.0
    assert retrieved["retrieval_hit"]["cites_positive"]["mean"] == 1.0
    assert retrieved["retrieval_miss"]["abstained"]["mean"] == 1.0  # q2 got the wrong chunk
    # Faithfulness is not scored for the abstention.
    assert retrieved["retrieval_miss"]["faithfulness"]["n"] == 0
    assert retrieved["retrieval_miss"]["faithfulness"]["mean"] is None
    assert stats["contexts"]["oracle"]["all"]["abstained"]["mean"] == 0.0
    assert stats["contexts"]["oracle"]["all"]["yes_no"]["n"] == 1  # only q2 is yes/no
    assert stats["contexts"]["oracle"]["all"]["yes_no"]["mean"] == 1.0
    assert stats["oracle_minus_retrieved"]["abstained"]["mean"] == -0.5
    assert stats["abstention"]["retrieved"] == {"count": 1, "rate": 0.5}
    assert stats["unparseable"]["correctness"] == {"retrieved": 0, "oracle": 0}

    assert json.loads((settings.metrics_dir / "eval_answers.json").read_text()) == stats
    rows = [json.loads(line) for line in (settings.rag_dir / "answers_val.jsonl").open()]
    assert [r["retrieval_hit"] for r in rows] == [True, False]
    assert rows[0]["contexts"]["oracle"]["cited_chunk_ids"] == ["A#1"]
    assert fake_mlflow["experiment"] == "eval-answers"
    assert fake_mlflow["params"]["judge_model"] == settings.judge_model
    assert fake_mlflow["metrics"]["contexts.oracle.all.correctness.mean"] == 1.0
    assert len(fake_mlflow["artifacts"]) == 2
    assert fake_mlflow["chunks_digest"] == stats["chunks_digest"]


def test_unparseable_verdicts_are_counted(settings: Settings, fake_mlflow: Any) -> None:
    stats = answer_eval.run_answer_eval(
        settings, "val", 10, ["oracle"], rag=rag(settings), judge_llm=FakeJudge("garbage")
    )
    assert stats["unparseable"]["faithfulness"] == {"oracle": 2}
    assert stats["contexts"]["oracle"]["all"]["faithfulness"]["mean"] is None
    assert stats["oracle_minus_retrieved"] is None


def test_same_sample_every_run() -> None:
    rows = [
        EvalQuery.model_validate_json(query(f"qasper:{i}", "q", f"P{i % 7}", "A#1", "an answer"))
        for i in range(40)
    ]
    first = answer_eval.sample_queries(rows, 10, 13)
    assert len(first) == 10
    assert answer_eval.sample_queries(list(reversed(rows)), 10, 13) == first
    assert answer_eval.sample_queries(rows, 10, 14) != first
    assert len(answer_eval.sample_queries(rows, 100, 13)) == 40


def test_cache_only(settings: Settings, fake_mlflow: Any) -> None:
    empty = answer_eval.run_answer_eval(
        settings, "val", 10, cache_only=True, rag=rag(settings, NoCalls()), judge_llm=NoCalls()
    )
    assert empty["generations"]["retrieved"] == {
        "ok": 0,
        "missing": 2,
        "context_too_long": 0,
        "error": 0,
    }
    assert empty["contexts"]["retrieved"]["all"]["correctness"]["mean"] is None

    live = answer_eval.run_answer_eval(
        settings, "val", 10, rag=rag(settings), judge_llm=FakeJudge()
    )
    judge_cache_only = answer_eval.run_answer_eval(
        settings, "val", 10, cache_only=True, rag=rag(settings, NoCalls()), judge_llm=NoCalls()
    )
    assert judge_cache_only["contexts"] == live["contexts"]
    assert judge_cache_only["judge_missing"]["correctness"] == {"retrieved": 0, "oracle": 0}
    assert judge_cache_only["latency"]["oracle"]["live_calls"] == 0

    # A judge version that was never run: every verdict is missing and counted, none guessed.
    new_judge = answer_eval.run_answer_eval(
        settings, "val", 10, cache_only=True, rag=rag(settings, NoCalls()), judge_llm=NoCalls(),
        judge_version="correct-v1",
    )  # fmt: skip
    assert new_judge["judge_missing"]["correctness"] == {"retrieved": 2, "oracle": 2}
    assert new_judge["judge_missing"]["faithfulness"] == {"retrieved": 0, "oracle": 0}
    assert new_judge["contexts"]["oracle"]["all"]["correctness"]["mean"] is None
    assert new_judge["contexts"]["oracle"]["all"]["faithfulness"]["mean"] == 1.0


def test_context_too_long_is_counted(settings: Settings, fake_mlflow: Any) -> None:
    generator = FakeGenerator()
    stats = answer_eval.run_answer_eval(
        settings, "val", rag=rag(settings, generator, options={"num_ctx": 10}),
        judge_llm=FakeJudge(),
    )  # fmt: skip
    assert generator.calls == 0
    assert stats["generations"]["oracle"] == {
        "ok": 0,
        "missing": 0,
        "context_too_long": 2,
        "error": 0,
    }
    rows = [json.loads(line) for line in (settings.rag_dir / "answers_val.jsonl").open()]
    assert rows[0]["contexts"]["retrieved"]["status"] == "context_too_long"


def test_unknown_context(settings: Settings) -> None:
    with pytest.raises(ValueError, match="contexts"):
        answer_eval.run_answer_eval(settings, "val", 10, ["gold"], rag=rag(settings))  # type: ignore[list-item]


def test_eval_answers_cli(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    monkeypatch.setattr("paperpilot.rag.pipeline.load_rag", lambda s, **kw: rag(s))
    monkeypatch.setattr(answer_eval, "_judge_client", lambda s: FakeJudge())
    runner = CliRunner()
    result = runner.invoke(app, ["eval", "answers", "--sample", "5", "--contexts", "oracle"])
    assert result.exit_code == 0, result.output
    assert "oracle" in result.output
    # A smaller sample and one context is not the default run: its own dir, no DVC outputs.
    assert not (settings.metrics_dir / "eval_answers.json").exists()
    out = settings.rag_dir / "runs" / "val-baseline-rag-v1-k5-dense-n5-oracle"
    stats = json.loads((out / "metrics.json").read_text())
    assert list(stats["contexts"]) == ["oracle"] and stats["sample"] == 2
    assert stats["sample_requested"] == 5

    import mlflow  # the real run, on the tmp sqlite store

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    runs = mlflow.search_runs(experiment_names=["eval-answers"], output_format="list")
    assert len(runs) == 1 and runs[0].data.tags["chunks_digest"] == stats["chunks_digest"]

    for bad in (["--contexts", "gold"], ["--sample", "0"], ["--sample", "201"], ["-k", "0"],
                ["--faithful-version", "faithful-v9"]):  # fmt: skip
        assert runner.invoke(app, ["eval", "answers", *bad]).exit_code != 0


def _dvc_args() -> list[str]:
    """The `paperpilot ...` arguments of the eval_answers stage in dvc.yaml."""
    yaml = pytest.importorskip("yaml")
    stage = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]["eval_answers"]
    words = stage["cmd"].split()
    return words[words.index("paperpilot") + 1 :]


def test_dvc_stage_command_is_the_default_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _dvc_args()
    for flag in ("--split", "--sample", "--k", "--mode", "--prompt-version", "--judge-version",
                 "--faithful-version", "--retriever", "--reranker"):  # fmt: skip
        assert flag in args  # every default pinned, so a changed setting cannot move the stage
    assert args[args.index("--reranker") + 1] == answer_eval.DEFAULT_RUN.reranker == "none"
    assert args[args.index("--faithful-version") + 1] == answer_eval.DEFAULT_RUN.faithful_version
    assert args[args.index("--judge-version") + 1] == answer_eval.DEFAULT_RUN.correct_version
    assert args[args.index("--retriever") + 1] == answer_eval.DEFAULT_RUN.retriever == "base"
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    monkeypatch.setattr(
        "paperpilot.rag.pipeline.load_rag",
        lambda s, **kw: rag(s, k=kw["k"], mode=kw["mode"], prompt_version=kw["prompt_version"]),
    )
    monkeypatch.setattr(answer_eval, "_judge_client", lambda s: FakeJudge())
    monkeypatch.setattr(answer_eval, "mlflow_run", _no_mlflow)
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    stats = json.loads((settings.metrics_dir / "eval_answers.json").read_text())
    assert stats["run"] == answer_eval.run_name(answer_eval.DEFAULT_RUN)
    assert (settings.rag_dir / "answers_val.jsonl").exists()
    assert not (settings.rag_dir / "runs").exists()


def test_settings_defaults_are_the_default_run() -> None:
    fields = Settings.model_fields
    default = answer_eval.DEFAULT_RUN
    assert fields["llm_model"].default == default.llm_model
    assert fields["judge_model"].default == default.judge_model
    assert fields["judge_correct_version"].default == default.correct_version
    assert fields["judge_faithful_version"].default == default.faithful_version
    assert fields["rag_prompt_version"].default == default.prompt_version
    assert fields["top_k"].default == default.k
    assert fields["rag_search_mode"].default == default.mode
    assert fields["retriever"].default == default.retriever
    assert fields["reranker"].default == default.reranker == "none"


@pytest.mark.parametrize(
    ("change", "suffix"),
    [
        ({"split": "test"}, None),
        ({"sample": 50}, "-n50"),
        ({"contexts": ("retrieved",)}, "-retrieved"),
        ({"faithful_version": "faithful-v1"}, "-faithful-v1"),
        ({"correct_version": "correct-v1"}, "-correct-v1"),
        ({"llm_model": "groq/llama-3.3-70b-versatile"}, "-gen_groq_llama-3.3-70b-versatile"),
        ({"judge_model": "ollama_chat/qwen2.5:7b"}, "-judge_ollama_chat_qwen2.5_7b"),
        ({"retriever": "ft-v1"}, "-ret_ft-v1"),
        ({"reranker": "ms-minilm"}, "-rr_ms-minilm"),
    ],
)
def test_only_the_default_run_is_default(change: dict[str, Any], suffix: str | None) -> None:
    default = answer_eval.DEFAULT_RUN
    assert answer_eval.is_default_run(default)
    assert answer_eval.run_name(default) == "val-baseline-rag-v1-k5-dense"
    assert default.correct_version == "correct-v2"
    run = replace(default, **change)
    assert not answer_eval.is_default_run(run)
    name = answer_eval.run_name(run)
    assert name != answer_eval.run_name(default)
    if suffix is None:
        assert name == "test-baseline-rag-v1-k5-dense"
    else:
        assert name == "val-baseline-rag-v1-k5-dense" + suffix


def test_fine_tuned_retriever_never_writes_the_dvc_outputs(
    settings: Settings, fake_mlflow: dict[str, Any]
) -> None:
    manifest = settings.index_runs_dir / "ft-v1" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    digest = pipeline._sha256([settings.chunks_path])
    manifest.write_text(json.dumps({"chunks_digest": digest, "model_digest": "abc"}))
    ft = settings.model_copy(update={"retriever": "ft-v1"})
    # Every other field is the default run's: only the retriever differs.
    stats = answer_eval.run_answer_eval(ft, "val", rag=rag(ft), judge_llm=FakeJudge())
    assert stats["run"] == "val-baseline-rag-v1-k5-dense-ret_ft-v1"
    assert stats["retriever"] == "ft-v1" and stats["model_digest"] == "abc"
    assert not (settings.metrics_dir / "eval_answers.json").exists()
    assert not (settings.rag_dir / "answers_val.jsonl").exists()
    out = settings.rag_dir / "runs" / stats["run"]
    assert (out / "metrics.json").exists() and (out / "answers.jsonl").exists()
    assert fake_mlflow["params"]["retriever"] == "ft-v1" and fake_mlflow["model_digest"] == "abc"

    base = answer_eval.run_answer_eval(settings, "val", rag=rag(settings), judge_llm=FakeJudge())
    assert base["retriever"] == "base" and base["model_digest"] is None  # legacy: no manifest
    assert (settings.metrics_dir / "eval_answers.json").exists()


def test_reranked_run_never_writes_the_dvc_outputs(
    settings: Settings, fake_mlflow: dict[str, Any]
) -> None:
    from paperpilot.reranking.names import HUB_RERANKERS

    models = settings.data_dir.parent / "models"  # not the repo's models/ (no fetched copy)
    rr = settings.model_copy(update={"reranker": "ms-minilm", "models_dir": models})
    stats = answer_eval.run_answer_eval(rr, "val", rag=rag(rr), judge_llm=FakeJudge())
    hub, revision = HUB_RERANKERS["ms-minilm"]
    assert stats["run"] == "val-baseline-rag-v1-k5-dense-rr_ms-minilm"
    assert stats["reranker"] == "ms-minilm" and stats["reranker_digest"] == f"{hub}@{revision}"
    assert stats["rerank_candidates"] == rr.rerank_candidates == 50  # Part 8 records the depth
    assert not (settings.metrics_dir / "eval_answers.json").exists()
    assert not (settings.rag_dir / "answers_val.jsonl").exists()
    assert (settings.rag_dir / "runs" / stats["run"] / "metrics.json").exists()
    assert fake_mlflow["params"]["reranker"] == "ms-minilm"
    assert fake_mlflow["reranker_digest"] == stats["reranker_digest"]

    default = answer_eval.run_answer_eval(settings, "val", rag=rag(settings), judge_llm=FakeJudge())
    assert default["run"] == "val-baseline-rag-v1-k5-dense"  # unchanged by Part 6
    assert default["reranker"] == "none" and default["reranker_digest"] is None
    assert default["rerank_candidates"] is None
    assert (settings.metrics_dir / "eval_answers.json").exists()


def test_eval_answers_cli_test_split_needs_final(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def fake_load_rag(s: Settings, **kw: Any) -> RagPipeline:
        seen.append(s.retriever)
        return rag(s)

    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    monkeypatch.setattr("paperpilot.rag.pipeline.load_rag", fake_load_rag)
    runner = CliRunner()
    refused = runner.invoke(app, ["eval", "answers", "--split", "test"])
    assert refused.exit_code == 2 and not seen  # usage error; text is colour-wrapped on CI
    bad = runner.invoke(app, ["eval", "answers", "--retriever", "Not Valid"])
    assert bad.exit_code == 2 and not seen


def test_run_answer_eval_test_split_needs_final(settings: Settings) -> None:
    with pytest.raises(ValueError, match="final=True"):
        answer_eval.run_answer_eval(settings, "test", rag=rag(settings), judge_llm=FakeJudge())


# ---------- metric fixes ----------


def test_strict_correctness_and_answered_only_metrics(
    settings: Settings, fake_mlflow: dict[str, Any]
) -> None:
    # FakeJudge gives every answer score 1, also q2's "I don't know.": strict forces it to 0.
    stats = answer_eval.run_answer_eval(
        settings, "val", 10, rag=rag(settings), judge_llm=FakeJudge('{"supported": false}')
    )
    retrieved = stats["contexts"]["retrieved"]
    assert retrieved["all"]["correctness"]["mean"] == 1.0
    assert retrieved["all"]["correctness_strict"]["mean"] == 0.5
    miss = retrieved["retrieval_miss"]
    for name in ("has_citation", "invalid_citation_rate", "cites_positive", "answer_words"):
        assert miss[name]["n"] == 0  # the only miss abstained: not counted
    assert retrieved["all"]["has_citation"] == {"n": 1, "mean": 1.0, "ci_low": 1.0, "ci_high": 1.0}
    # The answered row is judged unfaithful (1), the abstention is not unsupported (0).
    assert retrieved["all"]["unsupported_answer"]["mean"] == 0.5
    assert retrieved["retrieval_hit"]["answer_words"]["mean"] == 5.0
    assert stats["hedge"]["retrieved"] == {"count": 0, "rate": 0.0}
    oracle = stats["contexts"]["oracle"]["all"]
    assert oracle["yes_no_opens"]["mean"] == 1.0 and oracle["yes_no_accuracy"]["mean"] == 1.0
    assert retrieved["all"]["yes_no_opens"]["mean"] == 0.0  # q2 abstained
    assert retrieved["all"]["yes_no_accuracy"]["n"] == 0
    assert stats["oracle_minus_retrieved"]["correctness_strict"]["mean"] == 0.5


def test_judged_scores() -> None:
    base = dict.fromkeys(answer_eval.METRICS)
    abstained = base | {"abstained": 1.0, "correctness": 1.0}
    assert answer_eval.judged_scores(abstained) == {
        "correctness_strict": 0.0,
        "unsupported_answer": 0.0,
    }
    uncited = base | {"abstained": 0.0, "correctness": 0.5}
    assert answer_eval.judged_scores(uncited) == {
        "correctness_strict": 0.5,
        "unsupported_answer": None,
    }
    faithful = uncited | {"faithfulness": 1.0}
    assert answer_eval.judged_scores(faithful)["unsupported_answer"] == 0.0


# ---------- question sets ----------


def _pool(n_papers: int = 60, per_paper: int = 4) -> list[EvalQuery]:
    return [
        EvalQuery.model_validate_json(
            query(f"qasper:{p:03d}-{i}", f"q{p}-{i}", f"P{p:03d}", "A#1", "an answer")
        )
        for p in range(n_papers)
        for i in range(per_paper)
    ]


def test_question_sets_are_disjoint() -> None:
    rows = _pool()
    sets = {
        name: answer_eval.select_questions(rows, name, 40, 13) for name in answer_eval.QUESTION_SETS
    }
    ids = {name: {q.query_id for q in qs} for name, qs in sets.items()}
    papers = {name: {q.paper_id for q in qs} for name, qs in sets.items()}
    assert sets["baseline"] == answer_eval.sample_queries(rows, 40, 13)
    assert not ids["baseline"] & ids["tune"]
    assert not ids["baseline"] & ids["confirm"]
    assert not ids["tune"] & ids["confirm"]
    assert papers["tune"] <= papers["baseline"]
    assert not papers["confirm"] & (papers["baseline"] | papers["tune"])
    # tune: every non-baseline question of the baseline's papers, capped at TUNE_SIZE
    n_tune_pool = len(papers["baseline"]) * 4 - 40
    assert len(sets["tune"]) == min(answer_eval.TUNE_SIZE, n_tune_pool)
    assert len(sets["confirm"]) == (60 - len(papers["baseline"])) * 4
    again = answer_eval.select_questions(list(reversed(rows)), "tune", 40, 13)
    assert again == sets["tune"]  # seeded, independent of file order
    with pytest.raises(ValueError, match="--sample"):
        answer_eval.select_questions(rows, "tune", 40, 13, sample=10)


def test_sample_is_a_subset_of_the_baseline() -> None:
    rows = _pool()
    baseline = answer_eval.select_questions(rows, "baseline", 40, 13)
    others = {
        q.query_id
        for name in ("tune", "confirm")
        for q in answer_eval.select_questions(rows, name, 40, 13)
    }
    previous: set[str] = set()
    for n in (1, 5, 10, 39, 40):
        picked = {q.query_id for q in answer_eval.select_questions(rows, "baseline", 40, 13, n)}
        assert len(picked) == n
        assert picked <= {q.query_id for q in baseline} and not picked & others
        assert previous <= picked  # a prefix of one draw: growing the sample keeps the rest
        previous = picked
    with pytest.raises(ValueError, match="at most"):
        answer_eval.select_questions(rows, "baseline", 40, 13, sample=41)


def test_baseline_is_the_dvc_sample() -> None:
    """The baseline set is the 200 questions the first Part 4 run answered (fixture), and the
    real tune / confirm sets are disjoint from it (skipped without the DVC data)."""
    val = ROOT / "data" / "eval" / "val.jsonl"
    if not val.exists():
        pytest.skip("data/eval/val.jsonl not present")
    rows = [EvalQuery.model_validate_json(line) for line in val.open()]
    seed = Settings.model_fields["eval_seed"].default
    expected = json.loads(
        (ROOT / "tests" / "fixtures" / "answer_eval_baseline_ids.json").read_text()
    )
    sets = {
        name: answer_eval.select_questions(rows, name, answer_eval.BASELINE_SIZE, seed)
        for name in answer_eval.QUESTION_SETS
    }
    assert [q.query_id for q in sets["baseline"]] == expected
    small = answer_eval.select_questions(rows, "baseline", answer_eval.BASELINE_SIZE, seed, 50)
    assert len(small) == 50 and {q.query_id for q in small} <= set(expected)
    assert len(answer_eval.eligible(rows)) == 862
    assert (len(sets["tune"]), len(sets["confirm"])) == (200, 339)
    base_papers = {q.paper_id for q in sets["baseline"]}
    assert not {q.paper_id for q in sets["confirm"]} & base_papers
    ids = [q.query_id for qs in sets.values() for q in qs]
    assert len(ids) == len(set(ids))


# ---------- output isolation ----------


def test_non_default_run_writes_its_own_dir(
    settings: Settings, fake_mlflow: dict[str, Any]
) -> None:
    stats = answer_eval.run_answer_eval(
        settings, "val", rag=rag(settings, prompt_version="rag-v2"), judge_llm=FakeJudge()
    )
    out = settings.rag_dir / "runs" / "val-baseline-rag-v2-k5-dense"
    assert json.loads((out / "metrics.json").read_text()) == stats
    assert len((out / "answers.jsonl").read_text().splitlines()) == 2
    assert not (settings.metrics_dir / "eval_answers.json").exists()
    assert not (settings.rag_dir / "answers_val.jsonl").exists()
    assert stats["prompt_versions"]["rag"] == "rag-v2" and stats["run"] == out.name
    assert fake_mlflow["params"]["subset"] == "baseline"
    assert fake_mlflow["params"]["prompt_version"] == "rag-v2"
    assert fake_mlflow["artifacts"] == [str(out / "metrics.json"), str(out / "answers.jsonl")]


def test_new_judge_version_reuses_generations(
    settings: Settings, fake_mlflow: dict[str, Any]
) -> None:
    first = FakeJudge()
    answer_eval.run_answer_eval(settings, "val", rag=rag(settings), judge_llm=first)
    default_metrics = (settings.metrics_dir / "eval_answers.json").read_text()

    generator, judge = FakeGenerator(), FakeJudge()
    stats = answer_eval.run_answer_eval(
        settings, "val", rag=rag(settings, generator), judge_llm=judge, judge_version="correct-v1"
    )
    assert generator.calls == 0  # every generation came from the cache
    # Same distinct (question, reference, answer) triples as v2, judged once each with v1.
    assert judge.correct_calls == first.correct_calls > 0
    assert judge.calls == judge.correct_calls  # faithfulness verdicts are cached too
    out = settings.rag_dir / "runs" / "val-baseline-rag-v1-k5-dense-correct-v1"
    assert stats["run"] == out.name and (out / "metrics.json").exists()
    assert stats["prompt_versions"]["correct"] == "correct-v1"
    assert fake_mlflow["params"]["correct_prompt_version"] == "correct-v1"
    # The default (DVC) outputs are untouched.
    assert (settings.metrics_dir / "eval_answers.json").read_text() == default_metrics

    settings.judge_correct_version = "correct-v1"  # same run through the setting, all cached
    again = answer_eval.run_answer_eval(
        settings, "val", rag=rag(settings, NoCalls()), judge_llm=NoCalls()
    )
    assert again["contexts"] == stats["contexts"]
    with pytest.raises(ValueError, match="judge version"):
        answer_eval.run_answer_eval(settings, "val", rag=rag(settings), judge_version="v9")


def test_confirm_set_and_k_go_to_run_dir(
    settings: Settings, fake_mlflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(answer_eval, "BASELINE_SIZE", 1)  # baseline: one paper; confirm: other
    stats = answer_eval.run_answer_eval(
        settings, "val", rag=rag(settings, k=3), judge_llm=FakeJudge(), question_set="confirm"
    )
    assert stats["subset"] == "confirm" and stats["sample"] == 1
    assert (settings.rag_dir / "runs" / "val-confirm-rag-v1-k3-dense" / "metrics.json").exists()
    assert not (settings.metrics_dir / "eval_answers.json").exists()


def test_eval_answers_cli_flags(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_load_rag(s: Settings, **kw: Any) -> RagPipeline:
        seen.update(kw)
        return rag(s, k=kw["k"], mode=kw["mode"], prompt_version=kw["prompt_version"])

    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    monkeypatch.setattr("paperpilot.rag.pipeline.load_rag", fake_load_rag)
    monkeypatch.setattr(answer_eval, "_judge_client", lambda s: FakeJudge())
    monkeypatch.setattr(answer_eval, "mlflow_run", _no_mlflow)
    args = ["eval", "answers", "--prompt-version", "rag-v2", "--k", "4", "--mode", "bm25"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert seen == {"k": 4, "mode": "bm25", "prompt_version": "rag-v2"}
    assert (settings.rag_dir / "runs" / "val-baseline-rag-v2-k4-bm25" / "answers.jsonl").exists()
    assert not (settings.metrics_dir / "eval_answers.json").exists()

    judged = CliRunner().invoke(app, [*args, "--judge-version", "correct-v1"])
    assert judged.exit_code == 0, judged.output
    assert (settings.rag_dir / "runs" / "val-baseline-rag-v2-k4-bm25-correct-v1").is_dir()
    faithful = CliRunner().invoke(app, [*args, "--faithful-version", "faithful-v1"])
    assert faithful.exit_code == 0, faithful.output
    assert (settings.rag_dir / "runs" / "val-baseline-rag-v2-k4-bm25-faithful-v1").is_dir()

    for bad in (["--subset", "holdout"], ["--prompt-version", "rag-v9"], ["--subset", "tune",
                "--sample", "5"], ["--judge-version", "correct-v9"]):  # fmt: skip
        assert CliRunner().invoke(app, ["eval", "answers", *bad]).exit_code != 0


# ---------- faithfulness judge, judge options, empty retrieval, errors ----------


class RecordingJudge(FakeJudge):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[LLMRequest] = []

    def complete(self, req: LLMRequest) -> str:
        self.requests.append(req)
        return super().complete(req)

    def faithful_requests(self) -> list[LLMRequest]:
        return [r for r in self.requests if r.messages[0]["content"] in FAITHFUL_PROMPTS.values()]


class SecondPassageGenerator:
    """Cites the passage holding the evidence by its number in the context."""

    def complete(self, req: LLMRequest) -> str:
        user = req.messages[1]["content"]
        return "Low rank adapters [2]." if "[2] t § s\nWe train" in user else "I don't know."


class EvidenceSecondSearcher(FakeSearcher):
    RANKINGS: ClassVar[dict[str, list[str]]] = {"q1": ["B#0", "A#1"], "q2": ["B#0"]}


def test_faithfulness_judge_sees_the_cited_numbers(
    settings: Settings, fake_mlflow: dict[str, Any]
) -> None:
    judge = RecordingJudge()
    stats = answer_eval.run_answer_eval(
        settings, "val", contexts=["retrieved"], judge_llm=judge,
        rag=rag(settings, SecondPassageGenerator(), EvidenceSecondSearcher()),
    )  # fmt: skip
    (req,) = judge.faithful_requests()
    user = req.messages[1]["content"]
    assert user.startswith(f"Passages:\n[2] We train {EVIDENCE} only.")
    assert "[1]" not in user and user.endswith("Answer: Low rank adapters [2].")
    assert stats["prompt_versions"]["faithful"] == "faithful-v2"
    assert fake_mlflow["params"]["faithful_prompt_version"] == "faithful-v2"
    # Ollama judge: the context window goes with every judge request.
    assert {tuple(r.options.items()) for r in judge.requests} == {
        (("num_ctx", settings.llm_num_ctx),)
    }


def test_faithful_version_rejudges_only_faithfulness(
    settings: Settings, fake_mlflow: dict[str, Any]
) -> None:
    answer_eval.run_answer_eval(settings, "val", rag=rag(settings), judge_llm=FakeJudge())
    generator, judge = FakeGenerator(), RecordingJudge()
    stats = answer_eval.run_answer_eval(
        settings, "val", rag=rag(settings, generator), judge_llm=judge,
        faithful_version="faithful-v1",
    )  # fmt: skip
    assert generator.calls == 0 and judge.correct_calls == 0
    assert len(judge.faithful_requests()) == judge.calls > 0
    out = settings.rag_dir / "runs" / "val-baseline-rag-v1-k5-dense-faithful-v1"
    assert stats["run"] == out.name and (out / "metrics.json").exists()
    assert stats["prompt_versions"]["faithful"] == "faithful-v1"
    assert fake_mlflow["params"]["faithful_prompt_version"] == "faithful-v1"
    with pytest.raises(ValueError, match="faithful version"):
        answer_eval.run_answer_eval(settings, "val", rag=rag(settings), faithful_version="v9")


def test_non_ollama_judge_gets_no_options(settings: Settings, fake_mlflow: Any) -> None:
    settings.judge_model = "groq/llama-3.3-70b-versatile"
    judge = RecordingJudge()
    stats = answer_eval.run_answer_eval(settings, "val", rag=rag(settings), judge_llm=judge)
    assert judge.requests and all(r.options == {} for r in judge.requests)
    assert stats["run"] == "val-baseline-rag-v1-k5-dense-judge_groq_llama-3.3-70b-versatile"
    assert not (settings.metrics_dir / "eval_answers.json").exists()


class EmptySearcher(FakeSearcher):
    RANKINGS: ClassVar[dict[str, list[str]]] = {"q1": [], "q2": ["B#0"]}


def test_empty_retrieval_abstains_without_llm_call(settings: Settings, fake_mlflow: Any) -> None:
    generator = FakeGenerator()
    stats = answer_eval.run_answer_eval(
        settings, "val", contexts=["retrieved"], judge_llm=FakeJudge(),
        rag=rag(settings, generator, EmptySearcher()),
    )  # fmt: skip
    assert stats["generations"]["retrieved"]["ok"] == 2
    assert stats["retrieval_hit_rate"] == 0.0
    assert stats["abstention"]["retrieved"] == {"count": 2, "rate": 1.0}
    (path,) = (settings.rag_dir / "runs").glob("*/answers.jsonl")
    first = json.loads(path.read_text().splitlines()[0])
    assert first["retrieved_chunk_ids"] == [] and first["contexts"]["retrieved"]["answer"] == (
        "I don't know."
    )
    assert generator.calls == 1  # only q2, which retrieved a passage


class EmptyGenerator:
    def complete(self, req: LLMRequest) -> str:
        return "  "


def test_empty_generator_reply_is_an_error_not_cached(settings: Settings, fake_mlflow: Any) -> None:
    stats = answer_eval.run_answer_eval(
        settings, "val", rag=rag(settings, EmptyGenerator()), judge_llm=FakeJudge()
    )
    assert stats["generations"]["oracle"]["error"] == 2
    assert stats["generations"]["oracle"]["ok"] == 0
    generator = FakeGenerator()
    stats = answer_eval.run_answer_eval(
        settings, "val", rag=rag(settings, generator), judge_llm=FakeJudge()
    )
    # Nothing was cached, so all 3 distinct prompts are asked again (q1's retrieved and oracle
    # contexts are the same chunk, one prompt).
    assert generator.calls == 3 and stats["generations"]["oracle"]["error"] == 0


def test_latency_p95_is_rounded(settings: Settings, fake_mlflow: Any) -> None:
    stats = answer_eval.run_answer_eval(settings, "val", rag=rag(settings), judge_llm=FakeJudge())
    for mode in ("retrieval", "retrieved", "oracle"):
        p95 = stats["latency"][mode]["p95_s"]
        assert p95 is not None and p95 == round(p95, 3)


@contextmanager
def _no_mlflow(settings: Settings, experiment: str, run_name: str) -> Iterator[Any]:
    class Fake:
        def __getattr__(self, name: str) -> Any:
            return lambda *args, **kwargs: None

    yield Fake()
