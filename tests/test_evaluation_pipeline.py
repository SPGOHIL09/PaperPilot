"""End-to-end Part 3 pipeline on tiny fixtures: QASPER -> synthetic (cached LLM) -> labels.

No network, GPU or ml extra: the LLM answers are written into the cache through the same
export -> import flow the Colab notebook uses, and retrieval uses a fake retriever.
"""

import json
import random
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, ClassVar

import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.config import Settings
from paperpilot.evaluation import judge, pipeline
from paperpilot.evaluation.passages import Passage
from paperpilot.evaluation.schema import EvalQuery, Question
from paperpilot.evaluation.splits import assign_split
from paperpilot.evaluation.synth import build_request
from paperpilot.indexing.chunker import chunk_paper
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Hit
from paperpilot.ingest.schema import Paper, Section

FIXTURE = Path(__file__).parent / "fixtures" / "qasper_sample.json"
QASPER_ID = "1912.01214"
OUR_TITLE = "Cross-lingual Pre-training for Zero-shot NMT"  # differs from QASPER's on purpose

_rng = random.Random(0)
_LETTERS = "bcdfghjklmnpqrstvwxz"
_VOWELS = "aeiou"


def word() -> str:
    """A fresh pseudo-word: passages and questions share no vocabulary unless we want them to."""
    return "".join(_rng.choice(_LETTERS) + _rng.choice(_VOWELS) for _ in range(4))


def words(n: int) -> list[str]:
    return [word() for _ in range(n)]


def sentence(n: int = 13) -> str:
    w = words(n)
    return " ".join([w[0].capitalize(), *w[1:]]) + "."


def count_words(texts: list[str]) -> list[int]:
    return [len(t.split()) for t in texts]


def make_paper(paper_id: str, title: str, sections: list[Section]) -> Paper:
    return Paper(
        paper_id=paper_id,
        title=title,
        authors=["A. Author"],
        abstract="A short abstract.",
        categories=["cs.CL"],
        published=date(2024, 1, 1),
        sections=sections,
        text_source="ar5iv",
    )


def synth_paper(paper_id: str) -> Paper:
    # 30 one-paragraph sections of 130 words: each is one passage and (max 300 tokens) one chunk.
    sections = [
        Section(heading=f"Part {i}", text=" ".join(sentence() for _ in range(10)))
        for i in range(30)
    ]
    return make_paper(paper_id, f"Paper {paper_id}", sections)


def qasper_paper() -> Paper:
    # No Introduction: the evidence of "Why do low-resource pairs perform poorly?" can't map.
    experiments = (
        "Table 1 and 2 report zero-shot results on Europarl and Multi-UN evaluation sets, "
        "respectively. We compare our approaches with related approaches of pivoting, "
        "multilingual NMT (MNMT) [19], and cross-lingual transfer without pretraining [16]."
    )
    return make_paper(
        QASPER_ID, OUR_TITLE, [Section(heading="Experiments > Main Results", text=experiments)]
    )


def pick_ids(seed: int, ratios: tuple[float, float, float]) -> tuple[str, str]:
    """A paper id that lands in train and one that lands in val or test."""
    train = held_out = None
    for i in range(1000):
        pid = f"2401.{i:05d}"
        split = assign_split(pid, seed, ratios)
        if split == "train" and train is None:
            train = pid
        elif split != "train" and held_out is None:
            held_out = pid
    assert train and held_out
    return train, held_out


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        metrics_dir=tmp_path / "metrics",
        qdrant_location=str(tmp_path / "data" / "index" / "qdrant"),  # not the repo's index
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        synth_passages_per_paper={"train": 8, "val": 4, "test": 4},
    )


@pytest.fixture
def corpus(settings: Settings) -> dict[str, str]:
    """papers.jsonl, chunks.jsonl (real chunker) and the QASPER files. Returns paper ids."""
    train_id, held_id = pick_ids(settings.eval_seed, settings.eval_split_ratios)
    papers = [qasper_paper(), synth_paper(train_id), synth_paper(held_id)]
    settings.processed_dir.mkdir(parents=True)
    settings.papers_path.write_text("".join(p.model_dump_json() + "\n" for p in papers))
    chunks = [c for p in papers for c in chunk_paper(p, count_words, 300, 50)]
    settings.chunks_path.write_text("".join(c.model_dump_json() + "\n" for c in chunks))

    raw = json.loads(FIXTURE.read_text())
    qdir = pipeline.qasper_dir(settings)
    qdir.mkdir(parents=True)
    # test: our paper + 2004.00001 (not ingested); dev: one more paper we don't have.
    (qdir / "qasper-test-v0.3.json").write_text(json.dumps(raw))
    (qdir / "qasper-dev-v0.3.json").write_text(json.dumps({"2004.00003": raw["2004.00001"]}))
    (qdir / "paper_ids.txt").write_text(f"{QASPER_ID}\n2004.00001\n2004.00003\n")
    return {"train": train_id, "held_out": held_id}


def synth_reply(question: str, evidence: str, answer: str = "An answer.") -> str:
    return json.dumps({"question": question, "answer": answer, "evidence": evidence})


def first_sentence(passage: Passage) -> str:
    return passage.text.split(". ")[0] + "."


def fresh_question(n: int = 10) -> str:
    return "Which " + " ".join(words(n - 1)) + "?"


def fill_synth_cache(settings: Settings, paper_ids: dict[str, str]) -> dict[str, Any]:
    """Export the generator requests, answer them like Colab would, import the answers."""
    exported = pipeline.run_synth_export(settings, "synth")
    plan = list(pipeline.plan_passages(settings))
    by_paper: dict[str, list[Passage]] = {}
    for passage, _ in plan:
        by_paper.setdefault(passage.paper_id, []).append(passage)
    train, held = by_paper[paper_ids["train"]], by_paper[paper_ids["held_out"]]
    assert len(train) == 8 and len(held) == 4

    good = fresh_question()
    replies = [  # one behaviour per train passage, in plan order
        synth_reply(good, first_sentence(train[0])),
        synth_reply("What do the authors " + " ".join(words(8)) + "?", first_sentence(train[1])),
        synth_reply("Why " + word() + "?", first_sentence(train[2])),  # too short
        synth_reply(first_sentence(train[3]).rstrip(".") + "?", first_sentence(train[3])),
        synth_reply(fresh_question(), sentence()),  # evidence not in the passage
        "Sorry, I cannot help with that.",  # parse error
        json.dumps({"skip": True}),
        synth_reply(good, first_sentence(train[7])),  # duplicate of the first question
    ]
    held_questions = [fresh_question() for _ in range(3)]
    replies += [
        synth_reply(q, first_sentence(p)) for q, p in zip(held_questions, held[:3], strict=True)
    ]
    # held[3] gets no answer: a cache miss.

    passages = train + held[:3]
    rows = [
        {"key": build_request(p, settings.qa_model).key, "text": text}
        for p, text in zip(passages, replies, strict=True)
    ]
    rows.append({"key": "not-exported", "text": "ignored"})
    responses = settings.eval_dir / "synth_responses.jsonl"
    responses.write_text("".join(json.dumps(r) + "\n" for r in rows))
    imported = pipeline.run_import(settings, responses)
    return {"exported": exported, "imported": imported, "held_questions": held_questions}


def fill_judge_cache(settings: Settings, held_questions: list[str]) -> dict[str, Any]:
    """Judge: accept the first held-out question, reject the second (not standalone), leave the
    third missing. Each question has one (standalone) request.
    """
    exported = pipeline.run_synth_export(settings, "judge")
    path = pipeline.requests_path(settings, "judge")
    reqs = [json.loads(line) for line in path.read_text().splitlines()]
    kinds = {held_questions[0]: "general", held_questions[1]: "detail"}
    rows = []
    for req in reqs:
        user = req["messages"][1]["content"]
        for question, kind in kinds.items():
            if question in user:  # lowercase pseudo-words: no name, so "detail" is not standalone
                text = json.dumps({"name": None, "kind": kind})
                rows.append({"key": req["key"], "text": text})
    responses = settings.eval_dir / "judge_responses.jsonl"
    responses.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"exported": exported, "imported": pipeline.run_import(settings, responses)}


def test_end_to_end(
    settings: Settings, corpus: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    held_split = assign_split(corpus["held_out"], settings.eval_seed, settings.eval_split_ratios)

    # --- QASPER ---
    q = pipeline.run_qasper(settings)
    assert q["splits"]["test"]["papers_in_qasper"] == 2
    assert q["splits"]["test"]["papers_in_corpus"] == 1
    assert q["splits"]["test"]["kept"] == 3
    assert q["splits"]["test"]["dropped"] == {"figure_table_only": 1, "unanswerable": 1}
    assert q["splits"]["val"]["papers_in_corpus"] == 0
    qasper = pipeline.read_questions(pipeline.qasper_questions_path(settings))
    assert all(OUR_TITLE in x.query for x in qasper)
    assert json.loads((settings.metrics_dir / "eval_qasper.json").read_text()) == q

    # --- synthetic: export -> import -> export again only has the miss ---
    filled = fill_synth_cache(settings, corpus)
    assert filled["exported"]["exported"] == 12  # 8 train + 4 held-out passages, none cached
    assert filled["imported"]["imported"] == 11
    assert filled["imported"]["ignored_unknown_keys"] == 1  # "not-exported"
    assert filled["imported"]["duplicates"] == 0
    saved = json.loads((settings.metrics_dir / "eval_import_synth.json").read_text())
    assert saved["imported"] == 11 and saved["known_keys_from"] == ["plan", "requests_file"]
    again = pipeline.run_synth_export(settings, "synth")
    assert (again["requests"], again["cached"], again["exported"]) == (12, 11, 1)

    judged = fill_judge_cache(settings, filled["held_questions"])
    # one request per held-out question that passed the filters
    assert judged["exported"]["exported"] == 3
    assert judged["imported"]["imported"] == 2

    s = pipeline.run_synth(settings, allow_partial=True)  # 2 of 15 answers missing
    assert s["papers"] == 2 and s["qasper_papers_excluded"] == 1
    assert s["missing_rate"] == round(2 / 15, 4) and s["over_missing_limit"]
    assert not s["blocked"]
    assert (s["passages"], s["cache_hits"], s["cache_misses"]) == (12, 11, 1)
    assert (s["generated"], s["skipped"], s["parse_errors"]) == (9, 1, 1)
    assert s["rejected"] == {
        "evidence_too_short": 0,
        "evidence_not_in_passage": 1,
        "deictic": 1,
        "length": 1,
        "overlap": 1,
        "duplicate": 1,
    }
    assert s["passed_filters"] == 4
    assert s["judge"] == {
        "requests": 3,
        "cache_hits": 2,
        "missing": 1,
        "live_calls": 0,
        "accepted": 1,
        "rejected": 1,
        "parse_errors": 0,
    }
    assert s["kept"]["train"] == 1 and s["kept"][held_split] == 1 and s["kept"]["total"] == 2
    assert s["prompt_versions"] == {"synth": "synth-v1", "judge": "judge-v4"}
    assert set(json.loads((settings.metrics_dir / "eval_synth.json").read_text())) == set(s)
    synth_qs = pipeline.read_questions(pipeline.synth_questions_path(settings))
    assert [x.query for x in synth_qs if x.split != "train"] == [filled["held_questions"][0]]

    # --- labels ---
    d = pipeline.run_label(settings)
    assert d["papers_in_two_splits"] == 0
    assert d["unmapped_rate"] == {"qasper": round(1 / 3, 4), "synthetic": 0.0}
    rows = {
        split: [
            EvalQuery.model_validate_json(line)
            for line in pipeline.split_path(settings, split).read_text().splitlines()
        ]
        for split in ("train", "val", "test")
    }
    papers = {split: {r.paper_id for r in rs} for split, rs in rows.items()}
    assert not papers["train"] & papers["val"] and not papers["train"] & papers["test"]
    assert not papers["val"] & papers["test"]
    assert papers["train"] == {corpus["train"]}
    assert {QASPER_ID} <= papers["test"] and corpus["held_out"] in papers[held_split]

    qasper_rows = [r for r in rows["test"] if r.source == "qasper"]
    assert len(qasper_rows) == 2
    for r in qasper_rows:
        assert r.positive_chunk_ids == [f"{QASPER_ID}#0001"]  # Experiments (#0000 = Abstract)
        assert r.query_id.startswith("qasper:") and r.evidence
    line = json.loads(pipeline.split_path(settings, "train").read_text().splitlines()[0])
    assert set(line) == {
        "query_id",
        "query",
        "positive_chunk_ids",
        "answer",
        "source",
        "paper_id",
        "evidence",
    }

    test_stats = d["splits"]["test"]
    assert test_stats["unmapped"]["qasper"] == 1
    assert test_stats["unmapped_rate"]["qasper"] == round(1 / 3, 4)
    for key in (
        "queries",
        "papers",
        "by_source",
        "avg_positives",
        "p95_positives",
        "max_positives",
        "partially_mapped",
        "evidence_items_ambiguous",
        "multi_positive_share",
        "overlap_p50",
    ):
        assert key in test_stats
    assert d["splits"]["train"]["overlap_p50"]["synthetic"] == 0.0  # fresh words only
    assert test_stats["max_positives"] == 1 and test_stats["p95_positives"] == 1
    assert d["chunks_digest"] == pipeline._sha256([settings.chunks_path])
    assert json.loads((settings.metrics_dir / "eval_dataset.json").read_text()) == d

    # --- MLflow run with the dataset digest ---
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    runs = mlflow.search_runs(experiment_names=["eval-dataset"], output_format="list")
    assert len(runs) == 1
    assert len(runs[0].data.tags["dataset_digest"]) == 64
    inputs = {i.dataset.name for i in mlflow.get_run(runs[0].info.run_id).inputs.dataset_inputs}
    assert inputs == {"eval-train", "eval-val", "eval-test"}
    assert runs[0].data.metrics["splits.test.queries"] == test_stats["queries"]
    assert runs[0].data.tags["chunks_digest"] == d["chunks_digest"]
    assert runs[0].data.metrics["synth.passed_filters"] == 4  # eval_synth stats logged too

    # --- hand audit through the CLI: 2 judged questions, the human accepts both ---
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    result = CliRunner().invoke(app, ["eval", "audit", "--n", "5"], input="y\ny\n")
    assert result.exit_code == 0, result.output
    assert "Agreement with the judge: 0.5 on 2 questions" in result.output
    assert len(pipeline.audit_path(settings).read_text().splitlines()) == 2
    # rerun with everything answered: no prompts, same summary
    result = CliRunner().invoke(app, ["eval", "audit", "--n", "5"])
    assert result.exit_code == 0, result.output
    assert "Resuming: 2/2 already answered" in result.output
    assert "Agreement with the judge: 0.5 on 2 questions" in result.output


def test_label_fails_if_a_paper_is_in_two_splits(settings: Settings) -> None:
    settings.processed_dir.mkdir(parents=True)
    paper = synth_paper("2401.99999")
    settings.chunks_path.write_text(
        "".join(c.model_dump_json() + "\n" for c in chunk_paper(paper, count_words, 300, 50))
    )
    evidence = paper.sections[0].text.split(". ")[0]

    def question(qid: str, split: str) -> Question:
        return Question.model_validate(
            {
                "query_id": qid,
                "query": "q",
                "raw_question": "q",
                "answer": None,
                "source": "synthetic",
                "paper_id": paper.paper_id,
                "evidence": [evidence],
                "split": split,
            }
        )

    settings.eval_dir.mkdir(parents=True)
    pipeline.synth_questions_path(settings).write_text(
        question("synth:a", "train").model_dump_json()
        + "\n"
        + question("synth:b", "test").model_dump_json()
        + "\n"
    )
    with pytest.raises(ValueError, match="more than one split"):
        pipeline.run_label(settings)


def test_synth_cli_fails_on_cache_misses_unless_partial(
    settings: Settings, corpus: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    result = CliRunner().invoke(app, ["eval", "synth"])  # nothing cached at all
    assert result.exit_code == 1
    assert "Not in the cache: 12 generator answers, 0 judge answers" in result.output
    assert "no generator answer is cached" in result.output

    result = CliRunner().invoke(app, ["eval", "synth", "--allow-partial"])
    assert result.exit_code == 0, result.output
    assert "Warning: partial dataset" in result.output


def fill_synth_only(settings: Settings) -> None:
    """Every generator answer cached (all usable); no judge answers."""
    cache = pipeline.JsonlCache(pipeline.cache_dir(settings), "synth")
    for passage, _ in pipeline.plan_passages(settings):
        reply = synth_reply(fresh_question(), first_sentence(passage))
        cache.put(build_request(passage, settings.qa_model).key, settings.qa_model, reply)


def test_synth_cli_fails_on_missing_judge_answers(
    settings: Settings, corpus: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fill_synth_only(settings)
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    result = CliRunner().invoke(app, ["eval", "synth"])
    assert result.exit_code == 1
    assert "Not in the cache: 0 generator answers, 4 judge answers" in result.output


def test_judge_requests_one_per_candidate_and_uncached_ones_are_missing(
    settings: Settings, corpus: dict[str, str]
) -> None:
    fill_synth_only(settings)
    reqs = pipeline._requests(settings, "judge")
    assert len(reqs) == 4 and len({r.key for r in reqs}) == 4  # 4 candidates x 1
    assert all("Passage:" not in r.messages[1]["content"] for r in reqs)
    plan = pipeline.plan_passages(settings, splits=pipeline.JUDGED_SPLITS)
    candidates, _ = pipeline.build_candidates(settings, plan, Counter())
    stats: Counter[str] = Counter()
    verdicts = pipeline.judge_candidates(settings, candidates, stats)
    assert len(verdicts) == 4 and set(verdicts.values()) == {None}
    assert stats["judge_cache_misses"] == 4 and stats["judge_cache_hits"] == 0


def test_failing_synth_run_keeps_the_dvc_outputs(
    settings: Settings, corpus: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fill_synth_only(settings)  # 4 of 16 requests (the judge's) missing: 25%
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    result = CliRunner().invoke(app, ["eval", "synth"])
    assert result.exit_code == 1
    questions, metrics = pipeline.partial_paths(settings)
    assert str(questions) in result.output and "--allow-partial" in result.output
    assert not pipeline.synth_questions_path(settings).exists()  # no new DVC output
    assert not (settings.metrics_dir / "eval_synth.json").exists()
    assert questions.exists() and json.loads(metrics.read_text())["blocked"] is True

    # Under the limit: the outputs are written, with a warning listing the misses.
    lenient = settings.model_copy(update={"synth_max_missing_rate": 0.3})
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: lenient)
    result = CliRunner().invoke(app, ["eval", "synth"])
    assert result.exit_code == 0, result.output
    assert "Warning: continuing without them: 4 val/test questions are not judged" in result.output
    assert pipeline.synth_questions_path(settings).exists()
    assert json.loads((settings.metrics_dir / "eval_synth.json").read_text())["blocked"] is False


def _result(requests: int, misses: int, judge_requests: int = 0, judge_missing: int = 0) -> dict:
    return {
        "requests": requests,
        "cache_hits": requests - misses,
        "cache_misses": misses,
        "judge": {"requests": judge_requests, "missing": judge_missing},
    }


def test_missing_rate_limit(settings: Settings) -> None:
    assert settings.synth_max_missing_rate == 0.005
    problems, rate, blocking = pipeline.missing_problems(settings, _result(1000, 1))
    assert problems == ["1 generator answers are missing"] and rate == 0.001 and not blocking
    problems, rate, blocking = pipeline.missing_problems(settings, _result(800, 0, 200, 100))
    assert problems == ["100 val/test questions are not judged yet"] and rate == 0.1 and blocking
    assert pipeline.missing_problems(settings, _result(5, 5))[2]  # nothing cached
    assert pipeline.missing_problems(settings, _result(5, 0)) == ([], 0.0, False)


def test_synth_cli_one_miss_in_a_thousand_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(result: dict[str, Any]) -> Any:
        def run(settings: Settings, **kwargs: Any) -> dict[str, Any]:
            problems, rate, blocking = pipeline.missing_problems(settings, result)
            blocked = blocking and not kwargs["allow_partial"]
            return {
                **result,
                "judge": {**result["judge"], "accepted": 0, "rejected": 0},
                "passages": result["requests"],
                "generated": 0,
                "skipped": 0,
                "parse_errors": 0,
                "rejected": {},
                "kept": {},
                "overlap_p50": None,
                "missing_rate": rate,
                "max_missing_rate": settings.synth_max_missing_rate,
                "missing_problems": problems,
                "over_missing_limit": blocking,
                "blocked": blocked,
                "questions_path": "q",
                "metrics_path": "m",
            }

        return run

    settings = Settings(_env_file=None)
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    monkeypatch.setattr(pipeline, "run_synth", fake_run(_result(1000, 1)))
    result = CliRunner().invoke(app, ["eval", "synth"])
    assert result.exit_code == 0, result.output
    assert "Warning: continuing without them: 1 generator answers are missing" in result.output
    monkeypatch.setattr(pipeline, "run_synth", fake_run(_result(1000, 100)))
    result = CliRunner().invoke(app, ["eval", "synth"])
    assert result.exit_code == 1
    assert "10.00% of the requests" in result.output


def test_judge_export_refuses_train() -> None:
    args = ["eval", "synth-export", "--kind", "judge", "--split", "train"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "only checks val and test" in result.output


def test_import_keeps_answers_beyond_the_last_export(
    settings: Settings, corpus: dict[str, str]
) -> None:
    held_split = assign_split(corpus["held_out"], settings.eval_seed, settings.eval_split_ratios)
    exported = pipeline.run_synth_export(settings, "synth", split=held_split)
    assert exported["exported"] == 4  # only the held-out paper's passages in the requests file
    plan = list(pipeline.plan_passages(settings))  # 8 train + 4 held-out passages
    rows = [{"key": build_request(p, settings.qa_model).key, "text": "{}"} for p, _ in plan]
    responses = settings.eval_dir / "synth_responses.jsonl"
    responses.write_text("".join(json.dumps(r) + "\n" for r in rows))
    stats = pipeline.run_import(settings, responses)
    assert (stats["imported"], stats["ignored_unknown_keys"]) == (12, 0)  # train answers kept
    again = pipeline.run_import(settings, responses)
    assert (again["imported"], again["duplicates"]) == (0, 12)


def test_qasper_papers_need_their_id_file(settings: Settings, corpus: dict[str, str]) -> None:
    pipeline.qasper_dir(settings).joinpath("paper_ids.txt").unlink()
    with pytest.raises(FileNotFoundError, match="qasper-download"):
        list(pipeline.plan_passages(settings))


def test_qasper_download_writes_metrics(settings: Settings, corpus: dict[str, str]) -> None:
    # Every archive's files are present, so nothing is downloaded.
    (pipeline.qasper_dir(settings) / "qasper-train-v0.3.json").write_text("{}")
    stats = pipeline.run_qasper_download(settings)
    saved = json.loads((settings.metrics_dir / "qasper_download.json").read_text())
    assert saved["paper_ids"] == stats["paper_ids"] == 3
    assert saved["splits"]["test"]["papers"] == stats["splits"]["test"]["papers"] == 2
    assert saved["splits"]["dev"]["papers"] == 1


def test_import_needs_the_exported_requests(settings: Settings, tmp_path: Path) -> None:
    responses = tmp_path / "judge_responses.jsonl"
    responses.write_text('{"key": "k", "text": "t"}\n')
    with pytest.raises(FileNotFoundError):
        pipeline.run_import(settings, responses)
    with pytest.raises(ValueError, match="--kind"):
        pipeline.run_import(settings, tmp_path / "answers.jsonl")


# ---------- retrieval ----------


EVIDENCE = "low rank adapters"


def chunk(chunk_id: str, text: str = f"We train {EVIDENCE} only.") -> Chunk:
    paper_id = chunk_id.split("#")[0]
    return Chunk(chunk_id=chunk_id, paper_id=paper_id, title="t", section="s", text=text)


class FakeRetriever:
    """Returns a fixed ranking per query, whatever the mode."""

    RANKINGS: ClassVar[dict[str, list[str]]] = {
        "q1": ["A#0", "A#1", "A#2"],  # positive at rank 2
        "q2": ["B#0", "B#1"],  # 1 of 2 positives at rank 1
        "q3": ["C#0", "C#1"],  # positive not found
    }

    def __init__(self, indexed: set[str] | None = None, text: str | None = None) -> None:
        ids = {cid for ranking in self.RANKINGS.values() for cid in ranking}
        self.indexed = indexed if indexed is not None else ids | {"B#5", "C#9"}
        self.text = text  # None: chunks hold the evidence

    def _chunk(self, cid: str) -> Chunk:
        return chunk(cid) if self.text is None else chunk(cid, self.text)

    def search(self, query: str, k: int, mode: str) -> list[Hit]:
        return [Hit(self._chunk(cid), 1.0) for cid in self.RANKINGS[query][:k]]

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        return {cid: self._chunk(cid) for cid in chunk_ids if cid in self.indexed}


class FakeMlflow:
    def __init__(self) -> None:
        self.params: dict[str, Any] = {}
        self.metrics: dict[str, float] = {}
        self.tags: dict[str, str] = {}
        self.artifacts: list[str] = []

    def log_params(self, params: dict[str, Any]) -> None:
        self.params |= params

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self.metrics |= metrics

    def set_tag(self, key: str, value: str) -> None:
        self.tags[key] = value

    def log_artifact(self, path: str) -> None:
        self.artifacts.append(path)


def write_val(settings: Settings) -> None:
    """val.jsonl, plus the chunks.jsonl it was labelled from and its digest in eval_dataset.json."""
    queries = [
        EvalQuery(query_id="1", query="q1", positive_chunk_ids=["A#1"], answer=None,
                  source="qasper", paper_id="A", evidence=["other words", EVIDENCE]),
        EvalQuery(query_id="2", query="q2", positive_chunk_ids=["B#0", "B#5"], answer=None,
                  source="synthetic", paper_id="B", evidence=[EVIDENCE]),
        EvalQuery(query_id="3", query="q3", positive_chunk_ids=["C#9"], answer=None,
                  source="synthetic", paper_id="C", evidence=[EVIDENCE]),
    ]  # fmt: skip
    settings.eval_dir.mkdir(parents=True)
    pipeline.split_path(settings, "val").write_text(
        "".join(q.model_dump_json() + "\n" for q in queries)
    )
    settings.processed_dir.mkdir(parents=True)
    settings.chunks_path.write_text(chunk("A#1").model_dump_json() + "\n")
    write_digest(settings, "eval_dataset", pipeline._sha256([settings.chunks_path]))


def write_digest(settings: Settings, name: str, digest: str) -> None:
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    (settings.metrics_dir / f"{name}.json").write_text(json.dumps({"chunks_digest": digest}))


def test_run_retrieval_aggregates(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    write_val(settings)
    write_digest(settings, "index", pipeline._sha256([settings.chunks_path]))
    monkeypatch.setattr(
        "paperpilot.indexing.pipeline.load_retriever", lambda settings: FakeRetriever()
    )
    fake = FakeMlflow()

    @contextmanager
    def fake_run(settings: Settings, experiment: str, run_name: str) -> Iterator[FakeMlflow]:
        assert experiment == "eval-retrieval"
        yield fake

    monkeypatch.setattr(pipeline, "mlflow_run", fake_run)

    stats = pipeline.run_retrieval(settings, "val", ("dense", "bm25"))
    assert set(stats["modes"]) == {"dense", "bm25"}
    dense = stats["modes"]["dense"]
    assert dense["qasper"]["recall@5"]["mean"] == 1.0
    assert dense["qasper"]["mrr@10"]["mean"] == 0.5
    synthetic = dense["synthetic"]
    assert synthetic["queries"] == 2 and synthetic["papers"] == 2
    assert synthetic["recall@5"]["mean"] == 0.5  # hit rate: q2 hit, q3 miss
    assert synthetic["recall_frac@5"]["mean"] == 0.25  # q2 found 1 of 2 positives
    assert synthetic["mrr@10"]["mean"] == 0.5
    assert dense["all"]["recall@5"]["mean"] == pytest.approx(2 / 3, abs=1e-4)
    ci = dense["all"]["recall@5"]
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    for name in pipeline.METRICS:
        assert name in dense["all"]

    assert json.loads((settings.metrics_dir / "eval_retrieval.json").read_text()) == stats
    assert fake.metrics["dense.all.recall_at_5.mean"] == pytest.approx(2 / 3, abs=1e-4)
    assert fake.params["split"] == "val"
    assert "dataset_digest" in fake.tags and fake.artifacts
    assert (
        fake.tags["chunks_digest"]
        == stats["chunks_digest"]
        == pipeline._sha256([settings.chunks_path])
    )


def test_run_retrieval_writes_rankings(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    write_val(settings)
    write_digest(settings, "index", pipeline._sha256([settings.chunks_path]))
    monkeypatch.setattr(
        "paperpilot.indexing.pipeline.load_retriever", lambda settings: FakeRetriever()
    )
    fake = FakeMlflow()

    @contextmanager
    def fake_run(settings: Settings, experiment: str, run_name: str) -> Iterator[FakeMlflow]:
        yield fake

    monkeypatch.setattr(pipeline, "mlflow_run", fake_run)
    stats = pipeline.run_retrieval(settings, "val", ("dense", "bm25"))
    assert stats["retriever"] == "base"
    path = settings.eval_dir / "rankings" / "val-base.jsonl"
    rows = [json.loads(line) for line in path.open()]
    assert [r["query_id"] for r in rows] == ["1", "2", "3"]
    assert rows[0]["source"] == "qasper" and rows[0]["paper_id"] == "A"
    assert rows[0]["modes"]["dense"]["ranked"] == ["A#0", "A#1", "A#2"]
    assert rows[0]["modes"]["bm25"]["scores"]["mrr@10"] == 0.5
    assert set(rows[2]["modes"]["dense"]["scores"]) == set(pipeline.METRICS)
    assert str(path) in fake.artifacts


def test_fine_tuned_retrieval_never_writes_the_dvc_metric(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_val(settings)
    write_digest(settings, "index", pipeline._sha256([settings.chunks_path]))
    manifest = settings.data_dir / "index_runs" / "ft-v1" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps({"chunks_digest": pipeline._sha256([settings.chunks_path]), "model_digest": "d"})
    )
    seen: list[str] = []

    def load(s: Settings) -> FakeRetriever:
        seen.append(s.retriever)
        return FakeRetriever()

    monkeypatch.setattr("paperpilot.indexing.pipeline.load_retriever", load)
    fake = FakeMlflow()

    @contextmanager
    def fake_run(settings: Settings, experiment: str, run_name: str) -> Iterator[FakeMlflow]:
        assert run_name.endswith("-ret_ft-v1")
        yield fake

    monkeypatch.setattr(pipeline, "mlflow_run", fake_run)
    stats = pipeline.run_retrieval(settings, "val", ("dense",), retriever="ft-v1")
    assert seen == ["ft-v1"]
    assert not (settings.metrics_dir / "eval_retrieval.json").exists()
    saved = settings.metrics_dir / "embedder" / "eval-val-ft-v1.json"
    assert json.loads(saved.read_text()) == stats
    assert stats["retriever"] == "ft-v1" and stats["model_digest"] == "d"
    assert (settings.eval_dir / "rankings" / "val-ft-v1.jsonl").exists()
    assert not (settings.eval_dir / "rankings" / "val-base.jsonl").exists()
    assert fake.params["retriever"] == "ft-v1" and fake.tags["model_digest"] == "d"


def test_base_test_run_never_overwrites_the_val_metric(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_val(settings)
    write_digest(settings, "index", pipeline._sha256([settings.chunks_path]))
    test_path = pipeline.split_path(settings, "test")
    test_path.write_text(pipeline.split_path(settings, "val").read_text())
    val_metric = settings.metrics_dir / "eval_retrieval.json"
    val_metric.write_text('{"split": "val"}')
    monkeypatch.setattr(
        "paperpilot.indexing.pipeline.load_retriever", lambda settings: FakeRetriever()
    )

    @contextmanager
    def fake_run(settings: Settings, experiment: str, run_name: str) -> Iterator[FakeMlflow]:
        yield FakeMlflow()

    monkeypatch.setattr(pipeline, "mlflow_run", fake_run)
    with pytest.raises(ValueError, match="final"):
        pipeline.run_retrieval(settings, "test", ("dense",))
    stats = pipeline.run_retrieval(settings, "test", ("dense",), final=True)
    assert json.loads(val_metric.read_text()) == {"split": "val"}
    saved = settings.metrics_dir / "final_test-base.json"
    assert json.loads(saved.read_text()) == stats and stats["reopened"] is False
    assert (settings.eval_dir / "rankings" / "test-base.jsonl").exists()


def test_test_split_is_scored_once_unless_reopened(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_val(settings)
    write_digest(settings, "index", pipeline._sha256([settings.chunks_path]))
    pipeline.split_path(settings, "test").write_text(
        pipeline.split_path(settings, "val").read_text()
    )
    loads: list[str] = []

    def load(s: Settings) -> FakeRetriever:
        loads.append(s.retriever)
        return FakeRetriever()

    monkeypatch.setattr("paperpilot.indexing.pipeline.load_retriever", load)

    @contextmanager
    def fake_run(settings: Settings, experiment: str, run_name: str) -> Iterator[FakeMlflow]:
        yield FakeMlflow()

    monkeypatch.setattr(pipeline, "mlflow_run", fake_run)
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    first = pipeline.run_retrieval(settings, "test", ("dense",), final=True)
    saved = settings.metrics_dir / "final_test-base.json"

    runner = CliRunner()
    refused = runner.invoke(app, ["eval", "retrieval", "--split", "test", "--final"])
    assert refused.exit_code == 1 and "--reopen" in refused.output
    assert json.loads(saved.read_text()) == first and loads == ["base"]
    no_final = runner.invoke(app, ["eval", "retrieval", "--split", "val", "--reopen"])
    assert no_final.exit_code != 0 and loads == ["base"]

    ok = runner.invoke(
        app, ["eval", "retrieval", "--split", "test", "--final", "--reopen", "--mode", "dense"]
    )
    assert ok.exit_code == 0, ok.output
    again = json.loads(saved.read_text())
    assert again["reopened"] is True and again["reopened_at"]
    [prev] = settings.metrics_dir.glob("final_test-base.json.*.prev")
    assert json.loads(prev.read_text()) == first
    assert len(list((settings.eval_dir / "rankings").glob("test-base.jsonl.*.prev"))) == 1


def test_retrieval_metrics_names() -> None:
    assert pipeline.retrieval_metrics_name("val", "base") == "eval_retrieval"
    assert pipeline.retrieval_metrics_name("train", "base") == "eval_retrieval-train"
    assert pipeline.retrieval_metrics_name("test", "base") == "final_test-base"
    assert pipeline.retrieval_metrics_name("test", "ft-v1") == "final_test-ft-v1"
    assert pipeline.retrieval_metrics_name("val", "ft-v1") == "embedder/eval-val-ft-v1"


def test_eval_retrieval_test_split_needs_final(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)

    def fake_run_retrieval(
        s: Settings, split: str, modes: Any, final: bool = False, reopen: bool = False
    ) -> dict[str, Any]:
        assert final == (split == "test")
        calls.append((split, s.retriever))
        return {"modes": {}, "queries": 0, "retriever": s.retriever}

    monkeypatch.setattr(pipeline, "run_retrieval", fake_run_retrieval)
    runner = CliRunner()
    refused = runner.invoke(app, ["eval", "retrieval", "--split", "test"])
    assert refused.exit_code == 2 and not calls  # usage error; text is colour-wrapped on CI
    ok = runner.invoke(app, ["eval", "retrieval", "--split", "test", "--final"])
    assert ok.exit_code == 0, ok.output
    ok = runner.invoke(app, ["eval", "retrieval", "--retriever", "ft-v1"])
    assert ok.exit_code == 0, ok.output
    assert calls == [("test", "base"), ("val", "ft-v1")]


def test_run_retrieval_fails_if_positives_are_not_indexed(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_val(settings)
    stale = FakeRetriever(indexed={"A#1", "B#0", "B#5"})  # C#9 missing: index from other chunks
    monkeypatch.setattr("paperpilot.indexing.pipeline.load_retriever", lambda settings: stale)
    with pytest.raises(ValueError, match=r"1 of the 4 positive chunk ids .* C#9"):
        pipeline.run_retrieval(settings, "val", ("bm25",))
    assert not (settings.metrics_dir / "eval_retrieval.json").exists()


def test_run_retrieval_fails_after_rechunking(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_val(settings)
    monkeypatch.setattr(
        "paperpilot.indexing.pipeline.load_retriever", lambda settings: FakeRetriever()
    )
    settings.chunks_path.write_text(chunk("A#1", "re-chunked").model_dump_json() + "\n")
    with pytest.raises(ValueError, match="eval label"):  # labels from the old chunks.jsonl
        pipeline.run_retrieval(settings, "val", ("bm25",))

    write_digest(settings, "eval_dataset", pipeline._sha256([settings.chunks_path]))
    write_digest(settings, "index", "digest-of-the-old-chunks")
    with pytest.raises(ValueError, match="paperpilot index"):  # index from the old chunks.jsonl
        pipeline.run_retrieval(settings, "val", ("bm25",))
    assert not (settings.metrics_dir / "eval_retrieval.json").exists()


def test_run_retrieval_fails_if_indexed_text_changed(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_val(settings)  # no digest in index.json (an index built before it was recorded)
    changed = FakeRetriever(text="Same ids, but the text of another chunker run.")
    monkeypatch.setattr("paperpilot.indexing.pipeline.load_retriever", lambda settings: changed)
    with pytest.raises(ValueError, match=r"3 of the 3 queries .* no indexed positive"):
        pipeline.run_retrieval(settings, "val", ("bm25",))
    assert not (settings.metrics_dir / "eval_retrieval.json").exists()


def test_flatten_metrics_skips_non_numbers() -> None:
    stats = {"a": {"recall@5": 1, "b": None, "c": "x", "d": True}, "e": 2.5}
    flat = pipeline.flatten_metrics(stats)
    assert flat == {"a.recall_at_5": 1.0, "e": 2.5}


# ---------- hand audit: saved per answer, resumable ----------


def audit_candidate(i: int) -> pipeline.Candidate:
    question = Question(
        query_id=f"synth:{i}",
        query=f"Question {i}?",
        raw_question=f"Question {i}?",
        answer=None,
        source="synthetic",
        paper_id="2401.00001",
        evidence=["e"],
        split="val",
    )
    passage = Passage(
        passage_id=f"2401.00001:p{i}", paper_id="2401.00001", title="T", section="S", text="x"
    )
    return pipeline.Candidate(question=question, passage=passage, overlap=0.0)


def test_audit_summary_from_rows_uses_latest_row_of_the_sample(tmp_path: Path) -> None:
    rows = [
        {"query_id": "a", "judge": True, "human": False},
        {"query_id": "a", "judge": True, "human": True},  # re-answered: latest wins
        {"query_id": "b", "judge": False, "human": False},
        {"query_id": "old", "judge": True, "human": False},  # not in the current sample
    ]
    stats = pipeline.audit_summary(rows, tmp_path / "audit.jsonl", {"a": True, "b": False})
    assert stats["items"] == 2
    assert stats["agreement"] == 1.0
    assert stats["human_accept_rate"] == 0.5
    assert pipeline.audit_summary([], tmp_path, {"a": True})["agreement"] is None


def test_audit_summary_compares_with_the_current_judge(tmp_path: Path) -> None:
    # saved under an older judge that said yes; the current judge says no
    rows = [{"query_id": "a", "judge": True, "human": False}]
    stats = pipeline.audit_summary(rows, tmp_path / "audit.jsonl", {"a": False})
    assert stats["agreement"] == 1.0
    stats = pipeline.audit_summary(rows, tmp_path / "audit.jsonl", {"a": True})
    assert stats["agreement"] == 0.0


def test_judge_parse_errors_are_warned(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    class Garbled:
        def complete(self, req: Any) -> str:
            return "not json"

    stats: Counter[str] = Counter()
    with caplog.at_level("WARNING"):
        verdicts = pipeline.judge_candidates(settings, [audit_candidate(1)], stats, Garbled())
    assert verdicts == {"synth:1": None}
    assert stats["judge_parse_errors"] == 1
    assert "1 judge replies are unparseable" in caplog.text


def test_audit_row_records_the_judge(settings: Settings) -> None:
    row = pipeline.audit_row(audit_candidate(1), True, False, settings.judge_model)
    assert row["judge"] is True
    assert row["judge_model"] == settings.judge_model
    assert row["judge_prompt_version"] == judge.JUDGE_PROMPT_VERSION


def test_read_audit_rows_ignores_truncated_last_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "audit.jsonl"
    good = json.dumps({"query_id": "a", "judge": True, "human": True})
    path.write_text(good + '\n{"query_id": "b", "ju')
    with caplog.at_level("WARNING"):
        assert [r["query_id"] for r in pipeline.read_audit_rows(path)] == ["a"]
    assert "unreadable" in caplog.text
    # appending after a truncated line starts a fresh line, so the new row is readable
    pipeline.append_audit_row(path, pipeline.audit_row(audit_candidate(3), True, False, "m"))
    assert [r["query_id"] for r in pipeline.read_audit_rows(path)] == ["a", "synth:3"]
    assert pipeline.read_audit_rows(tmp_path / "missing.jsonl") == []


def test_audit_cli_saves_each_answer_and_resumes(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [(audit_candidate(i), i % 2 == 0) for i in range(3)]  # judge: yes, no, yes
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    monkeypatch.setattr(pipeline, "audit_sample", lambda _settings, _n: items)
    path = pipeline.audit_path(settings)

    # the session ends after one answer (input runs out = Ctrl-C): that answer is on disk
    result = CliRunner().invoke(app, ["eval", "audit"], input="y\n")
    assert result.exit_code == 130, result.output
    assert "1/3 answers saved" in result.output
    assert [r["query_id"] for r in pipeline.read_audit_rows(path)] == ["synth:0"]

    # rerun: skips the answered item, asks only the other two
    result = CliRunner().invoke(app, ["eval", "audit"], input="y\ny\n")
    assert result.exit_code == 0, result.output
    assert "Resuming: 1/3 already answered" in result.output
    assert "Question 0?" not in result.output
    assert result.output.count("Clear without the passage") == 2
    assert [r["query_id"] for r in pipeline.read_audit_rows(path)] == [
        "synth:0",
        "synth:1",
        "synth:2",
    ]
    assert "Agreement with the judge: 0.6667 on 3 questions (you accepted 1.0)" in result.output

    # --restart deletes the saved answers
    result = CliRunner().invoke(app, ["eval", "audit", "--restart"], input="n\nn\nn\n")
    assert result.exit_code == 0, result.output
    assert "Resuming" not in result.output
    assert "Agreement with the judge: 0.3333 on 3 questions (you accepted 0.0)" in result.output
    assert len(pipeline.read_audit_rows(path)) == 3

    # --restart with nothing to audit keeps the saved answers
    monkeypatch.setattr(pipeline, "audit_sample", lambda _settings, _n: [])
    result = CliRunner().invoke(app, ["eval", "audit", "--restart"])
    assert result.exit_code == 1, result.output
    assert len(pipeline.read_audit_rows(path)) == 3
