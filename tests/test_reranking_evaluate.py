"""Part 6 fetch, candidates and reranker eval on fakes (no model, index, network or GPU)."""

import hashlib
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import _sha256, rankings_path
from paperpilot.evaluation.qasper import strip_paper_suffix
from paperpilot.evaluation.schema import EvalQuery
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Hit
from paperpilot.reranking import evaluate, fetch, names
from paperpilot.reranking.schema import CandidateRow
from paperpilot.training import select, views
from paperpilot.training.pipeline import final_test_outputs

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ("A", "B", "C")
PER_PAPER = 30
N = 25  # rerank_candidates in these tests (> DEPTH_VIEW, so depth 20 differs)


def chunk(cid: str) -> Chunk:
    paper = cid.rpartition("#")[0]
    return Chunk(chunk_id=cid, paper_id=paper, title=f"T{paper}", section="S", text=f"text {cid}")


CHUNKS = {f"{p}#{i}": chunk(f"{p}#{i}") for p in PAPERS for i in range(PER_PAPER)}


def query(qid: str, paper: str, positive: str, source: str = "qasper") -> EvalQuery:
    text = f"question {qid}" + (f' (paper: "T{paper}")' if source == "qasper" else "")
    return EvalQuery(
        query_id=qid, query=text, positive_chunk_ids=[positive], answer=None, source=source,
        paper_id=paper, evidence=["e"],
    )  # fmt: skip


QUERIES = [
    query("q1", "A", "A#12"),  # stage-1 rank 13: the reranker lifts it
    query("q2", "B", "B#3"),  # rank 4: already in the top 5
    query("q3", "C", "C#22", "synthetic"),  # rank 23: beyond depth 20
    query("q4", "C", "C#0"),  # rank 1
]
PAPER_OF_QUERY = {q.query: q.paper_id for q in QUERIES} | {
    strip_paper_suffix(q.query): q.paper_id for q in QUERIES
}


def stage1_ids(paper: str) -> list[str]:
    """The fake stage-1 order: the query's paper in chunk order, then the other papers."""
    return [f"{paper}#{i}" for i in range(PER_PAPER)] + [
        f"{p}#{i}" for p in PAPERS if p != paper for i in range(PER_PAPER)
    ]


class FakeSearcher:
    def __init__(self) -> None:
        self.asked: list[tuple[int, str]] = []

    def search(self, query: str, k: int = 5, mode: Any = "hybrid") -> list[Hit]:
        self.asked.append((k, mode))
        ids = stage1_ids(PAPER_OF_QUERY[query])[:k]
        return [Hit(CHUNKS[c], 1.0 - i / 100) for i, c in enumerate(ids)]

    def search_paper(self, query: str, paper_id: str, k: int = 5) -> list[Hit]:
        return [Hit(CHUNKS[f"{paper_id}#{i}"], 0.5) for i in range(k)]


# The reranker's preferred chunks; it only "understands" queries with the title suffix.
PREFERRED = {"A#12": 5.0, "C#22": 3.0, "B#22": 9.0}
RAW = {strip_paper_suffix(q.query) for q in QUERIES if q.source == "qasper"}


class FakeReranker:
    def __init__(self) -> None:
        self.pairs = 0
        self.truncated = 0
        self.queries: list[str] = []

    def score(self, query: str, chunks: Sequence[Chunk]) -> np.ndarray:
        self.queries.append(query)
        self.pairs += len(chunks)
        self.truncated += 1
        if query in RAW:
            return np.zeros(len(chunks), dtype=np.float32)  # raw question: stage-1 order kept
        return np.array([PREFERRED.get(c.chunk_id, 0.0) for c in chunks], dtype=np.float32)


class Clock:
    """Each call advances 0.1 s, so every scored query takes 0.1 s."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 0.1
        return self.t


@pytest.fixture
def logged(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []

    class Fake:
        def __init__(self, run: dict[str, Any]) -> None:
            self.run = run

        def log_params(self, params: dict[str, Any]) -> None:
            self.run.setdefault("params", {}).update(params)

        def log_metrics(self, metrics: dict[str, float]) -> None:
            self.run.setdefault("metrics", {}).update(metrics)

        def log_metric(self, key: str, value: float) -> None:
            self.run.setdefault("metrics", {})[key] = value

        def set_tag(self, key: str, value: str) -> None:
            self.run.setdefault("tags", {})[key] = value

        def log_artifact(self, path: str) -> None:
            self.run.setdefault("artifacts", []).append(path)

    @contextmanager
    def fake_run(settings: Settings, experiment: str, run_name: str) -> Iterator[Any]:
        runs.append({"experiment": experiment, "name": run_name})
        yield Fake(runs[-1])

    monkeypatch.setattr(evaluate, "mlflow_run", fake_run)
    return runs


def write_lines(path: Path, rows: Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join((r.model_dump_json() if hasattr(r, "model_dump_json") else json.dumps(r)) + "\n"
                for r in rows)
    )  # fmt: skip


def write_stage1(settings: Settings, split: Any, ranked: dict[str, list[str]]) -> None:
    rows = [{"query_id": qid, "modes": {"dense": {"ranked": r}}} for qid, r in ranked.items()]
    write_lines(rankings_path(settings, split, "base"), rows)


STAGE1 = {q.query_id: stage1_ids(q.paper_id)[:10] for q in QUERIES}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        metrics_dir=tmp_path / "metrics",
        models_dir=tmp_path / "models",
        qdrant_location=str(tmp_path / "index" / "qdrant"),
        rerank_candidates=N,
        device="cpu",
    )
    write_lines(s.chunks_path, list(CHUNKS.values()))
    s.metrics_dir.mkdir(parents=True)
    digest = _sha256([s.chunks_path])
    (s.metrics_dir / "eval_dataset.json").write_text(json.dumps({"chunks_digest": digest}))
    for split in ("val", "test"):
        write_lines(s.eval_dir / f"{split}.jsonl", QUERIES)
        write_stage1(s, split, STAGE1)
    return s


def fetched(settings: Settings, name: str = "ms-minilm") -> Path:
    local = names.model_dir(settings, name)
    local.mkdir(parents=True, exist_ok=True)
    (local / "model.safetensors").write_bytes(b"weights " + name.encode())
    return local


def candidates(settings: Settings, split: Any = "val", **kw: Any) -> dict[str, Any]:
    return evaluate.run_candidates(settings, split, "base", searcher=FakeSearcher(), **kw)


def rerank(
    settings: Settings, split: Any = "val", name: str = "ms-minilm", **kw: Any
) -> dict[str, Any]:
    fetched(settings, name)
    return evaluate.run_eval(
        settings, split, "base", name, scorer=FakeReranker(), clock=Clock(), **kw
    )


def as_final(settings: Settings, **kw: Any) -> dict[str, Any]:
    """The test-split arguments `pipeline.run_final` passes: final=True and what was opened
    when it started (here: now)."""
    return {"final": True, "_opened_before": evaluate.opened_test_outputs(settings), **kw}


# ---------- pure helpers ----------


def test_ranking_rows_work_with_select_compare() -> None:
    base = [evaluate.ranking_row(q, stage1_ids(q.paper_id)) for q in QUERIES]
    better = [evaluate.ranking_row(q, [*q.positive_chunk_ids, "X#1"]) for q in QUERIES]
    assert all(len(r["modes"]["dense"]["ranked"]) == 10 for r in base)  # cut at 10
    table = select.compare(base, better, seed=13, n_resamples=200, modes=evaluate.MODES)
    assert table["dense"]["qasper"]["recall@5"]["base"] == pytest.approx(2 / 3, abs=1e-4)
    assert table["dense"]["qasper"]["recall@5"]["candidate"] == 1.0
    assert table["dense"]["synthetic"]["queries"] == 1
    eligible, reasons = select.eligibility(table)
    assert isinstance(eligible, bool) and isinstance(reasons, list)
    assert base[0]["paper_top1"] == 1.0
    assert evaluate.ranking_row(QUERIES[0], ["B#1"])["paper_top1"] == 0.0
    assert evaluate.ranking_row(QUERIES[0], [])["paper_top1"] == 0.0


def test_reranked_ids_by_score_ties_keep_stage1_order() -> None:
    assert evaluate.reranked_ids(["a", "b", "c", "d"], [0.0, 2.0, 0.0, 1.0]) == ["b", "d", "a", "c"]


def test_candidate_recall_at_each_depth() -> None:
    rows = {
        q.query_id: CandidateRow(
            query_id=q.query_id, candidate_ids=stage1_ids(q.paper_id)[:50], scores=[0.0] * 50
        )
        for q in QUERIES
    }
    recall = evaluate.candidate_recall(QUERIES, rows, seed=13)
    qasper = recall["qasper"]  # positives at ranks 13, 4, 1
    assert [qasper[f"recall@{k}"]["mean"] for k in (5, 10, 20, 50)] == pytest.approx(
        [2 / 3, 2 / 3, 1.0, 1.0], abs=1e-4
    )
    syn = recall["synthetic"]  # rank 23
    assert [syn[f"recall@{k}"]["mean"] for k in (5, 10, 20, 50)] == [0.0, 0.0, 0.0, 1.0]


def test_agreement_check_threshold() -> None:
    ids = [f"P#{j}" for j in range(12)]
    rows = [
        CandidateRow(query_id=f"q{i}", candidate_ids=ids, scores=[0.0] * 12) for i in range(100)
    ]
    same = {r.query_id: r.candidate_ids[:10] for r in rows}
    assert evaluate.check_agreement(rows, same)["share"] == 1.0
    one_off = same | {"q0": ["P#1", "P#0", *same["q0"][2:]]}
    assert evaluate.check_agreement(rows, one_off)["agree"] == 99  # 99% passes
    two_off = one_off | {"q1": same["q1"][:9]}
    with pytest.raises(ValueError, match=r"98\.00% < 99%"):
        evaluate.check_agreement(rows, two_off)
    with pytest.raises(ValueError, match="no stage-1 ranking"):
        evaluate.check_agreement(rows, {"q0": same["q0"]})


def test_latency_stats() -> None:
    stats = evaluate.latency_stats([0.1 * i for i in range(1, 21)])  # 0.1 .. 2.0
    assert stats["n"] == 20
    assert stats["p50"] == pytest.approx(1.05)
    assert stats["p95"] == pytest.approx(1.9)  # nearest rank: the 19th of 20
    assert stats["max"] == pytest.approx(2.0) and stats["mean"] == pytest.approx(1.05)
    assert evaluate.latency_stats([0.3])["p95"] == 0.3
    assert evaluate.latency_stats([])["p95"] is None


# ---------- names / fetch ----------


def test_pipeline_source_is_local_only(settings: Settings) -> None:
    with pytest.raises(FileNotFoundError, match="reranker fetch ms-minilm"):
        names.model_source(settings, "ms-minilm", local_only=True)
    with pytest.raises(FileNotFoundError, match="reranker fetch ms-minilm"):
        names.local_digest(settings, "ms-minilm")
    local = fetched(settings)
    assert names.model_source(settings, "ms-minilm", local_only=True) == (str(local), None)
    expected = hashlib.sha256(b"weights ms-minilm").hexdigest()
    assert names.local_digest(settings, "ms-minilm") == expected


def test_fetch_downloads_the_pinned_revision_and_records_the_digest(settings: Settings) -> None:
    calls: list[tuple[str, str, str, list[str]]] = []

    def download(repo: str, revision: str, local_dir: str, ignore: list[str]) -> str:
        calls.append((repo, revision, local_dir, ignore))
        (Path(local_dir) / "model.safetensors").write_bytes(b"w")
        (Path(local_dir) / "config.json").write_text("{}")
        (Path(local_dir) / ".cache").mkdir()
        (Path(local_dir) / ".cache" / "x.lock").write_text("")
        return local_dir

    stats = fetch.run_fetch(settings, "bge-rr-base", download)
    hub, rev = names.HUB_RERANKERS["bge-rr-base"]
    assert calls == [(hub, rev, str(names.model_dir(settings, "bge-rr-base")), calls[0][3])]
    assert "onnx/*" in calls[0][3]
    assert stats["digest"] == hashlib.sha256(b"w").hexdigest()
    assert stats["digest"] == names.local_digest(settings, "bge-rr-base")
    assert stats["files"] == ["config.json", "model.safetensors"]
    saved = json.loads((settings.metrics_dir / "reranker" / "fetch-bge-rr-base.json").read_text())
    assert saved == stats

    with pytest.raises(ValueError, match="not a hub reranker"):
        fetch.run_fetch(settings, "ft-minilm", download)
    with pytest.raises(FileNotFoundError, match=r"no model\.safetensors"):
        fetch.run_fetch(settings, "ms-minilm", lambda *a: None)


# ---------- candidates ----------


def test_run_candidates_writes_candidates_none_rows_and_views(
    settings: Settings, logged: list[dict[str, Any]]
) -> None:
    searcher = FakeSearcher()
    stats = evaluate.run_candidates(settings, "val", "base", searcher=searcher)
    assert (N, "dense") in searcher.asked
    rows = {
        r.query_id: r
        for r in (
            CandidateRow.model_validate_json(line)
            for line in evaluate.candidates_path(settings, "val", "base").read_text().splitlines()
        )
    }
    assert all(len(r.candidate_ids) == N == len(r.scores) for r in rows.values())
    none = select.read_rankings(evaluate.rows_path(settings, "val", "base", "none"))
    for row in none:  # none = candidates[:10], in the rankings row format
        assert row["modes"]["dense"]["ranked"] == rows[row["query_id"]].candidate_ids[:10]
        assert set(row["modes"]["dense"]["scores"]) == {"recall@5", "recall_frac@5", "mrr@10",
                                                        "ndcg@10"}  # fmt: skip
    assert stats["agreement"] == {"queries": 4, "agree": 4, "share": 1.0, "min": 0.99}
    assert stats["recall"]["qasper"]["recall@20"]["mean"] == 1.0
    assert stats["recall"]["synthetic"]["recall@20"]["mean"] == 0.0
    assert "reopened" not in stats  # val
    # Part 5's bi-encoder views of this stage 1, in the run dir only
    out = evaluate.run_dir(settings, "val", "base")
    assert evaluate.two_stage_path(settings, "val", "base").exists()
    assert (out / "val-base-rawq.jsonl").exists()
    assert not views.view_rankings_path(settings, "val", "base", "two_stage").exists()
    metrics = json.loads(evaluate.metrics_path(settings, "val", "base", "candidates").read_text())
    assert metrics == stats
    assert logged[-1]["experiment"] == "reranker" and logged[-1]["name"] == "candidates-val-base"


def test_run_candidates_refuses_disagreeing_stage1(
    settings: Settings, logged: list[dict[str, Any]]
) -> None:
    write_stage1(settings, "val", STAGE1 | {"q1": list(reversed(STAGE1["q1"]))})
    with pytest.raises(ValueError, match="do not come from the evaluated"):
        candidates(settings)
    assert not evaluate.run_dir(settings, "val", "base").exists()  # nothing written
    rankings_path(settings, "val", "base").unlink()
    with pytest.raises(FileNotFoundError, match="retrieval eval"):
        candidates(settings)


# ---------- reranker eval ----------


def test_run_eval_reranks_and_reports(settings: Settings, logged: list[dict[str, Any]]) -> None:
    candidates(settings)
    with pytest.raises(FileNotFoundError, match="reranker fetch ms-minilm"):  # local dir only
        evaluate.run_eval(settings, "val", "base", "ms-minilm", scorer=FakeReranker())
    scorer = FakeReranker()
    fetched(settings)
    stats = evaluate.run_eval(settings, "val", "base", "ms-minilm", scorer=scorer, clock=Clock())

    rows = {r["query_id"]: r for r in select.read_rankings(
        evaluate.rows_path(settings, "val", "base", "ms-minilm"))}  # fmt: skip
    assert rows["q1"]["modes"]["dense"]["ranked"][:2] == ["A#12", "A#0"]  # lifted, ties stage 1
    assert rows["q2"]["modes"]["dense"]["ranked"][0] == "B#22"
    assert rows["q3"]["modes"]["dense"]["ranked"][0] == "C#22"
    cmp = stats["comparison"]  # reranker - none on the same candidates
    assert cmp["qasper"]["recall@5"]["base"] == pytest.approx(2 / 3, abs=1e-4)
    assert cmp["qasper"]["recall@5"]["candidate"] == 1.0
    assert cmp["synthetic"]["recall@5"]["diff"] == 1.0

    ro = stats["report_only"]
    assert ro["report_only"] is True
    # (b) depth 20: C#22 (rank 23) is not reranked any more
    depth = {r["query_id"]: r for r in select.read_rankings(
        evaluate.rows_path(settings, "val", "base", "ms-minilm", "depth_20"))}  # fmt: skip
    assert "C#22" not in depth["q3"]["modes"]["dense"]["ranked"]
    assert depth["q1"]["modes"]["dense"]["ranked"][0] == "A#12"
    assert ro["depth_20"]["synthetic"]["recall@5"]["diff"] == -1.0
    # (a) raw question: QASPER only, stage 1 unchanged, the reranker gets no title suffix
    raw = select.read_rankings(
        evaluate.rows_path(settings, "val", "base", "ms-minilm", "raw_question")
    )
    assert {r["query_id"] for r in raw} == {"q1", "q2", "q4"}
    assert "question q1" in scorer.queries  # suffix stripped for the reranker
    assert raw[0]["modes"]["dense"]["ranked"] == STAGE1["q1"]  # zero scores: stage-1 order
    assert ro["raw_question"]["qasper"]["recall@5"]["diff"] == pytest.approx(-1 / 3, abs=1e-4)
    # (e) paper_top1 after reranking (B#22 is still paper B) and (d) vs the bi-encoder two-stage
    assert ro["paper_top1"]["qasper"]["candidate"] == 1.0
    assert ro["vs_bi_encoder_two_stage"]["qasper"]["queries"] == 3

    assert stats["latency"]["n"] == 4 and stats["latency"]["p95"] == pytest.approx(0.1)
    assert stats["latency"]["candidates"] == N
    assert stats["truncation"]["pairs"] == 4 * N  # main pass only: no warm-up, no raw view
    assert stats["truncation"]["truncated"] == 4
    assert stats["digests"]["reranker"] == names.local_digest(settings, "ms-minilm")
    cand = evaluate.candidates_path(settings, "val", "base")
    assert stats["digests"]["candidates"] == hashlib.sha256(cand.read_bytes()).hexdigest()
    saved = json.loads(evaluate.metrics_path(settings, "val", "base", "ms-minilm").read_text())
    assert saved == stats
    run = logged[-1]
    assert (run["experiment"], run["name"]) == ("reranker", "eval-val-base-ms-minilm")
    assert run["tags"]["reranker_digest"] == stats["digests"]["reranker"]
    assert "comparison.qasper.recall_at_5.diff" in run["metrics"]


def test_run_eval_refuses_bad_inputs(settings: Settings, logged: list[dict[str, Any]]) -> None:
    fetched(settings)
    with pytest.raises(FileNotFoundError, match="reranker candidates --split val --stage1 base"):
        evaluate.run_eval(settings, "val", "base", "ms-minilm", scorer=FakeReranker())
    for bad in ("none", "candidates"):
        with pytest.raises(ValueError, match="not a reranker"):
            evaluate.run_eval(settings, "val", "base", bad, scorer=FakeReranker())
    candidates(settings)
    split_file = settings.eval_dir / "val.jsonl"
    saved_split = split_file.read_text()
    split_file.write_text(saved_split + "\n")  # the split changed after the candidates
    with pytest.raises(ValueError, match=r"digests\.split"):
        evaluate.run_eval(settings, "val", "base", "ms-minilm", scorer=FakeReranker())
    split_file.write_text(saved_split)
    none = evaluate.rows_path(settings, "val", "base", "none")
    saved_none = none.read_text()
    none.write_text(saved_none + "\n")  # none rows not the candidates run's
    with pytest.raises(ValueError, match=r"digests\.none"):
        evaluate.run_eval(settings, "val", "base", "ms-minilm", scorer=FakeReranker())
    none.write_text(saved_none)
    write_lines(settings.chunks_path, list(CHUNKS.values())[:-1])  # re-chunked since
    with pytest.raises(ValueError, match=r"another chunks\.jsonl"):
        evaluate.run_eval(settings, "val", "base", "ms-minilm", scorer=FakeReranker())


def test_run_eval_takes_the_depth_from_the_candidates(
    settings: Settings, logged: list[dict[str, Any]]
) -> None:
    candidates(settings)
    other = settings.model_copy(update={"rerank_candidates": 50})  # not what was retrieved
    fetched(other)
    stats = evaluate.run_eval(other, "val", "base", "ms-minilm", scorer=FakeReranker())
    assert stats["candidates"] == stats["latency"]["candidates"] == N
    assert stats["report_only"]["depth_20"]["base_is"] == f"reranker, depth {N}"


# ---------- the test split ----------


def test_test_split_is_only_entered_through_run_final_and_opened_once(
    settings: Settings, logged: list[dict[str, Any]]
) -> None:
    part5_before = final_test_outputs(settings)
    for kw in ({}, {"final": True}, {"_opened_before": []}):  # run_final passes both
        with pytest.raises(ValueError, match="reranker final"):
            candidates(settings, "test", **kw)
        with pytest.raises(ValueError, match="reranker final"):
            rerank(settings, "test", **kw)
    assert evaluate.opened_test_outputs(settings) == []

    started = as_final(settings)  # one run_final: the same snapshot for every step
    first = candidates(settings, "test", **started)
    assert first["reopened"] is False
    stats = rerank(settings, "test", **started)
    assert stats["reopened"] is False
    assert rerank(settings, "test", "bge-rr-base", **started)["reopened"] is False

    with pytest.raises(FileExistsError, match="already opened"):  # any test output counts
        candidates(settings, "test", **as_final(settings))
    with pytest.raises(FileExistsError, match="already opened"):
        rerank(settings, "test", **as_final(settings))

    again = as_final(settings, reopen=True)
    redo_cand = candidates(settings, "test", **again)
    assert redo_cand["reopened"] is True and redo_cand["reopened_at"]
    redo = rerank(settings, "test", **again)
    assert redo["reopened"] is True
    out = evaluate.run_dir(settings, "test", "base")
    assert len(list(out.glob("candidates.jsonl.*.prev"))) == 1
    assert len(list(out.glob("ms-minilm.jsonl.*.prev"))) == 1
    metrics_dir = settings.metrics_dir / "reranker" / "test" / "base"
    assert len(list(metrics_dir.glob("ms-minilm.json.*.prev"))) == 1

    # Run isolation: only metrics/reranker/ and data/rerank/test/ were written.
    opened = evaluate.opened_test_outputs(settings)
    assert opened and all(
        p.is_relative_to(settings.metrics_dir / "reranker")
        or p.is_relative_to(settings.rerank_dir / "test")
        for p in opened
    )
    assert final_test_outputs(settings) == part5_before  # Part 5's guard sees nothing new
    assert [p.name for p in part5_before] == ["test-base.jsonl"]  # the stage-1 input only
    assert sorted(p.name for p in settings.metrics_dir.iterdir()) == [
        "eval_dataset.json",
        "reranker",
    ]


def test_a_second_reranker_on_an_opened_test_split_is_refused(
    settings: Settings, logged: list[dict[str, Any]]
) -> None:
    started = as_final(settings)
    candidates(settings, "test", **started)
    rerank(settings, "test", **started)
    with pytest.raises(FileExistsError, match="already opened"):
        rerank(settings, "test", "bge-rr-base", **as_final(settings))
    assert not evaluate.metrics_path(settings, "test", "base", "bge-rr-base").exists()


def test_part5_final_glob_stays_empty_after_part6_writes(
    settings: Settings, logged: list[dict[str, Any]]
) -> None:
    started = as_final(settings)
    candidates(settings, "test", **started)
    rerank(settings, "test", **started)
    rankings_path(settings, "test", "base").unlink()  # the Part 5 input, not a Part 6 output
    assert final_test_outputs(settings) == []


# ---------- CLI ----------


@pytest.mark.parametrize(
    "args",
    [
        ["reranker", "candidates", "--split", "test"],  # only `reranker final` opens test
        ["reranker", "candidates", "--split", "test", "--final"],
        ["reranker", "candidates", "--split", "train"],
        ["reranker", "candidates", "--stage1", "Not Valid"],
        ["reranker", "eval", "--reranker", "ms-minilm", "--split", "test"],
        ["reranker", "eval", "--reranker", "ms-minilm", "--split", "test", "--final"],
        ["reranker", "eval", "--reranker", "none"],
        ["reranker", "eval", "--reranker", "candidates"],
        ["reranker", "eval", "--reranker", "Not Valid"],
        ["reranker", "eval"],  # --reranker is required
        ["reranker", "fetch", "ft-minilm"],
    ],
)
def test_cli_refusals_are_usage_errors(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    called: list[str] = []
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    monkeypatch.setattr(evaluate, "run_candidates", lambda *a, **kw: called.append("c"))
    monkeypatch.setattr(evaluate, "run_eval", lambda *a, **kw: called.append("e"))
    monkeypatch.setattr(fetch, "run_fetch", lambda *a, **kw: called.append("f"))
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and not called


def test_cli_test_split_points_to_reranker_final(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    for command in (["candidates"], ["eval", "--reranker", "ms-minilm"]):
        result = CliRunner().invoke(app, ["reranker", *command, "--split", "test"])
        assert result.exit_code == 2
        assert "reranker final" in " ".join(result.output.replace("│", " ").split())
    assert evaluate.opened_test_outputs(settings) == []


def test_cli_missing_inputs_exit_1(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, logged: list[dict[str, Any]]
) -> None:
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    fetched(settings)
    result = CliRunner().invoke(app, ["reranker", "eval", "--reranker", "ms-minilm"])
    assert result.exit_code == 1  # no candidates yet


def test_cli_eval_and_candidates_pass_their_options(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, logged: list[dict[str, Any]]
) -> None:
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    seen: dict[str, Any] = {}
    real_candidates, real_eval = evaluate.run_candidates, evaluate.run_eval

    def fake_candidates(s: Settings, split: Any, stage1: str, **kw: Any) -> dict[str, Any]:
        seen["candidates"] = (split, stage1, kw)
        return real_candidates(s, split, stage1, searcher=FakeSearcher(), **kw)

    def fake_eval(s: Settings, split: Any, stage1: str, rr: str, **kw: Any) -> dict[str, Any]:
        seen["eval"] = (split, stage1, rr, kw)
        return real_eval(s, split, stage1, rr, scorer=FakeReranker(), **kw)

    monkeypatch.setattr(evaluate, "run_candidates", fake_candidates)
    monkeypatch.setattr(evaluate, "run_eval", fake_eval)
    fetched(settings)
    result = CliRunner().invoke(app, ["reranker", "candidates"])
    assert result.exit_code == 0, result.output
    assert seen["candidates"] == ("val", "base", {})
    result = CliRunner().invoke(app, ["reranker", "eval", "--reranker", "ms-minilm"])
    assert result.exit_code == 0, result.output
    assert seen["eval"] == ("val", "base", "ms-minilm", {})
    assert "QASPER dense recall@5 +0.3333" in result.stdout and "p95" in result.stdout


# ---------- DVC ----------


def test_dvc_stages_match_the_registry() -> None:
    yaml = pytest.importorskip("yaml")
    dvc = yaml.safe_load((ROOT / "dvc.yaml").read_text())
    stages = dvc["stages"]
    assert stages["fetch_reranker"]["matrix"]["name"] == list(names.HUB_RERANKERS)
    assert set(stages["rerank_candidates"]["foreach"]) == {"base", "qtr-hn"}
    matrix = stages["eval_reranker"]["matrix"]
    assert matrix["stage1"] == ["base", "qtr-hn"]
    assert set(matrix["reranker"]) <= set(names.HUB_RERANKERS) | {"ft-minilm"}
    assert "none" not in matrix["reranker"]
    for path in ("final_test.json", "answers_val.json", "final_test_answers.json"):
        assert f"metrics/reranker/{path}" in dvc["metrics"]
