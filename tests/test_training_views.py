"""Report-only query-format views of `embedder final`, with a fake searcher (no index or model)."""

import json
from pathlib import Path
from typing import Any

import pytest

from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import rankings_path
from paperpilot.evaluation.qasper import paper_suffix
from paperpilot.evaluation.schema import EvalQuery
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Hit
from paperpilot.training import views


def chunk(cid: str) -> Chunk:
    return Chunk(chunk_id=cid, paper_id=cid.split("#")[0], title="T", section="S", text="x")


class FakeSearcher:
    """Full-index search never finds a gold chunk; within a paper, `<paper>#1` ranks first."""

    def __init__(self) -> None:
        self.queries: list[str] = []
        self.papers: list[str] = []

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        assert mode == "dense"
        self.queries.append(query)
        return [Hit(chunk("zz#0"), 0.9)]

    def search_paper(self, query: str, paper_id: str, k: int = 5) -> list[Hit]:
        self.queries.append(query)
        self.papers.append(paper_id)
        return [Hit(chunk(f"{paper_id}#1"), 0.8), Hit(chunk(f"{paper_id}#0"), 0.7)][:k]


def query(i: int, paper: str, source: str = "qasper") -> EvalQuery:
    suffix = paper_suffix('Title "with" (quotes)') if source == "qasper" else ""
    return EvalQuery(
        query_id=f"{source[0]}{i}",
        query=f"question {i}?{suffix}",
        positive_chunk_ids=[f"{paper}#1"],
        answer=None,
        source=source,  # type: ignore[arg-type]
        paper_id=paper,
        evidence=["e"],
    )


QUERIES = [query(0, "a"), query(1, "b"), query(2, "b"), query(3, "c"), query(4, "s", "synthetic")]
STAGE1 = {
    "q0": ["a#3", "b#0"],  # right paper
    "q1": ["b#2"],  # right paper
    "q2": ["a#0", "b#1"],  # wrong paper at top-1 (the gold chunk at rank 2 does not count)
    "q3": [],  # nothing ranked
    "s4": ["s#1"],
}


def test_view_rows_raw_question_and_two_stage() -> None:
    searcher = FakeSearcher()
    rows = views.view_rows(searcher, QUERIES, STAGE1)

    assert set(rows) == {"raw_question", "two_stage"}
    for view_rows in rows.values():  # QASPER only, in split order
        assert [r["query_id"] for r in view_rows] == ["q0", "q1", "q2", "q3"]
    assert all("paper:" not in q for q in searcher.queries)  # suffix stripped everywhere
    assert set(searcher.queries) == {"question 0?", "question 1?", "question 2?", "question 3?"}
    assert searcher.papers == ["a", "a", "b"]  # grouped by stage-1 paper; q3 has none

    raw = [r["modes"]["dense"]["scores"]["recall@5"] for r in rows["raw_question"]]
    assert raw == [0.0, 0.0, 0.0, 0.0]
    two = rows["two_stage"]
    assert [r["modes"]["dense"]["scores"]["recall@5"] for r in two] == [1.0, 1.0, 0.0, 0.0]
    assert [r["modes"]["dense"]["scores"]["mrr@10"] for r in two] == [1.0, 1.0, 0.0, 0.0]
    assert [r["stage1_paper"] for r in two] == ["a", "b", "a", None]
    assert [r["paper_top1"] for r in two] == [1.0, 1.0, 0.0, 0.0]
    assert two[2]["modes"]["dense"]["ranked"] == ["a#1", "a#0"]


def test_view_rows_needs_a_stage1_ranking_per_qasper_query() -> None:
    with pytest.raises(ValueError, match="no stage-1 ranking"):
        views.view_rows(FakeSearcher(), QUERIES, {"q0": ["a#1"]})


def two_stage_rows(hits: list[float], top1: list[float]) -> dict[str, list[dict[str, Any]]]:
    def rows(values: list[float], extra: bool) -> list[dict[str, Any]]:
        out = []
        for i, (hit, t1) in enumerate(zip(values, top1, strict=True)):
            scores = {"recall@5": hit, "recall_frac@5": hit, "mrr@10": hit / 2, "ndcg@10": hit}
            row: dict[str, Any] = {
                "query_id": f"q{i}",
                "source": "qasper",
                "paper_id": f"p{i // 2}",
                "modes": {"dense": {"ranked": [], "scores": scores}},
            }
            out.append(row | ({"paper_top1": t1} if extra else {}))
        return out

    return {"raw_question": rows([0.0] * len(hits), False), "two_stage": rows(hits, True)}


def test_summarize_is_report_only_with_paired_diffs() -> None:
    base = two_stage_rows([0.0] * 10 + [1.0] * 10, [1.0] * 18 + [0.0] * 2)
    better = two_stage_rows([1.0] * 4 + [0.0] * 6 + [1.0] * 10, [1.0] * 20)
    out = views.summarize({"base": base, "ft": better}, "base", seed=13, n_resamples=500)

    assert out["report_only"] is True and "never read by selection" in out["note"]
    assert set(out["views"]) == {"raw_question", "two_stage"}
    two = out["views"]["two_stage"]
    assert two["queries"] == 20 and two["papers"] == 10
    assert two["retrievers"] == {
        "base": {"recall@5": 0.5, "mrr@10": 0.25},
        "ft": {"recall@5": 0.7, "mrr@10": 0.35},
    }
    diff = two["comparisons"]["ft"]
    assert set(diff) == {"recall@5", "mrr@10"}
    assert diff["recall@5"]["diff"] == pytest.approx(0.2)
    assert diff["recall@5"]["ci_low"] <= 0.2 <= diff["recall@5"]["ci_high"]
    assert out["views"]["raw_question"]["comparisons"]["ft"]["recall@5"]["diff"] == 0.0
    assert out["paper_top1"]["retrievers"] == {"base": 0.9, "ft": 1.0}
    assert out["paper_top1"]["comparisons"]["ft"]["diff"] == pytest.approx(0.1)
    assert "guardrails" not in json.dumps(out) and "eligible" not in json.dumps(out)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", metrics_dir=tmp_path / "metrics")


def test_run_views_reads_stage1_and_writes_rankings(settings: Settings, tmp_path: Path) -> None:
    split_file = settings.eval_dir / "val.jsonl"
    split_file.parent.mkdir(parents=True)
    split_file.write_text("".join(q.model_dump_json() + "\n" for q in QUERIES))
    with pytest.raises(FileNotFoundError, match="retrieval eval"):
        views.run_views(settings, "val", "base", searcher=FakeSearcher())
    stage1 = rankings_path(settings, "val", "base")
    stage1.parent.mkdir(parents=True)
    stage1.write_text(
        "".join(
            json.dumps({"query_id": qid, "modes": {"dense": {"ranked": ranked}}}) + "\n"
            for qid, ranked in STAGE1.items()
        )
    )
    out = tmp_path / "out"
    rows = views.run_views(settings, "val", "base", searcher=FakeSearcher(), out_dir=out)
    names = sorted(p.name for p in out.iterdir())
    assert names == ["val-base-rawq.jsonl", "val-base-twostage.jsonl"]
    lines = (out / "val-base-twostage.jsonl").read_text().splitlines()
    saved = [json.loads(line) for line in lines]
    assert saved == rows["two_stage"]
    assert not views.view_rankings_path(settings, "val", "base", "two_stage").exists()
    assert views.view_rankings_path(settings, "test", "qtr-hn", "raw_question").name == (
        "test-qtr-hn-rawq.jsonl"
    )


def test_run_views_holds_out_the_test_split(settings: Settings) -> None:
    with pytest.raises(ValueError, match="final=True"):
        views.run_views(settings, "test", "base", searcher=FakeSearcher())
