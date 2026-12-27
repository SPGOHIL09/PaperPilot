"""Report-only query-format views of `embedder final` (pre-registered before the test split was
opened). They measure how much of a retriever's QASPER score is the query format: every QASPER
query is `question (paper: "<title>")` (`evaluation.qasper.paper_suffix`).

For QASPER queries only (synthetic queries have no suffix and are skipped), dense mode, on the
full index of each retriever:
- `raw_question`: the same queries with the suffix stripped (`strip_paper_suffix`).
- `two_stage`: stage 1 is the full-query dense ranking of the retrieval eval (its rankings file);
  the paper of its top-1 chunk is searched alone with the raw question. A wrong stage-1 paper
  holds no gold chunk, so the query misses.
- `paper_top1` (diagnostic): share of queries whose stage-1 top-1 chunk is in the gold paper.

Nothing here feeds selection, guardrails or the winner: the summary goes under `report_only`.
"""

import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from paperpilot.config import Settings
from paperpilot.evaluation.metrics import paired_bootstrap_diff
from paperpilot.evaluation.pipeline import (
    RETRIEVE_K,
    _write_jsonl,
    rankings_path,
    read_eval_split,
    score_query,
)
from paperpilot.evaluation.qasper import strip_paper_suffix
from paperpilot.evaluation.schema import EvalQuery, Split
from paperpilot.indexing.search import Hit, SearchMode
from paperpilot.training import select
from paperpilot.training.data import paper_of

VIEWS = {"raw_question": "rawq", "two_stage": "twostage"}  # view -> rankings file suffix
VIEW_METRICS = ("recall@5", "mrr@10")
SOURCE = "qasper"
NOTE = (
    "report_only: query-format views (QASPER only, dense, full index), pre-registered before "
    "the test split was opened; never read by selection or by the winner logic"
)


class PaperSearcher(Protocol):
    def search(self, query: str, k: int = 5, mode: SearchMode = "hybrid") -> list[Hit]: ...

    def search_paper(self, query: str, paper_id: str, k: int = 5) -> list[Hit]: ...


def view_rankings_path(
    settings: Settings, split: Split, retriever: str, view: str, out_dir: Path | None = None
) -> Path:
    """`data/eval/rankings/<split>-<retriever>-{rawq,twostage}.jsonl` (or under `out_dir`)."""
    path = rankings_path(settings, split, f"{retriever}-{VIEWS[view]}")
    return path if out_dir is None else out_dir / path.name


def _row(q: EvalQuery, ranked: list[str]) -> dict[str, Any]:
    scores = score_query(ranked, q.positive_chunk_ids)
    return {
        "query_id": q.query_id,
        "source": q.source,
        "paper_id": q.paper_id,
        "modes": {"dense": {"ranked": ranked, "scores": scores}},
    }


def _top_paper(ranked: Sequence[str]) -> str | None:
    return paper_of(ranked[0]) if ranked else None


def view_rows(
    searcher: PaperSearcher,
    queries: Sequence[EvalQuery],
    stage1: Mapping[str, Sequence[str]],
    k: int = RETRIEVE_K,
) -> dict[str, list[dict[str, Any]]]:
    """`{view: rows}` in the rankings format (mode "dense"), for the QASPER queries.

    `stage1[query_id]` is the full-query dense ranking (chunk ids). two_stage rows also hold
    `stage1_paper` and `paper_top1` (1.0 if it is the gold paper).
    """
    qasper = [q for q in queries if q.source == SOURCE]
    missing = [q.query_id for q in qasper if q.query_id not in stage1]
    if missing:
        raise ValueError(
            f"{len(missing)} QASPER queries have no stage-1 ranking (e.g. {missing[0]}): the "
            "rankings file and the split differ"
        )
    top = {q.query_id: _top_paper(stage1[q.query_id]) for q in qasper}
    # Grouped by stage-1 paper so the searcher's per-paper vector cache is reused.
    order = sorted(range(len(qasper)), key=lambda i: (top[qasper[i].query_id] or "", i))
    raw_rows: dict[int, dict[str, Any]] = {}
    two_rows: dict[int, dict[str, Any]] = {}
    for i in order:
        q = qasper[i]
        raw = strip_paper_suffix(q.query)
        raw_hits = searcher.search(raw, k=k, mode="dense")
        raw_rows[i] = _row(q, [h.chunk.chunk_id for h in raw_hits])
        paper = top[q.query_id]
        two_hits = searcher.search_paper(raw, paper, k=k) if paper else []
        two_rows[i] = _row(q, [h.chunk.chunk_id for h in two_hits]) | {
            "stage1_paper": paper,
            "paper_top1": float(paper == q.paper_id),
        }
    n = len(qasper)
    return {
        "raw_question": [raw_rows[i] for i in range(n)],
        "two_stage": [two_rows[i] for i in range(n)],
    }


def run_views(
    settings: Settings,
    split: Split,
    retriever: str,
    *,
    final: bool = False,
    searcher: PaperSearcher | None = None,
    out_dir: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """The views of `retriever` on `split`, written to `view_rankings_path` (or `out_dir`).

    Stage 1 is read from the retriever's rankings file of that split (written by its retrieval
    eval), so it is the reported full-query ranking. The test split needs `final=True` (only
    `embedder final` passes it). `searcher` defaults to the retriever's full index.
    """
    if split == "test" and not final:
        raise ValueError("the test split is held out for the final evaluation: pass final=True")
    stage1_path = rankings_path(settings, split, retriever)
    if not stage1_path.exists():
        raise FileNotFoundError(
            f"{stage1_path} is missing; run the {split} retrieval eval of {retriever!r} first"
        )
    stage1 = {
        r["query_id"]: r["modes"]["dense"]["ranked"] for r in select.read_rankings(stage1_path)
    }
    if searcher is None:
        from paperpilot.indexing.pipeline import load_retriever

        searcher = load_retriever(settings.model_copy(update={"retriever": retriever}))
    rows = view_rows(searcher, read_eval_split(settings, split), stage1)
    for view, view_rows_ in rows.items():
        _write_jsonl(view_rankings_path(settings, split, retriever, view, out_dir), view_rows_)
    return rows


def _mean(values: Sequence[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def summarize(
    rows: Mapping[str, Mapping[str, Sequence[dict[str, Any]]]],
    base: str,
    seed: int,
    n_resamples: int = select.N_RESAMPLES,
) -> dict[str, Any]:
    """The `report_only` block: per view, each retriever's recall@5 / mrr@10 and the paired
    paper-level bootstrap difference of every other retriever minus `base` (`select.compare`);
    `paper_top1` likewise. `rows[name][view]` are `view_rows` outputs."""
    others = [name for name in rows if name != base]
    out: dict[str, Any] = {"report_only": True, "note": NOTE, "source": SOURCE, "views": {}}
    for view in VIEWS:
        base_rows = rows[base][view]
        entry: dict[str, Any] = {
            "queries": len(base_rows),
            "papers": len({r["paper_id"] for r in base_rows}),
            "retrievers": {
                name: {
                    m: _mean([float(r["modes"]["dense"]["scores"][m]) for r in rows[name][view]])
                    for m in VIEW_METRICS
                }
                for name in rows
            },
            "comparisons": {},
        }
        for name in others:
            table = select.compare(
                base_rows, rows[name][view], seed, n_resamples=n_resamples, modes=("dense",)
            )["dense"].get(SOURCE, {})
            entry["comparisons"][name] = {m: table[m] for m in VIEW_METRICS if m in table}
        out["views"][view] = entry

    top1: dict[str, Any] = {
        "retrievers": {
            name: _mean([float(r["paper_top1"]) for r in rows[name]["two_stage"]]) for name in rows
        },
        "comparisons": {},
    }
    for name in others:
        pairs = select.pair_rankings(rows[base]["two_stage"], rows[name]["two_stage"])
        if not pairs:
            continue
        vb = [float(b["paper_top1"]) for b, _ in pairs]
        vc = [float(c["paper_top1"]) for _, c in pairs]
        diff, low, high = paired_bootstrap_diff(
            vc, vb, [b["paper_id"] for b, _ in pairs], n=n_resamples, seed=seed
        )
        top1["comparisons"][name] = {
            "base": round(statistics.fmean(vb), 4),
            "candidate": round(statistics.fmean(vc), 4),
            "diff": round(diff, 4),
            "ci_low": round(low, 4),
            "ci_high": round(high, 4),
        }
    out["paper_top1"] = top1
    return out
