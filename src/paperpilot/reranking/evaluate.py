"""Part 6 evaluation: stage-1 candidates, then the same candidates reranked (val, or test once).

- `run_candidates` (`paperpilot reranker candidates`, DVC `rerank_candidates@<stage1>`): the
  stage-1 retriever's dense top `settings.rerank_candidates` per query ->
  `data/rerank/<split>/<stage1>/candidates.jsonl` (`CandidateRow`), plus
  - `none.jsonl`: candidates[:10] in the rankings row format of `evaluation.pipeline` (the "no
    reranking" side of every comparison, so `training.select.compare(..., modes=("dense",))`
    works unchanged);
  - Part 5's bi-encoder query-format views of this stage 1 (`training.views.run_views`), written
    into the same directory (view (d)); Part 5's own files are never written;
  - `metrics/reranker/<split>/<stage1>/candidates.json`: candidate recall@{5,10,20,50} per
    source, the agreement check and digests.
  Agreement check: candidates[:10] must equal the stage-1 retrieval eval's ranking
  (`data/eval/rankings/<split>-<stage1>.jsonl`) for >= 99% of the queries, so the reranker is
  compared with the reported stage-1 numbers; it raises otherwise.
- `run_eval` (`paperpilot reranker eval`, DVC `eval_reranker@<stage1>-<reranker>`): scores
  (query, `Chunk.embedding_text()`) for every candidate with the reranker, orders by its score
  alone (ties: stage-1 rank), writes `data/rerank/<split>/<stage1>/<reranker>.jsonl` (same row
  format) and `metrics/reranker/<split>/<stage1>/<reranker>.json`: the paired comparison with
  `none`, latency p50/p95 (seconds per query at N candidates, scoring only), truncation, the
  candidates and reranker digests, and report-only views:
  (a) `raw_question`: the reranker scores the QASPER question without its title suffix
      (stage 1 unchanged), against the reranker with the full query;
  (b) `depth_20`: reranking only the top 20 candidates, against depth 50;
  (e) `paper_top1`: share of queries whose top-1 chunk is in the gold paper, after vs before
      reranking;
  (d) `vs_bi_encoder_two_stage`: the reranker against Part 5's bi-encoder two-stage view.
  (View (c) is stage1=`qtr-hn`: the same commands with `--stage1 qtr-hn`.)
  Views decide nothing: no selection or eligibility reads `report_only`.

The test split is entered only through `pipeline.run_final` (`paperpilot reranker final`), which
checks the selection, the winner and the model digests first: it passes `final=True` and the
private `_opened_before` (the Part 6 test outputs on disk when it started, `opened_test_outputs`);
`run_candidates` and `run_eval` refuse the test split without it, and refuse when any of those
outputs exist unless `reopen` (the old files are kept as `<name>.<timestamp>.prev` and the
metrics record `reopened`). So a second reranker cannot be scored on an opened test split. Part 6
test outputs live only under `metrics/reranker/` and `data/rerank/test/`.

Pipeline commands use the reranker from `models/reranker/<name>` only (never the hub), and its
digest is the sha256 of its `model.safetensors` (`names.local_digest`).
"""

import json
import statistics
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.progress import track

from paperpilot.config import Settings
from paperpilot.evaluation.metrics import hit_at_k, paired_bootstrap_diff
from paperpilot.evaluation.pipeline import (
    RETRIEVE_K,
    SOURCES,
    _sha256,
    _write_jsonl,
    _write_metrics,
    aggregate,
    check_chunks_digest,
    flatten_metrics,
    keep_previous,
    mlflow_run,
    prev_stamp,
    rankings_path,
    read_eval_split,
    score_query,
    split_path,
)
from paperpilot.evaluation.qasper import strip_paper_suffix
from paperpilot.evaluation.schema import EvalQuery, Split
from paperpilot.indexing import retrievers
from paperpilot.indexing.schema import Chunk
from paperpilot.reranking.model import Reranker
from paperpilot.reranking.names import NONE, check_name, local_digest
from paperpilot.reranking.schema import CandidateRow
from paperpilot.reranking.search import rerank_order
from paperpilot.training import select, views
from paperpilot.training.data import paper_of

EXPERIMENT = "reranker"
SPLITS: tuple[Split, ...] = ("val", "test")
MODES = ("dense",)  # stage 1 is dense retrieval; the rows hold that mode only
CANDIDATE_KS = (5, 10, 20, 50)
CANDIDATE_METRICS = tuple(f"recall@{k}" for k in CANDIDATE_KS)
AGREEMENT_MIN = 0.99  # share of queries whose candidates[:10] equal the stage-1 ranking
DEPTH_VIEW = 20
VIEW_SUFFIX = {"raw_question": "rawq", "depth_20": "d20"}  # view -> rows file suffix
CANDIDATES = "candidates"  # file stem of the candidates (and their metrics): not a reranker
VIEW_SOURCE = "qasper"
NOTE = (
    "report_only: views pre-registered in docs/parts/06-reranker.md; never read by selection, "
    "eligibility or the winner logic"
)
LATENCY_NOTE = (
    "seconds per query spent in reranker.score (all candidates of one query), after one "
    "untimed warm-up query; retrieval and chunk loading excluded"
)


# ---------- paths ----------


def run_dir(settings: Settings, split: Split, stage1: str) -> Path:
    """`data/rerank/<split>/<stage1>/`: candidates and every reranker's rows on them."""
    return settings.rerank_dir / split / stage1


def candidates_path(settings: Settings, split: Split, stage1: str) -> Path:
    return run_dir(settings, split, stage1) / f"{CANDIDATES}.jsonl"


def rows_path(
    settings: Settings, split: Split, stage1: str, reranker: str, view: str | None = None
) -> Path:
    """`<run dir>/<reranker>.jsonl` (`none` = no reranking), or `<reranker>-{rawq,d20}.jsonl`."""
    suffix = f"-{VIEW_SUFFIX[view]}" if view else ""
    return run_dir(settings, split, stage1) / f"{reranker}{suffix}.jsonl"


def two_stage_path(settings: Settings, split: Split, stage1: str) -> Path:
    """Part 5's bi-encoder two-stage view of `stage1`, as written into the run dir."""
    return views.view_rankings_path(
        settings, split, stage1, "two_stage", run_dir(settings, split, stage1)
    )


def metrics_name(split: Split, stage1: str, name: str) -> str:
    """`reranker/<split>/<stage1>/<name>` (under `metrics/`); name = candidates or a reranker."""
    return f"reranker/{split}/{stage1}/{name}"


def metrics_path(settings: Settings, split: Split, stage1: str, name: str) -> Path:
    return settings.metrics_dir / f"{metrics_name(split, stage1, name)}.json"


def opened_test_outputs(settings: Settings) -> list[Path]:
    """Every Part 6 test output on disk (`.prev` copies included): if any exists, the test
    split was opened."""
    roots = (settings.rerank_dir / "test", settings.metrics_dir / "reranker" / "test")
    found = [p for root in roots if root.is_dir() for p in sorted(root.rglob("*")) if p.is_file()]
    found += sorted((settings.metrics_dir / "reranker").glob("final_test*"))
    return found


# ---------- pure helpers ----------


def ranking_row(q: EvalQuery, ranked: Sequence[str]) -> dict[str, Any]:
    """One query in the rankings row format (`evaluation.pipeline.run_retrieval`, dense only),
    plus `paper_top1` (1.0 if the top chunk is in the gold paper)."""
    top = list(ranked)[:RETRIEVE_K]
    return {
        "query_id": q.query_id,
        "source": q.source,
        "paper_id": q.paper_id,
        "modes": {"dense": {"ranked": top, "scores": score_query(top, q.positive_chunk_ids)}},
        "paper_top1": float(bool(top) and paper_of(top[0]) == q.paper_id),
    }


def reranked_ids(candidate_ids: Sequence[str], scores: Sequence[float] | Any) -> list[str]:
    """The candidates by reranker score, ties by stage-1 rank (their order in the list)."""
    return [candidate_ids[i] for i in rerank_order(scores, range(len(candidate_ids)))]


def candidate_recall(
    queries: Sequence[EvalQuery], rows: Mapping[str, CandidateRow], seed: int
) -> dict[str, Any]:
    """recall@{5,10,20,50} (hit rate: any positive among the top k candidates) per source."""
    scores = [
        {
            m: hit_at_k(rows[q.query_id].candidate_ids, q.positive_chunk_ids, k)
            for m, k in zip(CANDIDATE_METRICS, CANDIDATE_KS, strict=True)
        }
        for q in queries
    ]
    return aggregate(queries, scores, seed, metrics=CANDIDATE_METRICS)


def check_agreement(
    rows: Iterable[CandidateRow],
    stage1: Mapping[str, Sequence[str]],
    k: int = RETRIEVE_K,
    minimum: float = AGREEMENT_MIN,
) -> dict[str, Any]:
    """`{queries, agree, share, min}`; ValueError if fewer than `minimum` of the queries have
    candidates[:k] equal to their stage-1 ranking, or a query has no stage-1 ranking."""
    rows = list(rows)
    missing = [r.query_id for r in rows if r.query_id not in stage1]
    if missing:
        raise ValueError(
            f"{len(missing)} queries have no stage-1 ranking (e.g. {missing[0]}): the rankings "
            "file and the split differ; rerun the stage-1 retrieval eval"
        )
    agree = sum(r.candidate_ids[:k] == list(stage1[r.query_id])[:k] for r in rows)
    share = agree / len(rows) if rows else 0.0
    result = {"queries": len(rows), "agree": agree, "share": round(share, 4), "min": minimum}
    if share < minimum:
        raise ValueError(
            f"candidates[:{k}] equal the stage-1 ranking for only {agree} of {len(rows)} queries "
            f"({share:.2%} < {minimum:.0%}): the candidates do not come from the evaluated "
            "stage-1 retriever (another index or model?)"
        )
    return result


def latency_stats(seconds: Sequence[float]) -> dict[str, Any]:
    """`{n, p50, p95, mean, max}` in seconds (p95: nearest rank, the smallest value >= 95%)."""
    if not seconds:
        return {"n": 0, "p50": None, "p95": None, "mean": None, "max": None}
    ordered = sorted(seconds)
    p95 = ordered[max(0, -(-95 * len(ordered) // 100) - 1)]
    return {
        "n": len(ordered),
        "p50": round(statistics.median(ordered), 4),
        "p95": round(p95, 4),
        "mean": round(statistics.fmean(ordered), 4),
        "max": round(ordered[-1], 4),
    }


def _compare(
    base: Sequence[dict[str, Any]], candidate: Sequence[dict[str, Any]], seed: int
) -> dict[str, Any]:
    """`select.compare` in dense mode: `{source: {queries, papers, <metric>: {...}}}`."""
    return dict(select.compare(base, candidate, seed, modes=MODES)["dense"])


def paired_field(
    base: Sequence[dict[str, Any]],
    candidate: Sequence[dict[str, Any]],
    field: str,
    seed: int,
    n_resamples: int = select.N_RESAMPLES,
) -> dict[str, Any]:
    """Per source: means of row `field` and the paired paper-level bootstrap diff."""
    pairs = select.pair_rankings(base, candidate)
    out: dict[str, Any] = {}
    for source in SOURCES:
        rows = [(b, c) for b, c in pairs if b["source"] == source]
        if not rows:
            continue
        vb = [float(b[field]) for b, _ in rows]
        vc = [float(c[field]) for _, c in rows]
        diff, low, high = paired_bootstrap_diff(
            vc, vb, [b["paper_id"] for b, _ in rows], n=n_resamples, seed=seed
        )
        out[source] = {
            "queries": len(rows),
            "base": round(statistics.fmean(vb), 4),
            "candidate": round(statistics.fmean(vc), 4),
            "diff": round(diff, 4),
            "ci_low": round(low, 4),
            "ci_high": round(high, 4),
        }
    return out


# ---------- test-split guard ----------


FINAL_ONLY = (
    "the Part 6 test split is scored only by `paperpilot reranker final --candidate <winner>` "
    "(it checks the selection, the winner and the model digests, and opens the split once)"
)


def _guard_test(split: Split, final: bool, reopen: bool, started: Sequence[Path] | None) -> bool:
    """Whether this run reopens the test split; raise if it may not run. `started` is the
    `_opened_before` that only `pipeline.run_final` passes (None: not called by it)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}, got {split!r}")
    if split != "test":
        return False
    if not final or started is None:
        raise ValueError(FINAL_ONLY)
    if started and not reopen:
        raise FileExistsError(
            f"the Part 6 test split was already opened: {', '.join(map(str, started[:3]))} "
            "exist(s). It is scored once. Pass --reopen to rerun it (recorded in the file; the "
            "old files are kept as .prev)"
        )
    return bool(started)


def _keep_previous(paths: Iterable[Path], now: datetime) -> None:
    for path in paths:
        if path.exists():
            keep_previous(path, prev_stamp(now))


def _reopen_fields(split: Split, reopened: bool, now: datetime) -> dict[str, Any]:
    if split != "test":
        return {}
    return {
        "reopened": reopened,
        "reopened_at": now.isoformat(timespec="seconds") if reopened else None,
    }


# ---------- candidates ----------


def run_candidates(
    settings: Settings,
    split: Split,
    stage1: str,
    *,
    final: bool = False,
    reopen: bool = False,
    searcher: views.PaperSearcher | None = None,
    _opened_before: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Write the stage-1 candidates of `split`, the `none` rows, Part 5's bi-encoder views and
    their metrics (see the module docstring). `searcher` defaults to `stage1`'s index.
    `_opened_before` is private to `pipeline.run_final` (the test split needs it)."""
    name = retrievers.check_name(stage1)
    reopened = _guard_test(split, final, reopen, _opened_before)
    stage_settings = settings.model_copy(update={"retriever": name})
    queries = read_eval_split(settings, split)
    if not queries:
        raise ValueError(f"{split_path(settings, split)} is empty")
    stage1_path = rankings_path(settings, split, name)
    if not stage1_path.exists():
        raise FileNotFoundError(
            f"{stage1_path} is missing (the agreement check compares with it); run the {split} "
            f"retrieval eval of {name!r} first"
        )
    chunks_digest = check_chunks_digest(stage_settings)
    if searcher is None:
        from paperpilot.indexing.pipeline import load_retriever  # Qdrant + the embedding model

        searcher = load_retriever(stage_settings)

    n = settings.rerank_candidates
    rows: list[CandidateRow] = []
    for q in track(queries, description=f"Stage-1 candidates ({name})"):
        hits = searcher.search(q.query, k=n, mode="dense")
        rows.append(
            CandidateRow(
                query_id=q.query_id,
                candidate_ids=[h.chunk.chunk_id for h in hits],
                scores=[float(h.score) for h in hits],
            )
        )
    by_id = {r.query_id: r for r in rows}
    stage1_ranked = {
        r["query_id"]: r["modes"]["dense"]["ranked"] for r in select.read_rankings(stage1_path)
    }
    agreement = check_agreement(rows, stage1_ranked)  # before anything is written
    none_rows = [ranking_row(q, by_id[q.query_id].candidate_ids) for q in queries]

    out_dir = run_dir(settings, split, name)
    cand_path = candidates_path(settings, split, name)
    none_path = rows_path(settings, split, name, NONE)
    bi_paths = [
        views.view_rankings_path(settings, split, name, view, out_dir) for view in views.VIEWS
    ]
    out_metrics = metrics_path(settings, split, name, CANDIDATES)
    now = datetime.now(UTC)
    if reopened:
        _keep_previous([cand_path, none_path, *bi_paths, out_metrics], now)
    # (d) Part 5's bi-encoder views on this stage 1, into the run dir (never Part 5's files).
    views.run_views(settings, split, name, final=final, searcher=searcher, out_dir=out_dir)
    _write_jsonl(cand_path, rows)
    _write_jsonl(none_path, none_rows)

    stats: dict[str, Any] = {
        "split": split,
        "stage1": name,
        "mode": "dense",
        "queries": len(queries),
        "candidates": n,
        "short_lists": sum(len(r.candidate_ids) < n for r in rows),
        "recall": candidate_recall(queries, by_id, settings.eval_seed),
        "note": "recall@k = hit rate: any positive among the top k stage-1 candidates",
        "agreement": agreement,
        "stage1_model_digest": retrievers.retriever_info(stage_settings)["model_digest"],
        "digests": {
            "chunks": chunks_digest,
            "split": _sha256([split_path(settings, split)]),
            "stage1_rankings": _sha256([stage1_path]),
            "candidates": _sha256([cand_path]),
            "none": _sha256([none_path]),
            "bi_encoder_views": {p.name: _sha256([p]) for p in bi_paths if p.exists()},
        },
        **_reopen_fields(split, reopened, now),
    }
    written = _write_metrics(settings, metrics_name(split, name, CANDIDATES), stats)
    with mlflow_run(settings, EXPERIMENT, f"candidates-{split}-{name}") as mlflow:
        mlflow.log_params({"split": split, "stage1": name, "candidates": n})
        mlflow.log_metrics(flatten_metrics({"recall": stats["recall"]}))
        mlflow.log_metric("agreement_share", agreement["share"])
        for key, digest in stats["digests"].items():
            if isinstance(digest, str):
                mlflow.set_tag(f"{key}_digest", digest)
        mlflow.log_artifact(str(written))
    return stats


# ---------- reranking ----------


def _read_candidates(path: Path) -> list[CandidateRow]:
    with path.open() as f:
        return [CandidateRow.model_validate_json(line) for line in f if line.strip()]


def _load_chunks(path: Path, wanted: set[str]) -> dict[str, Chunk]:
    """The chunks of chunks.jsonl whose id is in `wanted` (streamed: 200k+ chunks)."""
    found: dict[str, Chunk] = {}
    with path.open() as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                if data["chunk_id"] in wanted:
                    found[data["chunk_id"]] = Chunk.model_validate(data)
    return found


def _counter(scorer: Reranker, attr: str) -> int | None:
    value = getattr(scorer, attr, None)
    return value if isinstance(value, int) else None


def run_eval(
    settings: Settings,
    split: Split,
    stage1: str,
    reranker: str,
    *,
    final: bool = False,
    reopen: bool = False,
    scorer: Reranker | None = None,
    clock: Callable[[], float] = time.perf_counter,
    _opened_before: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Rerank the candidates of (`split`, `stage1`) with `reranker`, write its rows and
    metrics, log to MLflow (see the module docstring). `scorer` defaults to the cross-encoder
    in `models/reranker/<reranker>` (never the hub); `clock` times the scoring (tests).
    `_opened_before` is private to `pipeline.run_final` (the test split needs it).

    Raises unless the candidates metrics' digests match the current chunks, split and `none`
    rows. N (the rerank depth recorded for latency) is the candidates' recorded `candidates`."""
    rr = check_name(reranker)
    if rr in (NONE, CANDIDATES):
        raise ValueError(f"{rr!r} is not a reranker to evaluate (none is written by candidates)")
    name = retrievers.check_name(stage1)
    out_paths = [
        rows_path(settings, split, name, rr),
        *(rows_path(settings, split, name, rr, view) for view in VIEW_SUFFIX),
        metrics_path(settings, split, name, rr),
    ]
    reopened = _guard_test(split, final, reopen, _opened_before)
    cand_path = candidates_path(settings, split, name)
    cand_metrics = metrics_path(settings, split, name, CANDIDATES)
    none_path = rows_path(settings, split, name, NONE)
    inputs = [cand_path, cand_metrics, none_path, two_stage_path(settings, split, name)]
    missing = [p for p in inputs if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{missing[0]} is missing; run `paperpilot reranker candidates --split {split} "
            f"--stage1 {name}`"
        )
    chunks_digest = _sha256([settings.chunks_path])
    cand_stats = json.loads(cand_metrics.read_text())
    recorded = cand_stats.get("digests", {})
    if recorded.get("chunks") != chunks_digest:
        raise ValueError(
            f"the candidates in {cand_path} were retrieved from another chunks.jsonl than "
            f"{settings.chunks_path} (digests.chunks in {cand_metrics} differs); rerun "
            "`paperpilot reranker candidates`"
        )
    for key, path in (("split", split_path(settings, split)), ("none", none_path)):
        if recorded.get(key) != _sha256([path]):
            raise ValueError(
                f"{path} is not the file the candidates were written with (digests.{key} in "
                f"{cand_metrics} differs); rerun `paperpilot reranker candidates`"
            )
    n = cand_stats.get("candidates")
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"{cand_metrics} records no candidates depth; rerun the candidates")
    queries = read_eval_split(settings, split)
    candidates = {r.query_id: r for r in _read_candidates(cand_path)}
    if set(candidates) != {q.query_id for q in queries}:
        raise ValueError(
            f"{cand_path} and {split_path(settings, split)} cover different queries; rerun "
            "`paperpilot reranker candidates`"
        )
    none_rows = select.read_rankings(none_path)
    bi_two_stage = select.read_rankings(two_stage_path(settings, split, name))
    digest = local_digest(settings, rr)  # before loading: a missing model fails fast
    wanted = {cid for r in candidates.values() for cid in r.candidate_ids}
    chunks = _load_chunks(settings.chunks_path, wanted)
    if len(chunks) != len(wanted):
        raise ValueError(
            f"{len(wanted) - len(chunks)} candidate chunk ids are not in {settings.chunks_path}; "
            "rerun `paperpilot reranker candidates`"
        )
    if scorer is None:
        from paperpilot.reranking.model import load_reranker  # loads the cross-encoder

        scorer = load_reranker(settings.model_copy(update={"reranker": rr}), local_only=True)

    def texts(q: EvalQuery) -> list[Chunk]:
        return [chunks[cid] for cid in candidates[q.query_id].candidate_ids]

    scorer.score(queries[0].query, texts(queries[0]))  # warm-up (model load, kernels): untimed
    pairs0, truncated0 = _counter(scorer, "pairs"), _counter(scorer, "truncated")
    seconds: list[float] = []
    rows: list[dict[str, Any]] = []
    depth_rows: list[dict[str, Any]] = []
    for q in track(queries, description=f"Reranking ({rr})"):
        ids = candidates[q.query_id].candidate_ids
        batch = texts(q)
        start = clock()
        scores = scorer.score(q.query, batch)
        seconds.append(clock() - start)
        rows.append(ranking_row(q, reranked_ids(ids, scores)))
        depth_rows.append(ranking_row(q, reranked_ids(ids[:DEPTH_VIEW], scores[:DEPTH_VIEW])))
    pairs1, truncated1 = _counter(scorer, "pairs"), _counter(scorer, "truncated")

    qasper = [q for q in queries if q.source == VIEW_SOURCE]
    raw_rows = [
        ranking_row(
            q,
            reranked_ids(
                candidates[q.query_id].candidate_ids,
                scorer.score(strip_paper_suffix(q.query), texts(q)),
            ),
        )
        for q in track(qasper, description=f"Raw-question view ({rr})")
    ]

    seed = settings.eval_seed
    qasper_ids = {q.query_id for q in qasper}
    rr_qasper = [r for r in rows if r["query_id"] in qasper_ids]
    report_only = {
        "report_only": True,
        "note": NOTE,
        "raw_question": {
            "base_is": "reranker, full query",
            "candidate_is": "reranker, raw question",
            **_compare(rr_qasper, raw_rows, seed),
        },
        "depth_20": {
            "base_is": f"reranker, depth {n}",
            "candidate_is": f"reranker, depth {DEPTH_VIEW}",
            **_compare(rows, depth_rows, seed),
        },
        "paper_top1": {
            "base_is": "stage 1 (none)",
            "candidate_is": "reranker",
            **paired_field(none_rows, rows, "paper_top1", seed),
        },
        "vs_bi_encoder_two_stage": {
            "base_is": "Part 5 bi-encoder two-stage view",
            "candidate_is": "reranker",
            **_compare(bi_two_stage, rr_qasper, seed),
        },
    }

    main_path, raw_path, depth_path, _ = out_paths
    now = datetime.now(UTC)
    if reopened:
        _keep_previous(out_paths, now)
    _write_jsonl(main_path, rows)
    _write_jsonl(raw_path, raw_rows)
    _write_jsonl(depth_path, depth_rows)
    pairs = None if pairs0 is None or pairs1 is None else pairs1 - pairs0
    truncated = None if truncated0 is None or truncated1 is None else truncated1 - truncated0
    from paperpilot.utils.device import resolve_device

    stats: dict[str, Any] = {
        "split": split,
        "stage1": name,
        "reranker": rr,
        "queries": len(queries),
        "candidates": n,
        "max_length": settings.rerank_max_length,
        "batch_size": settings.rerank_batch_size,
        "device": resolve_device(settings.device),
        "comparison": _compare(none_rows, rows, seed),  # reranker - none, same candidates
        "note": "comparison: reranker - none (stage-1 order) on the same candidates, dense",
        "latency": latency_stats(seconds) | {"candidates": n},
        "latency_note": LATENCY_NOTE,
        "truncation": {
            "pairs": pairs,
            "truncated": truncated,
            "share": round(truncated / pairs, 4) if pairs and truncated is not None else None,
            "max_length": settings.rerank_max_length,
        },
        "digests": {
            "candidates": _sha256([cand_path]),
            "reranker": digest,
            "chunks": chunks_digest,
            "split": _sha256([split_path(settings, split)]),
            "rows": _sha256([main_path]),
        },
        "report_only": report_only,
        **_reopen_fields(split, reopened, now),
    }
    written = _write_metrics(settings, metrics_name(split, name, rr), stats)
    with mlflow_run(settings, EXPERIMENT, f"eval-{split}-{name}-{rr}") as mlflow:
        mlflow.log_params(
            {
                "split": split,
                "stage1": name,
                "reranker": rr,
                "candidates": n,
                "max_length": settings.rerank_max_length,
                "batch_size": settings.rerank_batch_size,
                "device": stats["device"],
                "bootstrap_seed": seed,
            }
        )
        mlflow.log_metrics(flatten_metrics({"comparison": stats["comparison"]}))
        mlflow.log_metrics(flatten_metrics({"latency": stats["latency"]}))
        mlflow.log_metrics(flatten_metrics({"truncation": stats["truncation"]}))
        mlflow.log_metrics(flatten_metrics(report_only, "report_only."))
        for key, value in stats["digests"].items():
            mlflow.set_tag(f"{key}_digest", value)
        mlflow.log_artifact(str(written))
        mlflow.log_artifact(str(main_path))
    return stats
