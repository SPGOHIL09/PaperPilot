"""Training data for the fine-tuned reranker (Part 6, `ft-minilm`).

`run_data` (`paperpilot reranker data`, DVC `reranker_data`) writes one `RerankExample` per
QASPER-train query to `data/train/reranker/examples.jsonl` (training) or `dev.jsonl` (the dev
slice), and `metrics/reranker_data.json`.

- Queries: QASPER-train only, rebuilt with Part 5's `build_qasper_train`. The rebuilt chunks must
  equal Part 5's (`data/train/embedder/qasper_train_chunks.jsonl`, and the pool digest recorded
  in `metrics/embedder_data.json`), or it raises: same pool, same labels, same chunk ids.
- Candidates: the base model's top `settings.rerank_candidates` (50, the inference depth) over
  Part 5's pool (train-split corpus chunks + QASPER-train chunks). The miner gets the query with
  the BGE prefix, as stage 1 does at search time; the example keeps the query as received (with
  its ` (paper: "<title>")` suffix, without the prefix), which is what the reranker scores.
  Part 5's pool-vector cache (`data/train/embedder/mining/`) is reused read-only: on a cache miss
  the vectors go to `data/train/reranker/mining/` and the miss is recorded in the metrics.
- Negatives: candidates that pass rules 1-4 of `training.negatives.select_negatives` (the
  margin rule 5 is off: the positive's score is +inf), then `settings.reranker_negatives` sampled
  uniformly with a per-query seed. Fewer survivors: all of them, the shortfall is counted.
- Dev slice: a stable, seed-free share (`settings.reranker_dev_share`) of the QASPER-train
  papers by a hash of the paper id. Chunks of dev papers are never a training negative.
- Leakage: every paper an example touches must be a train-split corpus paper or a QASPER-train
  paper, else it raises. The val/test eval files are never opened.
"""

import hashlib
import json
import logging
import math
import random
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import (
    _read_chunks,
    _sha256,
    _write_jsonl,
    _write_metrics,
    flatten_metrics,
    mlflow_run,
    qasper_dir,
)
from paperpilot.evaluation.qasper import split_path as qasper_split_path
from paperpilot.evaluation.schema import EvalQuery
from paperpilot.indexing.schema import Chunk
from paperpilot.reranking.schema import RerankExample
from paperpilot.training.data import (
    Miner,
    SentenceTransformerMiner,
    is_qasper_train,
    paper_of,
    pool_digest,
    split_corpus,
)
from paperpilot.training.negatives import REASONS, NegativeRules, select_negatives
from paperpilot.training.pipeline import mining_dir, qasper_chunks_path
from paperpilot.training.qasper_train import build_qasper_train
from paperpilot.utils.device import resolve_device

log = logging.getLogger(__name__)

EXPERIMENT = "reranker"
RUN_NAME = "reranker-data"
METRICS = "reranker_data"
SOURCE = "qasper"
SAMPLE_EXAMPLES = 10  # examples logged to MLflow
NO_MARGIN = math.inf  # as the positive's score: disables the similarity margin (rule 5)
RULES_USED = REASONS[:4]  # rules 1-4; "too_similar" (rule 5) never fires


# ---------- paths ----------


def examples_path(settings: Settings) -> Path:
    return settings.reranker_train_dir / "examples.jsonl"


def dev_path(settings: Settings) -> Path:
    return settings.reranker_train_dir / "dev.jsonl"


def read_examples(path: Path) -> list[RerankExample]:
    with path.open() as f:
        return [RerankExample.model_validate_json(line) for line in f if line.strip()]


# ---------- dev slice ----------


def is_dev_paper(paper_id: str, share: float) -> bool:
    """True for a stable `share` of papers: sha256 of the paper id, no seed."""
    h = int(hashlib.sha256(paper_id.encode()).hexdigest()[:16], 16)
    return h / 16**16 < share


# ---------- examples ----------


def rerank_rules(settings: Settings) -> NegativeRules:
    """Part 5's rules with the inference depth; the margin is disabled by `NO_MARGIN`."""
    return replace(NegativeRules.from_settings(settings), max_rank=settings.rerank_candidates)


def build_rerank_examples(
    queries: Sequence[EvalQuery],
    pool: list[Chunk],
    miner: Miner,
    rules: NegativeRules,
    *,
    query_prefix: str,
    n_negatives: int,
    seed: int,
    excluded_papers: Collection[str] = (),
) -> tuple[list[RerankExample], dict[str, Any]]:
    """One example per query with up to `n_negatives` negatives sampled from its candidates.

    Candidates are the miner's top `rules.max_rank` for `query_prefix + query`; chunks of
    `excluded_papers` are dropped (their stage-1 ranks are kept), then rules 1-4 filter them and
    `n_negatives` survivors are sampled uniformly (seed `<seed>:<query_id>`), kept in rank order.
    """
    index = {c.chunk_id: i for i, c in enumerate(pool)}
    missing = sorted({p for q in queries for p in q.positive_chunk_ids if p not in index})
    if missing:
        raise ValueError(
            f"{len(missing)} positive chunk ids are not in the train pool (e.g. "
            f"{', '.join(missing[:5])})"
        )
    excluded = set(excluded_papers)
    bad = sorted({q.paper_id for q in queries if q.paper_id in excluded})
    if bad:
        raise ValueError(f"queries on excluded papers: {', '.join(bad[:5])}")
    ranked = miner.mine([query_prefix + q.query for q in queries], pool, rules.max_rank)

    examples: list[RerankExample] = []
    rejected: Counter[str] = Counter()
    per_query: Counter[int] = Counter()
    pos_in_top = excluded_candidates = same_paper = survivors_total = 0
    for q, top in zip(queries, ranked, strict=True):
        positives = [pool[index[p]] for p in q.positive_chunk_ids]
        positive_ids = set(q.positive_chunk_ids)
        pos_in_top += any(pool[i].chunk_id in positive_ids for i, _ in top)
        rank_of: dict[str, int] = {}
        candidates: list[tuple[Chunk, float]] = []
        for rank, (i, score) in enumerate(top, 1):
            if pool[i].paper_id in excluded:
                excluded_candidates += 1
                continue
            rank_of[pool[i].chunk_id] = rank
            candidates.append((pool[i], score))
        survivors, why = select_negatives(
            q.evidence, positives, candidates, NO_MARGIN, rules, len(candidates), q.answer
        )
        rejected += why
        survivors_total += len(survivors)
        rng = random.Random(f"{seed}:{q.query_id}")
        picked = rng.sample(survivors, min(n_negatives, len(survivors)))
        picked.sort(key=lambda c: rank_of[c.chunk_id])
        per_query[len(picked)] += 1
        same_paper += sum(c.paper_id == q.paper_id for c in picked)
        examples.append(
            RerankExample(
                query_id=q.query_id,
                source=SOURCE,
                paper_id=q.paper_id,
                query=q.query,
                positive_ids=[c.chunk_id for c in positives],
                positives=[c.embedding_text() for c in positives],
                negative_ids=[c.chunk_id for c in picked],
                negatives=[c.embedding_text() for c in picked],
                negative_ranks=[rank_of[c.chunk_id] for c in picked],
            )
        )

    n_neg = sum(len(e.negative_ids) for e in examples)
    short = {k: v for k, v in per_query.items() if k < n_negatives}
    stats: dict[str, Any] = {
        "examples": len(examples),
        "papers": len({e.paper_id for e in examples}),
        "negatives": n_neg,
        "negatives_per_query": {str(k): per_query[k] for k in sorted(per_query)},
        "mean_negatives_per_query": round(n_neg / len(examples), 4) if examples else None,
        "mean_survivors_per_query": round(survivors_total / len(examples), 4) if examples else None,
        "shortfall_queries": sum(short.values()),
        "shortfall_negatives": sum((n_negatives - k) * v for k, v in short.items()),
        "no_negative_queries": per_query[0],
        "same_paper_share": round(same_paper / n_neg, 4) if n_neg else None,
        "positive_in_top_k_share": round(pos_in_top / len(examples), 4) if examples else None,
        "excluded_dev_candidates": excluded_candidates,
        "rejected": {r: rejected[r] for r in REASONS},
    }
    return examples, stats


def touched_papers(e: RerankExample) -> set[str]:
    return {e.paper_id, *map(paper_of, e.positive_ids), *map(paper_of, e.negative_ids)}


def check_leakage(examples: Iterable[RerankExample], train_ids: Collection[str]) -> int:
    """Raise unless every paper an example touches is a train-split corpus paper or a
    QASPER-train paper. Returns the number of examples checked."""
    bad: set[str] = set()
    n = 0
    for e in examples:
        n += 1
        bad |= {p for p in touched_papers(e) if p not in train_ids and not is_qasper_train(p)}
    if bad:
        raise ValueError(
            f"{len(bad)} paper(s) outside the train split in the reranker examples: "
            f"{', '.join(sorted(bad)[:10])}"
        )
    return n


def check_dev_separation(examples: Iterable[RerankExample], dev_papers: Collection[str]) -> None:
    """Raise if a training example touches a dev paper (query, positive or negative)."""
    bad = sorted({p for e in examples for p in touched_papers(e) if p in dev_papers})
    if bad:
        raise ValueError(f"training examples touch dev papers: {', '.join(bad[:10])}")


# ---------- Part 5 consistency ----------


def check_part5_pool(
    settings: Settings, qasper_chunks: Sequence[Chunk], pool: Sequence[Chunk]
) -> dict[str, Any]:
    """Raise unless the rebuilt QASPER-train chunks (and pool) equal Part 5's.

    Checked against `data/train/embedder/qasper_train_chunks.jsonl` and the pool digest in
    `metrics/embedder_data.json`, whichever exist; at least one must.
    """
    checked: dict[str, Any] = {"qasper_train_chunks": False, "pool": False}
    path = qasper_chunks_path(settings)
    if path.exists():
        if pool_digest(list(_read_chunks(path))) != pool_digest(qasper_chunks):
            raise ValueError(
                f"the rebuilt QASPER-train chunks differ from Part 5's {path}: the chunker, "
                "tokenizer or labelling settings changed; rerun `paperpilot embedder data`"
            )
        checked["qasper_train_chunks"] = True
    metrics = settings.metrics_dir / "embedder_data.json"
    recorded = json.loads(metrics.read_text()).get("digests", {}) if metrics.exists() else {}
    if recorded.get("pool"):
        if recorded["pool"] != pool_digest(pool):
            raise ValueError(
                f"the training pool differs from Part 5's (pool digest in {metrics}); "
                "rerun `paperpilot embedder data`"
            )
        checked["pool"] = True
    if not any(checked.values()):
        raise FileNotFoundError(
            f"neither {path} nor a pool digest in {metrics}: run `paperpilot embedder data` first"
        )
    return checked


# ---------- audit ----------


def audit_id(query_id: str, negative_id: str) -> str:
    return "rr-" + hashlib.sha256(f"{query_id}|{negative_id}".encode()).hexdigest()[:10]


def negatives_audit(examples: Sequence[RerankExample], n: int, seed: int) -> list[dict[str, Any]]:
    """`n` random (query, negative passage) items for blind labelling: does the passage answer
    the query? The labeller sees `id`, `query`, `passage` and fills `label`; where the passage
    came from is under `meta`, to be hidden while labelling."""
    pairs = [(i, j) for i, e in enumerate(examples) for j in range(len(e.negative_ids))]
    picks = random.Random(seed).sample(pairs, min(n, len(pairs)))
    rows = []
    for i, j in picks:
        e = examples[i]
        rows.append(
            {
                "id": audit_id(e.query_id, e.negative_ids[j]),
                "query": e.query,
                "passage": e.negatives[j],
                "label": None,  # labeller: "ok" (not an answer) or "false_negative"
                "meta": {
                    "query_id": e.query_id,
                    "negative_id": e.negative_ids[j],
                    "rank": e.negative_ranks[j],
                    "same_paper": paper_of(e.negative_ids[j]) == e.paper_id,
                },
            }
        )
    return rows


# ---------- stage ----------


def _miner(settings: Settings, pool: list[Chunk], device: str) -> tuple[Miner, dict[str, Any]]:
    """The base-model miner, on Part 5's cache dir when it holds this pool, else on ours (Part 5's
    dir is never written)."""
    miner = SentenceTransformerMiner(
        settings.embedding_model, device, mining_dir(settings), settings.embedding_batch_size
    )
    key = miner.cache_key(pool)
    hit = (mining_dir(settings) / f"pool-{key}.npy").exists()
    if not hit:
        log.warning("Part 5's pool-vector cache misses key %s; embedding the pool again", key)
        miner.cache_dir = settings.reranker_train_dir / "mining"
    return miner, {"pool_cache": "hit" if hit else "miss", "pool_cache_key": key}


def run_data(
    settings: Settings,
    *,
    miner: Miner | None = None,
    tokenizer: Callable[[list[str]], list[int]] | None = None,
    dump_negatives: int = 0,
    dump_path: Path | None = None,
) -> dict[str, Any]:
    """Build the reranker's training and dev examples and their stats; optionally dump `N` blind
    audit items to `dump_path` (default `settings.reranker_audit_path`)."""
    titles, train_ids = split_corpus(settings)
    qasper_path = qasper_split_path(qasper_dir(settings), "train")
    if not qasper_path.exists():
        raise FileNotFoundError(
            f"{qasper_path} is missing; run `paperpilot eval qasper-download` (dvc repro)"
        )
    if tokenizer is None:
        from paperpilot.indexing.embed import load_token_counter

        tokenizer = load_token_counter(settings.embedding_model)
    qasper_chunks, queries, qasper_stats = build_qasper_train(
        qasper_path,
        titles.keys(),
        titles.values(),
        tokenizer,
        max_tokens=settings.chunk_max_tokens,
        overlap=settings.chunk_overlap_tokens,
        min_cov=settings.label_min_coverage,
        fallback_cov=settings.label_fallback_coverage,
        max_hits=settings.label_max_chunks_per_evidence,
    )
    corpus_pool = [c for c in _read_chunks(settings.chunks_path) if c.paper_id in train_ids]
    pool: list[Chunk] = corpus_pool + qasper_chunks  # Part 5's order: same cache key
    part5_checked = check_part5_pool(settings, qasper_chunks, pool)

    share = settings.reranker_dev_share
    qasper_papers = sorted({c.paper_id for c in qasper_chunks})
    dev_papers = {p for p in qasper_papers if is_dev_paper(p, share)}
    train_queries = [q for q in queries if q.paper_id not in dev_papers]
    dev_queries = [q for q in queries if q.paper_id in dev_papers]

    rules = rerank_rules(settings)
    device = resolve_device(settings.device)
    cache: dict[str, Any] = {"pool_cache": "not_used"}
    if miner is None:
        miner, cache = _miner(settings, pool, device)
    common: dict[str, Any] = {
        "query_prefix": settings.embedding_query_prefix,
        "n_negatives": settings.reranker_negatives,
        "seed": settings.eval_seed,
    }
    train, train_stats = build_rerank_examples(
        train_queries, pool, miner, rules, excluded_papers=dev_papers, **common
    )
    dev, dev_stats = build_rerank_examples(dev_queries, pool, miner, rules, **common)
    check_leakage([*train, *dev], train_ids)
    check_dev_separation(train, dev_papers)
    _write_jsonl(examples_path(settings), train)
    _write_jsonl(dev_path(settings), dev)

    from paperpilot.indexing.retrievers import model_digest

    held_out = set(titles) - train_ids  # val/test corpus papers, QASPER dev/test included
    touched = set().union(*(touched_papers(e) for e in [*train, *dev]))
    stats: dict[str, Any] = {
        "examples": len(train),
        "queries": len(queries),
        "train": train_stats,
        "dev": {
            **dev_stats,
            "share": share,
            "papers_in_slice": len(dev_papers),
            "qasper_train_papers": len(qasper_papers),
        },
        "qasper_train": {
            k: qasper_stats[k]
            for k in ("papers_kept", "excluded_in_corpus", "unmapped", "queries", "chunks")
        },
        "train_pool": {
            "chunks": len(pool),
            "corpus_chunks": len(corpus_pool),
            "qasper_train_chunks": len(qasper_chunks),
            "corpus_papers": len(train_ids),
        },
        "mining": {
            "model": settings.embedding_model,
            "device": device,
            "top_k": rules.max_rank,
            "margin": "off",
            "rules": list(RULES_USED),
            "skip_neighbours": rules.skip_neighbours,
            "answer_max_words": rules.answer_max_words,
            "coverage_threshold": rules.coverage_threshold,
            "negatives_per_query": settings.reranker_negatives,
            "seed": settings.eval_seed,
            **cache,
        },
        "part5_match": part5_checked,
        "digests": {
            "chunks": _sha256([settings.chunks_path]),
            "qasper_train": _sha256([qasper_path]),
            "qasper_train_chunks": pool_digest(qasper_chunks),
            "pool": pool_digest(pool),
            "mining_model": model_digest(settings.embedding_model),
            "examples": _sha256([examples_path(settings)]),
            "dev": _sha256([dev_path(settings)]),
        },
        "leakage": {
            "val_test_paper_ids_in_examples": len(touched & held_out),  # 0: checked above
            "non_train_papers": sum(not is_qasper_train(p) and p not in train_ids for p in touched),
            "dev_papers_in_train_examples": 0,  # checked above
            "checked": True,
        },
    }
    metrics_path = _write_metrics(settings, METRICS, stats)
    _log_run(settings, stats, metrics_path, train[:SAMPLE_EXAMPLES])

    if dump_negatives > 0:
        path = dump_path or settings.reranker_audit_path
        audit = negatives_audit(train, dump_negatives, settings.eval_seed)
        _write_jsonl(path, audit)
        stats = {**stats, "dump_path": str(path), "dumped": len(audit)}
    return stats


def _log_run(
    settings: Settings, stats: dict[str, Any], metrics_path: Path, samples: list[RerankExample]
) -> None:
    with mlflow_run(settings, EXPERIMENT, RUN_NAME) as mlflow:
        mining = {k: v for k, v in stats["mining"].items() if k != "rules"}
        mlflow.log_params({f"mining.{k}": v for k, v in mining.items()})
        mlflow.log_params(
            {
                "reranker_dev_share": settings.reranker_dev_share,
                "chunk_max_tokens": settings.chunk_max_tokens,
                "chunk_overlap_tokens": settings.chunk_overlap_tokens,
            }
        )
        mlflow.log_metrics(flatten_metrics({k: v for k, v in stats.items() if k != "mining"}))
        for name, digest in stats["digests"].items():
            mlflow.set_tag(f"{name}_digest", digest)
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_dict([e.model_dump() for e in samples], "samples/examples.json")
