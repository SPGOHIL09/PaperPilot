"""Part 5 pipeline: embedder training data and training.

- `run_embedder_data` (`paperpilot embedder data`, DVC `embedder_data`): reads train-only inputs
  (`data/eval/train.jsonl`, QASPER train, the train-split corpus chunks), mines one hard negative
  per example with the base model and writes `data/train/embedder/{examples,
  qasper_train_chunks}.jsonl` and `metrics/embedder_data.json`. The val/test eval files are
  never opened.
- `run_train` (`paperpilot embedder train --config NAME`, DVC `train_embedder@NAME`): trains
  one named config into `models/embedder/<name>` and writes `metrics/embedder/train-<name>.json`.
  It reads val QASPER queries for the learning-curve monitor only (see `training.trainer`).
- `run_select` (`paperpilot embedder select`, DVC `select_embedder`): compares each config's val
  rankings with base by the pre-registered protocol in `training.select`, writes
  `metrics/embedder_selection.json` and registers the winner in MLflow (alias `candidate`).
- `run_final` (`paperpilot embedder final --candidate NAME`): scores base and the selected
  winner on the test split once and writes `metrics/final_test_retrieval.json`, with the
  report-only query-format views of `training.views` under `report_only`.
"""

import importlib.metadata
import json
import logging
import subprocess
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import (
    SEARCH_MODES,
    _read_chunks,
    _sha256,
    _write_jsonl,
    _write_metrics,
    flatten_metrics,
    keep_previous,
    mlflow_run,
    prev_stamp,
    qasper_dir,
    rankings_path,
    retrieval_metrics_name,
)
from paperpilot.evaluation.qasper import split_path as qasper_split_path
from paperpilot.evaluation.schema import EvalQuery
from paperpilot.indexing.retrievers import (
    BASE,
    HUB_MODELS,
    manifest_path,
    read_manifest,
    resolve_retriever,
)
from paperpilot.indexing.schema import Chunk
from paperpilot.training import select, views
from paperpilot.training.configs import EMBEDDER_CONFIGS, EmbedderConfig, config_digest
from paperpilot.training.data import (
    MINING_DIR,
    Miner,
    SentenceTransformerMiner,
    build_examples,
    check_leakage,
    is_qasper_train,
    negatives_audit,
    paper_of,
    pool_digest,
    sample_triples,
    split_corpus,
)
from paperpilot.training.negatives import NegativeRules
from paperpilot.training.qasper_train import build_qasper_train
from paperpilot.training.schema import TrainExample, TrainSource
from paperpilot.training.trainer import TrainResult, train
from paperpilot.utils.device import resolve_device

log = logging.getLogger(__name__)

SAMPLE_TRIPLES = 20  # example triples logged to MLflow
SOURCES: tuple[TrainSource, ...] = ("synthetic", "qasper_train")


def examples_path(settings: Settings) -> Path:
    return settings.train_dir / "examples.jsonl"


def qasper_chunks_path(settings: Settings) -> Path:
    return settings.train_dir / "qasper_train_chunks.jsonl"


def mining_dir(settings: Settings) -> Path:
    """Cache of pool vectors; not a DVC output (DVC would delete it before every run)."""
    return settings.train_dir / MINING_DIR


def read_examples(settings: Settings) -> list[TrainExample]:
    with examples_path(settings).open() as f:
        return [TrainExample.model_validate_json(line) for line in f if line.strip()]


def _train_queries(path: Path, train_ids: set[str]) -> list[EvalQuery]:
    """The synthetic train queries; raise if one is about a paper outside the train split."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `paperpilot eval label` (dvc repro)")
    with path.open() as f:
        queries = [EvalQuery.model_validate_json(line) for line in f if line.strip()]
    bad = sorted({q.paper_id for q in queries if q.paper_id not in train_ids})
    if bad:
        raise ValueError(
            f"{path} has queries on {len(bad)} paper(s) outside the train split "
            f"(e.g. {', '.join(bad[:5])}); the eval splits and the corpus disagree"
        )
    return queries


def _check_labels_digest(settings: Settings, chunks_digest: str) -> None:
    """Raise if train.jsonl was labelled against another chunks.jsonl (chunk ids are positions)."""
    path = settings.metrics_dir / "eval_dataset.json"
    if not path.exists():
        return
    labelled = json.loads(path.read_text()).get("chunks_digest")
    if labelled is not None and labelled != chunks_digest:
        raise ValueError(
            "data/eval/train.jsonl was labelled against another chunks.jsonl (chunks_digest in "
            f"{path} differs); rerun `paperpilot eval label`"
        )


def run_embedder_data(
    settings: Settings,
    *,
    miner: Miner | None = None,
    tokenizer: Callable[[list[str]], list[int]] | None = None,
    dump_negatives: int = 0,
    dump_path: Path | None = None,
) -> dict[str, Any]:
    """Build the training examples and their stats; optionally dump triples for an audit.

    `miner` defaults to the base model (`settings.embedding_model`) on `resolve_device()`;
    `tokenizer` (for chunking QASPER train like the corpus) to that model's tokenizer.
    """
    titles, train_ids = split_corpus(settings)
    chunks_digest = _sha256([settings.chunks_path])
    _check_labels_digest(settings, chunks_digest)
    train_path = settings.eval_dir / "train.jsonl"  # never val.jsonl / test.jsonl
    synthetic = _train_queries(train_path, train_ids)

    qasper_path = qasper_split_path(qasper_dir(settings), "train")
    if not qasper_path.exists():
        raise FileNotFoundError(
            f"{qasper_path} is missing; run `paperpilot eval qasper-download` (dvc repro)"
        )
    if tokenizer is None:
        from paperpilot.indexing.embed import load_token_counter

        tokenizer = load_token_counter(settings.embedding_model)
    qasper_chunks, qasper_queries, qasper_stats = build_qasper_train(
        qasper_path,
        titles.keys(),  # every corpus paper (any split) excludes its QASPER-train twin
        titles.values(),
        tokenizer,
        max_tokens=settings.chunk_max_tokens,
        overlap=settings.chunk_overlap_tokens,
        min_cov=settings.label_min_coverage,
        fallback_cov=settings.label_fallback_coverage,
        max_hits=settings.label_max_chunks_per_evidence,
    )
    _write_jsonl(qasper_chunks_path(settings), qasper_chunks)

    corpus_pool = [c for c in _read_chunks(settings.chunks_path) if c.paper_id in train_ids]
    pool: list[Chunk] = corpus_pool + qasper_chunks
    queries: list[tuple[EvalQuery, TrainSource]] = [(q, "synthetic") for q in synthetic]
    queries += [(q, "qasper_train") for q in qasper_queries]

    rules = NegativeRules.from_settings(settings)
    device = resolve_device(settings.device)
    if miner is None:
        miner = SentenceTransformerMiner(
            settings.embedding_model, device, mining_dir(settings), settings.embedding_batch_size
        )
    examples, meta, negatives = build_examples(
        queries, pool, miner, rules, settings.embedding_query_prefix, settings.eval_seed
    )
    check_leakage(examples, train_ids)
    held_out = set(titles) - train_ids  # val/test corpus papers, QASPER dev/test included
    touched = {
        p
        for e in examples
        for p in (e.paper_id, paper_of(e.positive_id), *map(paper_of, e.negative_ids))
    }
    _write_jsonl(examples_path(settings), examples)

    from paperpilot.indexing.retrievers import model_digest

    rows = Counter(e.source for e in examples)
    stats: dict[str, Any] = {
        "examples": len(examples),
        "rows": {s: rows[s] for s in SOURCES},
        "queries": {"synthetic": len(synthetic), "qasper_train": len(qasper_queries)},
        "papers": {s: len({e.paper_id for e in examples if e.source == s}) for s in SOURCES},
        "qasper_train": {
            "papers_kept": qasper_stats["papers_kept"],
            "excluded_in_corpus": qasper_stats["excluded_in_corpus"],
            "excluded_by_id": qasper_stats["excluded_by_id"],
            "excluded_by_title": qasper_stats["excluded_by_title"],
            "unmapped": qasper_stats["unmapped"],
            "partially_mapped": qasper_stats["partially_mapped"],
            "questions_kept": qasper_stats["questions_kept"],
            "queries": qasper_stats["queries"],
            "chunks": qasper_stats["chunks"],
        },
        "train_pool": {
            "chunks": len(pool),
            "corpus_chunks": len(corpus_pool),
            "qasper_train_chunks": len(qasper_chunks),
            "corpus_papers": len(train_ids),
        },
        "negatives": negatives,
        "mining": {
            "model": settings.embedding_model,
            "device": device,
            "top_k": rules.max_rank,
            "margin": rules.margin,
            "skip_neighbours": rules.skip_neighbours,
            "answer_max_words": rules.answer_max_words,
            "coverage_threshold": rules.coverage_threshold,
            "seed": settings.eval_seed,
        },
        "digests": {
            "chunks": chunks_digest,
            "train_split": _sha256([train_path]),
            "qasper_train": _sha256([qasper_path]),
            "pool": pool_digest(pool),
            "mining_model": model_digest(settings.embedding_model),
            "examples": _sha256([examples_path(settings)]),
        },
        "leakage": {
            "val_test_paper_ids_in_examples": len(touched & held_out),  # 0: checked above
            "non_train_papers": sum(not is_qasper_train(p) and p not in train_ids for p in touched),
            "checked": True,
        },
    }
    metrics_path = _write_metrics(settings, "embedder_data", stats)
    _log_run(
        settings,
        stats,
        metrics_path,
        sample_triples(examples, meta, SAMPLE_TRIPLES, settings.eval_seed),
    )

    if dump_negatives > 0:
        path = dump_path or settings.negatives_audit_path
        audit = negatives_audit(examples, meta, dump_negatives, settings.eval_seed)
        _write_jsonl(path, audit)
        stats = {**stats, "dump_path": str(path), "dumped": len(audit)}
    return stats


def _log_run(
    settings: Settings, stats: dict[str, Any], metrics_path: Path, samples: list[dict[str, Any]]
) -> None:
    with mlflow_run(settings, "embedder", "embedder-data") as mlflow:
        mlflow.log_params({f"mining.{k}": v for k, v in stats["mining"].items()})
        mlflow.log_params(
            {
                "chunk_max_tokens": settings.chunk_max_tokens,
                "chunk_overlap_tokens": settings.chunk_overlap_tokens,
                "label_min_coverage": settings.label_min_coverage,
                "label_fallback_coverage": settings.label_fallback_coverage,
                "embedding_query_prefix": settings.embedding_query_prefix,
            }
        )
        mlflow.log_metrics(flatten_metrics({k: v for k, v in stats.items() if k != "mining"}))
        for name, digest in stats["digests"].items():
            mlflow.set_tag(f"{name}_digest", digest)
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_dict(samples, "samples/triples.json")


# ---------- training ----------

TrainFn = Callable[[EmbedderConfig, Settings, Sequence[TrainExample]], TrainResult]
LIBRARIES = ("torch", "transformers", "sentence-transformers", "datasets", "accelerate")


def get_config(name: str) -> EmbedderConfig:
    """The registered config `name`; ValueError naming the known configs otherwise."""
    if name not in EMBEDDER_CONFIGS:
        raise ValueError(
            f"unknown embedder config {name!r}; known: {', '.join(EMBEDDER_CONFIGS)} "
            "(add a new entry to training/configs.py rather than editing one)"
        )
    return EMBEDDER_CONFIGS[name]


def library_versions() -> dict[str, str | None]:
    """Installed versions of the training libraries (None when one is missing)."""
    versions: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run_train(settings: Settings, config_name: str, train_fn: TrainFn = train) -> dict[str, Any]:
    """Train config `config_name`, write `metrics/embedder/train-<name>.json`, log to MLflow.

    `train_fn` is `trainer.train` (tests inject a fake one).
    """
    cfg = get_config(config_name)
    if cfg.base_model != settings.embedding_model:
        raise ValueError(
            f"config {cfg.name!r} fine-tunes {cfg.base_model!r} but settings.embedding_model is "
            f"{settings.embedding_model!r} (the model that mined the negatives and is the base "
            "retriever); unset PAPERPILOT_EMBEDDING_MODEL or add a config for that model"
        )
    path = examples_path(settings)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `paperpilot embedder data` (dvc repro)")
    rows = read_examples(settings)
    examples_digest = _sha256([path])
    data_metrics = settings.metrics_dir / "embedder_data.json"
    data_digests = (
        json.loads(data_metrics.read_text()).get("digests", {}) if data_metrics.exists() else {}
    )
    if data_digests.get("examples") not in (None, examples_digest):
        log.warning("%s differs from the examples recorded in %s", path, data_metrics)

    result = train_fn(cfg, settings, rows)

    from paperpilot.indexing.retrievers import model_digest

    stats: dict[str, Any] = {
        "config": {**asdict(cfg), "data_sources": list(cfg.data_sources)},
        "config_digest": config_digest(cfg),
        "device": result.device,
        "rows": result.rows,
        "dropped_no_negative": result.dropped_no_negative,
        "steps": result.steps,
        "seconds": result.seconds,
        "loss_by_epoch": result.loss_by_epoch,
        "monitor": result.monitor,
        "monitor_queries": result.monitor_queries,
        "monitor_note": (
            "within-paper retrieval, epochs 0..N; learning curves only, never used for selection "
            "or early stopping"
        ),
        "overfit": result.overfit,
        "model_dir": str(result.model_dir),
        "model_digest": model_digest(str(result.model_dir)),
        "data_digest": data_digests.get("examples"),
        "examples_digest": examples_digest,
        "versions": library_versions(),
    }
    metrics_path = _write_metrics(settings, f"embedder/train-{cfg.name}", stats)
    _log_train_run(settings, cfg, stats, data_digests, metrics_path)
    return stats


def _log_train_run(
    settings: Settings,
    cfg: EmbedderConfig,
    stats: dict[str, Any],
    data_digests: dict[str, Any],
    metrics_path: Path,
) -> None:
    with mlflow_run(settings, "embedder", f"train-{cfg.name}") as mlflow:
        mlflow.log_params({**stats["config"], "data_sources": ",".join(cfg.data_sources)})
        mlflow.log_params(
            {
                "config_digest": stats["config_digest"],
                "device": stats["device"],
                "data_digest": stats["data_digest"],
                "monitor_queries": settings.embedder_monitor_queries,
            }
        )
        for epoch, value in enumerate(stats["loss_by_epoch"], 1):
            mlflow.log_metric("train_loss", value, step=epoch)
        for name, curves in stats["monitor"].items():
            for metric, values in curves.items():
                key = f"monitor.{name}.{metric}".replace("@", "_at_")
                for epoch, value in enumerate(values):
                    mlflow.log_metric(key, value, step=epoch)
        mlflow.log_metrics(
            {
                "rows": stats["rows"],
                "dropped_no_negative": stats["dropped_no_negative"],
                "steps": stats["steps"],
                "seconds": stats["seconds"],
                "overfit": float(stats["overfit"]),
            }
        )
        mlflow.set_tag("model_digest", stats["model_digest"])
        mlflow.set_tag("examples_digest", stats["examples_digest"])
        for name, digest in data_digests.items():
            mlflow.set_tag(f"data.{name}_digest", digest)
        for name, version in stats["versions"].items():
            mlflow.set_tag(f"version.{name}", version or "missing")
        mlflow.log_artifact(str(metrics_path))


# ---------- selection (val) and the final test run ----------

REGISTERED_MODEL = "paperpilot-embedder"
CANDIDATE_ALIAS = "candidate"
SELECTION = "embedder_selection"
FINAL_TEST = "final_test_retrieval"
REFERENCE_MODELS = tuple(HUB_MODELS)  # reported next to the configs, never eligible

# (mlflow module, settings, model dir, alias, tags) -> registered version or None (skipped)
Registrar = Callable[[Any, Settings, Path, str, dict[str, str]], str | None]


def register_embedder(
    mlflow: Any, settings: Settings, model_dir: Path, alias: str, tags: dict[str, str]
) -> str | None:
    """Log `model_dir` in the active run, register it as REGISTERED_MODEL with `alias` and tags.

    Skipped with a warning (None) without sentence-transformers or the model directory.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        log.warning("sentence-transformers is not installed (uv sync --extra ml): not registered")
        return None
    if not model_dir.is_dir():
        log.warning("%s is missing (dvc pull / train it): not registered", model_dir)
        return None
    model = SentenceTransformer(str(model_dir), device=resolve_device(settings.device))
    info = mlflow.sentence_transformers.log_model(
        model, name="embedder", registered_model_name=REGISTERED_MODEL
    )
    version = str(info.registered_model_version)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(REGISTERED_MODEL, alias, version)
    for key, value in tags.items():
        client.set_model_version_tag(REGISTERED_MODEL, version, key, value)
    return version


def protocol_commit(settings: Settings) -> str | None:
    """settings.protocol_commit (PAPERPILOT_PROTOCOL_COMMIT), else `git rev-parse HEAD`."""
    if settings.protocol_commit:
        return settings.protocol_commit
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _protocol() -> dict[str, Any]:
    return {
        "primary": f"{select.PRIMARY_SOURCE} {select.PRIMARY_MODE} {select.PRIMARY_METRIC}",
        "ship_min_gain": select.SHIP_MIN_GAIN,
        "tie_band": select.TIE_BAND,
        "syn_guard": select.SYN_GUARD,
        "n_resamples": select.N_RESAMPLES,
        "complexity_order": list(select.COMPLEXITY_ORDER),
    }


def _train_metrics(settings: Settings, name: str) -> dict[str, Any]:
    path = settings.metrics_dir / "embedder" / f"train-{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _model_digest(settings: Settings, name: str) -> str | None:
    """Digest of retriever `name`'s model: from its index manifest, else `train-<name>.json`."""
    manifest = read_manifest(settings.model_copy(update={"retriever": name})) or {}
    digest = manifest.get("model_digest") or _train_metrics(settings, name).get("model_digest")
    return str(digest) if digest else None


def run_select(settings: Settings, registrar: Registrar = register_embedder) -> dict[str, Any]:
    """Compare every config with base on val, pick the winner by the pre-registered protocol
    (`training.select`), write `metrics/embedder_selection.json` and log/register it in MLflow.

    `registrar` registers the winner (tests inject a fake one).
    """
    base_path = rankings_path(settings, "val", BASE)
    paths = {name: rankings_path(settings, "val", name) for name in EMBEDDER_CONFIGS}
    missing = {name: p for name, p in {BASE: base_path, **paths}.items() if not p.exists()}
    if missing:
        stages = ["eval_retrieval" if name == BASE else f"eval_embedder@{name}" for name in missing]
        raise FileNotFoundError(
            "missing val rankings: "
            + ", ".join(str(p) for p in missing.values())
            + "; run `uv run dvc repro "
            + " ".join(stages)
            + "`"
        )
    seed = settings.eval_seed
    base_rows = select.read_rankings(base_path)
    results: dict[str, Any] = {}
    for name, path in paths.items():
        table = select.compare(base_rows, select.read_rankings(path), seed)
        eligible, reasons = select.eligibility(table)
        results[name] = {
            "reference": False,
            "rankings_digest": _sha256([path]),
            "model_digest": _model_digest(settings, name),
            "modes": table,
            "guardrails": select.guardrails(table),
            "eligible": eligible,
            "reasons": reasons,
        }
    for name in REFERENCE_MODELS:
        path = rankings_path(settings, "val", name)
        if path.exists():
            table = select.compare(base_rows, select.read_rankings(path), seed)
            results[name] = {
                "reference": True,
                "rankings_digest": _sha256([path]),
                "model_digest": _model_digest(settings, name),
                "modes": table,
                "guardrails": select.guardrails(table),
                "eligible": False,
                "reasons": ["reference model: reported only, never selected"],
            }
    winner, reason = select.choose_winner(results)
    stats: dict[str, Any] = {
        "split": "val",
        "protocol": {**_protocol(), "seed": seed},
        "protocol_commit": protocol_commit(settings),
        "base_rankings_digest": _sha256([base_path]),
        "configs": results,
        "winner": winner,
        "reason": reason,
        "registered_version": None,
    }

    with mlflow_run(settings, "embedder", "select") as mlflow:
        mlflow.log_params({f"protocol.{k}": v for k, v in stats["protocol"].items()})
        mlflow.log_metrics(flatten_metrics({n: r["modes"] for n, r in results.items()}))
        mlflow.set_tag("winner", winner or "base")
        mlflow.set_tag("protocol_commit", stats["protocol_commit"] or "unknown")
        if winner is not None:
            train_stats = _train_metrics(settings, winner)
            gain = select.primary_gain(results[winner]["modes"])
            tags = {
                "config": winner,
                "model_digest": str(train_stats.get("model_digest")),
                "data_digest": str(train_stats.get("data_digest")),
                "val_gain": str(gain),
                "protocol_commit": str(stats["protocol_commit"]),
            }
            model_dir = settings.models_dir / "embedder" / winner
            version = registrar(mlflow, settings, model_dir, CANDIDATE_ALIAS, tags)
            stats["registered_version"] = version
        metrics_path = _write_metrics(settings, SELECTION, stats)  # after registration
        mlflow.log_artifact(str(metrics_path))
    return stats


def _check_index(settings: Settings, name: str) -> None:
    """FileNotFoundError telling how to build it if retriever `name` has no index."""
    resolved = resolve_retriever(settings.model_copy(update={"retriever": name}))
    path = manifest_path(resolved)
    if path is None:  # Qdrant server or in-memory: nothing on disk to check
        return
    if not path.is_file() and not (name == BASE and Path(resolved.qdrant_location).exists()):
        raise FileNotFoundError(
            f"no index for retriever {name!r}; run `paperpilot index --retriever {name}`"
        )


def final_test_outputs(settings: Settings) -> list[Path]:
    """Test outputs on disk: if any exists, the final test ran or started (and was seen)."""
    found = [settings.metrics_dir / f"{FINAL_TEST}.json"]
    found += sorted(settings.metrics_dir.glob("final_test-*.json"))
    found += sorted((settings.eval_dir / "rankings").glob("test-*.jsonl"))
    return [p for p in found if p.exists()]


def _check_selected_model(
    settings: Settings, selection: dict[str, Any], candidate: str, selection_path: Path
) -> None:
    """Raise if the candidate's index (manifest `model_digest`) is not the selected model.

    Selections written before the digest was recorded have none: warn and check against the
    digest in `train-<candidate>.json` instead, when there is one."""
    manifest = read_manifest(settings.model_copy(update={"retriever": candidate})) or {}
    current = manifest.get("model_digest")
    expected = selection.get("configs", {}).get(candidate, {}).get("model_digest")
    if expected is None:
        expected = _train_metrics(settings, candidate).get("model_digest")
        log.warning(
            "%s records no model_digest for %r: checking the index against %s",
            selection_path,
            candidate,
            f"train-{candidate}.json" if expected else "nothing (unverified)",
        )
        if expected is None:
            return
    if current != expected:
        raise ValueError(
            f"the {candidate!r} index was built from model {current!r}, not the selected "
            f"{expected!r} ({selection_path}): rebuild it from the selected model "
            f"(`paperpilot index --retriever {candidate}`) or select again"
        )


RetrievalFn = Callable[..., dict[str, Any]]
ViewsFn = Callable[..., dict[str, list[dict[str, Any]]]]


def run_final(
    settings: Settings,
    candidate: str,
    reopen: bool = False,
    with_bge_base: bool = False,
    retrieval_fn: RetrievalFn | None = None,
    views_fn: ViewsFn | None = None,
) -> dict[str, Any]:
    """Score base and the selected `candidate` (and bge-base) on the test split, once.

    Refuses a candidate that is not the recorded winner of `metrics/embedder_selection.json`,
    or whose index was built from another model than the one selected (`model_digest`), and a
    second run unless `reopen`. A run counts as started as soon as any test output exists
    (`final_test_retrieval.json`, `metrics/final_test-*.json`, `data/eval/rankings/test-*.jsonl`),
    so a run that failed partway also needs `reopen`. On reopen the previous files are kept as
    `<name>.<timestamp>.prev` and the new result records `reopened`. Writes
    `metrics/final_test_retrieval.json`: per source/metric values, diffs and paired CIs; no
    guardrails or winner logic, and nothing here feeds back into
    selection. `retrieval_fn` defaults to `evaluation.pipeline.run_retrieval`.

    `report_only` holds the pre-registered query-format views (`training.views`: QASPER raw
    question, two-stage, stage-1 paper top-1) of every retriever, with their rankings in
    `data/eval/rankings/test-<name>-{rawq,twostage}.jsonl`; reported only, like the rest.
    `views_fn` defaults to `views.run_views`.
    """
    selection_path = settings.metrics_dir / f"{SELECTION}.json"
    if not selection_path.exists():
        raise FileNotFoundError(f"{selection_path} is missing; run `paperpilot embedder select`")
    selection = json.loads(selection_path.read_text())
    winner = selection.get("winner")
    if winner is None:
        raise ValueError(
            f"{selection_path} has no winner (base stays): there is no candidate to test"
        )
    if candidate != winner:
        raise ValueError(
            f"{candidate!r} is not the selected embedder: {selection_path} records {winner!r}"
        )
    names = [BASE, candidate] + (list(REFERENCE_MODELS) if with_bge_base else [])
    for name in names:
        _check_index(settings, name)
    _check_selected_model(settings, selection, candidate, selection_path)
    out_path = settings.metrics_dir / f"{FINAL_TEST}.json"
    started = final_test_outputs(settings)
    previous = bool(started)
    if previous and not reopen:
        raise FileExistsError(
            f"the final test already ran (or started): {', '.join(map(str, started[:3]))} "
            "exist(s). The test split is scored once. Pass --reopen to rerun it (recorded in the "
            "file; the old files are kept as .prev)"
        )
    if retrieval_fn is None:
        from paperpilot.evaluation.pipeline import run_retrieval

        retrieval_fn = run_retrieval

    runs: dict[str, Any] = {}
    for name in names:
        stats = retrieval_fn(
            settings, "test", SEARCH_MODES, retriever=name, final=True, reopen=reopen
        )
        runs[name] = {
            "model_digest": stats.get("model_digest"),
            "metrics": str(settings.metrics_dir / f"{retrieval_metrics_name('test', name)}.json"),
            "rankings_digest": _sha256([rankings_path(settings, "test", name)]),
        }
    base_rows = select.read_rankings(rankings_path(settings, "test", BASE))
    comparisons = {
        name: select.compare(
            base_rows, select.read_rankings(rankings_path(settings, "test", name)),
            settings.eval_seed,
        )
        for name in names[1:]
    }  # fmt: skip
    views_fn = views_fn or views.run_views
    view_rows = {name: views_fn(settings, "test", name, final=True) for name in names}
    report_only = views.summarize(view_rows, BASE, settings.eval_seed)
    report_only["rankings"] = {
        name: {
            view: {"path": str(path), "digest": _sha256([path])}
            for view in views.VIEWS
            if (path := views.view_rankings_path(settings, "test", name, view)).exists()
        }
        for name in names
    }
    stamp = datetime.now(UTC)
    now = stamp.isoformat(timespec="seconds")
    result: dict[str, Any] = {
        "split": "test",
        "candidate": candidate,
        "references": names[2:],
        "selection": {
            "winner": winner,
            "protocol_commit": selection.get("protocol_commit"),
            "digest": _sha256([selection_path]),
        },
        "seed": settings.eval_seed,
        "n_resamples": select.N_RESAMPLES,
        "retrievers": runs,
        "comparisons": comparisons,
        "report_only": report_only,
        "run_at": now,
        "reopened": previous,
        "reopened_at": now if previous else None,
        "note": "test results are reported only; they never feed back into selection",
    }
    if out_path.exists():
        keep_previous(out_path, prev_stamp(stamp))
    metrics_path = _write_metrics(settings, FINAL_TEST, result)
    with mlflow_run(settings, "embedder", f"final-test-{candidate}") as mlflow:
        mlflow.log_params({"candidate": candidate, "references": ",".join(names[2:])})
        mlflow.log_metrics(flatten_metrics(comparisons))
        mlflow.log_metrics(flatten_metrics(report_only, "report_only."))
        mlflow.set_tag("reopened", str(previous).lower())
        mlflow.log_artifact(str(metrics_path))
    return result
