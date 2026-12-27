"""Fine-tune the cross-encoder reranker (Part 6, `paperpilot reranker train --config ft-minilm`).

Data: `data/train/reranker/examples.jsonl` (QASPER-train, `reranking.data`). Every example gives
one (query, passage, label) pair per positive (label 1) and per sampled negative (label 0). The
query is as received (with its ` (paper: "<title>")` suffix) and the passages are already
`Chunk.embedding_text()`: the reranker's input at search time.

Loss: binary cross-entropy on the raw logit with `pos_weight = negative pairs / positive pairs`,
so the few positives weigh as much as the many negatives.

Dev: `data/train/reranker/dev.jsonl` (a hashed 10% of the QASPER-train papers, never a training
negative) is scored before training (step 0) and every quarter epoch by sentence-transformers'
`CrossEncoderRerankingEvaluator` (nDCG@10, MRR@10, MAP; `always_rerank_positives=False`). A
checkpoint is saved at every evaluation and the one with the best dev nDCG@10 is kept
(`load_best_model_at_end`): the dev slice picks a checkpoint, never a configuration. Val and test
are never read.

`run_train` (DVC `train_reranker@<name>`) checks the base model and that the example files are
the ones `metrics/reranker_data.json` recorded, then writes `models/reranker/<name>` and
`metrics/reranker/train-<name>.json`. With `--seed N` it is a report-only retrain (the seed
spread) into `models/reranker/<name>-seed<N>` and `metrics/reranker/train-<name>-seed<N>.json`,
not a DVC stage.

PyTorch, sentence-transformers and datasets (the `ml` extra) are imported inside `train`, so
everything else here runs without them.
"""

import json
import logging
import math
import random
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import _sha256, _write_metrics, mlflow_run
from paperpilot.reranking.configs import RERANKER_CONFIGS, RerankerConfig, config_digest
from paperpilot.reranking.data import EXPERIMENT, dev_path, examples_path, read_examples
from paperpilot.reranking.data import METRICS as DATA_METRICS
from paperpilot.reranking.names import local_digest, model_dir
from paperpilot.reranking.schema import RerankExample
from paperpilot.training.pipeline import library_versions
from paperpilot.training.trainer import overfit_flag
from paperpilot.utils.device import resolve_device

log = logging.getLogger(__name__)

DEV_NAME = "dev"  # evaluator name: its metrics are `dev_<metric>`, `eval_dev_<metric>` in training
DEV_METRICS = ("ndcg@10", "mrr@10", "map")
BEST_METRIC = f"eval_{DEV_NAME}_ndcg@10"

Pair = tuple[str, str, float]  # (query, passage, label)


# ---------- pairs ----------


def labeled_pairs(examples: Iterable[RerankExample]) -> list[Pair]:
    """(query, passage, label) pairs: label 1.0 for each positive, 0.0 for each negative.

    The query is the example's (as received); passages are `Chunk.embedding_text()` already."""
    pairs: list[Pair] = []
    for e in examples:
        pairs += [(e.query, p, 1.0) for p in e.positives]
        pairs += [(e.query, n, 0.0) for n in e.negatives]
    return pairs


def pos_weight(pairs: Sequence[Pair]) -> float:
    """Negative pairs / positive pairs (BCE weight of a positive). ValueError without both."""
    positives = sum(label == 1.0 for _, _, label in pairs)
    negatives = len(pairs) - positives
    if not positives or not negatives:
        raise ValueError(f"need positive and negative pairs (got {positives} and {negatives})")
    return negatives / positives


def dev_samples(examples: Iterable[RerankExample]) -> list[dict[str, Any]]:
    """`CrossEncoderRerankingEvaluator` samples: the query, its positives and `documents`.

    `documents` lists the negatives (stage-1 rank order) before the positives, so a score tie
    never favours a positive. The examples hold every labelled positive (not only those in the
    stage-1 top 50), so all positives are in `documents`; its `base_*` metrics are meaningless."""
    return [
        {"query": e.query, "positive": list(e.positives), "documents": [*e.negatives, *e.positives]}
        for e in examples
        if e.positives
    ]


# ---------- training arguments ----------


def eval_steps(cfg: RerankerConfig, n_pairs: int) -> int:
    """Optimizer steps between dev evaluations: a `1 / cfg.evals_per_epoch` share of an epoch."""
    steps_per_epoch = math.ceil(n_pairs / cfg.batch_size)
    return max(1, math.ceil(steps_per_epoch / cfg.evals_per_epoch))


def training_kwargs(cfg: RerankerConfig, device: str, n_pairs: int) -> dict[str, Any]:
    """Keyword arguments of `CrossEncoderTrainingArguments` (without `output_dir`).

    fp16 only on CUDA (MPS and CPU train in fp32). Evaluate, save and log every quarter epoch;
    the best checkpoint by dev nDCG@10 is loaded at the end."""
    every = eval_steps(cfg, n_pairs)
    return {
        "learning_rate": cfg.lr,
        "num_train_epochs": cfg.epochs,
        "per_device_train_batch_size": cfg.batch_size,
        # Transformers v5: a float < 1 is a share of the steps (`warmup_ratio` is deprecated).
        "warmup_steps": cfg.warmup_ratio,
        "weight_decay": cfg.weight_decay,
        "lr_scheduler_type": "linear",
        "seed": cfg.seed,
        "data_seed": cfg.seed,
        "fp16": device == "cuda",
        "bf16": False,
        "use_cpu": device == "cpu",
        "report_to": "none",  # we log to MLflow ourselves
        "dataloader_num_workers": 0,
        "eval_strategy": "steps",
        "eval_steps": every,
        "save_strategy": "steps",
        "save_steps": every,
        "save_total_limit": 2,  # the best and the latest checkpoint
        "logging_strategy": "steps",
        "logging_steps": every,
        "load_best_model_at_end": True,
        "metric_for_best_model": BEST_METRIC,
        "greater_is_better": True,
    }


def model_kwargs(device: str) -> dict[str, Any]:
    """Extra `from_pretrained` kwargs: on MPS, eager attention, because PyTorch's fused SDPA
    kernel on MPS does not support the dropout used in training (NotImplementedError)."""
    return {"attn_implementation": "eager"} if device == "mps" else {}


# ---------- result ----------


def dev_point(step: int, epoch: float, metrics: dict[str, Any], prefix: str) -> dict[str, Any]:
    """One dev-curve point from evaluator metrics named `<prefix><metric>`."""
    point: dict[str, Any] = {"step": step, "epoch": round(epoch, 4)}
    for m in DEV_METRICS:
        if f"{prefix}{m}" in metrics:
            point[m] = round(float(metrics[f"{prefix}{m}"]), 4)
    return point


def best_step(curve: Sequence[dict[str, Any]], checkpoint: str | None) -> int | None:
    """The kept checkpoint's step (`.../checkpoint-<step>`), else the first step > 0 with the
    highest dev nDCG@10 (the trainer keeps the first best)."""
    if checkpoint:
        return int(checkpoint.rstrip("/").rsplit("-", 1)[-1])
    trained = [p for p in curve if p["step"] > 0 and "ndcg@10" in p]
    if not trained:
        return None
    return max(trained, key=lambda p: (p["ndcg@10"], -p["step"]))["step"]


def overfit(cfg: RerankerConfig, loss: Sequence[float], dev: Sequence[float]) -> bool:
    """Part 5's flag over the last epoch of evaluations: train loss fell while dev nDCG@10 fell.

    `loss` and `dev` are aligned (one value per evaluation after step 0)."""
    return overfit_flag([-v for v in loss], list(dev), window=cfg.evals_per_epoch)


@dataclass
class RerankTrainResult:
    name: str  # what was saved: the config name, or `<config>-seed<N>` for a seed retrain
    device: str
    model_dir: Path
    examples: int
    dev_queries: int
    pairs: int
    positive_pairs: int
    pos_weight: float
    eval_steps: int
    steps: int
    seconds: float
    loss_curve: list[dict[str, Any]]  # {"step", "loss"}: mean train loss since the last log
    dev_curve: list[dict[str, Any]]  # {"step", "epoch", "ndcg@10", "mrr@10", "map"}, step 0 first
    best_step: int | None
    overfit: bool


def _seed_everything(seed: int) -> None:
    from transformers import set_seed  # seeds random, numpy and torch (CUDA / MPS too)

    random.seed(seed)
    np.random.seed(seed)
    set_seed(seed)


def train(
    cfg: RerankerConfig,
    settings: Settings,
    examples: Sequence[RerankExample],
    dev: Sequence[RerankExample],
    name: str,
) -> RerankTrainResult:
    """Fine-tune `models/reranker/<cfg.base>` on `examples`, keep the best dev checkpoint and
    save it to `models/reranker/<name>`."""
    try:
        import torch
        from datasets import Dataset
        from sentence_transformers.cross_encoder import (
            CrossEncoder,
            CrossEncoderTrainer,
            CrossEncoderTrainingArguments,
        )
        from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
        from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
        from transformers import TrainerCallback
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("Training needs the ml extra: run `uv sync --extra ml`.") from e

    device = resolve_device(settings.device)
    _seed_everything(cfg.seed)
    pairs = labeled_pairs(examples)
    weight = pos_weight(pairs)
    samples = dev_samples(dev)
    if not samples:
        raise ValueError("no dev queries with a positive")

    model = CrossEncoder(
        str(model_dir(settings, cfg.base)),
        device=device,
        max_length=settings.rerank_max_length,
        model_kwargs=model_kwargs(device) or None,
    )
    evaluator = CrossEncoderRerankingEvaluator(
        samples,
        at_k=10,
        always_rerank_positives=False,
        name=DEV_NAME,
        batch_size=settings.rerank_batch_size,
        write_csv=False,
    )
    dev_curve = [dev_point(0, 0.0, evaluator(model), f"{DEV_NAME}_")]
    log.info("step 0 dev: %s", dev_curve[0])
    loss_curve: list[dict[str, Any]] = []

    class Curves(TrainerCallback):
        def on_evaluate(
            self, args: Any, state: Any, control: Any, metrics: Any = None, **kwargs: Any
        ) -> None:
            point = dev_point(state.global_step, state.epoch or 0.0, metrics or {}, "eval_dev_")
            dev_curve.append(point)
            log.info("dev: %s", point)

        def on_log(
            self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any
        ) -> None:
            if logs and "loss" in logs:
                loss_curve.append(
                    {"step": state.global_step, "loss": round(float(logs["loss"]), 4)}
                )

    dataset = Dataset.from_dict(
        {
            "query": [q for q, _, _ in pairs],
            "passage": [p for _, p, _ in pairs],
            "label": [label for _, _, label in pairs],
        }
    )
    loss = BinaryCrossEntropyLoss(model, pos_weight=torch.tensor(weight))
    kwargs = training_kwargs(cfg, device, len(pairs))
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as scratch:  # checkpoints; the best is loaded at the end
        args = CrossEncoderTrainingArguments(output_dir=scratch, **kwargs)
        trainer = CrossEncoderTrainer(
            model=model,
            args=args,
            train_dataset=dataset,
            loss=loss,
            evaluator=evaluator,
            callbacks=[Curves()],
        )
        output = trainer.train()
        checkpoint = trainer.state.best_model_checkpoint
    seconds = round(time.perf_counter() - start, 1)

    out_dir = model_dir(settings, name)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir))
    trained = dev_curve[1:]
    losses = [p["loss"] for p in loss_curve]
    return RerankTrainResult(
        name=name,
        device=device,
        model_dir=out_dir,
        examples=len(examples),
        dev_queries=len(samples),
        pairs=len(pairs),
        positive_pairs=sum(label == 1.0 for _, _, label in pairs),
        pos_weight=round(weight, 4),
        eval_steps=kwargs["eval_steps"],
        steps=int(output.global_step),
        seconds=seconds,
        loss_curve=loss_curve,
        dev_curve=dev_curve,
        best_step=best_step(dev_curve, checkpoint),
        overfit=overfit(cfg, losses, [p.get("ndcg@10", 0.0) for p in trained]),
    )


# ---------- stage ----------

TrainFn = Callable[
    [RerankerConfig, Settings, Sequence[RerankExample], Sequence[RerankExample], str],
    RerankTrainResult,
]


def get_config(name: str) -> RerankerConfig:
    """The registered config `name`; ValueError naming the known configs otherwise."""
    if name not in RERANKER_CONFIGS:
        raise ValueError(
            f"unknown reranker config {name!r}; known: {', '.join(RERANKER_CONFIGS)} "
            "(add a new entry to reranking/configs.py rather than editing one)"
        )
    return RERANKER_CONFIGS[name]


def output_name(cfg: RerankerConfig, seed: int | None) -> str:
    """`<config>` for the registered run, `<config>-seed<N>` for a report-only seed retrain."""
    return cfg.name if seed is None else f"{cfg.name}-seed{seed}"


def check_data_digests(settings: Settings) -> dict[str, Any]:
    """The `reranker_data` metrics, after checking that the examples and dev files are the ones
    they recorded (FileNotFoundError if a file is missing, ValueError if a digest differs)."""
    paths = {"examples": examples_path(settings), "dev": dev_path(settings)}
    metrics = settings.metrics_dir / f"{DATA_METRICS}.json"
    for path in (*paths.values(), metrics):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing; run `paperpilot reranker data` (dvc repro)"
            )
    data = json.loads(metrics.read_text())
    recorded = data.get("digests", {})
    for key, path in paths.items():
        if recorded.get(key) != _sha256([path]):
            raise ValueError(
                f"{path} differs from the {key} digest recorded in {metrics}; rerun "
                "`paperpilot reranker data` (dvc repro reranker_data)"
            )
    return data


def run_train(
    settings: Settings,
    config_name: str,
    *,
    seed: int | None = None,
    train_fn: TrainFn = train,
) -> dict[str, Any]:
    """Train config `config_name` (with `seed`: a report-only retrain saved as
    `<name>-seed<N>`), write `metrics/reranker/train-<name>.json` and log to MLflow.

    Reads only the training and dev examples (never val or test). `train_fn` is `train` (tests
    inject a fake one)."""
    cfg = get_config(config_name)
    if seed is not None:
        cfg = replace(cfg, seed=seed)
    name = output_name(cfg, seed)
    base_digest = local_digest(settings, cfg.base)  # FileNotFoundError: fetch it first
    data = check_data_digests(settings)
    examples = read_examples(examples_path(settings))
    dev = read_examples(dev_path(settings))

    result = train_fn(cfg, settings, examples, dev, name)

    stats: dict[str, Any] = {
        "name": name,
        "config": asdict(cfg),
        "config_digest": config_digest(cfg),
        "report_only": seed is not None,
        "seed": cfg.seed,
        "device": result.device,
        "negatives_per_query": data.get("mining", {}).get(
            "negatives_per_query", settings.reranker_negatives
        ),
        "max_length": settings.rerank_max_length,
        "examples": result.examples,
        "dev_queries": result.dev_queries,
        "pairs": result.pairs,
        "positive_pairs": result.positive_pairs,
        "pos_weight": result.pos_weight,
        "eval_steps": result.eval_steps,
        "steps": result.steps,
        "seconds": result.seconds,
        "loss_curve": result.loss_curve,
        "dev_curve": result.dev_curve,
        "dev_note": (
            "QASPER-train dev slice, step 0 = the base model; picks the kept checkpoint "
            "(best dev nDCG@10), never a configuration"
        ),
        "best_step": result.best_step,
        "overfit": result.overfit,
        "model_dir": str(result.model_dir),
        "model_digest": local_digest(settings, name),
        "digests": {
            "base_model": base_digest,
            "examples": data["digests"]["examples"],
            "dev": data["digests"]["dev"],
        },
        "versions": library_versions(),
    }
    metrics_path = _write_metrics(settings, f"reranker/train-{name}", stats)
    _log_train_run(settings, stats, metrics_path)
    return stats


def _log_train_run(settings: Settings, stats: dict[str, Any], metrics_path: Path) -> None:
    with mlflow_run(settings, EXPERIMENT, f"train-{stats['name']}") as mlflow:
        mlflow.log_params(stats["config"])
        mlflow.log_params(
            {
                "config_digest": stats["config_digest"],
                "device": stats["device"],
                "report_only": stats["report_only"],
                "negatives_per_query": stats["negatives_per_query"],
                "max_length": stats["max_length"],
                "pos_weight": stats["pos_weight"],
                "eval_steps": stats["eval_steps"],
            }
        )
        for point in stats["loss_curve"]:
            mlflow.log_metric("train_loss", point["loss"], step=point["step"])
        for point in stats["dev_curve"]:
            for metric in DEV_METRICS:
                if metric in point:
                    key = f"dev.{metric}".replace("@", "_at_")
                    mlflow.log_metric(key, point[metric], step=point["step"])
        mlflow.log_metrics(
            {
                k: float(stats[k])
                for k in ("examples", "dev_queries", "pairs", "positive_pairs", "steps", "seconds")
            }
            | {"overfit": float(stats["overfit"])}
            | ({"best_step": float(stats["best_step"])} if stats["best_step"] is not None else {})
        )
        mlflow.set_tag("model_digest", stats["model_digest"])
        for key, digest in stats["digests"].items():
            mlflow.set_tag(f"{key}_digest", digest)
        for lib, version in stats["versions"].items():
            mlflow.set_tag(f"version.{lib}", version or "missing")
        mlflow.log_artifact(str(metrics_path))
