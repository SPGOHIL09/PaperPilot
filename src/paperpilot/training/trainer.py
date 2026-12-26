"""Fine-tune the embedder on the training examples (Part 5, `paperpilot embedder train`).

Loss: CachedMultipleNegativesRankingLoss. Every other positive (and hard negative) in the batch
is a negative for an anchor; the cached variant computes the same gradients in mini-batches,
so the batch size (the number of in-batch negatives) is not limited by memory. The
`no_duplicates` batch sampler keeps two rows with the same text out of one batch (a duplicate
positive would be a false in-batch negative).

Monitor: after every epoch (and before training, "epoch 0") the model ranks the chunks of the
query's OWN paper for two fixed query samples:
- "train": `settings.embedder_monitor_queries` training queries of this config,
- "val": as many val QASPER queries (`data/eval/val.jsonl`).
Recall@5 (hit) and MRR@10 per epoch give the learning curves and an overfit flag. These numbers
are a MONITOR ONLY: they never pick a config, an epoch or stop training early (the val
retrieval eval of the saved final model does the selection), so val is not tuned on twice.

PyTorch, sentence-transformers and datasets (the `ml` extra) are imported inside `train`, so
everything else here runs without them.
"""

import logging
import random
import shutil
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from paperpilot.config import Settings
from paperpilot.indexing.schema import Chunk
from paperpilot.training.configs import EmbedderConfig
from paperpilot.training.data import rows_for_config
from paperpilot.training.schema import TrainExample
from paperpilot.utils.device import resolve_device

log = logging.getLogger(__name__)

MONITOR_METRICS = ("recall@5", "mrr@10")
OVERFIT_WINDOW = 2  # epochs looked back by the overfit flag

Encode = Callable[[list[str]], np.ndarray]  # texts -> L2-normalized vectors (one row per text)


def model_dir(settings: Settings, name: str) -> Path:
    """Where config `name`'s model is saved (`resolve_retriever` loads it from there)."""
    return settings.models_dir / "embedder" / name


# ---------- training arguments and data ----------


def training_kwargs(cfg: EmbedderConfig, device: str) -> dict[str, Any]:
    """Keyword arguments of `SentenceTransformerTrainingArguments` (without `output_dir`).

    fp16 only on CUDA (MPS and CPU train in fp32). No checkpoints, evaluation or early stopping:
    the final model is saved by `train`. The loss is logged once per epoch (its epoch mean).
    """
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
        "batch_sampler": "no_duplicates",  # = BatchSamplers.NO_DUPLICATES (a str enum)
        "fp16": device == "cuda",
        "bf16": False,
        "use_cpu": device == "cpu",
        "report_to": "none",  # we log to MLflow ourselves
        "dataloader_num_workers": 0,
        "save_strategy": "no",
        "eval_strategy": "no",
        "logging_strategy": "epoch",
    }


def model_kwargs(device: str) -> dict[str, Any]:
    """Extra `from_pretrained` kwargs: on MPS, eager attention, because PyTorch's fused SDPA
    kernel on MPS does not support the dropout used in training (NotImplementedError)."""
    return {"attn_implementation": "eager"} if device == "mps" else {}


def training_rows(
    cfg: EmbedderConfig, rows: Iterable[TrainExample]
) -> tuple[list[TrainExample], int]:
    """(rows `cfg` trains on, rows dropped for lacking a negative).

    With `hard_negatives=1` every row needs a negative (the dataset's columns must be uniform),
    so rows without one are dropped and counted.
    """
    selected = rows_for_config(cfg, rows)
    if cfg.hard_negatives == 0:
        return selected, 0
    kept = [r for r in selected if r.negatives]
    return kept, len(selected) - len(kept)


def dataset_columns(rows: Sequence[TrainExample], hard_negatives: int) -> dict[str, list[str]]:
    """(anchor, positive[, negative]) columns, in the order the loss reads them."""
    columns = {"anchor": [r.anchor for r in rows], "positive": [r.positive for r in rows]}
    if hard_negatives:
        columns["negative"] = [r.negatives[0] for r in rows]
    return columns


# ---------- monitor ----------


@dataclass
class MonitorSet:
    """Queries, each ranked against the chunks of its own paper.

    `candidates[i]` indexes into `texts` (the paper's chunks); `positives[i]` holds positions in
    `candidates[i]`.
    """

    name: str
    anchors: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    candidates: list[list[int]] = field(default_factory=list)
    positives: list[set[int]] = field(default_factory=list)


def build_monitor_set(
    name: str,
    queries: Sequence[tuple[str, str, Collection[str]]],
    chunks_by_paper: dict[str, list[Chunk]],
) -> MonitorSet:
    """A MonitorSet from (anchor with prefix, paper_id, positive chunk ids) triples.

    Queries whose paper has no chunks or none of whose positives is among them are skipped.
    """
    out = MonitorSet(name)
    offsets: dict[str, list[int]] = {}
    for anchor, paper_id, positive_ids in queries:
        chunks = chunks_by_paper.get(paper_id, [])
        if paper_id not in offsets:
            start = len(out.texts)
            out.texts += [c.embedding_text() for c in chunks]
            offsets[paper_id] = list(range(start, len(out.texts)))
        wanted = set(positive_ids)
        positions = {i for i, c in enumerate(chunks) if c.chunk_id in wanted}
        if not positions:
            continue
        out.anchors.append(anchor)
        out.candidates.append(offsets[paper_id])
        out.positives.append(positions)
    return out


def monitor_metrics(
    score_rows: Sequence[np.ndarray], positives: Sequence[Collection[int]]
) -> dict[str, float]:
    """Mean Recall@5 (hit) and MRR@10 of per-query score vectors over candidate positions.

    Ties are broken by position (the earlier chunk first), so the result is deterministic.
    """
    if not score_rows:
        return {m: 0.0 for m in MONITOR_METRICS}
    hits, rr = [], []
    for scores, pos in zip(score_rows, positives, strict=True):
        ranked = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")[:10]
        ranks = [r for r, i in enumerate(ranked, 1) if int(i) in pos]
        hits.append(1.0 if ranks and ranks[0] <= 5 else 0.0)
        rr.append(1.0 / ranks[0] if ranks else 0.0)
    return {"recall@5": round(float(np.mean(hits)), 4), "mrr@10": round(float(np.mean(rr)), 4)}


def evaluate_monitor(encode: Encode, mset: MonitorSet) -> dict[str, float]:
    """Encode the set's anchors and chunks with `encode` and score within-paper retrieval."""
    if not mset.anchors:
        return monitor_metrics([], [])
    queries = encode(mset.anchors)
    docs = encode(mset.texts)
    rows = [docs[c] @ q for q, c in zip(queries, mset.candidates, strict=True)]
    return monitor_metrics(rows, mset.positives)


def overfit_flag(
    train: Sequence[float], val: Sequence[float], window: int = OVERFIT_WINDOW
) -> bool:
    """True when, over the last `window` epochs, the train monitor rose while val fell.

    The curves cover epochs 0..N; `train()` passes the MRR@10 curves (finer than the hit rate)."""
    if len(train) < 2 or len(train) != len(val):
        return False
    w = min(window, len(train) - 1)
    return train[-1] > train[-1 - w] and val[-1] < val[-1 - w]


def _sample(items: Sequence[str], n: int, seed: int) -> list[str]:
    ordered = sorted(items)
    return random.Random(seed).sample(ordered, min(n, len(ordered)))


def monitor_queries(
    cfg: EmbedderConfig, settings: Settings, rows: Sequence[TrainExample]
) -> tuple[list[tuple[str, str, set[str]]], list[tuple[str, str, set[str]]]]:
    """(train, val) monitor queries as (anchor, paper_id, positive ids), seeded by `cfg.seed`.

    Train: queries of this config's sources (all their positives, even of rows dropped for
    training). Val: QASPER queries of `data/eval/val.jsonl`, with the query prefix.
    """
    from paperpilot.evaluation.pipeline import read_eval_split

    n = settings.embedder_monitor_queries
    by_query: dict[str, tuple[str, str, set[str]]] = {}
    for r in rows:
        if r.source in cfg.data_sources:
            by_query.setdefault(r.query_id, (r.anchor, r.paper_id, set()))[2].add(r.positive_id)
    train = [by_query[q] for q in _sample(list(by_query), n, cfg.seed)]

    val_rows = {q.query_id: q for q in read_eval_split(settings, "val") if q.source == "qasper"}
    prefix = settings.embedding_query_prefix
    val = [
        (prefix + val_rows[q].query, val_rows[q].paper_id, set(val_rows[q].positive_chunk_ids))
        for q in _sample(list(val_rows), n, cfg.seed)
    ]
    return train, val


def load_monitor_sets(
    cfg: EmbedderConfig, settings: Settings, rows: Sequence[TrainExample]
) -> dict[str, MonitorSet]:
    """The "train" and "val" monitor sets with the chunks of their papers."""
    from paperpilot.evaluation.pipeline import _read_chunks
    from paperpilot.training.pipeline import qasper_chunks_path

    train, val = monitor_queries(cfg, settings, rows)
    papers = {p for _, p, _ in (*train, *val)}
    chunks_by_paper: dict[str, list[Chunk]] = defaultdict(list)
    paths = [settings.chunks_path]
    if "qasper_train" in cfg.data_sources:
        paths.append(qasper_chunks_path(settings))
    for path in paths:
        for c in _read_chunks(path):
            if c.paper_id in papers:
                chunks_by_paper[c.paper_id].append(c)
    return {
        "train": build_monitor_set("train", train, chunks_by_paper),
        "val": build_monitor_set("val", val, chunks_by_paper),
    }


# ---------- training ----------


@dataclass
class TrainResult:
    config: str
    device: str
    model_dir: Path
    rows: int  # rows trained on
    dropped_no_negative: int
    steps: int
    seconds: float
    loss_by_epoch: list[float]  # mean train loss of epochs 1..N
    monitor: dict[str, dict[str, list[float]]]  # set -> metric -> values of epochs 0..N
    monitor_queries: dict[str, int]
    overfit: bool


def _seed_everything(seed: int) -> None:
    from transformers import set_seed  # seeds random, numpy and torch (CUDA / MPS too)

    random.seed(seed)
    np.random.seed(seed)
    set_seed(seed)


def train(cfg: EmbedderConfig, settings: Settings, rows: Sequence[TrainExample]) -> TrainResult:
    """Fine-tune `cfg.base_model` on `rows` and save it to `models/embedder/<cfg.name>`.

    The val monitor is for the learning curves only (see the module docstring): it never
    selects a model or stops training.
    """
    try:
        from datasets import Dataset
        from sentence_transformers import (
            SentenceTransformer,
            SentenceTransformerTrainer,
            SentenceTransformerTrainingArguments,
        )
        from sentence_transformers.sentence_transformer.losses import (
            CachedMultipleNegativesRankingLoss,
        )
        from transformers import TrainerCallback
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("Training needs the ml extra: run `uv sync --extra ml`.") from e

    device = resolve_device(settings.device)
    _seed_everything(cfg.seed)
    train_rows, dropped = training_rows(cfg, rows)
    if not train_rows:
        raise ValueError(f"no training rows for config {cfg.name!r} (sources {cfg.data_sources})")
    monitors = load_monitor_sets(cfg, settings, rows)

    model = SentenceTransformer(
        cfg.base_model, device=device, model_kwargs=model_kwargs(device) or None
    )

    def encode(texts: list[str]) -> np.ndarray:
        was_training = model.training
        vectors = model.encode(
            texts,
            batch_size=settings.embedding_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        model.train(was_training)
        return np.asarray(vectors, dtype=np.float32)

    curves: dict[str, dict[str, list[float]]] = {
        name: {m: [] for m in MONITOR_METRICS} for name in monitors
    }

    def record(epoch: int) -> None:
        for name, mset in monitors.items():
            for metric, value in evaluate_monitor(encode, mset).items():
                curves[name][metric].append(value)
        latest = {n: {m: v[-1] for m, v in c.items()} for n, c in curves.items()}
        log.info("epoch %d monitor: %s", epoch, latest)

    losses: list[float] = []

    class Monitor(TrainerCallback):
        def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            record(round(state.epoch or 0))

        def on_log(
            self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any
        ) -> None:
            if logs and "loss" in logs:  # once per epoch: the epoch's mean loss
                losses.append(round(float(logs["loss"]), 4))

    record(0)  # before training
    dataset = Dataset.from_dict(dataset_columns(train_rows, cfg.hard_negatives))
    loss = CachedMultipleNegativesRankingLoss(
        model, scale=cfg.scale, mini_batch_size=cfg.mini_batch_size
    )
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as scratch:  # nothing is saved there (save_strategy no)
        args = SentenceTransformerTrainingArguments(
            output_dir=scratch, **training_kwargs(cfg, device)
        )
        trainer = SentenceTransformerTrainer(
            model=model, args=args, train_dataset=dataset, loss=loss, callbacks=[Monitor()]
        )
        output = trainer.train()
    seconds = round(time.perf_counter() - start, 1)

    out_dir = model_dir(settings, cfg.name)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir))
    return TrainResult(
        config=cfg.name,
        device=device,
        model_dir=out_dir,
        rows=len(train_rows),
        dropped_no_negative=dropped,
        steps=int(output.global_step),
        seconds=seconds,
        loss_by_epoch=losses,
        monitor=curves,
        monitor_queries={name: len(m.anchors) for name, m in monitors.items()},
        overfit=overfit_flag(curves["train"]["mrr@10"], curves["val"]["mrr@10"]),
    )
