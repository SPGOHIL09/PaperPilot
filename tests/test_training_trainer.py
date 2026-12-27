"""Part 5 training without torch: the training arguments, rows, the monitor and `run_train`
with a fake train function (no network, GPU or ml extra)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from paperpilot.config import Settings
from paperpilot.evaluation.schema import EvalQuery
from paperpilot.indexing.schema import Chunk
from paperpilot.training import pipeline
from paperpilot.training.configs import EMBEDDER_CONFIGS, EmbedderConfig, config_digest
from paperpilot.training.schema import TrainExample
from paperpilot.training.trainer import (
    MonitorSet,
    TrainResult,
    build_monitor_set,
    dataset_columns,
    evaluate_monitor,
    load_monitor_sets,
    model_dir,
    model_kwargs,
    monitor_metrics,
    overfit_flag,
    training_kwargs,
    training_rows,
)

ROOT = Path(__file__).resolve().parent.parent
PREFIX = "q: "


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        metrics_dir=tmp_path / "metrics",
        models_dir=tmp_path / "models",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        embedding_query_prefix=PREFIX,
        device="cpu",
    )


def example(i: int, source: str = "synthetic", negative: bool = True, **kw: Any) -> TrainExample:
    paper = kw.pop("paper_id", f"p{i}")
    data: dict[str, Any] = {
        "example_id": f"q{i}|{paper}#0001",
        "query_id": f"q{i}",
        "source": source,
        "paper_id": paper,
        "anchor": f"{PREFIX}question {i}",
        "positive_id": f"{paper}#0001",
        "positive": f"positive {i}",
        "negative_ids": [f"x{i}#0002"] if negative else [],
        "negatives": [f"negative {i}"] if negative else [],
    }
    return TrainExample.model_validate(data | kw)


# ---------- training arguments and rows ----------


def test_training_kwargs() -> None:
    cfg = EMBEDDER_CONFIGS["syn-hn"]
    kwargs = training_kwargs(cfg, "mps")
    assert kwargs["fp16"] is False and kwargs["bf16"] is False
    assert training_kwargs(cfg, "cuda")["fp16"] is True
    assert training_kwargs(cfg, "cpu")["fp16"] is False
    assert training_kwargs(cfg, "cpu")["use_cpu"] is True and kwargs["use_cpu"] is False
    assert kwargs["batch_sampler"] == "no_duplicates"
    assert kwargs["report_to"] == "none"
    assert kwargs["save_strategy"] == "no" and kwargs["eval_strategy"] == "no"
    assert kwargs["dataloader_num_workers"] == 0
    assert kwargs["learning_rate"] == cfg.lr
    assert kwargs["num_train_epochs"] == cfg.epochs
    assert kwargs["per_device_train_batch_size"] == cfg.batch_size
    assert kwargs["warmup_steps"] == cfg.warmup_ratio
    assert kwargs["weight_decay"] == cfg.weight_decay
    assert kwargs["lr_scheduler_type"] == "linear"
    assert kwargs["seed"] == kwargs["data_seed"] == cfg.seed
    assert "output_dir" not in kwargs


def test_model_kwargs_eager_attention_on_mps_only() -> None:
    assert model_kwargs("mps") == {"attn_implementation": "eager"}
    assert model_kwargs("cuda") == {} and model_kwargs("cpu") == {}


def test_training_kwargs_accepted_by_sentence_transformers(tmp_path: Path) -> None:
    st = pytest.importorskip("sentence_transformers")
    from sentence_transformers.sentence_transformer.training_args import BatchSamplers

    args = st.SentenceTransformerTrainingArguments(
        output_dir=str(tmp_path), **training_kwargs(EMBEDDER_CONFIGS["syn-hn"], "cpu")
    )
    assert args.batch_sampler == BatchSamplers.NO_DUPLICATES


def test_training_rows_drop_rows_without_negative() -> None:
    rows = [example(1), example(2, negative=False), example(3, source="qasper_train")]
    kept, dropped = training_rows(EMBEDDER_CONFIGS["syn-hn"], rows)
    assert [r.query_id for r in kept] == ["q1"] and dropped == 1
    assert dataset_columns(kept, 1) == {
        "anchor": [f"{PREFIX}question 1"],
        "positive": ["positive 1"],
        "negative": ["negative 1"],
    }

    kept, dropped = training_rows(EMBEDDER_CONFIGS["syn-inb"], rows)
    assert [r.query_id for r in kept] == ["q1", "q2"] and dropped == 0
    assert all(not r.negatives for r in kept)
    assert set(dataset_columns(kept, 0)) == {"anchor", "positive"}


# ---------- monitor ----------


def test_monitor_metrics() -> None:
    rows = [
        np.array([0.9, 0.1, 0.5]),  # positive 0 at rank 1
        np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.0]),  # positive 6 last (rank 7): MRR 1/7
        np.array([0.5, 0.5]),  # tie: the earlier position ranks first, positive 1 at rank 2
    ]
    out = monitor_metrics(rows, [{0}, {6}, {1}])
    assert out["recall@5"] == round(2 / 3, 4)
    assert out["mrr@10"] == round((1 + 1 / 7 + 1 / 2) / 3, 4)
    assert monitor_metrics([np.zeros(12)], [{11}]) == {"recall@5": 0.0, "mrr@10": 0.0}
    assert monitor_metrics([], []) == {"recall@5": 0.0, "mrr@10": 0.0}


def chunk(paper: str, pos: int, text: str) -> Chunk:
    return Chunk(chunk_id=f"{paper}#{pos:04d}", paper_id=paper, title=paper, section="S", text=text)


def fake_encode(texts: list[str]) -> np.ndarray:
    """2-d unit vectors: "alpha" texts point one way, everything else the other."""
    return np.array([[1.0, 0.0] if "alpha" in t else [0.0, 1.0] for t in texts])


def test_build_and_evaluate_monitor_set() -> None:
    chunks = {
        "a": [chunk("a", 0, "beta"), chunk("a", 1, "alpha")],
        "b": [chunk("b", 0, "alpha"), chunk("b", 1, "beta")],
    }
    mset = build_monitor_set(
        "val",
        [
            ("alpha query", "a", {"a#0001"}),
            ("alpha query", "b", {"b#0001"}),  # the other (beta) chunk wins: rank 2
            ("lost", "c", {"c#0000"}),  # paper without chunks: skipped
            ("alpha", "a", {"z#0000"}),  # positive not among the paper's chunks: skipped
        ],
        chunks,
    )
    assert len(mset.anchors) == 2 and len(mset.texts) == 4  # each paper's chunks once
    assert mset.positives == [{1}, {1}]
    out = evaluate_monitor(fake_encode, mset)
    assert out == {"recall@5": 1.0, "mrr@10": 0.75}
    assert evaluate_monitor(fake_encode, MonitorSet("empty"))["mrr@10"] == 0.0


@pytest.mark.parametrize(
    ("train", "val", "expected"),
    [
        ([0.5, 0.6, 0.7, 0.8], [0.5, 0.6, 0.55, 0.5], True),  # train up, val down
        ([0.5, 0.6, 0.7, 0.8], [0.5, 0.6, 0.65, 0.7], False),  # both up
        ([0.5, 0.6, 0.6, 0.6], [0.5, 0.6, 0.55, 0.5], False),  # train flat
        ([0.5, 0.7], [0.5, 0.4], True),  # one epoch: the window shrinks
        ([0.5], [0.5], False),
    ],
)
def test_overfit_flag(train: list[float], val: list[float], expected: bool) -> None:
    assert overfit_flag(train, val) is expected


def write_jsonl(path: Path, rows: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))


def test_load_monitor_sets(settings: Settings) -> None:
    settings = settings.model_copy(update={"embedder_monitor_queries": 2})
    corpus = [chunk(p, i, f"{p} text {i}") for p in ("p1", "p2", "p3", "v1") for i in range(3)]
    write_jsonl(settings.chunks_path, corpus)
    write_jsonl(pipeline.qasper_chunks_path(settings), [chunk("qasper:t1", 1, "qasper text")])

    def val_query(qid: str, source: str) -> EvalQuery:
        return EvalQuery(
            query_id=qid,
            query="what?",
            positive_chunk_ids=["v1#0001"],
            answer=None,
            source=source,  # type: ignore[arg-type]
            paper_id="v1",
            evidence=["text"],
        )

    write_jsonl(
        settings.eval_dir / "val.jsonl",
        [val_query("v-a", "qasper"), val_query("v-b", "synthetic")],
    )
    rows = [example(i, paper_id=f"p{i}") for i in (1, 2, 3)]
    rows.append(example(1, paper_id="p1", positive_id="p1#0002"))  # 2nd positive of q1
    rows.append(example(9, source="qasper_train", paper_id="qasper:t1"))
    sets = load_monitor_sets(EMBEDDER_CONFIGS["syn-hn"], settings, rows)
    assert len(sets["train"].anchors) == 2  # sampled from the 3 synthetic queries
    assert all(a.startswith(PREFIX) for a in sets["train"].anchors)
    assert all(len(c) == 3 for c in sets["train"].candidates)  # the paper's own chunks
    assert sets["val"].anchors == [f"{PREFIX}what?"]  # QASPER only, prefix added
    assert sets["val"].positives == [{1}]
    again = load_monitor_sets(EMBEDDER_CONFIGS["syn-hn"], settings, rows)
    assert again["train"].anchors == sets["train"].anchors  # seeded

    every = settings.model_copy(update={"embedder_monitor_queries": 10})
    full = load_monitor_sets(EMBEDDER_CONFIGS["syn-hn"], every, rows)["train"]
    assert len(full.anchors) == 3
    assert full.positives[full.anchors.index(f"{PREFIX}question 1")] == {1, 2}

    qtr = load_monitor_sets(EMBEDDER_CONFIGS["qtr-hn"], settings, rows)
    assert qtr["train"].texts == ["qasper:t1\nS\n\nqasper text"]


# ---------- DVC matrix ----------


@pytest.mark.parametrize("stage", ["train_embedder", "index_embedder", "eval_embedder"])
def test_dvc_matrix_matches_registry(stage: str) -> None:
    yaml = pytest.importorskip("yaml")
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    assert stages[stage]["matrix"]["config"] == list(EMBEDDER_CONFIGS)


# ---------- run_train ----------


def fake_train(cfg: EmbedderConfig, settings: Settings, rows: Any) -> TrainResult:
    out = model_dir(settings, cfg.name)
    out.mkdir(parents=True)
    (out / "model.safetensors").write_bytes(b"weights")
    return TrainResult(
        config=cfg.name,
        device="cpu",
        model_dir=out,
        rows=len(rows) - 1,
        dropped_no_negative=1,
        steps=6,
        seconds=1.5,
        loss_by_epoch=[1.2, 0.8, 0.6],
        monitor={
            "train": {"recall@5": [0.5, 0.6, 0.7, 0.8], "mrr@10": [0.4, 0.5, 0.6, 0.7]},
            "val": {"recall@5": [0.5, 0.6, 0.6, 0.5], "mrr@10": [0.4, 0.5, 0.45, 0.4]},
        },
        monitor_queries={"train": 2, "val": 1},
        overfit=True,
    )


def test_run_train_unknown_config(settings: Settings) -> None:
    with pytest.raises(ValueError, match="unknown embedder config 'nope'"):
        pipeline.run_train(settings, "nope", train_fn=fake_train)


def test_run_train_refuses_another_base_model(settings: Settings) -> None:
    other = settings.model_copy(update={"embedding_model": "BAAI/bge-base-en-v1.5"})
    with pytest.raises(ValueError, match=r"settings\.embedding_model"):
        pipeline.run_train(other, "syn-hn", train_fn=fake_train)


def test_run_train_missing_examples(settings: Settings) -> None:
    with pytest.raises(FileNotFoundError, match="embedder data"):
        pipeline.run_train(settings, "syn-hn", train_fn=fake_train)


def test_run_train_writes_metrics(settings: Settings) -> None:
    write_jsonl(pipeline.examples_path(settings), [example(1), example(2, negative=False)])
    settings.metrics_dir.mkdir(parents=True)
    (settings.metrics_dir / "embedder_data.json").write_text(
        json.dumps({"digests": {"examples": "abc", "chunks": "def"}})
    )
    stats = pipeline.run_train(settings, "syn-hn", train_fn=fake_train)

    path = settings.metrics_dir / "embedder" / "train-syn-hn.json"
    assert json.loads(path.read_text()) == stats
    cfg = EMBEDDER_CONFIGS["syn-hn"]
    assert stats["config"]["name"] == "syn-hn"
    assert stats["config"]["data_sources"] == ["synthetic"]
    assert stats["config_digest"] == config_digest(cfg)
    assert stats["rows"] == 1 and stats["dropped_no_negative"] == 1
    assert stats["steps"] == 6 and stats["device"] == "cpu"
    assert stats["loss_by_epoch"] == [1.2, 0.8, 0.6]
    assert stats["monitor"]["val"]["mrr@10"] == [0.4, 0.5, 0.45, 0.4]
    assert stats["overfit"] is True
    assert stats["model_dir"] == str(model_dir(settings, "syn-hn"))
    assert len(stats["model_digest"]) == 64
    assert stats["data_digest"] == "abc"
    assert len(stats["examples_digest"]) == 64
    assert set(stats["versions"]) == set(pipeline.LIBRARIES)

    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    run = mlflow.search_runs(experiment_names=["embedder"], output_format="list")[0]
    assert run.info.run_name == "train-syn-hn"
    assert run.data.params["config_digest"] == config_digest(cfg)
    assert run.data.params["data_digest"] == "abc"
    history = mlflow.MlflowClient().get_metric_history(run.info.run_id, "monitor.val.mrr_at_10")
    assert [m.step for m in history] == [0, 1, 2, 3]


def test_cli_embedder_train(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from paperpilot.cli import app

    seen: list[str] = []

    def fake_run(settings: Settings, name: str) -> dict[str, Any]:
        seen.append(name)
        return {
            "rows": 1,
            "dropped_no_negative": 0,
            "steps": 1,
            "seconds": 1.0,
            "device": "cpu",
            "loss_by_epoch": [1.0],
            "monitor": {"val": {"mrr@10": [0.1, 0.2]}},
            "overfit": False,
            "model_dir": "models/embedder/syn-hn",
            "model_digest": "0" * 64,
        }

    monkeypatch.setattr(pipeline, "run_train", fake_run)
    runner = CliRunner()
    result = runner.invoke(app, ["embedder", "train", "--config", "syn-hn"])
    assert result.exit_code == 0, result.output
    assert seen == ["syn-hn"]
    bad = runner.invoke(app, ["embedder", "train", "--config", "nope"])
    assert bad.exit_code != 0 and seen == ["syn-hn"]
