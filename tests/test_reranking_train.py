"""Part 6 reranker training without torch: configs, pairs, training arguments, the dev curve
helpers and `run_train` with a fake train function (no network, GPU or ml extra)."""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import _sha256, _write_jsonl
from paperpilot.reranking import trainer
from paperpilot.reranking.configs import GRID, RERANKER_CONFIGS, RerankerConfig, config_digest
from paperpilot.reranking.data import dev_path, examples_path
from paperpilot.reranking.names import HUB_RERANKERS, model_dir
from paperpilot.reranking.schema import RerankExample
from paperpilot.reranking.trainer import (
    RerankTrainResult,
    best_step,
    dev_samples,
    eval_steps,
    labeled_pairs,
    model_kwargs,
    overfit,
    pos_weight,
    training_kwargs,
)

ROOT = Path(__file__).resolve().parent.parent
CFG = RERANKER_CONFIGS["ft-minilm"]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        metrics_dir=tmp_path / "metrics",
        models_dir=tmp_path / "models",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        device="cpu",
    )


def example(i: int, positives: int = 1, negatives: int = 2) -> RerankExample:
    return RerankExample(
        query_id=f"q{i}",
        source="qasper",
        paper_id=f"qasper:p{i}",
        query=f'question {i} (paper: "T{i}")',
        positive_ids=[f"qasper:p{i}#{j}" for j in range(positives)],
        positives=[f"T{i}\nS\n\npositive {i}.{j}" for j in range(positives)],
        negative_ids=[f"n{i}#{j}" for j in range(negatives)],
        negatives=[f"N\nS\n\nnegative {i}.{j}" for j in range(negatives)],
        negative_ranks=list(range(1, negatives + 1)),
    )


# ---------- configs ----------


def test_config_digest_stable() -> None:
    assert config_digest(CFG) == config_digest(RerankerConfig("ft-minilm"))
    assert len(config_digest(CFG)) == 12
    assert config_digest(replace(CFG, seed=7)) != config_digest(CFG)


def test_recipe_is_the_protocol() -> None:
    assert (CFG.base, CFG.lr, CFG.batch_size, CFG.epochs) == ("ms-minilm", 2e-5, 16, 2)
    assert (CFG.warmup_ratio, CFG.weight_decay, CFG.seed, CFG.evals_per_epoch) == (
        0.1,
        0.01,
        13,
        4,
    )


@pytest.mark.parametrize("name", ["none", "ms-minilm", "bge-rr-base", "Bad_Name"])
def test_config_rejects_reserved_or_invalid_names(name: str) -> None:
    with pytest.raises(ValueError):
        RerankerConfig(name)


def test_config_base_must_be_a_hub_reranker() -> None:
    with pytest.raises(ValueError, match="base"):
        RerankerConfig("ft-x", base="ft-minilm")


def test_grid_order() -> None:
    assert GRID == ("ms-minilm", "ft-minilm", "bge-rr-base")
    assert set(GRID) == set(HUB_RERANKERS) | set(RERANKER_CONFIGS)


# ---------- pairs ----------


def test_labeled_pairs_and_pos_weight() -> None:
    pairs = labeled_pairs([example(1, positives=2, negatives=7), example(2, negatives=7)])
    assert len(pairs) == 17
    assert pairs[0] == ('question 1 (paper: "T1")', "T1\nS\n\npositive 1.0", 1.0)
    assert pairs[2] == ('question 1 (paper: "T1")', "N\nS\n\nnegative 1.0", 0.0)
    assert sum(label for _, _, label in pairs) == 3
    assert pos_weight(pairs) == pytest.approx(14 / 3)


def test_pos_weight_needs_both_labels() -> None:
    with pytest.raises(ValueError):
        pos_weight(labeled_pairs([example(1, negatives=0)]))
    with pytest.raises(ValueError):
        pos_weight([])


def test_dev_samples_put_negatives_first() -> None:
    (sample,) = dev_samples([example(1, positives=1, negatives=2), example(2, positives=0)])
    assert sample["positive"] == ["T1\nS\n\npositive 1.0"]
    assert sample["documents"] == [
        "N\nS\n\nnegative 1.0",
        "N\nS\n\nnegative 1.1",
        "T1\nS\n\npositive 1.0",
    ]


# ---------- training arguments ----------


@pytest.mark.parametrize("device", ["cuda", "mps", "cpu"])
def test_training_kwargs_fp16_only_on_cuda(device: str) -> None:
    kw = training_kwargs(CFG, device, 100)
    assert kw["fp16"] is (device == "cuda")
    assert kw["bf16"] is False
    assert kw["use_cpu"] is (device == "cpu")
    assert kw["learning_rate"] == 2e-5 and kw["num_train_epochs"] == 2
    assert kw["per_device_train_batch_size"] == 16
    assert kw["seed"] == 13 and kw["report_to"] == "none"
    assert kw["load_best_model_at_end"] is True
    assert kw["metric_for_best_model"] == "eval_dev_ndcg@10" and kw["greater_is_better"]
    assert kw["eval_steps"] == kw["save_steps"] == kw["logging_steps"]


def test_model_kwargs_eager_on_mps() -> None:
    assert model_kwargs("mps") == {"attn_implementation": "eager"}
    assert model_kwargs("cuda") == {} and model_kwargs("cpu") == {}


def test_eval_every_quarter_epoch() -> None:
    assert eval_steps(CFG, 100) == 2  # 7 steps per epoch
    assert eval_steps(CFG, 1882 * 8) == 236  # 941 steps per epoch
    assert eval_steps(CFG, 1) == 1


def test_best_step_and_overfit() -> None:
    curve = [
        {"step": 0, "ndcg@10": 0.5},
        {"step": 10, "ndcg@10": 0.6},
        {"step": 20, "ndcg@10": 0.7},
        {"step": 30, "ndcg@10": 0.7},
    ]
    assert best_step(curve, None) == 20
    assert best_step(curve, "/tmp/x/checkpoint-30") == 30
    assert best_step(curve[:1], None) is None
    cfg = replace(CFG, evals_per_epoch=2)
    assert overfit(cfg, [0.9, 0.7, 0.5], [0.7, 0.6, 0.5]) is True
    assert overfit(cfg, [0.9, 0.7, 0.5], [0.5, 0.6, 0.7]) is False


# ---------- DVC ----------


def test_dvc_matrices_match_the_registry() -> None:
    yaml = pytest.importorskip("yaml")
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    assert stages["eval_reranker"]["matrix"]["reranker"] == list(GRID)
    train = stages["train_reranker"]
    assert train["matrix"]["config"] == list(RERANKER_CONFIGS)
    deps = [str(d) for d in train["deps"]]
    assert not any("val" in d or "test" in d or "data/eval" in d for d in deps)
    assert {f"models/reranker/{c.base}" for c in RERANKER_CONFIGS.values()} <= set(deps)


# ---------- run_train ----------


def fake_train(
    cfg: RerankerConfig,
    settings: Settings,
    examples: Sequence[RerankExample],
    dev: Sequence[RerankExample],
    name: str,
) -> RerankTrainResult:
    out = model_dir(settings, name)
    out.mkdir(parents=True)
    (out / "model.safetensors").write_bytes(f"weights {cfg.seed}".encode())
    return RerankTrainResult(
        name=name,
        device="cpu",
        model_dir=out,
        examples=len(examples),
        dev_queries=len(dev),
        pairs=6,
        positive_pairs=2,
        pos_weight=2.0,
        eval_steps=1,
        steps=2,
        seconds=1.5,
        loss_curve=[{"step": 1, "loss": 0.9}, {"step": 2, "loss": 0.7}],
        dev_curve=[
            {"step": 0, "epoch": 0.0, "ndcg@10": 0.5, "mrr@10": 0.4, "map": 0.4},
            {"step": 1, "epoch": 0.5, "ndcg@10": 0.6, "mrr@10": 0.5, "map": 0.5},
            {"step": 2, "epoch": 1.0, "ndcg@10": 0.55, "mrr@10": 0.45, "map": 0.45},
        ],
        best_step=1,
        overfit=False,
    )


def prepare(settings: Settings) -> None:
    base = model_dir(settings, "ms-minilm")
    base.mkdir(parents=True)
    (base / "model.safetensors").write_bytes(b"base weights")
    _write_jsonl(examples_path(settings), [example(1), example(2)])
    _write_jsonl(dev_path(settings), [example(3)])
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    digests = {
        "examples": _sha256([examples_path(settings)]),
        "dev": _sha256([dev_path(settings)]),
    }
    (settings.metrics_dir / "reranker_data.json").write_text(
        json.dumps({"digests": digests, "mining": {"negatives_per_query": 7}})
    )


def test_run_train_writes_metrics(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(settings)
    opened: list[str] = []
    real_open = Path.open

    def spy(self: Path, *args: Any, **kwargs: Any) -> Any:
        opened.append(str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)
    stats = trainer.run_train(settings, "ft-minilm", train_fn=fake_train)
    monkeypatch.undo()

    assert not any(Path(p).name in ("val.jsonl", "test.jsonl") for p in opened)
    assert not any("/eval/" in p or "/rerank/" in p for p in opened)
    path = settings.metrics_dir / "reranker" / "train-ft-minilm.json"
    assert json.loads(path.read_text()) == stats
    assert stats["name"] == "ft-minilm" and stats["report_only"] is False
    assert stats["config_digest"] == config_digest(CFG) and stats["seed"] == 13
    assert stats["examples"] == 2 and stats["dev_queries"] == 1
    assert stats["negatives_per_query"] == 7
    assert stats["best_step"] == 1 and stats["overfit"] is False
    assert stats["dev_curve"][0]["step"] == 0
    assert stats["digests"]["examples"] == _sha256([examples_path(settings)])
    assert len(stats["digests"]["base_model"]) == 64
    assert len(stats["model_digest"]) == 64
    assert stats["model_dir"] == str(model_dir(settings, "ft-minilm"))

    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    run = mlflow.search_runs(experiment_names=["reranker"], output_format="list")[0]
    assert run.info.run_name == "train-ft-minilm"
    assert run.data.params["config_digest"] == config_digest(CFG)
    assert run.data.tags["base_model_digest"] == stats["digests"]["base_model"]
    assert run.data.tags["examples_digest"] == stats["digests"]["examples"]
    history = mlflow.MlflowClient().get_metric_history(run.info.run_id, "dev.ndcg_at_10")
    assert [m.step for m in history] == [0, 1, 2]


def test_run_train_seed_is_a_separate_report_only_run(settings: Settings) -> None:
    prepare(settings)
    stats = trainer.run_train(settings, "ft-minilm", seed=7, train_fn=fake_train)
    assert stats["name"] == "ft-minilm-seed7" and stats["report_only"] is True
    assert stats["seed"] == 7 and stats["config"]["name"] == "ft-minilm"
    assert (settings.metrics_dir / "reranker" / "train-ft-minilm-seed7.json").exists()
    assert stats["model_dir"] == str(model_dir(settings, "ft-minilm-seed7"))
    assert not model_dir(settings, "ft-minilm").exists()


def test_run_train_refuses_mismatched_data(settings: Settings) -> None:
    prepare(settings)
    _write_jsonl(examples_path(settings), [example(1)])  # changed after `reranker data`
    with pytest.raises(ValueError, match="examples digest"):
        trainer.run_train(settings, "ft-minilm", train_fn=fake_train)
    assert not model_dir(settings, "ft-minilm").exists()


def test_run_train_refuses_mismatched_dev(settings: Settings) -> None:
    prepare(settings)
    _write_jsonl(dev_path(settings), [example(4)])
    with pytest.raises(ValueError, match="dev digest"):
        trainer.run_train(settings, "ft-minilm", train_fn=fake_train)


def test_run_train_needs_data_metrics(settings: Settings) -> None:
    prepare(settings)
    (settings.metrics_dir / "reranker_data.json").unlink()
    with pytest.raises(FileNotFoundError, match="reranker data"):
        trainer.run_train(settings, "ft-minilm", train_fn=fake_train)


def test_run_train_needs_the_base_model(settings: Settings) -> None:
    with pytest.raises(FileNotFoundError, match="reranker fetch ms-minilm"):
        trainer.run_train(settings, "ft-minilm", train_fn=fake_train)


def test_run_train_unknown_config(settings: Settings) -> None:
    with pytest.raises(ValueError, match="unknown reranker config 'nope'"):
        trainer.run_train(settings, "nope", train_fn=fake_train)


# ---------- CLI ----------


def test_cli_reranker_train(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from paperpilot.cli import app

    seen: list[tuple[str, int | None]] = []

    def fake_run(settings: Settings, name: str, *, seed: int | None = None) -> dict[str, Any]:
        seen.append((name, seed))
        return {
            "name": name,
            "pairs": 10,
            "pos_weight": 7.0,
            "steps": 4,
            "seconds": 1.0,
            "device": "cpu",
            "dev_curve": [{"step": 0, "ndcg@10": 0.5}, {"step": 2, "ndcg@10": 0.6}],
            "best_step": 2,
            "overfit": False,
            "model_dir": "models/reranker/ft-minilm",
            "model_digest": "0" * 64,
        }

    monkeypatch.setattr(trainer, "run_train", fake_run)
    runner = CliRunner()
    result = runner.invoke(app, ["reranker", "train", "--config", "ft-minilm"])
    assert result.exit_code == 0, result.output
    assert "best 0.6 at step 2" in result.stdout
    result = runner.invoke(app, ["reranker", "train", "--config", "ft-minilm", "--seed", "7"])
    assert result.exit_code == 0, result.output
    assert seen == [("ft-minilm", None), ("ft-minilm", 7)]
    assert runner.invoke(app, ["reranker", "train", "--config", "nope"]).exit_code == 2
    assert len(seen) == 2

    def failing(settings: Settings, name: str, *, seed: int | None = None) -> dict[str, Any]:
        raise ValueError("digest mismatch")

    monkeypatch.setattr(trainer, "run_train", failing)
    assert runner.invoke(app, ["reranker", "train", "--config", "ft-minilm"]).exit_code == 1
