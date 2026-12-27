"""Part 5 selection on val and the final test run, on fake rankings (no index, model or MLflow)."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import METRICS, rankings_path
from paperpilot.training import pipeline, select, views
from paperpilot.training.configs import EMBEDDER_CONFIGS

BASE_Q = [0.0] * 20 + [1.0] * 20  # 40 QASPER queries on 20 papers (2 each): hit rate 0.5
BASE_S = [1.0] * 10 + [0.0] * 10  # 20 synthetic queries on 10 papers


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        metrics_dir=tmp_path / "metrics",
        models_dir=tmp_path / "models",
        qdrant_location=str(tmp_path / "data" / "index" / "qdrant"),
        protocol_commit="abc123",
        device="cpu",
    )


class FakeMlflow:
    def __init__(self) -> None:
        self.runs: list[str] = []
        self.params: dict[str, Any] = {}
        self.metrics: dict[str, float] = {}
        self.tags: dict[str, str] = {}
        self.artifacts: list[str] = []

    def log_params(self, params: dict[str, Any]) -> None:
        self.params |= params

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self.metrics |= metrics

    def set_tag(self, key: str, value: str) -> None:
        self.tags[key] = value

    def log_artifact(self, path: str) -> None:
        self.artifacts.append(path)


@pytest.fixture
def fake_mlflow(monkeypatch: pytest.MonkeyPatch) -> FakeMlflow:
    fake = FakeMlflow()

    @contextmanager
    def run(settings: Settings, experiment: str, run_name: str) -> Iterator[FakeMlflow]:
        assert experiment == "embedder"
        fake.runs.append(run_name)
        yield fake

    monkeypatch.setattr(pipeline, "mlflow_run", run)
    return fake


def ranking_rows(
    q_hits: list[float], s_hits: list[float], q_mrr: float = 0.5, s_hits_hybrid: Any = None
) -> list[dict[str, Any]]:
    """Rows in the `run_retrieval` rankings format; recall_frac = hit, mrr = hit * q_mrr."""
    rows = []
    for source, hits in (("qasper", q_hits), ("synthetic", s_hits)):
        for i, hit in enumerate(hits):
            mrr = hit * (q_mrr if source == "qasper" else 0.5)
            scores = {"recall@5": hit, "recall_frac@5": hit, "mrr@10": mrr, "ndcg@10": hit * 0.6}
            rows.append(
                {
                    "query_id": f"{source[0]}{i}",
                    "source": source,
                    "paper_id": f"{source[0]}p{i // 2}",
                    "modes": {
                        mode: {"ranked": ["x#0"], "scores": scores}
                        for mode in ("dense", "bm25", "hybrid")
                    },
                }
            )
    return rows


def improved(k: int) -> list[float]:
    """BASE_Q with k misses (in k different papers) turned into hits: gain k / 40."""
    hits = list(BASE_Q)
    for i in range(k):
        hits[2 * i] = 1.0
    return hits


def entry(diff: float, ci_low: float = 0.01) -> dict[str, Any]:
    return {"base": 0.5, "candidate": 0.5 + diff, "diff": diff, "ci_low": ci_low, "ci_high": 0.2}


def result(gain: float, eligible: bool = True, reference: bool = False) -> dict[str, Any]:
    return {
        "modes": {"dense": {"qasper": {"recall@5": entry(gain)}}},
        "eligible": eligible,
        "reference": reference,
    }


# ---------- pure selection ----------


def test_compare_has_every_mode_source_metric_with_ci() -> None:
    table = select.compare(ranking_rows(BASE_Q, BASE_S), ranking_rows(improved(6), BASE_S), 13)
    assert set(table) == {"dense", "hybrid"}
    for mode in table.values():
        assert set(mode) == {"qasper", "synthetic"}
        for source in mode.values():
            for metric in METRICS:
                assert set(source[metric]) == {"base", "candidate", "diff", "ci_low", "ci_high"}
    primary = table["dense"]["qasper"]["recall@5"]
    assert primary["base"] == 0.5 and primary["candidate"] == 0.65
    assert primary["diff"] == pytest.approx(0.15)
    assert 0 < primary["ci_low"] <= primary["diff"] <= primary["ci_high"]
    assert table["dense"]["qasper"]["queries"] == 40 and table["dense"]["qasper"]["papers"] == 20
    assert table["dense"]["synthetic"]["recall@5"]["diff"] == 0.0


def test_compare_refuses_different_queries() -> None:
    with pytest.raises(ValueError, match="different queries"):
        select.compare(ranking_rows(BASE_Q, BASE_S), ranking_rows(BASE_Q, BASE_S[:-1]), 13)


def test_eligible_when_gain_ci_and_guardrails_pass() -> None:
    table = select.compare(ranking_rows(BASE_Q, BASE_S), ranking_rows(improved(6), BASE_S), 13)
    assert all(g["passed"] for g in select.guardrails(table).values())
    assert select.eligibility(table) == (True, [])


def test_guardrail_failure_excludes() -> None:
    worse_syn = [0.0] * 20  # synthetic recall@5 0.5 -> 0.0
    table = select.compare(ranking_rows(BASE_Q, BASE_S), ranking_rows(improved(6), worse_syn), 13)
    checks = select.guardrails(table)
    assert not checks["synthetic_recall@5"]["passed"]
    eligible, reasons = select.eligibility(table)
    assert not eligible and any("synthetic_recall@5" in r for r in reasons)

    lower_mrr = select.compare(
        ranking_rows(BASE_Q, BASE_S), ranking_rows(improved(6), BASE_S, q_mrr=0.2), 13
    )
    assert not select.guardrails(lower_mrr)["qasper_mrr@10"]["passed"]
    assert not select.eligibility(lower_mrr)[0]


def test_small_gain_is_not_eligible() -> None:
    table = select.compare(ranking_rows(BASE_Q, BASE_S), ranking_rows(improved(1), BASE_S), 13)
    eligible, reasons = select.eligibility(table)  # +0.025 < 0.03
    assert not eligible and any("< 0.03" in r for r in reasons)


def test_tie_within_band_goes_to_the_simpler_config() -> None:
    results = {
        "mix-hn": result(0.060),
        "syn-hn": result(0.052),
        "syn-inb": result(0.045),  # 0.015 behind: outside the band
    }
    winner, reason = select.choose_winner(results)
    assert winner == "syn-hn" and "simpler" in reason
    winner, _ = select.choose_winner({"mix-hn": result(0.08), "syn-hn": result(0.05)})
    assert winner == "mix-hn"


def test_no_eligible_config_keeps_base() -> None:
    winner, reason = select.choose_winner({"syn-hn": result(0.1, eligible=False)})
    assert winner is None and "base stays" in reason


def test_reference_row_never_wins() -> None:
    results = {"syn-hn": result(0.04), "bge-base": result(0.2, reference=True)}
    assert select.choose_winner(results)[0] == "syn-hn"
    assert select.choose_winner({"bge-base": result(0.2, reference=True)})[0] is None


def test_complexity_order_covers_every_config() -> None:
    assert set(select.COMPLEXITY_ORDER) == set(EMBEDDER_CONFIGS)


# ---------- run_select ----------


def write_rankings(settings: Settings, split: str, name: str, rows: list[dict[str, Any]]) -> None:
    path = rankings_path(settings, split, name)  # type: ignore[arg-type]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_val(settings: Settings, gains: dict[str, int]) -> None:
    write_rankings(settings, "val", "base", ranking_rows(BASE_Q, BASE_S))
    for name in EMBEDDER_CONFIGS:
        write_rankings(settings, "val", name, ranking_rows(improved(gains.get(name, 0)), BASE_S))


class Registrar:
    def __init__(self) -> None:
        self.calls: list[tuple[Path, str, dict[str, str]]] = []

    def __call__(
        self, mlflow: Any, settings: Settings, model_dir: Path, alias: str, tags: dict[str, str]
    ) -> str:
        self.calls.append((model_dir, alias, tags))
        return "1"


def test_run_select_missing_rankings_lists_what_to_run(settings: Settings) -> None:
    write_rankings(settings, "val", "base", ranking_rows(BASE_Q, BASE_S))
    write_rankings(settings, "val", "syn-inb", ranking_rows(BASE_Q, BASE_S))
    with pytest.raises(FileNotFoundError) as exc:
        pipeline.run_select(settings, registrar=Registrar())
    message = str(exc.value)
    assert "eval_embedder@syn-hn" in message and "eval_embedder@mix-hn" in message
    assert "syn-inb" not in message.split("dvc repro")[1]


def test_run_select_writes_selection_and_registers_winner(
    settings: Settings, fake_mlflow: FakeMlflow
) -> None:
    write_val(settings, {"syn-inb": 6, "mix-hn": 6, "qtr-hn": 1})
    write_rankings(settings, "val", "bge-base", ranking_rows(improved(15), BASE_S))
    train = settings.metrics_dir / "embedder" / "train-syn-inb.json"
    train.parent.mkdir(parents=True)
    train.write_text(json.dumps({"model_digest": "md", "data_digest": "dd"}))
    registrar = Registrar()

    stats = pipeline.run_select(settings, registrar=registrar)

    saved = json.loads((settings.metrics_dir / "embedder_selection.json").read_text())
    assert saved["winner"] == stats["winner"] == "syn-inb"  # tie with mix-hn: simpler wins
    assert saved["protocol_commit"] == "abc123"
    assert saved["protocol"]["ship_min_gain"] == 0.03
    configs = saved["configs"]
    assert set(configs) == {*EMBEDDER_CONFIGS, "bge-base"}
    assert configs["bge-base"]["reference"] and not configs["bge-base"]["eligible"]
    assert configs["mix-hn"]["eligible"] and not configs["qtr-hn"]["eligible"]
    assert not configs["syn-hn"]["eligible"]
    primary = configs["syn-inb"]["modes"]["dense"]["qasper"]["recall@5"]
    assert primary["diff"] == pytest.approx(0.15) and primary["ci_low"] > 0
    assert "hybrid" in configs["syn-inb"]["modes"]

    assert fake_mlflow.runs == ["select"] and fake_mlflow.tags["winner"] == "syn-inb"
    assert any(k.startswith("syn-inb.dense.qasper.recall_at_5") for k in fake_mlflow.metrics)
    [(model_dir, alias, tags)] = registrar.calls
    assert alias == "candidate"
    assert model_dir == settings.models_dir / "embedder" / "syn-inb"
    assert tags["config"] == "syn-inb" and tags["model_digest"] == "md"
    assert tags["data_digest"] == "dd" and float(tags["val_gain"]) == pytest.approx(0.15)
    assert stats["registered_version"] == saved["registered_version"] == "1"
    assert configs["syn-inb"]["model_digest"] == "md"  # from train-syn-inb.json (no index here)
    assert configs["syn-hn"]["model_digest"] is None


def test_run_select_records_the_index_model_digest(
    settings: Settings, fake_mlflow: FakeMlflow
) -> None:
    write_val(settings, {"syn-inb": 6})
    build_indexes(settings, "syn-inb")
    manifest = settings.index_runs_dir / "syn-inb" / "manifest.json"
    manifest.write_text(json.dumps({"model_digest": "from-index"}))
    pipeline.run_select(settings, registrar=Registrar())
    saved = json.loads((settings.metrics_dir / "embedder_selection.json").read_text())
    assert saved["configs"]["syn-inb"]["model_digest"] == "from-index"


def test_run_select_without_winner_registers_nothing(
    settings: Settings, fake_mlflow: FakeMlflow
) -> None:
    write_val(settings, {"syn-hn": 1})
    registrar = Registrar()
    stats = pipeline.run_select(settings, registrar=registrar)
    assert stats["winner"] is None and "base stays" in stats["reason"]
    assert not registrar.calls and fake_mlflow.tags["winner"] == "base"
    saved = json.loads((settings.metrics_dir / "embedder_selection.json").read_text())
    assert saved["registered_version"] is None


# ---------- run_final ----------


def write_selection(settings: Settings, winner: str | None, digest: str | None = None) -> None:
    """A selection file; with `digest`, it records the winner's model_digest."""
    selection: dict[str, Any] = {"winner": winner, "protocol_commit": "abc123"}
    if digest is not None and winner is not None:
        selection["configs"] = {winner: {"model_digest": digest}}
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    (settings.metrics_dir / "embedder_selection.json").write_text(json.dumps(selection))


def build_indexes(settings: Settings, *names: str) -> None:
    Path(settings.qdrant_location).mkdir(parents=True)
    for name in names:
        manifest = settings.index_runs_dir / name / "manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("{}")


class FakeRetrieval:
    """Stands in for run_retrieval: writes test rankings (candidates gain 6 / 40); raises for
    retriever `fail_on`."""

    def __init__(self, settings: Settings, fail_on: str | None = None) -> None:
        self.settings = settings
        self.fail_on = fail_on
        self.calls: list[tuple[str, str, bool]] = []
        self.reopen: list[bool] = []

    def __call__(
        self,
        settings: Settings,
        split: str,
        modes: Any,
        retriever: str,
        final: bool = False,
        reopen: bool = False,
    ) -> dict[str, Any]:
        self.calls.append((split, retriever, final))
        self.reopen.append(reopen)
        if retriever == self.fail_on:
            raise RuntimeError(f"{retriever} crashed")
        hits = BASE_Q if retriever == "base" else improved(6)
        write_rankings(settings, split, retriever, ranking_rows(hits, BASE_S))
        return {"retriever": retriever, "model_digest": f"d-{retriever}"}


class FakeViews:
    """Stands in for views.run_views: QASPER rows of the fake rankings, written to disk."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bool]] = []

    def __call__(
        self, settings: Settings, split: str, retriever: str, final: bool = False
    ) -> dict[str, list[dict[str, Any]]]:
        self.calls.append((split, retriever, final))
        hits = BASE_Q if retriever == "base" else improved(6)
        rows = [r for r in ranking_rows(hits, BASE_S) if r["source"] == "qasper"]
        out = {
            "raw_question": rows,
            "two_stage": [r | {"stage1_paper": r["paper_id"], "paper_top1": 1.0} for r in rows],
        }
        for view, view_rows in out.items():
            path = views.view_rankings_path(settings, split, retriever, view)  # type: ignore[arg-type]
            path.write_text("".join(json.dumps(r) + "\n" for r in view_rows))
        return out


def test_final_refuses_a_non_winner_and_no_winner(settings: Settings) -> None:
    fake = FakeRetrieval(settings)
    with pytest.raises(FileNotFoundError, match="embedder select"):
        pipeline.run_final(settings, "syn-hn", retrieval_fn=fake)
    write_selection(settings, "syn-hn")
    with pytest.raises(ValueError, match="not the selected"):
        pipeline.run_final(settings, "mix-hn", retrieval_fn=fake)
    write_selection(settings, None)
    with pytest.raises(ValueError, match="base stays"):
        pipeline.run_final(settings, "syn-hn", retrieval_fn=fake)
    assert not fake.calls


def test_final_needs_the_indexes(settings: Settings) -> None:
    write_selection(settings, "syn-hn")
    Path(settings.qdrant_location).mkdir(parents=True)
    fake = FakeRetrieval(settings)
    with pytest.raises(FileNotFoundError, match="paperpilot index --retriever syn-hn"):
        pipeline.run_final(settings, "syn-hn", retrieval_fn=fake)
    assert not fake.calls


def test_final_runs_once_then_needs_reopen(settings: Settings, fake_mlflow: FakeMlflow) -> None:
    write_selection(settings, "syn-hn")
    build_indexes(settings, "syn-hn", "bge-base")
    fake = FakeRetrieval(settings)
    fake_views = FakeViews()

    stats = pipeline.run_final(
        settings, "syn-hn", with_bge_base=True, retrieval_fn=fake, views_fn=fake_views
    )
    assert fake.calls == [
        ("test", "base", True),
        ("test", "syn-hn", True),
        ("test", "bge-base", True),
    ]
    path = settings.metrics_dir / "final_test_retrieval.json"
    saved = json.loads(path.read_text())
    assert saved == stats and saved["reopened"] is False and saved["reopened_at"] is None
    primary = saved["comparisons"]["syn-hn"]["dense"]["qasper"]["recall@5"]
    assert primary["diff"] == pytest.approx(0.15) and "ci_low" in primary
    assert set(saved["comparisons"]) == {"syn-hn", "bge-base"}
    assert "winner" not in saved and "guardrails" not in json.dumps(saved)
    assert saved["selection"]["winner"] == "syn-hn"
    assert saved["retrievers"]["base"]["metrics"].endswith("final_test-base.json")
    assert not (settings.metrics_dir / "eval_retrieval.json").exists()

    assert fake_views.calls == [
        ("test", "base", True),
        ("test", "syn-hn", True),
        ("test", "bge-base", True),
    ]
    report = saved["report_only"]
    assert report["report_only"] is True
    two_stage = report["views"]["two_stage"]
    assert set(two_stage["retrievers"]) == {"base", "syn-hn", "bge-base"}
    assert set(two_stage["comparisons"]) == {"syn-hn", "bge-base"}
    assert two_stage["comparisons"]["syn-hn"]["recall@5"]["diff"] == pytest.approx(0.15)
    assert report["paper_top1"]["comparisons"]["syn-hn"]["diff"] == 0.0
    twostage_path = report["rankings"]["syn-hn"]["two_stage"]["path"]
    assert twostage_path.endswith("rankings/test-syn-hn-twostage.jsonl")
    assert any(k.startswith("report_only.views.two_stage") for k in fake_mlflow.metrics)

    with pytest.raises(FileExistsError, match="--reopen"):
        pipeline.run_final(settings, "syn-hn", retrieval_fn=fake, views_fn=fake_views)
    assert len(fake.calls) == 3

    again = pipeline.run_final(
        settings, "syn-hn", reopen=True, retrieval_fn=fake, views_fn=fake_views
    )
    assert again["reopened"] is True and again["reopened_at"]
    [previous] = settings.metrics_dir.glob("final_test_retrieval.json.*.prev")
    assert json.loads(previous.read_text()) == saved
    assert fake.reopen == [False] * 3 + [True] * 2  # reopened without bge-base
    assert json.loads(path.read_text())["reopened"] is True
    assert fake_mlflow.runs == ["final-test-syn-hn", "final-test-syn-hn"]


def test_final_refuses_a_model_that_is_not_the_selected_one(settings: Settings) -> None:
    write_selection(settings, "syn-hn", digest="selected")
    build_indexes(settings, "syn-hn")
    manifest = settings.index_runs_dir / "syn-hn" / "manifest.json"
    manifest.write_text(json.dumps({"model_digest": "retrained"}))
    fake = FakeRetrieval(settings)
    with pytest.raises(ValueError, match="not the selected 'selected'"):
        pipeline.run_final(settings, "syn-hn", retrieval_fn=fake, views_fn=FakeViews())
    assert not fake.calls


def test_final_without_a_recorded_digest_checks_the_train_metrics(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    write_selection(settings, "syn-hn")  # written before selections recorded model_digest
    build_indexes(settings, "syn-hn")
    manifest = settings.index_runs_dir / "syn-hn" / "manifest.json"
    manifest.write_text(json.dumps({"model_digest": "retrained"}))
    train = settings.metrics_dir / "embedder" / "train-syn-hn.json"
    train.parent.mkdir(parents=True)
    train.write_text(json.dumps({"model_digest": "trained"}))
    fake = FakeRetrieval(settings)
    with pytest.raises(ValueError, match="not the selected 'trained'"):
        pipeline.run_final(settings, "syn-hn", retrieval_fn=fake, views_fn=FakeViews())
    assert "records no model_digest" in caplog.text and not fake.calls


def test_final_failing_partway_needs_reopen(settings: Settings, fake_mlflow: FakeMlflow) -> None:
    write_selection(settings, "syn-hn", digest="d")
    build_indexes(settings, "syn-hn")
    manifest = settings.index_runs_dir / "syn-hn" / "manifest.json"
    manifest.write_text(json.dumps({"model_digest": "d"}))
    crashing = FakeRetrieval(settings, fail_on="syn-hn")
    with pytest.raises(RuntimeError, match="crashed"):
        pipeline.run_final(settings, "syn-hn", retrieval_fn=crashing, views_fn=FakeViews())
    assert not (settings.metrics_dir / "final_test_retrieval.json").exists()
    assert rankings_path(settings, "test", "base").exists()  # base was scored (and seen)

    fake = FakeRetrieval(settings)
    with pytest.raises(FileExistsError, match="--reopen"):
        pipeline.run_final(settings, "syn-hn", retrieval_fn=fake, views_fn=FakeViews())
    assert not fake.calls
    stats = pipeline.run_final(
        settings, "syn-hn", reopen=True, retrieval_fn=fake, views_fn=FakeViews()
    )
    assert stats["reopened"] is True and fake.reopen == [True, True]
    assert not list(settings.metrics_dir.glob("*.prev"))  # no earlier result file to keep


def test_registrar_skips_without_sentence_transformers(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    real_import = builtins.__import__

    def no_st(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("sentence_transformers"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_st)
    assert pipeline.register_embedder(object(), settings, Path("nope"), "candidate", {}) is None


def test_cli_final_reports_refusal(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from paperpilot.cli import app

    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    write_selection(settings, "syn-hn")
    result = CliRunner().invoke(app, ["embedder", "final", "--candidate", "mix-hn"])
    assert result.exit_code == 1 and "not the selected" in result.output
