"""Part 6 selection on val and the final test run, on fake rows and fakes (no model, MLflow
server, network or GPU)."""

import json
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import _sha256
from paperpilot.reranking import evaluate, names, pipeline, select
from paperpilot.reranking.configs import GRID
from paperpilot.training import select as part5

ROOT = Path(__file__).resolve().parents[1]
BASE_Q = [0.0] * 20 + [1.0] * 20  # 40 QASPER queries on 20 papers (2 each): hit rate 0.5
BASE_S = [1.0] * 10 + [0.0] * 10  # 20 synthetic queries on 10 papers


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        metrics_dir=tmp_path / "metrics",
        models_dir=tmp_path / "models",
        protocol_commit="abc123",
        device="cpu",
    )


class FakeVersion:
    def __init__(self, version: str, digest: str) -> None:
        self.version = version
        self.tags = {"model_digest": digest}


class FakeClient:
    def __init__(self, registered: FakeVersion | None) -> None:
        self.registered = registered

    def get_model_version_by_alias(self, name: str, alias: str) -> FakeVersion:
        from mlflow.exceptions import MlflowException

        assert name == "paperpilot-reranker" and alias == "candidate"
        if self.registered is None:
            raise MlflowException("no alias")
        return self.registered


class FakeMlflow:
    def __init__(self) -> None:
        self.runs: list[tuple[str, str]] = []
        self.params: dict[str, Any] = {}
        self.metrics: dict[str, float] = {}
        self.tags: dict[str, str] = {}
        self.artifacts: list[str] = []
        self.registered: FakeVersion | None = None

    def log_params(self, params: dict[str, Any]) -> None:
        self.params |= params

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self.metrics |= metrics

    def set_tag(self, key: str, value: str) -> None:
        self.tags[key] = value

    def log_artifact(self, path: str) -> None:
        self.artifacts.append(path)

    def MlflowClient(self) -> FakeClient:
        return FakeClient(self.registered)


@pytest.fixture
def fake_mlflow(monkeypatch: pytest.MonkeyPatch) -> FakeMlflow:
    fake = FakeMlflow()

    @contextmanager
    def run(settings: Settings, experiment: str, run_name: str) -> Iterator[FakeMlflow]:
        fake.runs.append((experiment, run_name))
        yield fake

    monkeypatch.setattr(pipeline, "mlflow_run", run)
    return fake


class Registrar:
    def __init__(self) -> None:
        self.calls: list[tuple[Path, str, dict[str, str]]] = []

    def __call__(
        self, mlflow: Any, settings: Settings, model_dir: Path, alias: str, tags: dict[str, str]
    ) -> str:
        self.calls.append((model_dir, alias, tags))
        return "7"


def ranking_rows(q_hits: list[float], s_hits: list[float]) -> list[dict[str, Any]]:
    """Dense rows in the rankings format; recall_frac = hit, mrr = hit / 2."""
    rows = []
    for source, hits in (("qasper", q_hits), ("synthetic", s_hits)):
        for i, hit in enumerate(hits):
            scores = {"recall@5": hit, "recall_frac@5": hit, "mrr@10": hit / 2, "ndcg@10": hit}
            rows.append(
                {
                    "query_id": f"{source[0]}{i}",
                    "source": source,
                    "paper_id": f"{source[0]}p{i // 2}",
                    "modes": {"dense": {"ranked": ["x#0"], "scores": scores}},
                }
            )
    return rows


def improved(k: int) -> list[float]:
    """BASE_Q with k misses (in k different papers) turned into hits: gain k / 40."""
    hits = list(BASE_Q)
    for i in range(k):
        hits[2 * i] = 1.0
    return hits


def write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fetched(settings: Settings, name: str, weights: str = "") -> str:
    local = names.model_dir(settings, name)
    local.mkdir(parents=True, exist_ok=True)
    (local / "model.safetensors").write_bytes(f"weights {name}{weights}".encode())
    return names.local_digest(settings, name)


def write_val(
    settings: Settings,
    gains: dict[str, int],
    p95: dict[str, float] | None = None,
    candidates_digest: dict[str, str] | None = None,
    device: dict[str, str] | None = None,
) -> None:
    """Candidates (and their metrics), none rows and every reranker's rows and metrics on val
    (base stage 1)."""
    cand = evaluate.candidates_path(settings, "val", "base")
    write_lines(cand, [{"query_id": "q", "candidate_ids": ["x#0"], "scores": [1.0]}])
    none = evaluate.rows_path(settings, "val", "base", "none")
    write_lines(none, ranking_rows(BASE_Q, BASE_S))
    cand_metrics = evaluate.metrics_path(settings, "val", "base", evaluate.CANDIDATES)
    cand_metrics.parent.mkdir(parents=True, exist_ok=True)
    cand_metrics.write_text(json.dumps({"digests": {"none": _sha256([none])}}))
    for rr in GRID:
        rows = ranking_rows(improved(gains.get(rr, 0)), BASE_S)
        write_lines(evaluate.rows_path(settings, "val", "base", rr), rows)
        metrics = evaluate.metrics_path(settings, "val", "base", rr)
        metrics.parent.mkdir(parents=True, exist_ok=True)
        stats = {
            "device": (device or {}).get(rr, "mps"),
            "latency": {"p95": (p95 or {}).get(rr, 0.3), "candidates": 50},
            "digests": {
                "candidates": (candidates_digest or {}).get(rr, _sha256([cand])),
                "reranker": fetched(settings, rr),
            },
        }
        metrics.write_text(json.dumps(stats))


def entry(diff: float) -> dict[str, Any]:
    return {"base": 0.5, "candidate": 0.5 + diff, "diff": diff, "ci_low": 0.01, "ci_high": 0.2}


def result(gain: float, eligible: bool = True) -> dict[str, Any]:
    return {"modes": {"dense": {"qasper": {"recall@5": entry(gain)}}}, "eligible": eligible}


# ---------- pure rules ----------


def test_constants_match_the_protocol_and_part5_rules() -> None:
    assert (select.SHIP_MIN_GAIN, select.TIE_BAND, select.SYN_GUARD) == (0.03, 0.01, -0.02)
    assert select.N_RESAMPLES == 10_000 and select.LATENCY_P95_MAX_S == 1.0
    # rules 1 to 4 and the tie band are evaluated by training.select: same values required
    assert select.SHIP_MIN_GAIN == part5.SHIP_MIN_GAIN and select.TIE_BAND == part5.TIE_BAND
    assert select.SYN_GUARD == part5.SYN_GUARD and select.N_RESAMPLES == part5.N_RESAMPLES
    assert select.TIE_ORDER == GRID == ("ms-minilm", "ft-minilm", "bge-rr-base")


def test_latency_guard_is_rule_5() -> None:
    table = select.compare(ranking_rows(BASE_Q, BASE_S), ranking_rows(improved(6), BASE_S), 13)
    assert select.eligibility(table, {"p95": 1.0, "candidates": 50}, "mps") == (True, [])
    eligible, reasons = select.eligibility(table, {"p95": 1.2, "candidates": 50}, "mps")
    assert not eligible and reasons == ["latency p95 1.2 s > 1.0 s per query"]
    eligible, reasons = select.eligibility(table, {"p95": 0.1, "candidates": 20}, "mps")
    assert not eligible and "not 50" in reasons[0]
    assert not select.eligibility(table, {}, "mps")[0]  # no latency measured: fails
    # rule 5 is defined on MPS: a fast run elsewhere does not pass it
    for device in ("cuda", "cpu", None):
        eligible, reasons = select.eligibility(table, {"p95": 0.1, "candidates": 50}, device)
        assert not eligible and reasons == [
            f"latency measured on {device!r}, not 'mps' (rule 5 is defined on MPS)"
        ]
        assert select.latency_check({"p95": 0.1, "candidates": 50}, device)["passed"] is False
    assert select.latency_check({"p95": 0.1, "candidates": 50}, "mps")["passed"] is True


def test_tie_goes_to_the_cheaper_reranker_in_grid_order() -> None:
    winner, reason = select.choose_winner(
        {"bge-rr-base": result(0.060), "ft-minilm": result(0.055), "ms-minilm": result(0.052)}
    )
    assert winner == "ms-minilm" and "cheaper" in reason
    winner, _ = select.choose_winner({"bge-rr-base": result(0.06), "ft-minilm": result(0.055)})
    assert winner == "ft-minilm"
    winner, reason = select.choose_winner({"bge-rr-base": result(0.08), "ms-minilm": result(0.05)})
    assert winner == "bge-rr-base" and "highest" in reason


def test_no_eligible_reranker_is_a_null_result() -> None:
    winner, reason = select.choose_winner({"bge-rr-base": result(0.2, eligible=False)})
    assert winner is None and "none stays" in reason


# ---------- run_select ----------


def test_run_select_writes_selection_and_registers_winner(
    settings: Settings, fake_mlflow: FakeMlflow
) -> None:
    write_val(settings, {"ms-minilm": 6, "bge-rr-base": 6, "ft-minilm": 1}, p95={"ft-minilm": 2})
    registrar = Registrar()
    stats = pipeline.run_select(settings, registrar=registrar)

    saved = json.loads((settings.metrics_dir / "reranker_selection.json").read_text())
    assert saved == stats and saved["winner"] == "ms-minilm"  # tie with bge-rr-base: cheaper
    assert saved["protocol_commit"] == "abc123"
    assert saved["protocol_commit_source"] == "PAPERPILOT_PROTOCOL_COMMIT"
    assert saved["protocol"]["latency_p95_max_s"] == 1.0
    assert saved["protocol"]["tie_order"] == list(GRID)
    rr = saved["rerankers"]
    assert set(rr) == set(GRID) and rr["bge-rr-base"]["eligible"]
    assert not rr["ft-minilm"]["eligible"]
    assert any("latency" in r for r in rr["ft-minilm"]["reasons"])
    assert rr["ms-minilm"]["model_digest"] == names.local_digest(settings, "ms-minilm")
    assert saved["candidates_digest"] == _sha256(
        [evaluate.candidates_path(settings, "val", "base")]
    )
    primary = rr["ms-minilm"]["modes"]["dense"]["qasper"]["recall@5"]
    assert primary["diff"] == pytest.approx(0.15) and primary["ci_low"] > 0

    assert fake_mlflow.runs == [("reranker", "select")]
    assert fake_mlflow.tags["winner"] == "ms-minilm"
    [(model_dir, alias, tags)] = registrar.calls
    assert model_dir == settings.models_dir / "reranker" / "ms-minilm" and alias == "candidate"
    assert tags["model_digest"] == rr["ms-minilm"]["model_digest"]
    assert tags["protocol_commit"] == "abc123"
    assert saved["registered_version"] == "7" and saved["registration"] == "registered"


def test_run_select_skips_registration_when_already_registered(
    settings: Settings, fake_mlflow: FakeMlflow
) -> None:
    write_val(settings, {"ms-minilm": 6})
    fake_mlflow.registered = FakeVersion("3", names.local_digest(settings, "ms-minilm"))
    registrar = Registrar()
    stats = pipeline.run_select(settings, registrar=registrar)
    assert not registrar.calls
    assert stats["registered_version"] == "3" and "skipped" in stats["registration"]

    fake_mlflow.registered = FakeVersion("3", "another model")  # alias on other weights
    pipeline.run_select(settings, registrar=registrar)
    assert len(registrar.calls) == 1


def test_run_select_without_winner_registers_nothing(
    settings: Settings, fake_mlflow: FakeMlflow
) -> None:
    write_val(settings, {"ms-minilm": 1, "bge-rr-base": 6}, p95={"bge-rr-base": 1.5})
    registrar = Registrar()
    stats = pipeline.run_select(settings, registrar=registrar)
    assert stats["winner"] is None and "none stays" in stats["reason"]
    assert not registrar.calls and fake_mlflow.tags["winner"] == "none"
    saved = json.loads((settings.metrics_dir / "reranker_selection.json").read_text())
    assert saved["winner"] is None and saved["registered_version"] is None


def test_run_select_needs_one_candidates_digest(
    settings: Settings, fake_mlflow: FakeMlflow
) -> None:
    write_val(settings, {"ms-minilm": 6}, candidates_digest={"bge-rr-base": "older"})
    with pytest.raises(ValueError, match="different candidates"):
        pipeline.run_select(settings, registrar=Registrar())

    write_val(settings, {"ms-minilm": 6}, candidates_digest=dict.fromkeys(GRID, "stale"))
    with pytest.raises(ValueError, match="changed after"):
        pipeline.run_select(settings, registrar=Registrar())
    assert not (settings.metrics_dir / "reranker_selection.json").exists()


def test_run_select_refuses_a_latency_measured_off_mps(
    settings: Settings, fake_mlflow: FakeMlflow
) -> None:
    write_val(settings, {"ms-minilm": 6, "bge-rr-base": 6}, device={"ms-minilm": "cuda"})
    stats = pipeline.run_select(settings, registrar=Registrar())
    assert not stats["rerankers"]["ms-minilm"]["eligible"]
    assert any("not 'mps'" in r for r in stats["rerankers"]["ms-minilm"]["reasons"])
    assert stats["winner"] == "bge-rr-base"


def test_run_select_refuses_none_rows_not_from_the_candidates_run(
    settings: Settings, fake_mlflow: FakeMlflow
) -> None:
    write_val(settings, {"ms-minilm": 6})
    none = evaluate.rows_path(settings, "val", "base", "none")
    none.write_text(none.read_text() + "\n")
    with pytest.raises(ValueError, match=r"digests\.none"):
        pipeline.run_select(settings, registrar=Registrar())
    assert not (settings.metrics_dir / "reranker_selection.json").exists()


def test_run_select_keeps_the_recorded_protocol_commit(
    settings: Settings, fake_mlflow: FakeMlflow
) -> None:
    write_val(settings, {"ms-minilm": 6})
    pipeline.run_select(settings, registrar=Registrar())
    path = settings.metrics_dir / "reranker_selection.json"
    saved = path.read_text()
    moved = settings.model_copy(update={"protocol_commit": "def456"})
    with pytest.raises(ValueError, match=r"'abc123'.*'def456'"):
        pipeline.run_select(moved, registrar=Registrar())
    assert path.read_text() == saved  # not overwritten
    assert pipeline.run_select(settings, registrar=Registrar())["protocol_commit"] == "abc123"


def test_run_select_refuses_rows_scored_with_other_weights(
    settings: Settings, fake_mlflow: FakeMlflow
) -> None:
    write_val(settings, {"ms-minilm": 6})
    fetched(settings, "ft-minilm", weights=" retrained")
    with pytest.raises(ValueError, match="eval_reranker@base-ft-minilm"):
        pipeline.run_select(settings, registrar=Registrar())


def test_run_select_missing_inputs_names_the_stages(settings: Settings) -> None:
    write_val(settings, {})
    evaluate.rows_path(settings, "val", "base", "ft-minilm").unlink()
    with pytest.raises(FileNotFoundError) as exc:
        pipeline.run_select(settings, registrar=Registrar())
    stages = str(exc.value).split("dvc repro")[1]
    assert "eval_reranker@base-ft-minilm" in stages and "ms-minilm" not in stages


# ---------- protocol commit ----------


def git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
         *args],
        cwd=repo, capture_output=True, text=True, check=True,
    )  # fmt: skip
    return out.stdout.strip()


def test_protocol_commit_fallback_is_the_commit_that_added_the_doc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    doc = repo / pipeline.PROTOCOL_DOC
    doc.parent.mkdir(parents=True)
    git(repo, "init", "-q")
    doc.write_text("## Protocol\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "protocol")
    protocol = git(repo, "rev-parse", "HEAD")
    (repo / "code.py").write_text("x = 1\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "code")
    doc.write_text("## Protocol\n\n## Results\n")  # results added to the doc later
    git(repo, "commit", "-q", "-am", "results")
    head = git(repo, "rev-parse", "HEAD")

    monkeypatch.delenv("PAPERPILOT_PROTOCOL_COMMIT", raising=False)
    monkeypatch.chdir(repo / "docs")  # from a subdirectory too
    unset = Settings(_env_file=None, protocol_commit=None)
    commit, source = pipeline.protocol_commit(unset)
    assert commit == protocol != head and "diff-filter=A" in source

    pinned = Settings(_env_file=None, protocol_commit="pinned")
    assert pipeline.protocol_commit(pinned) == ("pinned", "PAPERPILOT_PROTOCOL_COMMIT")

    monkeypatch.chdir(tmp_path)  # not a git repository
    assert pipeline.protocol_commit(unset) == (None, "unknown")


# ---------- run_final ----------


def write_selection(settings: Settings, winner: str | None) -> None:
    rerankers = {rr: {"model_digest": fetched(settings, rr)} for rr in GRID}
    selection = {"winner": winner, "protocol_commit": "abc123", "rerankers": rerankers}
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    (settings.metrics_dir / "reranker_selection.json").write_text(json.dumps(selection))


class FakeStages:
    """Stand in for run_candidates / run_eval: write test outputs, record their calls; the eval
    of `fail_on` raises."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.calls: list[tuple[str, str, str | None, bool, bool]] = []
        self.opened: list[list[Path]] = []  # `_opened_before` of each call

    def candidates(
        self,
        settings: Settings,
        split: str,
        stage1: str,
        final: bool,
        reopen: bool,
        _opened_before: list[Path],
    ) -> dict[str, Any]:
        self.calls.append((split, stage1, None, final, reopen))
        self.opened.append(list(_opened_before))
        write_lines(evaluate.candidates_path(settings, split, stage1), [{"query_id": "q"}])  # type: ignore[arg-type]
        return {"recall": {"qasper": {"recall@50": {"mean": 0.9}}}, "digests": {"candidates": "c"}}

    def eval(
        self,
        settings: Settings,
        split: str,
        stage1: str,
        rr: str,
        final: bool,
        reopen: bool,
        _opened_before: list[Path],
    ) -> dict[str, Any]:
        self.calls.append((split, stage1, rr, final, reopen))
        self.opened.append(list(_opened_before))
        if rr == self.fail_on:
            raise RuntimeError(f"{rr} crashed")
        write_lines(evaluate.rows_path(settings, split, stage1, rr), [{"query_id": "q"}])  # type: ignore[arg-type]
        views = {v: {"qasper": {"recall@5": entry(0.01)}} for v in pipeline.TEST_VIEWS}
        return {
            "comparison": {"qasper": {"recall@5": entry(0.05)}},
            "latency": {"p95": 0.2, "candidates": 50},
            "digests": {"reranker": f"d-{rr}", "rows": f"r-{rr}"},
            "report_only": {"report_only": True, "note": "n", **views},
        }


def final(settings: Settings, fake: FakeStages, candidate: str, **kw: Any) -> dict[str, Any]:
    return pipeline.run_final(
        settings, candidate, candidates_fn=fake.candidates, eval_fn=fake.eval, **kw
    )


def test_final_refuses_without_selection_winner_or_as_a_non_winner(settings: Settings) -> None:
    fake = FakeStages()
    with pytest.raises(FileNotFoundError, match="reranker select"):
        final(settings, fake, "ms-minilm")
    write_selection(settings, None)
    with pytest.raises(ValueError, match="no winner"):
        final(settings, fake, "ms-minilm")
    write_selection(settings, "ms-minilm")
    with pytest.raises(ValueError, match="not the selected reranker"):
        final(settings, fake, "bge-rr-base")
    assert not fake.calls and not evaluate.opened_test_outputs(settings)


def test_final_refuses_a_model_that_is_not_the_selected_one(settings: Settings) -> None:
    write_selection(settings, "ms-minilm")
    fetched(settings, "ms-minilm", weights=" retrained")
    fake = FakeStages()
    with pytest.raises(ValueError, match="not the selected"):
        final(settings, fake, "ms-minilm")
    assert not fake.calls


def test_final_runs_once_then_needs_reopen(settings: Settings, fake_mlflow: FakeMlflow) -> None:
    write_selection(settings, "ft-minilm")
    fake = FakeStages()
    stats = final(settings, fake, "ft-minilm")
    assert fake.calls == [("test", "base", None, True, False)] + [
        ("test", "base", rr, True, False) for rr in GRID
    ]
    assert fake.opened == [[]] * 4  # one snapshot, taken before anything was written
    path = settings.metrics_dir / "reranker" / "final_test.json"
    saved = json.loads(path.read_text())
    assert saved == stats and saved["reopened"] is False and saved["reopened_at"] is None
    assert saved["rerankers"]["ft-minilm"]["role"] == "winner"
    assert saved["report_only_rerankers"] == ["ms-minilm", "bge-rr-base"]
    assert set(saved["report_only"]["views"]["ms-minilm"]) == set(pipeline.TEST_VIEWS)
    assert fake_mlflow.runs == [("reranker", "final-test-ft-minilm")]

    with pytest.raises(FileExistsError, match="--reopen"):
        final(settings, fake, "ft-minilm")
    assert len(fake.calls) == 4

    again = final(settings, fake, "ft-minilm", reopen=True)
    assert again["reopened"] is True and again["reopened_at"]
    assert all(reopen for *_, reopen in fake.calls[4:])
    assert all(opened and opened == fake.opened[4] for opened in fake.opened[4:])
    [previous] = (settings.metrics_dir / "reranker").glob("final_test.json.*.prev")
    assert json.loads(previous.read_text()) == saved


def test_final_failing_partway_needs_reopen(settings: Settings, fake_mlflow: FakeMlflow) -> None:
    write_selection(settings, "ms-minilm")
    with pytest.raises(RuntimeError, match="crashed"):
        final(settings, FakeStages(fail_on="ft-minilm"), "ms-minilm")
    assert not (settings.metrics_dir / "reranker" / "final_test.json").exists()
    assert evaluate.opened_test_outputs(settings)  # candidates and ms-minilm were seen

    fake = FakeStages()
    with pytest.raises(FileExistsError, match="--reopen"):
        final(settings, fake, "ms-minilm")
    assert not fake.calls
    stats = final(settings, fake, "ms-minilm", reopen=True)
    assert stats["reopened"] is True and all(reopen for *_, reopen in fake.calls)


# ---------- CLI and DVC ----------


def test_cli_exit_codes(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, fake_mlflow: FakeMlflow
) -> None:
    monkeypatch.setattr("paperpilot.cli.get_settings", lambda: settings)
    runner = CliRunner()
    assert runner.invoke(app, ["reranker", "select"]).exit_code == 1  # no val inputs
    assert runner.invoke(app, ["reranker", "final", "--candidate", "ms-minilm"]).exit_code == 1
    assert runner.invoke(app, ["reranker", "final"]).exit_code == 2  # --candidate required

    write_val(settings, {"ms-minilm": 6})
    real_select = pipeline.run_select
    monkeypatch.setattr(pipeline, "run_select", lambda s: real_select(s, registrar=Registrar()))
    result = runner.invoke(app, ["reranker", "select"])
    assert result.exit_code == 0, result.output
    assert runner.invoke(app, ["reranker", "final", "--candidate", "bge-rr-base"]).exit_code == 1


def test_dvc_select_stage_reads_every_reranker() -> None:
    yaml = pytest.importorskip("yaml")
    stage = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]["select_reranker"]
    assert stage["cmd"].endswith("paperpilot reranker select")
    deps = set(stage["deps"])
    for rr in GRID:
        assert f"data/rerank/val/base/{rr}.jsonl" in deps
        assert f"metrics/reranker/val/base/{rr}.json" in deps
        assert f"models/reranker/{rr}" in deps
    assert "src/paperpilot/evaluation/metrics.py" in deps
    assert [next(iter(m)) for m in stage["metrics"]] == ["metrics/reranker_selection.json"]
