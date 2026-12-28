"""Part 6 selection (val) and the once-only final test run.

- `run_select` (`paperpilot reranker select`, DVC `select_reranker`): compares every reranker of
  the grid (`configs.GRID`) with `none` on the same `base` val candidates by the pre-registered
  ship rule (`reranking.select`), writes `metrics/reranker_selection.json` and registers the
  winner in MLflow as `paperpilot-reranker` (alias `candidate`, an `mlflow.pyfunc` model).
- `run_final` (`paperpilot reranker final --candidate NAME`): scores all three rerankers on the
  `base` test candidates once (the non-winners are report-only) and writes
  `metrics/reranker/final_test.json`, with the pre-registered test views (a), (b), (d), (e).
  Its outputs live only under `metrics/reranker/` and `data/rerank/test/`.
"""

import importlib.metadata
import json
import logging
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import (
    _sha256,
    _write_metrics,
    flatten_metrics,
    keep_previous,
    mlflow_run,
    prev_stamp,
)
from paperpilot.evaluation.schema import Split
from paperpilot.reranking import evaluate, select
from paperpilot.reranking.configs import GRID, RERANKER_CONFIGS
from paperpilot.reranking.names import NONE, local_digest, model_dir
from paperpilot.training import select as part5

log = logging.getLogger(__name__)

STAGE1 = "base"  # the ship rule compares on base's candidates; qtr-hn (view c) is report-only
REGISTERED_MODEL = "paperpilot-reranker"
CANDIDATE_ALIAS = "candidate"
SELECTION = "reranker_selection"
FINAL_TEST = "reranker/final_test"
PROTOCOL_DOC = "docs/parts/06-reranker.md"
# Pre-registered test views: (a) raw question, (b) depth 20, (d) vs the bi-encoder two-stage
# view, (e) paper top-1 (keys of `run_eval`'s report_only). (c) and (f) are not test views.
TEST_VIEWS = ("raw_question", "depth_20", "vs_bi_encoder_two_stage", "paper_top1")

# (mlflow module, settings, model dir, alias, tags) -> registered version or None (skipped)
Registrar = Callable[[Any, Settings, Path, str, dict[str, str]], str | None]


# ---------- protocol commit ----------


def protocol_commit(settings: Settings) -> tuple[str | None, str]:
    """(commit, where it came from) of the pre-registered protocol.

    `settings.protocol_commit` (PAPERPILOT_PROTOCOL_COMMIT) if set; else the commit that added
    docs/parts/06-reranker.md (`git log --diff-filter=A --format=%H -- <doc>`, the oldest if it
    was added more than once), never HEAD: later edits of the doc (results) do not move it."""
    if settings.protocol_commit:
        return settings.protocol_commit, "PAPERPILOT_PROTOCOL_COMMIT"
    try:
        out = subprocess.run(
            ["git", "log", "--diff-filter=A", "--format=%H", "--", f":(top){PROTOCOL_DOC}"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None, "unknown"
    commits = out.stdout.split()
    if not commits:
        return None, "unknown"
    return commits[-1], f"git log --diff-filter=A -- {PROTOCOL_DOC}"


# ---------- registration ----------


def register_reranker(
    mlflow: Any, settings: Settings, model_path: Path, alias: str, tags: dict[str, str]
) -> str | None:
    """Log `model_path` in the active run as an `mlflow.pyfunc` model (`reranking.pyfunc`),
    register it as REGISTERED_MODEL with `alias` and tags.

    Skipped with a warning (None) without sentence-transformers or the model directory."""
    try:
        import sentence_transformers  # noqa: F401  (needed to load the logged model)
    except ImportError:
        log.warning("sentence-transformers is not installed (uv sync --extra ml): not registered")
        return None
    if not model_path.is_dir():
        log.warning("%s is missing (fetch / train it): not registered", model_path)
        return None
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, Schema

    from paperpilot.reranking.pyfunc import CrossEncoderPyfunc

    signature = ModelSignature(
        inputs=Schema([ColSpec("string", "query"), ColSpec("string", "text")]),
        outputs=Schema([ColSpec("double")]),
    )
    requirements = [  # explicit: inferring them would load the model in a subprocess
        f"{name}=={importlib.metadata.version(name)}"
        for name in ("mlflow", "sentence-transformers", "torch", "transformers")
    ]
    info = mlflow.pyfunc.log_model(
        name="reranker",
        python_model=CrossEncoderPyfunc(settings.rerank_max_length),
        artifacts={"model": str(model_path)},
        signature=signature,
        pip_requirements=requirements,
        registered_model_name=REGISTERED_MODEL,
    )
    version = str(info.registered_model_version)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(REGISTERED_MODEL, alias, version)
    for key, value in tags.items():
        client.set_model_version_tag(REGISTERED_MODEL, version, key, value)
    return version


def registered_version(mlflow: Any, alias: str, digest: str) -> str | None:
    """The version under REGISTERED_MODEL@`alias` if its `model_digest` tag is `digest`."""
    from mlflow.exceptions import MlflowException

    try:
        current = mlflow.MlflowClient().get_model_version_by_alias(REGISTERED_MODEL, alias)
    except MlflowException:  # no such model or alias yet
        return None
    tags = getattr(current, "tags", None) or {}
    return str(current.version) if tags.get("model_digest") == digest else None


# ---------- selection (val) ----------


def _read_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text()))


def _train_metrics(settings: Settings, name: str) -> dict[str, Any]:
    path = settings.metrics_dir / "reranker" / f"train-{name}.json"
    return _read_json(path) if path.exists() else {}


def run_select(settings: Settings, registrar: Registrar = register_reranker) -> dict[str, Any]:
    """Pick the reranker on val by the pre-registered ship rule (`reranking.select`), write
    `metrics/reranker_selection.json` and log/register it in MLflow (see the module docstring).

    Raises unless every reranker was scored on the same candidates (one candidates digest, equal
    to the current candidates file) with the weights now in `models/reranker/<name>`, the
    `none` rows are the ones the candidates run wrote, and an existing selection file records
    the same protocol commit as this run would.
    `registrar` registers the winner (tests inject a fake one)."""
    split: Split = "val"
    none_path = evaluate.rows_path(settings, split, STAGE1, NONE)
    cand_path = evaluate.candidates_path(settings, split, STAGE1)
    cand_metrics = evaluate.metrics_path(settings, split, STAGE1, evaluate.CANDIDATES)
    inputs = {
        rr: (
            evaluate.metrics_path(settings, split, STAGE1, rr),
            evaluate.rows_path(settings, split, STAGE1, rr),
        )
        for rr in GRID
    }
    missing = [p for p in (cand_path, none_path, cand_metrics) if not p.exists()]
    stages = [f"rerank_candidates@{STAGE1}"] if missing else []
    for rr, paths in inputs.items():
        absent = [p for p in paths if not p.exists()]
        missing += absent
        if absent:
            stages.append(f"eval_reranker@{STAGE1}-{rr}")
    if missing:
        raise FileNotFoundError(
            f"missing val inputs: {', '.join(map(str, missing))}; run `uv run dvc repro "
            + " ".join(stages)
            + "`"
        )
    metrics = {rr: _read_json(m) for rr, (m, _) in inputs.items()}
    recorded = {rr: m.get("digests", {}).get("candidates") for rr, m in metrics.items()}
    if len(set(recorded.values())) != 1:
        raise ValueError(
            f"the rerankers were scored on different candidates (digests {recorded}); rerun "
            f"every eval_reranker@{STAGE1}-<name> on the current candidates"
        )
    candidates_digest = _sha256([cand_path])
    if next(iter(recorded.values())) != candidates_digest:
        raise ValueError(
            f"{cand_path} changed after the rerankers scored it; rerun every "
            f"eval_reranker@{STAGE1}-<name>"
        )
    none_digest = _sha256([none_path])
    if _read_json(cand_metrics).get("digests", {}).get("none") != none_digest:
        raise ValueError(
            f"{none_path} is not the file the candidates run wrote (digests.none in "
            f"{cand_metrics} differs); rerun rerank_candidates@{STAGE1}"
        )

    seed = settings.eval_seed
    none_rows = part5.read_rankings(none_path)
    results: dict[str, Any] = {}
    for rr, (m_path, rows) in inputs.items():
        digest = local_digest(settings, rr)
        scored_with = metrics[rr].get("digests", {}).get("reranker")
        if scored_with != digest:
            raise ValueError(
                f"{m_path} was scored with reranker weights {scored_with!r}, but "
                f"{model_dir(settings, rr)} now holds {digest!r}; rerun "
                f"eval_reranker@{STAGE1}-{rr}"
            )
        table = select.compare(none_rows, part5.read_rankings(rows), seed)
        latency = metrics[rr].get("latency", {})
        eligible, reasons = select.eligibility(table, latency, metrics[rr].get("device"))
        results[rr] = {
            "model_digest": digest,
            "rows_digest": _sha256([rows]),
            "metrics_digest": _sha256([m_path]),
            "device": metrics[rr].get("device"),
            "modes": table,
            "guardrails": part5.guardrails(table),
            "latency": select.latency_check(latency, metrics[rr].get("device")),
            "eligible": eligible,
            "reasons": reasons,
        }
    winner, reason = select.choose_winner(results)
    commit, commit_source = protocol_commit(settings)
    selection_path = settings.metrics_dir / f"{SELECTION}.json"
    if selection_path.exists():
        previous = _read_json(selection_path).get("protocol_commit")
        if previous != commit:
            raise ValueError(
                f"{selection_path} records protocol_commit {previous!r} but this run would "
                f"write {commit!r} ({commit_source}): set PAPERPILOT_PROTOCOL_COMMIT={previous} "
                "to keep the pre-registered protocol, or move the old selection away first"
            )
    stats: dict[str, Any] = {
        "split": split,
        "stage1": STAGE1,
        "protocol": {**select.protocol(), "seed": seed},
        "protocol_commit": commit,
        "protocol_commit_source": commit_source,
        "candidates_digest": candidates_digest,
        "none_digest": none_digest,
        "rerankers": results,
        "winner": winner,
        "reason": reason,
        "registered_version": None,
        "registration": None,
    }

    with mlflow_run(settings, evaluate.EXPERIMENT, "select") as mlflow:
        mlflow.log_params({f"protocol.{k}": v for k, v in stats["protocol"].items()})
        mlflow.log_metrics(flatten_metrics({n: r["modes"] for n, r in results.items()}))
        mlflow.log_metrics(flatten_metrics({n: r["latency"] for n, r in results.items()}))
        mlflow.set_tag("winner", winner or NONE)
        mlflow.set_tag("protocol_commit", commit or "unknown")
        mlflow.set_tag("candidates_digest", candidates_digest)
        if winner is not None:
            digest = results[winner]["model_digest"]
            version = registered_version(mlflow, CANDIDATE_ALIAS, digest)
            if version is not None:
                stats["registration"] = "already registered (same model_digest): skipped"
            else:
                train = _train_metrics(settings, winner) if winner in RERANKER_CONFIGS else {}
                tags = {
                    "reranker": winner,
                    "model_digest": digest,
                    "candidates_digest": candidates_digest,
                    "val_gain": str(part5.primary_gain(results[winner]["modes"])),
                    "latency_p95_s": str(results[winner]["latency"]["p95"]),
                    "protocol_commit": str(commit),
                }
                if train:
                    tags["config_digest"] = str(train.get("config_digest"))
                    tags["examples_digest"] = str(train.get("digests", {}).get("examples"))
                version = registrar(
                    mlflow, settings, model_dir(settings, winner), CANDIDATE_ALIAS, tags
                )
                stats["registration"] = "registered" if version else "skipped (see the log)"
            stats["registered_version"] = version
        path = _write_metrics(settings, SELECTION, stats)  # after registration
        mlflow.log_artifact(str(path))
    return stats


# ---------- the final test run ----------

StageFn = Callable[..., dict[str, Any]]


def run_final(
    settings: Settings,
    candidate: str,
    reopen: bool = False,
    candidates_fn: StageFn | None = None,
    eval_fn: StageFn | None = None,
) -> dict[str, Any]:
    """Score every reranker of the grid on the `base` test candidates, once.

    Refuses when there is no selection or no winner, a `candidate` that is not the selected
    winner, a reranker whose `models/reranker/<name>` digest differs from the one recorded at
    selection, and a second run unless `reopen`. Any existing Part 6 test output counts as an
    opening (`evaluate.opened_test_outputs`), so a run that failed partway also needs `reopen`;
    on reopen the previous files are kept as `<name>.<timestamp>.prev` and the result records
    `reopened`/`reopened_at`. Writes `metrics/reranker/final_test.json`; the non-winners and the
    views are report-only and nothing here feeds back into selection.
    `candidates_fn`/`eval_fn` default to `evaluate.run_candidates`/`evaluate.run_eval`."""
    selection_path = settings.metrics_dir / f"{SELECTION}.json"
    if not selection_path.exists():
        raise FileNotFoundError(f"{selection_path} is missing; run `paperpilot reranker select`")
    selection = _read_json(selection_path)
    winner = selection.get("winner")
    if winner is None:
        raise ValueError(
            f"{selection_path} has no winner (null result, none stays): there is no candidate "
            "to test"
        )
    if candidate != winner:
        raise ValueError(
            f"{candidate!r} is not the selected reranker: {selection_path} records {winner!r}"
        )
    selected = selection.get("rerankers", {})
    for rr in GRID:
        expected = selected.get(rr, {}).get("model_digest")
        current = local_digest(settings, rr)
        if current != expected:
            raise ValueError(
                f"{model_dir(settings, rr)} holds model {current!r}, not the selected "
                f"{expected!r} ({selection_path}): restore the selected model or select again"
            )
    started = evaluate.opened_test_outputs(settings)
    if started and not reopen:
        raise FileExistsError(
            f"the Part 6 test split was already opened: {', '.join(map(str, started[:3]))} "
            "exist(s). It is scored once. Pass --reopen to rerun it (recorded in the file; the "
            "old files are kept as .prev)"
        )
    reopened = bool(started)
    candidates_fn = candidates_fn or evaluate.run_candidates
    eval_fn = eval_fn or evaluate.run_eval

    split: Split = "test"
    # `_opened_before`: the only way into the test split (evaluate refuses it otherwise).
    cand = candidates_fn(settings, split, STAGE1, final=True, reopen=reopen, _opened_before=started)
    evals = {
        rr: eval_fn(settings, split, STAGE1, rr, final=True, reopen=reopen, _opened_before=started)
        for rr in GRID
    }

    stamp = datetime.now(UTC)
    now = stamp.isoformat(timespec="seconds")
    result: dict[str, Any] = {
        "split": split,
        "stage1": STAGE1,
        "candidate": candidate,
        "report_only_rerankers": [rr for rr in GRID if rr != candidate],
        "selection": {
            "winner": winner,
            "protocol_commit": selection.get("protocol_commit"),
            "digest": _sha256([selection_path]),
        },
        "seed": settings.eval_seed,
        "n_resamples": select.N_RESAMPLES,
        "candidates": {
            "recall": cand.get("recall"),
            "digest": cand.get("digests", {}).get("candidates"),
            "metrics": str(evaluate.metrics_path(settings, split, STAGE1, evaluate.CANDIDATES)),
        },
        "rerankers": {
            rr: {
                "role": "winner" if rr == candidate else "report_only",
                "model_digest": e["digests"]["reranker"],
                "comparison": e["comparison"],
                "latency": e["latency"],
                "rows_digest": e["digests"]["rows"],
                "metrics": str(evaluate.metrics_path(settings, split, STAGE1, rr)),
            }
            for rr, e in evals.items()
        },
        "report_only": {
            "report_only": True,
            "note": evaluate.NOTE,
            "views": {rr: {v: e["report_only"][v] for v in TEST_VIEWS} for rr, e in evals.items()},
        },
        "run_at": now,
        "reopened": reopened,
        "reopened_at": now if reopened else None,
        "note": "test results are reported only; they never feed back into selection",
    }
    out_path = settings.metrics_dir / f"{FINAL_TEST}.json"
    if out_path.exists():
        keep_previous(out_path, prev_stamp(stamp))
    written = _write_metrics(settings, FINAL_TEST, result)
    with mlflow_run(settings, evaluate.EXPERIMENT, f"final-test-{candidate}") as mlflow:
        mlflow.log_params({"candidate": candidate, "rerankers": ",".join(GRID)})
        mlflow.log_metrics(
            flatten_metrics({rr: r["comparison"] for rr, r in result["rerankers"].items()})
        )
        mlflow.log_metrics(flatten_metrics(result["report_only"]["views"], "report_only."))
        mlflow.set_tag("reopened", str(reopened).lower())
        mlflow.log_artifact(str(written))
    return result
