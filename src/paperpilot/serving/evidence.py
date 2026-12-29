"""Part 8 container evidence from the Part 7 bench (docs/parts/08-promotion-ci.md, D2 and T0).

- `run_bench_repeat` (D2): the whole bench, repeated back to back against the same running
  service, written as `{"back_to_back": [<bench JSON of each run>, ...]}` in the order the runs
  were made, errored runs included. A run with errors is followed by one more run, at most
  `max_reruns` times (the protocol's "rerun only if it had errors, at most 2 reruns"); the gate
  (`release.rules.check_d2`) counts them again from the file.
- `assemble_sweep` (T0): the service cannot restart itself with another thread cap, so each
  `serve_torch_threads` setting is benched on its own (`serve bench --offset 200 --n 100 --out`,
  against a service started with that `PAPERPILOT_SERVE_TORCH_THREADS`), and the four files
  are assembled into `{"sweep": {"default" | "2" | "4" | "8": {"threads", "latency_ms", ...}}}`.
  The thread count is the one the service reported in `/v1/models` (`torch_threads`); a
  numbered setting must report that number. The choice itself is the gate's (`check_t0`).

Both files record the Part 8 protocol commit; each bench run inside keeps the Part 7 fields of
the bench tool (its L1-L5 statuses refer to the Part 7 protocol).
"""

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from paperpilot.config import Settings
from paperpilot.release.evidence import PROTOCOL_DOC as RELEASE_PROTOCOL_DOC
from paperpilot.release.rules import T0_SETTINGS
from paperpilot.release.schema import file_sha256
from paperpilot.serving.bench import (
    WARMUP,
    Endpoint,
    bench_params,
    bench_stats,
    check_profile,
    log_to_mlflow,
    measure,
    protocol_commit,
    refuse_existing,
    require_protocol_commit,
    same_models,
    write_json,
)

log = logging.getLogger(__name__)

# T0's questions: val QASPER 221-320 measured, 201-220 as warm-up (offset 200).
T0_N, T0_WARMUP, T0_OFFSET = 100, 20, 200
T0_PATH = "/v1/search"


def run_errors(run: Mapping[str, Any]) -> int:
    """Failed requests of one bench run, over all its concurrency levels."""
    return sum(int(level.get("errors", 0)) for level in run["levels"].values())


def run_bench_repeat(
    settings: Settings,
    url: str,
    endpoint: Endpoint,
    n: int,
    concurrency: Sequence[int],
    profile: str,
    *,
    repeat: int,
    out: Path,
    max_reruns: int = 0,
    mode: str | None = None,
    warmup: int = WARMUP,
    offset: int = 0,
    ready_timeout_s: float | None = None,
    log_mlflow: bool = True,
    transport: httpx.BaseTransport | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Bench `repeat` times back to back (plus one run per errored run, at most `max_reruns`;
    after that the runs stop), write `{"back_to_back": [...]}` to `out` (never overwritten),
    log one MLflow run and return the file's stats. Concurrency 1 only (D2): the gate counts
    errors at concurrency 1, so another level could make a run errored here but not there."""
    check_profile(profile)
    if repeat < 1 or max_reruns < 0:
        raise ValueError("repeat must be >= 1 and max_reruns >= 0")
    if sorted(set(concurrency)) != [1]:
        raise ValueError("back-to-back runs are measured at concurrency 1 only")
    refuse_existing(out)
    commit = require_protocol_commit(settings)
    runs: list[dict[str, Any]] = []
    clean = errored = 0
    while clean < repeat:
        run, ready_s = measure(
            settings, url, endpoint, n, concurrency, mode=mode, warmup=warmup, offset=offset,
            ready_timeout_s=ready_timeout_s if not runs else None, transport=transport,
            clock=clock,
        )  # fmt: skip
        runs.append(bench_stats(profile, commit, run, ready_s, {}))
        if run_errors(run) == 0:
            clean += 1
            continue
        errored += 1
        log.warning("run %d had %d errors (%d of %d reruns)", len(runs), run_errors(run),
                    errored, max_reruns)  # fmt: skip
        if errored > max_reruns:
            log.warning("more than %d runs with errors: stopping", max_reruns)
            break
    stats = {
        "profile": profile,
        "protocol": RELEASE_PROTOCOL_DOC,
        "protocol_commit": protocol_commit(settings, Path(RELEASE_PROTOCOL_DOC)),
        "note": "every run in the order it was made, back to back against the same service, "
        "errored runs included; a run with errors was followed by one more run",
        "repeat": repeat,
        "max_reruns": max_reruns,
        "errored_runs": errored,
        "back_to_back": runs,
    }
    written = write_json(out, stats)
    if log_mlflow:
        first = runs[0]["runs"][endpoint]
        metrics: dict[str, Any] = {
            f"run_{i}": {"levels": r["runs"][endpoint]["levels"]}
            for i, r in enumerate(runs, start=1)
        }
        metrics["errored_runs"] = errored
        log_to_mlflow(
            settings,
            f"bench-{profile}-{endpoint}-x{repeat}",
            bench_params(profile, first) | {"repeat": repeat, "max_reruns": max_reruns},
            first["served"],
            commit,
            metrics,
            written,
        )
    return stats


def _sweep_entry(setting: str, path: Path) -> dict[str, Any]:
    """One setting of the T0 sweep from a single-run `serve bench --out` file."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or "back_to_back" in data:
        raise ValueError(f"{path} is not a single-run bench file (serve bench --out)")
    run = (data.get("runs") or {}).get("search")
    if not isinstance(run, dict) or run.get("path") != T0_PATH:
        raise ValueError(f"{path} has no {T0_PATH} run")
    one = (run.get("levels") or {}).get("1")
    if not isinstance(one, dict):
        raise ValueError(f"{path} has no concurrency-1 level")
    served = run.get("served") or {}
    threads = served.get("torch_threads")
    if setting != "default" and threads != int(setting):
        raise ValueError(
            f"{path}: the service reported torch_threads={threads!r}, the setting is {setting}: "
            f"start it with PAPERPILOT_SERVE_TORCH_THREADS={setting}"
        )
    for key, want in (("n", T0_N), ("warmup", T0_WARMUP), ("offset", T0_OFFSET)):
        if run.get(key) != want:
            raise ValueError(f"{path}: {key}={run.get(key)!r}, T0 needs {want}")
    if not served.get("reranker"):
        raise ValueError(f"{path}: no reranker served; T0 measures reranked search")
    if one.get("errors"):
        log.warning("%s (%s): %d failed requests", path, setting, one["errors"])
    return {
        "threads": threads,
        "latency_ms": one["latency_ms"],
        "requests": one.get("requests"),
        "errors": one.get("errors"),
        "path": run["path"],
        "mode": run.get("mode"),
        "n": run["n"],
        "warmup": run["warmup"],
        "offset": run["offset"],
        "measured_at": run.get("measured_at"),
        "load_average": run.get("load_average"),
        "load_average_end": run.get("load_average_end"),
        "profile": data.get("profile"),
        "served": served,
        "source": str(path),
        "source_sha256": file_sha256(path),
    }


def assemble_sweep(settings: Settings, inputs: Mapping[str, Path]) -> dict[str, Any]:
    """The T0 file from one bench file per setting (`default`, `2`, `4`, `8`, all needed):
    same models, same queries (val QASPER 221-320, warm-up 201-220), reranked search."""
    if set(inputs) != set(T0_SETTINGS):
        raise ValueError(
            f"one bench file per setting {', '.join(T0_SETTINGS)} is needed, got {sorted(inputs)}"
        )
    sweep = {s: _sweep_entry(s, inputs[s]) for s in T0_SETTINGS}
    first = sweep[T0_SETTINGS[0]]
    for setting, entry in sweep.items():
        if not same_models(entry["served"], first["served"]):
            raise ValueError(f"setting {setting} served other models than {T0_SETTINGS[0]}")
        if entry["mode"] != first["mode"]:
            raise ValueError(f"setting {setting} searched in {entry['mode']!r} mode")
    return {
        "protocol": RELEASE_PROTOCOL_DOC,
        "protocol_commit": protocol_commit(settings, Path(RELEASE_PROTOCOL_DOC)),
        "note": "T0 thread sweep: one bench per serve_torch_threads setting, reranked "
        "/v1/search at concurrency 1; the choice is the release gate's (rule T0)",
        "path": T0_PATH,
        "mode": first["mode"],
        "n": T0_N,
        "warmup": T0_WARMUP,
        "offset": T0_OFFSET,
        "served": first["served"],
        "sweep": sweep,
    }


def write_sweep(settings: Settings, inputs: Mapping[str, Path], out: Path) -> dict[str, Any]:
    """`assemble_sweep` written to `out` (never overwritten)."""
    refuse_existing(out)
    stats = assemble_sweep(settings, inputs)
    write_json(out, stats)
    return stats
