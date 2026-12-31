"""Latency benchmark of a running API (Part 7, thresholds L1-L5 in docs/parts/07-serving.md).

`run_bench` sends QASPER val queries (as stored in `data/eval/val.jsonl`, read only through
`evaluation.pipeline.read_eval_split`) to `/v1/search`, `/v1/ask` or `/v1/ask/stream` with httpx
from a thread pool, one pass per concurrency level:

- the first `warmup` queries (20) are sent once, untimed, and never measured;
- the next `n` queries are timed at every level (client-side wall time per request);
- latency stats are Part 6's (`reranking.evaluate.latency_stats`: p50 = median, p95 = nearest
  rank) in milliseconds over the successful requests; requests/s = successes / wall time;
- for `stream`, time to first token (the first `token` event) and total time are timed apart.

Results go to `metrics/serving/bench-<profile>.json` (one entry per endpoint, merged with the
profile's earlier runs of other endpoints that served the same models) with the protocol commit,
the served model digests from `/v1/models` and the L1-L5 statuses, and to MLflow (`serving`).
Part 8 additions: `offset` skips queries before the warm-up (T0 measures questions 221-320),
every run records its `load_average` (1/5/15 min, at its start and end), and `out` writes the
run alone to an explicit path (release evidence; `serving.evidence` repeats and assembles runs).
An `out` file is never overwritten, and while it is being measured `<out>.partial` records the
run (status, and for repeats the runs so far); it is removed only once `out` is written, so an
interrupted measurement leaves it behind and the next run with that `out` is refused.
Also holds what `parity` shares: the protocol commit, the served-model summary, profile names,
the metrics writer and MLflow logging.
"""

import json
import logging
import os
import re
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import (
    _write_metrics,
    flatten_metrics,
    mlflow_run,
    read_eval_split,
)
from paperpilot.release.schema import atomic_write_text
from paperpilot.reranking.evaluate import latency_stats
from paperpilot.serving.smoke import error_code, iter_sse, make_client

log = logging.getLogger(__name__)

Endpoint = Literal["search", "ask", "stream"]
ENDPOINTS: dict[str, str] = {
    "search": "/v1/search",
    "ask": "/v1/ask",
    "stream": "/v1/ask/stream",
}
EXPERIMENT = "serving"
PROTOCOL_DOC = Path("docs/parts/07-serving.md")
METRICS_SUBDIR = "serving"
WARMUP = 20
BENCH_SOURCE = "qasper"
PROFILE_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
KNOWN_PROFILES = (
    "native-mps-embedded",
    "native-mps-server",
    "native-cpu-server",
    "docker-cpu-server",
)

PASS, FAIL, REPORT = "pass", "fail", "report-only"
L1_P95_MS = 100.0
L2_P95_MPS_MS = 350.0
L2_CPU_FLAG_MS = 1000.0  # Part 6's 1.0 s reranker limit, measured on MPS
L3_TTFT_P95_MS = 2500.0
L1_N, L3_N = 200, 50
L5_CONCURRENCY = 4
_EPS = 1e-9


# ---------- shared with parity ----------


def check_profile(profile: str) -> str:
    """The profile (e.g. `native-mps-server`) if it is a lowercase slug, else ValueError."""
    if not PROFILE_RE.fullmatch(profile):
        raise ValueError(
            f"profile {profile!r} must be a lowercase slug such as {', '.join(KNOWN_PROFILES)}"
        )
    return profile


def metrics_name(kind: Literal["bench", "parity"], profile: str) -> str:
    """`serving/<kind>-<profile>` (under `metrics/`)."""
    return f"{METRICS_SUBDIR}/{kind}-{check_profile(profile)}"


def metrics_path(settings: Settings, kind: Literal["bench", "parity"], profile: str) -> Path:
    return settings.metrics_dir / f"{metrics_name(kind, profile)}.json"


def protocol_commit(settings: Settings, doc: Path = PROTOCOL_DOC) -> str | None:
    """settings.protocol_commit (PAPERPILOT_PROTOCOL_COMMIT), else the commit that ADDED the
    protocol doc (`git log --diff-filter=A`; later edits do not move it); None if not found."""
    if settings.protocol_commit:
        return settings.protocol_commit
    try:
        out = subprocess.run(
            ["git", "log", "--diff-filter=A", "--format=%H", "--", str(doc)],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commits = out.stdout.split()
    return commits[-1] if commits else None  # the oldest add, if the file was re-added


def require_protocol_commit(settings: Settings) -> str:
    commit = protocol_commit(settings)
    if commit is None:
        raise ValueError(
            f"{PROTOCOL_DOC} is not committed: the protocol is committed before any parity or "
            "latency run (or set PAPERPILOT_PROTOCOL_COMMIT)"
        )
    return commit


def served_models(models: dict[str, Any]) -> dict[str, Any]:
    """A flat summary of a `/v1/models` body: what served the run, with its digests."""
    retriever = models.get("retriever") or {}
    reranker = models.get("reranker") or {}
    llm = models.get("llm") or {}
    search = models.get("search") or {}
    app = models.get("app") or {}
    return {
        "device": models.get("device"),
        "retriever": retriever.get("name"),
        "retriever_label": retriever.get("label"),
        "qdrant": retriever.get("qdrant"),
        "reranker": reranker.get("name"),
        "reranker_label": reranker.get("label"),
        "reranker_candidates": reranker.get("candidates"),
        "llm": llm.get("model"),
        "default_mode": search.get("default_mode"),
        "app_version": app.get("version"),
        "app_git_commit": app.get("git_commit"),
        "startup_s": app.get("startup_s") or {},
        "torch_threads": models.get("torch_threads"),  # Part 8: None if not reported
        "torch_threads_set": models.get("torch_threads_set"),  # Part 8: None if not reported
        "release": models.get("release"),  # Part 8: {id, file_sha256, overrides} or None
        "digests": {
            "embedder": retriever.get("model_digest"),
            "embedder_weights": retriever.get("weights_sha256"),
            "chunks": retriever.get("chunks_digest"),
            "reranker": reranker.get("digest"),
            "ollama": llm.get("ollama_digest"),
        },
    }


def fetch_models(client: httpx.Client) -> dict[str, Any]:
    response = client.get("/v1/models")
    if response.status_code != 200:
        raise RuntimeError(
            f"GET /v1/models answered {response.status_code} ({error_code(response)}): "
            "is the service ready?"
        )
    body: dict[str, Any] = response.json()
    return body


def log_to_mlflow(
    settings: Settings,
    run_name: str,
    params: dict[str, Any],
    served: dict[str, Any],
    commit: str,
    metrics: dict[str, Any],
    artifact: Path,
) -> None:
    """One run in the `serving` experiment: params, digest tags, metrics, the JSON file."""
    with mlflow_run(settings, EXPERIMENT, run_name) as mlflow:
        mlflow.log_params({k: "none" if v is None else v for k, v in params.items()})
        mlflow.set_tag("protocol_commit", commit)
        for key, digest in served["digests"].items():
            if digest:
                mlflow.set_tag(f"{key}_digest", digest)
        mlflow.log_metrics(flatten_metrics(metrics))
        mlflow.log_artifact(str(artifact))


def read_previous(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        previous: dict[str, Any] = json.loads(path.read_text())
    except ValueError:
        log.warning("%s is not valid JSON; it is replaced", path)
        return {}
    return previous


def same_models(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True if two served-model summaries name the same models, digests, device and Qdrant."""
    keys = ("device", "retriever", "qdrant", "reranker", "llm", "digests")
    return all(a.get(k) == b.get(k) for k in keys)


# ---------- timing ----------


@dataclass
class Sample:
    """One timed request: `ok` with seconds, or an error code."""

    ok: bool
    seconds: float
    first_token_s: float | None = None
    code: str | None = None
    cached: bool = False


def time_to_ready(
    client: httpx.Client,
    timeout_s: float = 600.0,
    interval_s: float = 0.25,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> float:
    """Seconds until `GET /ready` answers 200 (connection errors and 503 are retried);
    TimeoutError after `timeout_s`. Start it right after starting the service (L4)."""
    start = clock()
    while True:
        try:
            if client.get("/ready").status_code == 200:
                return round(clock() - start, 3)
        except httpx.HTTPError:
            pass
        if clock() - start >= timeout_s:
            raise TimeoutError(f"/ready did not answer 200 within {timeout_s} s")
        sleep(interval_s)


def _request(
    client: httpx.Client,
    endpoint: Endpoint,
    body: dict[str, Any],
    clock: Callable[[], float],
) -> Sample:
    path = ENDPOINTS[endpoint]
    start = clock()
    try:
        if endpoint != "stream":
            response = client.post(path, json=body)
            seconds = clock() - start
            if response.status_code != 200:
                return Sample(False, seconds, code=error_code(response))
            cached = bool(endpoint == "ask" and response.json().get("cached"))
            return Sample(True, seconds, cached=cached)
        first: float | None = None
        cached = False
        with client.stream("POST", path, json=body) as response:
            if response.status_code != 200:
                response.read()
                return Sample(False, clock() - start, code=error_code(response))
            for event, data in iter_sse(response.iter_lines()):
                if event == "token" and first is None:
                    first = clock() - start
                elif event == "error":
                    return Sample(False, clock() - start, first, _event_code(data))
                elif event == "answer":
                    cached = bool(json.loads(data).get("response", {}).get("cached"))
        return Sample(True, clock() - start, first, cached=cached)
    except httpx.HTTPError as e:
        return Sample(False, clock() - start, code=type(e).__name__)


def _event_code(data: str) -> str:
    try:
        return str(json.loads(data)["error"]["code"])
    except (ValueError, KeyError, TypeError):
        return "error_event"


def level_stats(samples: Sequence[Sample], wall_s: float, endpoint: Endpoint) -> dict[str, Any]:
    """Stats of one concurrency level; latencies in ms over the successful requests."""
    ok = [s for s in samples if s.ok]
    errors: dict[str, int] = {}
    for s in samples:
        if not s.ok:
            code = s.code or "unknown"
            errors[code] = errors.get(code, 0) + 1
    stats: dict[str, Any] = {
        "requests": len(samples),
        "ok": len(ok),
        "errors": len(samples) - len(ok),
        "error_codes": errors,
        "wall_s": round(wall_s, 3),
        "requests_per_s": round(len(ok) / wall_s, 3) if wall_s > 0 else None,
        "latency_ms": latency_stats([s.seconds * 1000 for s in ok]),
    }
    if endpoint != "search":
        stats["cached"] = sum(s.cached for s in ok)
    if endpoint == "stream":
        firsts = [s.first_token_s * 1000 for s in ok if s.first_token_s is not None]
        stats["first_token_ms"] = latency_stats(firsts)
        stats["no_token"] = len(ok) - len(firsts)
    return stats


def run_level(
    client: httpx.Client,
    endpoint: Endpoint,
    bodies: Sequence[dict[str, Any]],
    concurrency: int,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    start = clock()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        samples = list(pool.map(lambda b: _request(client, endpoint, b, clock), bodies))
    return level_stats(samples, clock() - start, endpoint)


# ---------- thresholds ----------


def _entry(
    tid: str,
    measure: str,
    value: float | None,
    limit: float | None,
    status: str,
    note: str = "",
    **extra: Any,
) -> dict[str, Any]:
    return {
        "id": tid,
        "measure": measure,
        "value": value,
        "limit": limit,
        "status": status,
        "note": note,
        **extra,
    }


def _gate(value: float | None, limit: float, errors: int) -> str:
    if value is None or errors:
        return FAIL
    return PASS if value <= limit + _EPS else FAIL


def bench_thresholds(
    endpoint: Endpoint,
    levels: dict[str, dict[str, Any]],
    served: dict[str, Any],
    mode: str | None,
    n: int,
) -> list[dict[str, Any]]:
    """The L1/L2/L3/L5 entries that apply to one endpoint's run (keys of `levels` are the
    concurrency levels as strings). Errors at a gated level fail it."""
    out: list[dict[str, Any]] = []
    mode = mode or served.get("default_mode")
    reranked = served.get("reranker") is not None
    device = served.get("device")
    one = levels.get("1")
    if endpoint == "search" and one is not None:
        p95 = one["latency_ms"]["p95"]
        if not reranked:
            if served.get("qdrant") == "server" and mode == "dense":
                status, note = _gate(p95, L1_P95_MS, one["errors"]), ""
            else:
                status = REPORT
                note = f"{served.get('qdrant')} Qdrant, {mode}: reported alongside L1"
            out.append(
                _entry(
                    "L1", "search p95 ms, dense, no rerank, c=1", p95, L1_P95_MS, status, note,
                    n=n, protocol_n=L1_N,
                )
            )  # fmt: skip
        else:
            flagged = None
            if device == "mps":
                status, note = _gate(p95, L2_P95_MPS_MS, one["errors"]), ""
            else:
                status = REPORT
                flagged = p95 is not None and p95 > L2_CPU_FLAG_MS
                note = f"device {device}: reported; flagged if p95 > {L2_CPU_FLAG_MS:.0f} ms"
            out.append(
                _entry(
                    "L2", f"search p95 ms with reranker {served.get('reranker')}, c=1", p95,
                    L2_P95_MPS_MS, status, note, flagged=flagged, n=n,
                )
            )  # fmt: skip
    if endpoint == "search" and (four := levels.get(str(L5_CONCURRENCY))) is not None:
        out.append(
            _entry(
                "L5", f"search requests/s and p95 ms, c={L5_CONCURRENCY}",
                four["requests_per_s"], None, REPORT, p95_ms=four["latency_ms"]["p95"], n=n,
            )
        )  # fmt: skip
    if endpoint == "stream" and one is not None:
        ttft = one["first_token_ms"]["p95"]
        llm = str(served.get("llm") or "")
        if llm.startswith("ollama"):
            status, note = _gate(ttft, L3_TTFT_P95_MS, one["errors"]), ""
        else:
            status, note = REPORT, f"LLM {llm} is not a local Ollama: reported only"
        if one.get("cached"):
            note = (note + "; " if note else "") + f"{one['cached']} answers came from the cache"
        out.append(
            _entry(
                "L3", "stream time-to-first-token p95 ms, c=1", ttft, L3_TTFT_P95_MS, status,
                note, total_p95_ms=one["latency_ms"]["p95"], n=n, protocol_n=L3_N,
            )
        )  # fmt: skip
    return out


def ready_threshold(time_to_ready_s: float | None, served: dict[str, Any]) -> dict[str, Any]:
    """L4 (reported): the client-measured time to ready if measured, else the service's own
    startup seconds from `/v1/models`."""
    startup = served.get("startup_s") or {}
    server_s = round(sum(float(v) for v in startup.values()), 3) if startup else None
    if time_to_ready_s is not None:
        return _entry(
            "L4", "time to ready s (client, polling /ready)", time_to_ready_s, None, REPORT,
            server_startup_s=server_s,
        )  # fmt: skip
    return _entry(
        "L4", "time to ready s (service startup steps)", server_s, None, REPORT,
        "not polled: sum of /v1/models app.startup_s", server_startup_s=server_s,
    )  # fmt: skip


# ---------- the benchmark ----------


def bench_queries(
    settings: Settings, warmup: int, n: int, offset: int = 0
) -> tuple[list[str], list[str]]:
    """(warm-up queries, measured queries) from the QASPER val queries, in file order: the
    `offset` first are skipped, the next `warmup` warm up, the next `n` are measured. In the
    protocols' 1-based numbering: warm-up = questions offset+1 .. offset+warmup, measured =
    offset+warmup+1 .. offset+warmup+n (offset 0, warmup 20, n 200: 1-20 and 21-220)."""
    if offset < 0:
        raise ValueError("offset must be >= 0")
    queries = [q.query for q in read_eval_split(settings, "val") if q.source == BENCH_SOURCE]
    if len(queries) < offset + warmup + n:
        raise ValueError(
            f"{offset} skipped + {warmup} warm-up + {n} measured queries needed, the val split "
            f"has only {len(queries)} {BENCH_SOURCE} queries"
        )
    start = offset + warmup
    return queries[offset:start], queries[start : start + n]


def query_range(offset: int, warmup: int) -> str:
    """How the measured queries were chosen (the Part 7 text when offset is 0)."""
    text = f"{BENCH_SOURCE} val, file order; warm-up = the first {warmup}"
    if offset:
        text = (
            f"{BENCH_SOURCE} val, file order; the first {offset} skipped, warm-up = the next "
            f"{warmup}"
        )
    return text


def load_average() -> list[float] | None:
    """The 1, 5 and 15 minute load averages of the machine running the client; None where
    the OS has none (Windows)."""
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def write_json(path: Path, stats: dict[str, Any]) -> Path:
    """Write `stats` to an explicit `--out` path (folders created); an existing file is never
    overwritten (exclusive creation, FileExistsError)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(stats, indent=2) + "\n")
    return path


def partial_path(out: Path) -> Path:
    """`<out>.partial`: the marker of a measurement writing `out` that has not finished."""
    return out.with_name(out.name + ".partial")


def refuse_existing(out: Path | None) -> None:
    """An `--out` file is evidence: never overwrite one (delete it first on purpose), and never
    start over an interrupted measurement (`<out>.partial`) without a deliberate deletion."""
    if out is None:
        return
    partial = partial_path(out)
    if partial.exists():
        raise FileExistsError(
            f"{partial} exists: an earlier measurement writing {out} did not finish. Read it, "
            "delete it deliberately, and disclose the deletion and the reason in the results"
        )
    if out.exists():
        raise FileExistsError(f"{out} exists: an --out file is not overwritten; remove it first")


@dataclass
class Partial:
    """The `<out>.partial` record of a running measurement (rewritten atomically on update)."""

    path: Path
    state: dict[str, Any] = field(default_factory=dict)

    def update(self, **fields: Any) -> None:
        self.state.update(fields)
        atomic_write_text(self.path, json.dumps(self.state, indent=2) + "\n")


@contextmanager
def partial_marker(out: Path | None, kind: str, profile: str) -> Iterator[Partial | None]:
    """While the body measures and writes `out`: `<out>.partial` with `status` "running"; on
    any exception (KeyboardInterrupt included) `status` "aborted" and `aborted` "<reason>",
    left in place, and the exception re-raised; removed once the body has returned (it writes
    `out` last).
    `out` None (the metrics/ files): no marker."""
    if out is None:
        yield None
        return
    marker = Partial(partial_path(out))
    marker.update(
        kind=kind,
        profile=profile,
        out=str(out),
        status="running",
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    try:
        yield marker
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        marker.update(status="aborted", aborted=reason)
        raise
    marker.path.unlink()


def measure(
    settings: Settings,
    url: str,
    endpoint: Endpoint,
    n: int,
    concurrency: Sequence[int],
    *,
    mode: str | None = None,
    warmup: int = WARMUP,
    offset: int = 0,
    ready_timeout_s: float | None = None,
    transport: httpx.BaseTransport | None = None,
    clock: Callable[[], float] = time.perf_counter,
    profile: str = "run",
) -> tuple[dict[str, Any], float | None]:
    """One measurement of `endpoint` (warm-up, then every concurrency level): (the run entry
    of the bench JSON, the time to ready if polled). Nothing is written. Requests carry the
    ids `bench-<profile>-<nonce>-<n>`."""
    if endpoint not in ENDPOINTS:
        raise ValueError(f"unknown endpoint {endpoint!r}; one of {', '.join(ENDPOINTS)}")
    levels_in = sorted(set(concurrency))
    if not levels_in or levels_in[0] < 1 or n < 1 or warmup < 0:
        raise ValueError("n and every concurrency level must be >= 1, warmup >= 0")
    warm, measured = bench_queries(settings, warmup, n, offset)

    def body(query: str) -> dict[str, Any]:
        return {"query": query} | ({"mode": mode} if mode else {})

    with make_client(settings, url, transport, request_ids=profile) as client:
        ready_s = time_to_ready(client, ready_timeout_s) if ready_timeout_s is not None else None
        served = served_models(fetch_models(client))
        load_start = load_average()
        for query in warm:  # untimed; failures here surface in the measured levels
            _request(client, endpoint, body(query), clock)
        levels = {
            str(c): run_level(client, endpoint, [body(q) for q in measured], c, clock)
            for c in levels_in
        }
        load_end = load_average()

    run = {
        "endpoint": endpoint,
        "path": ENDPOINTS[endpoint],
        "mode": mode or served.get("default_mode"),
        "n": n,
        "warmup": warmup,
        "offset": offset,
        "queries": query_range(offset, warmup),
        "concurrency": levels_in,
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "load_average": load_start,  # 1/5/15 min, before the warm-up
        "load_average_end": load_end,  # 1/5/15 min, after the last level
        "served": served,
        "levels": levels,
        "thresholds": bench_thresholds(endpoint, levels, served, mode, n),
    }
    return run, ready_s


def bench_stats(
    profile: str,
    commit: str,
    run: dict[str, Any],
    ready_s: float | None,
    previous: dict[str, Any],
) -> dict[str, Any]:
    """The bench JSON of a profile: `run` merged with the `previous` file's runs of other
    endpoints that served the same models. `measured_at` and `load_average` at the top are
    the ones of `run` (the run just made)."""
    endpoint, served = run["endpoint"], run["served"]
    runs = {
        name: r
        for name, r in (previous.get("runs") or {}).items()
        if name != endpoint and same_models(r.get("served", {}), served)
    }
    dropped = set(previous.get("runs") or {}) - set(runs) - {endpoint}
    if dropped:
        log.warning("dropped earlier runs %s of %s: other models served them", dropped, profile)
    runs[endpoint] = run
    previous_ready = previous.get("time_to_ready_s") if not dropped else None
    ready_value = ready_s if ready_s is not None else previous_ready
    return {
        "profile": profile,
        "protocol_commit": commit,
        "protocol": str(PROTOCOL_DOC),
        "note": "val queries only; latency in ms (client wall time), p95 = nearest rank",
        "served": served,
        "time_to_ready_s": ready_value,
        "measured_at": run["measured_at"],
        "load_average": run["load_average"],
        "load_average_end": run["load_average_end"],
        "runs": runs,
        "thresholds": [t for r in runs.values() for t in r["thresholds"]]
        + [ready_threshold(ready_value, served)],
    }


def bench_params(profile: str, run: dict[str, Any]) -> dict[str, Any]:
    """MLflow params of a bench run."""
    served = run["served"]
    return {
        "profile": profile,
        "endpoint": run["endpoint"],
        "mode": run["mode"],
        "n": run["n"],
        "warmup": run["warmup"],
        "offset": run["offset"],
        "concurrency": ",".join(map(str, run["concurrency"])),
        "device": served["device"],
        "retriever": served["retriever"],
        "reranker": served["reranker"],
        "llm": served["llm"],
        "qdrant": served["qdrant"],
        "torch_threads": served.get("torch_threads"),
    }


def run_bench(
    settings: Settings,
    url: str,
    endpoint: Endpoint,
    n: int,
    concurrency: Sequence[int],
    profile: str,
    *,
    mode: str | None = None,
    warmup: int = WARMUP,
    offset: int = 0,
    out: Path | None = None,
    ready_timeout_s: float | None = None,
    log_mlflow: bool = True,
    transport: httpx.BaseTransport | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Benchmark `endpoint` of the API at `url` at each concurrency level; write
    `metrics/serving/bench-<profile>.json` (merged with the profile's other endpoints), or
    only this run to `out` (never overwritten), log to MLflow and return the file's stats.

    `mode` (None: the service default) is sent with every request; `offset` queries are
    skipped before the warm-up (see `bench_queries`); `ready_timeout_s` first polls /ready and
    records the time to ready (L4)."""
    check_profile(profile)
    refuse_existing(out)
    commit = require_protocol_commit(settings)
    with partial_marker(out, "bench", profile):
        run, ready_s = measure(
            settings, url, endpoint, n, concurrency, mode=mode, warmup=warmup, offset=offset,
            ready_timeout_s=ready_timeout_s, transport=transport, clock=clock, profile=profile,
        )  # fmt: skip
        if out is None:
            previous = read_previous(metrics_path(settings, "bench", profile))
            stats = bench_stats(profile, commit, run, ready_s, previous)
            written = _write_metrics(settings, metrics_name("bench", profile), stats)
        else:
            stats = bench_stats(profile, commit, run, ready_s, {})
            written = write_json(out, stats)
    if log_mlflow:
        log_to_mlflow(
            settings,
            f"bench-{profile}-{endpoint}",
            bench_params(profile, run),
            run["served"],
            commit,
            {"levels": run["levels"], "time_to_ready_s": ready_s},
            written,
        )
    return stats
