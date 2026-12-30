"""Part 8 container evidence writers (bench --offset / --repeat / --out, parity --out,
assemble-sweep): their output fed through the real release-gate rules (D1, D2, T0, E2 links).
httpx.MockTransport fakes and tmp files only (no network, no models, no container)."""

import itertools
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.config import Settings
from paperpilot.evaluation.schema import EvalQuery
from paperpilot.release import gate, rules
from paperpilot.release.rules import Component, Doc, Target
from paperpilot.serving import bench, evidence, parity
from serving_fakes import make_settings
from test_serving_bench_parity import FakeAPI, models_body, ranking, ref_row, write_jsonl

D = "d" * 64
CHUNKS = "c" * 64
R2 = Target("r2", Component("base", "BAAI/bge-small-en-v1.5"), Component("ft-minilm", D))
QASPER = 868  # all val QASPER questions, as in the protocol
QUERIES = [
    EvalQuery(
        query_id=f"qasper:{i}",
        query=f"question {i}",
        positive_chunk_ids=[f"p{i}#0001"],
        answer=None,
        source="qasper",
        paper_id=f"p{i}",
        evidence=["e"],
    )
    for i in range(QASPER)
] + [
    EvalQuery(
        query_id="synthetic:0",
        query="synthetic question 0",
        positive_chunk_ids=["s0#0001"],
        answer=None,
        source="synthetic",
        paper_id="s0",
        evidence=["e"],
    )
]


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Relative data / metrics folders under tmp_path, so the parity reference is recorded as
    `data/rerank/val/base/ft-minilm.jsonl`, the path D1 looks for."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench.os, "getloadavg", lambda: (1.5, 1.25, 1.0))
    s = make_settings(
        tmp_path,
        data_dir=Path("data"),
        metrics_dir=Path("metrics"),
        protocol_commit="feedbee",
        serve_log_dir=None,
    )
    write_jsonl(s.eval_dir / "val.jsonl", [q.model_dump() for q in QUERIES])
    return s


def release_models(
    settings: Settings, threads: int | None = 4, threads_set: bool = True
) -> dict[str, Any]:
    """`/v1/models` of the release config in a container: CPU, Qdrant server, ft-minilm."""
    body = models_body(settings, qdrant="server", device="cpu", reranker=True)
    body["retriever"]["model_digest"] = "BAAI/bge-small-en-v1.5@unpinned"
    body["retriever"]["chunks_digest"] = CHUNKS
    body["reranker"]["digest"] = D
    body["reranker"]["candidates"] = 50
    body["torch_threads"] = threads
    body["torch_threads_set"] = threads_set
    body["release"] = {"id": "r1", "file_sha256": "e" * 64, "overrides": ["reranker"]}
    return body


def as_doc(path: Path) -> Doc:
    return Doc(str(path), "f" * 64, json.loads(path.read_text()))


def step_clock(step_s: float) -> Callable[[], float]:
    """A clock that moves `step_s` per call: each request then takes exactly `step_s`."""
    ticks = itertools.count()
    return lambda: next(ticks) * step_s


QASPER_TEXT = [q.query for q in QUERIES if q.source == "qasper"]


# ---------- bench --offset and the recorded load average ----------


@pytest.mark.parametrize(
    ("offset", "warmup", "n", "warm", "measured"),
    [(0, 20, 200, (0, 20), (20, 220)), (200, 20, 100, (200, 220), (220, 320))],
)
def test_bench_queries_offset(
    settings: Settings,
    offset: int,
    warmup: int,
    n: int,
    warm: tuple[int, int],
    measured: tuple[int, int],
) -> None:
    """D2: warm-up 1-20, measured 21-220; T0: warm-up 201-220, measured 221-320 (1-based)."""
    got_warm, got_measured = bench.bench_queries(settings, warmup, n, offset)
    assert got_warm == QASPER_TEXT[warm[0] : warm[1]]
    assert got_measured == QASPER_TEXT[measured[0] : measured[1]]
    with pytest.raises(ValueError, match="868 qasper"):
        bench.bench_queries(settings, warmup, QASPER, offset)


def test_bench_offset_sends_the_t0_questions_and_records_load(settings: Settings) -> None:
    api = FakeAPI(release_models(settings))
    stats = bench.run_bench(
        settings, "http://api", "search", n=100, concurrency=[1], profile="docker-cpu-t4",
        offset=200, log_mlflow=False, transport=httpx.MockTransport(api),
    )  # fmt: skip
    assert api.queries("/v1/search") == QASPER_TEXT[200:320]
    run = stats["runs"]["search"]
    assert (run["offset"], run["n"], run["warmup"]) == (200, 100, 20)
    assert "the first 200 skipped" in run["queries"]
    assert run["load_average"] == run["load_average_end"] == [1.5, 1.25, 1.0]
    assert stats["load_average"] == [1.5, 1.25, 1.0] and stats["measured_at"] == run["measured_at"]
    assert run["served"]["torch_threads"] == 4 and run["served"]["release"]["id"] == "r1"
    assert run["served"]["torch_threads_set"] is True  # recorded for T0's default entry


def test_bench_offset_zero_keeps_the_part7_text(settings: Settings) -> None:
    api = FakeAPI(release_models(settings))
    stats = bench.run_bench(
        settings, "http://api", "search", n=2, concurrency=[1], profile="p", log_mlflow=False,
        transport=httpx.MockTransport(api),
    )  # fmt: skip
    assert stats["runs"]["search"]["queries"] == "qasper val, file order; warm-up = the first 20"
    assert api.queries("/v1/search") == QASPER_TEXT[:22]


def test_load_average_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_load() -> tuple[float, float, float]:
        raise OSError("no load average")

    monkeypatch.setattr(bench.os, "getloadavg", no_load)
    assert bench.load_average() is None


def test_bench_out_writes_only_there_and_never_overwrites(settings: Settings) -> None:
    out = Path("scratch/bench-default.json")
    kwargs: dict[str, Any] = {"n": 2, "concurrency": [1], "profile": "docker-cpu-t", "out": out}
    api = FakeAPI(release_models(settings))
    stats = bench.run_bench(
        settings, "http://api", "search", log_mlflow=False, transport=httpx.MockTransport(api),
        **kwargs,
    )  # fmt: skip
    assert json.loads(out.read_text()) == stats
    assert not (settings.metrics_dir / "serving").exists()
    with pytest.raises(FileExistsError, match="not overwritten"):
        bench.run_bench(settings, "http://api", "search", log_mlflow=False, **kwargs)


# ---------- D2: bench --repeat ----------


def failing_once(models: dict[str, Any], fail_calls: set[int]) -> httpx.MockTransport:
    """A FakeAPI whose n-th /v1/search request (0-based, over all runs) answers 500."""
    api = FakeAPI(models)
    count = itertools.count()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/search" and next(count) in fail_calls:
            err = {"error": {"code": "internal_error", "message": "x", "request_id": "r"}}
            return httpx.Response(500, json=err)
        return api(request)

    return httpx.MockTransport(handler)


def repeat(settings: Settings, transport: httpx.BaseTransport, **kw: Any) -> dict[str, Any]:
    out = Path("metrics/release/r2/bench-docker-cpu-release.json")
    stats = evidence.run_bench_repeat(
        settings, "http://api", "search", 200, [1], "docker-cpu-release", out=out,
        log_mlflow=False, transport=transport, **kw,
    )  # fmt: skip
    assert json.loads(out.read_text()) == stats
    assert not bench.partial_path(out).exists()  # removed once the file is written
    return stats


def test_repeat_three_clean_runs_pass_d2(settings: Settings) -> None:
    stats = repeat(settings, failing_once(release_models(settings), set()), repeat=3, max_reruns=2)
    runs = stats["back_to_back"]
    assert len(runs) == 3 and stats["errored_runs"] == 0
    assert stats["protocol"] == "docs/parts/08-promotion-ci.md"
    assert all(r["load_average"] == [1.5, 1.25, 1.0] for r in runs)
    path = "metrics/release/r2/bench-docker-cpu-release.json"
    d2 = rules.check_d2(R2, as_doc(Path(path)))
    assert d2.status == "pass", d2.detail
    assert d2.value["reruns"] == 0 and len(d2.value["p95_ms"]) == 3
    # E2 sees the served reranker and chunks digests of every error-free run
    served = gate._served(R2, Doc("p"), as_doc(Path(path)))
    assert [label for label, _ in served] == ["D1", "D2 run 1", "D2 run 2", "D2 run 3"]
    assert {s["digests"]["reranker"] for _, s in served[1:]} == {D}
    assert {s["digests"]["chunks"] for _, s in served[1:]} == {CHUNKS}


def test_repeat_reruns_an_errored_run_and_keeps_it(settings: Settings) -> None:
    # call 20 is the first measured request of run 1 (after its 20 warm-up requests)
    stats = repeat(settings, failing_once(release_models(settings), {20}), repeat=3, max_reruns=2)
    runs = stats["back_to_back"]
    assert len(runs) == 4 and stats["errored_runs"] == 1
    assert runs[0]["runs"]["search"]["levels"]["1"]["errors"] == 1
    d2 = rules.check_d2(R2, as_doc(Path("metrics/release/r2/bench-docker-cpu-release.json")))
    assert d2.status == "pass", d2.detail
    assert d2.value["reruns"] == 1


def test_repeat_stops_after_too_many_errored_runs(settings: Settings) -> None:
    every_run = {20 + 220 * i for i in range(10)}
    stats = repeat(
        settings, failing_once(release_models(settings), every_run), repeat=3, max_reruns=2
    )
    assert len(stats["back_to_back"]) == 3 and stats["errored_runs"] == 3
    d2 = rules.check_d2(R2, as_doc(Path("metrics/release/r2/bench-docker-cpu-release.json")))
    assert d2.status == "fail"
    assert "3 runs with errors, at most 2 reruns allowed" in d2.detail


def test_repeat_refuses_other_concurrency_and_existing_out(settings: Settings) -> None:
    out = Path("x.json")
    with pytest.raises(ValueError, match="concurrency 1 only"):
        evidence.run_bench_repeat(
            settings, "http://api", "search", 2, [1, 4], "p", repeat=3, out=out
        )
    out.write_text("{}")
    with pytest.raises(FileExistsError):
        evidence.run_bench_repeat(settings, "http://api", "search", 2, [1], "p", repeat=3, out=out)


B2B = Path("metrics/release/r2/bench-docker-cpu-release.json")


def dying_measure(
    monkeypatch: pytest.MonkeyPatch, module: Any, after: int, exc: BaseException
) -> list[dict[str, Any]]:
    """`module.measure` runs `after` times, then raises `exc`; returns the partial files seen
    at the start of each call."""
    real = module.measure
    seen: list[dict[str, Any]] = []

    def measure(*args: Any, **kw: Any) -> Any:
        partial = bench.partial_path(B2B)
        seen.append(json.loads(partial.read_text()) if partial.exists() else {})
        if len(seen) > after:
            raise exc
        return real(*args, **kw)

    monkeypatch.setattr(module, "measure", measure)
    return seen


@pytest.mark.parametrize(
    ("exc", "reason"),
    [(KeyboardInterrupt(), "KeyboardInterrupt"), (RuntimeError("died"), "RuntimeError: died")],
)
def test_repeat_that_dies_partway_leaves_an_aborted_partial(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, exc: BaseException, reason: str
) -> None:
    real = evidence.measure
    seen = dying_measure(monkeypatch, evidence, 2, exc)
    with pytest.raises(type(exc)):
        repeat(settings, failing_once(release_models(settings), set()), repeat=3)
    assert not B2B.exists()
    # rewritten after each run: what the second and third runs found when they started
    assert [len(p["back_to_back"]) for p in seen] == [0, 1, 2]
    assert {p["status"] for p in seen} == {"running"}
    partial = json.loads(bench.partial_path(B2B).read_text())
    assert partial["status"] == "aborted" and partial["aborted"] == reason
    assert len(partial["back_to_back"]) == 2 and partial["errored_runs"] == 0
    assert partial["kind"] == "bench-repeat" and partial["out"] == str(B2B)
    # the next run is refused until the partial is deleted on purpose
    monkeypatch.setattr(evidence, "measure", real)
    with pytest.raises(FileExistsError, match=r"did not finish.*disclose"):
        repeat(settings, failing_once(release_models(settings), set()), repeat=3)
    bench.partial_path(B2B).unlink()
    assert len(repeat(settings, failing_once(release_models(settings), set()), repeat=1)[
        "back_to_back"
    ]) == 1  # fmt: skip


def test_single_bench_that_dies_leaves_an_aborted_partial(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    dying_measure(monkeypatch, bench, 0, RuntimeError("no service"))
    with pytest.raises(RuntimeError):
        bench.run_bench(settings, "http://api", "search", 2, [1], "docker-cpu-t", out=B2B)
    partial = json.loads(bench.partial_path(B2B).read_text())
    assert (partial["kind"], partial["status"]) == ("bench", "aborted")
    assert not B2B.exists()
    with pytest.raises(FileExistsError, match="did not finish"):
        bench.run_bench(settings, "http://api", "search", 2, [1], "docker-cpu-t", out=B2B)


def test_write_json_never_overwrites(tmp_path: Path) -> None:
    out = tmp_path / "x.json"
    bench.write_json(out, {"a": 1})
    with pytest.raises(FileExistsError):
        bench.write_json(out, {"a": 2})
    assert json.loads(out.read_text()) == {"a": 1}


def test_cli_repeat_needs_out() -> None:
    result = CliRunner().invoke(app, ["serve", "bench", "--profile", "p", "--repeat", "3"])
    assert result.exit_code == 2
    assert "need --out" in result.stdout


# ---------- T0: one bench per thread setting, assembled ----------

# setting -> (torch_threads the service reports, seconds per request)
T0_RUNS = {"default": (8, 0.9), "2": (2, 1.0), "4": (4, 0.93), "8": (8, 0.905)}


def t0_benches(settings: Settings, tmp: Path, **over: Any) -> dict[str, Path]:
    files = {}
    for setting, (threads, seconds) in T0_RUNS.items():
        out = tmp / f"bench-t{setting}.json"
        kwargs: dict[str, Any] = {"n": 100, "offset": 200} | over
        bench.run_bench(
            settings, "http://api", "search", concurrency=[1], profile="docker-cpu-threads",
            out=out, log_mlflow=False, clock=step_clock(seconds),
            transport=httpx.MockTransport(
                FakeAPI(release_models(settings, threads, threads_set=setting != "default"))
            ), **kwargs,
        )  # fmt: skip
        files[setting] = out
    return files


def test_assembled_sweep_is_read_by_t0(settings: Settings, tmp_path: Path) -> None:
    files = t0_benches(settings, tmp_path / "t0")
    out = Path("metrics/release/r2/diag-threads.json")
    stats = evidence.write_sweep(settings, files, out)
    assert json.loads(out.read_text()) == stats
    sweep = stats["sweep"]
    assert {s: e["threads"] for s, e in sweep.items()} == {"default": 8, "2": 2, "4": 4, "8": 8}
    assert sweep["4"]["latency_ms"]["p50"] == pytest.approx(930.0)
    assert (stats["n"], stats["warmup"], stats["offset"]) == (100, 20, 200)
    assert sweep["2"]["source_sha256"] and sweep["2"]["load_average"] == [1.5, 1.25, 1.0]
    t0 = rules.check_t0(as_doc(out))
    assert (t0.status, t0.value) == ("pass", "4")  # 930 within 5% of 900, fewer threads


@pytest.mark.parametrize("reported", [True, None])
def test_sweep_default_must_report_threads_not_set(
    settings: Settings, tmp_path: Path, reported: bool | None
) -> None:
    files = t0_benches(settings, tmp_path)

    def report(data: dict[str, Any]) -> None:
        search_run(data)["served"]["torch_threads_set"] = reported

    rewrite(files["default"], report)
    with pytest.raises(ValueError, match="torch_threads_set=false, got " + repr(reported)):
        evidence.assemble_sweep(settings, files)


def test_t0_accepts_a_sweep_without_torch_threads_set(settings: Settings, tmp_path: Path) -> None:
    """The committed r2 sweep predates `torch_threads_set`: the gate must not require it."""
    stats = evidence.assemble_sweep(settings, t0_benches(settings, tmp_path))
    for served in (stats["served"], *(e["served"] for e in stats["sweep"].values())):
        served.pop("torch_threads_set", None)
    out = tmp_path / "diag-threads.json"
    out.write_text(json.dumps(stats))
    t0 = rules.check_t0(as_doc(out))
    assert (t0.status, t0.value) == ("pass", "4")


def test_sweep_refuses_a_wrong_thread_count(settings: Settings, tmp_path: Path) -> None:
    files = t0_benches(settings, tmp_path)
    files["2"], files["4"] = files["4"], files["2"]
    with pytest.raises(ValueError, match="torch_threads=4, the setting is 2"):
        evidence.assemble_sweep(settings, files)


def test_sweep_refuses_other_questions_and_missing_settings(
    settings: Settings, tmp_path: Path
) -> None:
    files = t0_benches(settings, tmp_path, offset=0)
    with pytest.raises(ValueError, match="offset=0, T0 needs 200"):
        evidence.assemble_sweep(settings, files)
    del files["8"]
    with pytest.raises(ValueError, match="one bench file per setting"):
        evidence.assemble_sweep(settings, files)


def rewrite(path: Path, fn: Callable[[dict[str, Any]], Any]) -> None:
    data = json.loads(path.read_text())
    fn(data)
    path.write_text(json.dumps(data))


def search_run(data: dict[str, Any]) -> dict[str, Any]:
    run: dict[str, Any] = data["runs"]["search"]
    return run


def test_sweep_ignores_the_ollama_digest(settings: Settings, tmp_path: Path) -> None:
    files = t0_benches(settings, tmp_path)
    rewrite(files["8"], lambda d: search_run(d)["served"]["digests"].update(ollama="sha256:x"))
    assert evidence.assemble_sweep(settings, files)["sweep"]["8"]["threads"] == 8


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        (
            lambda d: search_run(d)["served"]["digests"].update(reranker="0" * 64),
            "setting 8 served other models",
        ),
        (lambda d: search_run(d)["served"].update(llm="other"), "setting 8 served other models"),
        (lambda d: search_run(d).update(mode="hybrid"), "setting 8 searched in 'hybrid' mode"),
        (
            lambda d: search_run(d)["levels"]["1"].update(errors=2),
            r"\(8\): 2 failed requests",
        ),
        (lambda d: d.update(profile="native-cpu-server"), r"is not a docker-\* \(container\) run"),
        (lambda d: search_run(d).update(concurrency=[1, 4]), "one concurrency-1 level"),
        (lambda d: search_run(d)["levels"].pop("1"), "one concurrency-1 level"),
    ],
)
def test_sweep_refusals(settings: Settings, tmp_path: Path, change: Any, needle: str) -> None:
    files = t0_benches(settings, tmp_path)
    rewrite(files["8"], change)
    with pytest.raises(ValueError, match=needle):
        evidence.assemble_sweep(settings, files)


def test_cli_assemble_sweep(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = t0_benches(settings, tmp_path)
    monkeypatch.setattr("paperpilot.serving.cli.get_settings", lambda: settings)
    args = ["serve", "assemble-sweep", *(f"{s}={p}" for s, p in files.items())]
    result = CliRunner().invoke(app, [*args, "--out", "diag.json"])
    assert result.exit_code == 0, result.output
    assert json.loads(Path("diag.json").read_text())["sweep"]["4"]["threads"] == 4
    bad = CliRunner().invoke(app, ["serve", "assemble-sweep", "default", "--out", "y.json"])
    assert bad.exit_code == 2


# ---------- D1: parity --out ----------


def test_parity_out_is_read_by_d1(settings: Settings) -> None:
    rows = [ref_row(q, ranking(q)) for q in QUERIES]
    write_jsonl(settings.rerank_dir / "val" / "base" / "ft-minilm.jsonl", rows)
    rankings = {q.query: ranking(q) for q in QUERIES}
    for q in QUERIES[:20]:  # 20 of 868 differ: 97.7% >= 97%, recall unchanged
        rankings[q.query] = [*ranking(q)[:4], "other#0000", *ranking(q)[5:]]
    api = FakeAPI(release_models(settings), rankings=rankings)
    out = Path("metrics/release/r2/parity-docker-cpu-release.json")
    stats = parity.run_parity(
        settings, "http://api", "docker-cpu-release", out=out, log_mlflow=False,
        transport=httpx.MockTransport(api),
    )  # fmt: skip
    assert json.loads(out.read_text()) == stats
    assert not (settings.metrics_dir / "serving").exists()
    p3 = stats["checks"]["P3"]
    assert p3["reference"] == "data/rerank/val/base/ft-minilm.jsonl"
    assert p3["served"]["torch_threads"] == 4 and p3["served"]["app_git_commit"] == "abc123"
    d1 = rules.check_d1(R2, as_doc(out))
    assert d1.status == "pass", d1.detail
    assert d1.value == {"queries": 868, "match_rate": 0.977, "abs_recall_diff": 0.0}
    served = gate._served(R2, as_doc(out), Doc("p"))
    assert served[0][1]["digests"]["reranker"] == D
    assert not bench.partial_path(out).exists()
    with pytest.raises(FileExistsError):
        parity.run_parity(settings, "http://api", "docker-cpu-release", out=out)


def test_parity_that_dies_leaves_an_aborted_partial(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [ref_row(q, ranking(q)) for q in QUERIES]
    write_jsonl(settings.rerank_dir / "val" / "base" / "ft-minilm.jsonl", rows)

    def interrupted(*args: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(parity, "search_all", interrupted)
    out = Path("metrics/release/r2/parity-docker-cpu-release.json")
    transport = httpx.MockTransport(FakeAPI(release_models(settings)))
    with pytest.raises(KeyboardInterrupt):
        parity.run_parity(
            settings, "http://api", "docker-cpu-release", out=out, log_mlflow=False,
            transport=transport,
        )  # fmt: skip
    partial = json.loads(bench.partial_path(out).read_text())
    assert (partial["kind"], partial["status"], partial["aborted"]) == (
        "parity",
        "aborted",
        "KeyboardInterrupt",
    )
    assert not out.exists()
    with pytest.raises(FileExistsError, match="did not finish"):
        parity.run_parity(settings, "http://api", "docker-cpu-release", out=out)


def test_repeat_logs_one_mlflow_run(settings: Settings, tmp_path: Path) -> None:
    import mlflow

    logged = settings.model_copy(
        update={"mlflow_tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}"}
    )
    evidence.run_bench_repeat(
        logged, "http://api", "search", 2, [1], "docker-cpu-release", repeat=2,
        out=Path("b2b.json"), transport=httpx.MockTransport(FakeAPI(release_models(settings))),
    )  # fmt: skip
    mlflow.set_tracking_uri(logged.mlflow_tracking_uri)
    runs = mlflow.search_runs(experiment_names=["serving"], output_format="list")
    assert len(runs) == 1
    data = runs[0].data
    assert (data.params["repeat"], data.params["torch_threads"]) == ("2", "4")
    assert "run_2.levels.1.latency_ms.p95" in data.metrics
    assert data.metrics["errored_runs"] == 0.0
