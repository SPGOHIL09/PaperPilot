"""Bench, parity and smoke of the HTTP API (Part 7): httpx.MockTransport fakes and the real app
through Starlette's test transport; tmp files only (no network, no models, no real data)."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from paperpilot.config import Settings
from paperpilot.evaluation.schema import EvalQuery
from paperpilot.reranking.evaluate import latency_stats
from paperpilot.serving import bench, parity, smoke
from paperpilot.serving.app import create_app
from paperpilot.serving.bench import FAIL, PASS, REPORT
from paperpilot.serving.schemas import AskResponse, ModelsUsed, Passage, SearchResponse, Timings
from serving_fakes import FakeReranker, FakeStreamLLM, make_info, make_service, make_settings

# ---------- fixtures ----------

QUERIES = [
    EvalQuery(
        query_id=f"qasper:{i}",
        query=f'question {i} (paper: "Paper {i}")',
        positive_chunk_ids=[f"p{i}#0001"],
        answer=None,
        source="qasper",
        paper_id=f"p{i}",
        evidence=["e"],
    )
    for i in range(6)
] + [
    EvalQuery(
        query_id=f"synthetic:{i}",
        query=f"synthetic question {i}",
        positive_chunk_ids=[f"s{i}#0000"],
        answer=None,
        source="synthetic",
        paper_id=f"s{i}",
        evidence=["e"],
    )
    for i in range(2)
]


def ranking(q: EvalQuery) -> list[str]:
    """A reference top-10 with the positive at rank 2 (recall@5 = 1)."""
    pid = q.paper_id
    return [f"{pid}#0000", *q.positive_chunk_ids, *(f"{pid}#{n:04d}" for n in range(2, 10))]


def ref_row(q: EvalQuery, ranked: list[str]) -> dict[str, Any]:
    hit = float(any(c in q.positive_chunk_ids for c in ranked[:5]))
    return {
        "query_id": q.query_id,
        "source": q.source,
        "paper_id": q.paper_id,
        "modes": {"dense": {"ranked": ranked, "scores": {"recall@5": hit}}},
    }


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = make_settings(
        tmp_path,
        metrics_dir=tmp_path / "metrics",
        protocol_commit="feedbee",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        serve_log_dir=None,
    )
    write_jsonl(s.eval_dir / "val.jsonl", [q.model_dump() for q in QUERIES])
    return s


def models_body(
    settings: Settings, *, qdrant: str = "embedded", device: str = "mps", reranker: bool = False
) -> dict[str, Any]:
    body = make_info(settings, reranker=reranker).model_dump(mode="json")
    body["retriever"]["qdrant"] = qdrant
    body["retriever"]["model_digest"] = "sha256:embedder"
    body["device"] = device
    body["app"]["startup_s"] = {"load": 1.5, "guards": 0.5}
    return body


def sse(events: Sequence[tuple[str, Any]]) -> bytes:
    text = ": keep-alive\n\n"
    for name, data in events:
        text += f"event: {name}\ndata: {json.dumps(data)}\n\n"
    return text.encode()


def passage(n: int, chunk_id: str) -> Passage:
    pid = chunk_id.split("#")[0]
    return Passage(
        n=n, chunk_id=chunk_id, paper_id=pid, title="T", section="S", text="t", score=0.9,
        score_kind="cosine", stage1_rank=n, url=f"https://arxiv.org/abs/{pid}",
    )  # fmt: skip


def search_body(query: str, ids: Sequence[str]) -> dict[str, Any]:
    return SearchResponse(
        request_id="r", query=query, retrieval_query=query, mode="dense", reranked=False,
        passages=[passage(n, c) for n, c in enumerate(ids, 1)],
        timings=Timings(retrieve_ms=1, total_ms=2), models=ModelsUsed(retriever="base"),
    ).model_dump(mode="json")  # fmt: skip


def stream_events(cite_n: int = 1, cite_chunk: str = "c#0000") -> list[tuple[str, Any]]:
    p = passage(1, "c#0000")
    answer = AskResponse(
        request_id="r", query="q", answer="x [1].", abstained=False,
        citations=[{"n": cite_n, "chunk_id": cite_chunk, "paper_id": "c", "title": "T",
                    "section": "S", "url": "u"}],
        invalid_citations=[], passages=[p], cached=False,
        models=ModelsUsed(retriever="base"), timings=Timings(retrieve_ms=1, total_ms=2),
    )  # fmt: skip
    return [
        ("meta", {}),
        ("passages", {"passages": [p.model_dump(mode="json")]}),
        ("token", {"text": "x "}),
        ("token", {"text": "[1]."}),
        ("answer", {"response": answer.model_dump(mode="json")}),
    ]


class FakeAPI:
    """A MockTransport handler: /ready, /v1/models, /v1/search (rankings by query text),
    /v1/ask and /v1/ask/stream. Records every (path, body)."""

    def __init__(
        self,
        models: dict[str, Any],
        rankings: dict[str, list[str]] | None = None,
        stream: Sequence[tuple[str, Any]] | None = None,
        failing: Sequence[str] = (),
    ) -> None:
        self.models = models
        self.rankings = rankings or {}
        self.stream = stream_events() if stream is None else stream
        self.failing = set(failing)
        self.calls: list[tuple[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        self.calls.append((path, body))
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/ready":
            return httpx.Response(200, json={"ready": True, "problems": []})
        if path == "/v1/models":
            return httpx.Response(200, json=self.models)
        if body and body.get("query") in self.failing:
            err = {"error": {"code": "internal_error", "message": "x", "request_id": "r"}}
            return httpx.Response(500, json=err)
        if path == "/v1/search":
            ids = self.rankings.get(body["query"], ["x#0000"])
            return httpx.Response(200, json=search_body(body["query"], ids))
        if path == "/v1/ask":
            return httpx.Response(200, json={"cached": False})
        if path == "/v1/ask/stream":
            return httpx.Response(
                200, content=sse(self.stream), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(404)

    def queries(self, path: str) -> list[str]:
        return [b["query"] for p, b in self.calls if p == path]


# ---------- percentiles (Part 6's nearest rank) ----------


def test_latency_stats_are_nearest_rank() -> None:
    stats = latency_stats([float(v) for v in range(1, 21)])  # 1..20
    assert stats["p95"] == 19.0  # ceil(0.95 * 20) = 19th value
    assert stats["p50"] == 10.5  # median
    assert latency_stats([5.0, 1.0, 3.0])["p95"] == 5.0  # ceil(2.85) = 3rd value
    assert latency_stats([])["p95"] is None


def test_level_stats_in_ms_and_errors() -> None:
    samples = [bench.Sample(True, s / 1000) for s in (10.0, 20.0, 30.0, 40.0)]
    samples += [bench.Sample(False, 0.5, code="busy"), bench.Sample(False, 0.5, code="busy")]
    stats = bench.level_stats(samples, wall_s=2.0, endpoint="search")
    assert stats["latency_ms"] == latency_stats([10.0, 20.0, 30.0, 40.0])
    assert stats["latency_ms"]["p95"] == 40.0
    assert (stats["ok"], stats["errors"], stats["error_codes"]) == (4, 2, {"busy": 2})
    assert stats["requests_per_s"] == 2.0


def test_level_stats_stream_first_token() -> None:
    samples = [bench.Sample(True, 1.0, 0.2), bench.Sample(True, 2.0, None)]
    stats = bench.level_stats(samples, wall_s=3.0, endpoint="stream")
    assert stats["first_token_ms"]["n"] == 1
    assert stats["first_token_ms"]["p95"] == 200.0
    assert stats["no_token"] == 1


# ---------- thresholds ----------


def level(p95: float | None, errors: int = 0, **extra: Any) -> dict[str, Any]:
    return {"latency_ms": {"p95": p95}, "errors": errors, "requests_per_s": 9.5, **extra}


def by_id(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {e["id"]: e for e in entries}


@pytest.mark.parametrize(
    ("qdrant", "p95", "errors", "status"),
    [
        ("server", 80.0, 0, PASS),
        ("server", 100.0, 0, PASS),
        ("server", 120.0, 0, FAIL),
        ("server", 80.0, 1, FAIL),
        ("embedded", 500.0, 0, REPORT),
    ],
)
def test_l1_status(qdrant: str, p95: float, errors: int, status: str) -> None:
    served = {"qdrant": qdrant, "reranker": None, "device": "mps", "default_mode": "dense"}
    out = by_id(bench.bench_thresholds("search", {"1": level(p95, errors)}, served, None, 200))
    assert out["L1"]["status"] == status
    assert "L2" not in out


@pytest.mark.parametrize(
    ("device", "p95", "status", "flagged"),
    [
        ("mps", 300.0, PASS, None),
        ("mps", 400.0, FAIL, None),
        ("cpu", 900.0, REPORT, False),
        ("cpu", 1200.0, REPORT, True),
    ],
)
def test_l2_status(device: str, p95: float, status: str, flagged: bool | None) -> None:
    served = {"qdrant": "server", "reranker": "ft-minilm", "device": device}
    out = by_id(bench.bench_thresholds("search", {"1": level(p95)}, served, "dense", 200))
    assert (out["L2"]["status"], out["L2"]["flagged"]) == (status, flagged)
    assert "L1" not in out


def test_l3_and_l5_status() -> None:
    served = {"llm": "ollama_chat/qwen2.5:7b", "device": "mps"}
    stream = level(9000.0, first_token_ms={"p95": 2000.0})
    out = by_id(bench.bench_thresholds("stream", {"1": stream}, served, None, 50))
    assert out["L3"]["status"] == PASS
    assert out["L3"]["total_p95_ms"] == 9000.0
    slow = level(9000.0, first_token_ms={"p95": 3000.0})
    assert (
        by_id(bench.bench_thresholds("stream", {"1": slow}, served, None, 50))["L3"]["status"]
        == FAIL
    )
    hosted = {"llm": "groq/llama", "device": "mps"}
    assert (
        by_id(bench.bench_thresholds("stream", {"1": slow}, hosted, None, 50))["L3"]["status"]
        == REPORT
    )
    served = {"qdrant": "server", "reranker": None, "device": "mps"}
    out = by_id(bench.bench_thresholds("search", {"4": level(50.0)}, served, "dense", 200))
    assert out["L5"]["status"] == REPORT
    assert (out["L5"]["value"], out["L5"]["p95_ms"]) == (9.5, 50.0)
    assert "L1" not in out  # no concurrency-1 level


def test_l4_reported() -> None:
    served = {"startup_s": {"load": 1.5, "guards": 0.5}}
    assert bench.ready_threshold(3.2, served)["value"] == 3.2
    fallback = bench.ready_threshold(None, served)
    assert (fallback["value"], fallback["status"]) == (2.0, REPORT)


# ---------- profiles and the protocol commit ----------


def test_profile_file_names(settings: Settings) -> None:
    root = settings.metrics_dir / "serving"
    assert bench.metrics_path(settings, "bench", "native-mps-server") == (
        root / "bench-native-mps-server.json"
    )
    assert bench.metrics_path(settings, "parity", "docker-cpu-server") == (
        root / "parity-docker-cpu-server.json"
    )
    for bad in ("", "Native", "../x", "a b", "a/b"):
        with pytest.raises(ValueError, match="slug"):
            bench.check_profile(bad)


def test_protocol_commit(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    assert bench.protocol_commit(settings) == "feedbee"  # the override
    unset = settings.model_copy(update={"protocol_commit": None})
    assert bench.protocol_commit(unset, doc=Path("docs/no-such-protocol.md")) is None
    monkeypatch.setattr(bench, "protocol_commit", lambda s: None)
    with pytest.raises(ValueError, match="not committed"):
        bench.require_protocol_commit(unset)


def test_time_to_ready_polls_until_200() -> None:
    answers = iter([503, 503, 200])
    transport = httpx.MockTransport(lambda r: httpx.Response(next(answers), json={}))
    ticks = iter([0.0, 0.25, 0.75, 1.25])  # start, two timeout checks, the 200
    slept: list[float] = []
    with httpx.Client(base_url="http://api", transport=transport) as client:
        seconds = bench.time_to_ready(
            client, interval_s=0.5, clock=lambda: next(ticks), sleep=slept.append
        )
    assert seconds == 1.25
    assert slept == [0.5, 0.5]


def test_time_to_ready_times_out() -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(503, json={}))
    ticks = iter([0.0, 5.0, 11.0])
    with (
        httpx.Client(base_url="http://api", transport=transport) as client,
        pytest.raises(TimeoutError),
    ):
        bench.time_to_ready(client, timeout_s=10, clock=lambda: next(ticks), sleep=lambda s: None)


# ---------- run_bench ----------


def test_run_bench_search_excludes_warmup(settings: Settings) -> None:
    api = FakeAPI(models_body(settings, qdrant="server"))
    stats = bench.run_bench(
        settings, "http://api", "search", n=3, concurrency=[4, 1], profile="native-mps-server",
        warmup=2, log_mlflow=False, transport=httpx.MockTransport(api),
    )  # fmt: skip
    sent = api.queries("/v1/search")
    qasper = [q.query for q in QUERIES if q.source == "qasper"]
    assert sent[:2] == qasper[:2]  # warm-up first, once
    assert sorted(sent[2:]) == sorted(qasper[2:5] * 2)  # measured at both levels
    assert not any("synthetic" in q for q in sent)
    run = stats["runs"]["search"]
    assert run["concurrency"] == [1, 4]
    assert run["levels"]["1"]["latency_ms"]["n"] == 3
    assert run["levels"]["4"]["ok"] == 3
    assert run["served"]["digests"]["embedder"] == "sha256:embedder"
    assert stats["protocol_commit"] == "feedbee"
    ids = by_id(stats["thresholds"])
    assert set(ids) == {"L1", "L4", "L5"}
    assert ids["L4"]["value"] == 2.0  # no polling: the service's startup seconds
    written = json.loads(
        (settings.metrics_dir / "serving/bench-native-mps-server.json").read_text()
    )
    assert written == stats


def test_run_bench_stream_merges_with_search(settings: Settings) -> None:
    models = models_body(settings, qdrant="server")
    for endpoint in ("search", "stream"):
        stats = bench.run_bench(
            settings, "http://api", endpoint, n=2, concurrency=[1], profile="native-mps-server",
            warmup=1, log_mlflow=False, transport=httpx.MockTransport(FakeAPI(models)),
        )  # fmt: skip
    assert set(stats["runs"]) == {"search", "stream"}
    stream = stats["runs"]["stream"]["levels"]["1"]
    assert stream["first_token_ms"]["n"] == 2
    assert stream["ok"] == 2
    assert {"L1", "L3", "L4"} <= set(by_id(stats["thresholds"]))


def test_run_bench_drops_runs_of_other_models(settings: Settings) -> None:
    kwargs: dict[str, Any] = {"n": 1, "concurrency": [1], "profile": "p", "warmup": 0}
    bench.run_bench(
        settings, "http://api", "search", log_mlflow=False,
        transport=httpx.MockTransport(FakeAPI(models_body(settings))), **kwargs,
    )  # fmt: skip
    other = models_body(settings, device="cpu")
    stats = bench.run_bench(
        settings, "http://api", "ask", log_mlflow=False,
        transport=httpx.MockTransport(FakeAPI(other)), **kwargs,
    )  # fmt: skip
    assert set(stats["runs"]) == {"ask"}


def test_run_bench_counts_errors(settings: Settings) -> None:
    failing = [QUERIES[1].query]
    api = FakeAPI(models_body(settings, qdrant="server"), failing=failing)
    stats = bench.run_bench(
        settings, "http://api", "search", n=2, concurrency=[1], profile="p", warmup=0,
        log_mlflow=False, transport=httpx.MockTransport(api),
    )  # fmt: skip
    one = stats["runs"]["search"]["levels"]["1"]
    assert (one["ok"], one["error_codes"]) == (1, {"internal_error": 1})
    assert by_id(stats["thresholds"])["L1"]["status"] == FAIL


def test_run_bench_needs_enough_queries(settings: Settings) -> None:
    with pytest.raises(ValueError, match="only 6 qasper"):
        bench.run_bench(
            settings, "http://api", "search", n=200, concurrency=[1], profile="p",
            log_mlflow=False, transport=httpx.MockTransport(FakeAPI({})),
        )  # fmt: skip


# ---------- parity ----------


def test_parity_stats_order_and_set() -> None:
    qs = [*QUERIES[:4], QUERIES[-1]]  # four QASPER queries and one synthetic
    reference = {q.query_id: ref_row(q, ranking(q)) for q in qs}
    r = [ranking(q) for q in qs]
    served: dict[str, list[str] | None] = {
        qs[0].query_id: r[0],  # identical
        qs[1].query_id: [r[1][1], r[1][0], *r[1][2:]],  # same top-5 set, other order
        qs[2].query_id: [r[2][0], "other#0000", *r[2][2:]],  # positive lost from the top 5
        qs[3].query_id: None,  # the request failed
        qs[4].query_id: r[4],
    }
    p1 = parity.parity_stats("P1", qs, served, reference, "mps")
    gate = p1["groups"]["qasper"]
    assert (gate["queries"], gate["matches"], gate["match_rate"], gate["errors"]) == (4, 1, 0.25, 1)
    assert gate["recall@5"] == {"served": 0.5, "reference": 1.0, "diff": -0.5}
    assert p1["status"] == FAIL
    assert p1["mismatches"] == 3
    assert p1["mismatch_ids"] == [q.query_id for q in qs[1:4]]
    assert p1["groups"]["synthetic"]["match_rate"] == 1.0
    assert p1["groups"]["all"]["queries"] == 5

    p2 = parity.parity_stats("P2", qs, served, reference, "mps")
    assert p2["groups"]["qasper"]["matches"] == 2  # identical + same set
    assert p2["mismatch_ids"] == [qs[2].query_id, qs[3].query_id]


def test_parity_stats_pass_and_recall_tolerance() -> None:
    qs = [q for q in QUERIES if q.source == "qasper"]
    reference = {q.query_id: ref_row(q, ranking(q)) for q in qs}
    served: dict[str, list[str] | None] = {q.query_id: ranking(q) for q in qs}
    assert parity.parity_stats("P1", qs, served, reference, "mps")["status"] == PASS
    # one reordered top 10 (beyond the top 5): P1 order fails, P2 set and recall still pass
    q = qs[0]
    served[q.query_id] = [*ranking(q)[:5], *reversed(ranking(q)[5:])]
    p1 = parity.parity_stats("P1", qs, served, reference, "mps")
    assert p1["status"] == FAIL and "same top-10 order" in p1["reasons"][0]
    assert parity.parity_stats("P2", qs, served, reference, "mps")["status"] == PASS
    # P3 off MPS is reported only
    p3 = parity.parity_stats("P3", qs, served, reference, "cpu")
    assert p3["status"] == REPORT


def test_parity_stats_refuses_missing_reference() -> None:
    qs = QUERIES[:2]
    reference = {qs[0].query_id: ref_row(qs[0], ranking(qs[0]))}
    served: dict[str, list[str] | None] = {q.query_id: [] for q in qs}
    with pytest.raises(ValueError, match="not in the reference"):
        parity.parity_stats("P1", qs, served, reference, "mps")


def test_parity_refuses_other_splits(settings: Settings) -> None:
    def never(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request may be sent")

    for split in ("test", "train"):
        with pytest.raises(ValueError, match="val split only"):
            parity.run_parity(
                settings, "http://api", "p", split=split, transport=httpx.MockTransport(never)
            )


def test_check_served() -> None:
    parity.check_served("P1", {"retriever": "base", "qdrant": "embedded"})
    with pytest.raises(ValueError, match="needs 'embedded'"):
        parity.check_served("P1", {"retriever": "base", "qdrant": "server"})
    with pytest.raises(ValueError, match="not 'base'"):
        parity.check_served("P2", {"retriever": "ft-mix", "qdrant": "server"})
    with pytest.raises(ValueError, match="P3 needs 'ft-minilm'"):
        parity.check_served("P3", {"retriever": "base", "reranker": "other"})
    assert parity.choose_check({"reranker": "ft-minilm"}) == "P3"
    assert parity.choose_check({"qdrant": "server"}) == "P2"
    assert parity.choose_check({"qdrant": "embedded"}) == "P1"


def write_references(settings: Settings) -> None:
    rows = [ref_row(q, ranking(q)) for q in QUERIES]
    write_jsonl(settings.eval_dir / "rankings" / "val-base.jsonl", rows)
    write_jsonl(settings.rerank_dir / "val" / "base" / "ft-minilm.jsonl", rows)


def test_run_parity_p1_end_to_end(settings: Settings) -> None:
    write_references(settings)
    api = FakeAPI(models_body(settings), rankings={q.query: ranking(q) for q in QUERIES})
    stats = parity.run_parity(
        settings, "http://api", "native-mps-embedded", log_mlflow=False,
        transport=httpx.MockTransport(api),
    )  # fmt: skip
    bodies = [b for p, b in api.calls if p == "/v1/search"]
    assert [b["query"] for b in bodies] == [q.query for q in QUERIES]  # as stored, all sources
    assert all((b["k"], b["mode"], b["rerank"]) == (10, "dense", False) for b in bodies)
    p1 = stats["checks"]["P1"]
    assert p1["status"] == PASS
    assert p1["groups"]["qasper"]["queries"] == 6
    assert p1["groups"]["synthetic"]["queries"] == 2
    assert p1["mismatch_ids"] == []
    assert stats["protocol_commit"] == "feedbee"
    assert stats["thresholds"] == [{"id": "P1", "status": PASS, "reasons": [], "note": ""}]
    path = settings.metrics_dir / "serving" / "parity-native-mps-embedded.json"
    assert json.loads(path.read_text()) == stats


def test_run_parity_p3_reports_mismatches(settings: Settings) -> None:
    write_references(settings)
    rankings = {q.query: ranking(q) for q in QUERIES}
    rankings[QUERIES[0].query] = ["x#0000"] * 10
    models = models_body(settings, qdrant="server", reranker=True)
    api = FakeAPI(models, rankings=rankings)
    stats = parity.run_parity(
        settings, "http://api", "native-mps-server", log_mlflow=False,
        transport=httpx.MockTransport(api),
    )  # fmt: skip
    p3 = stats["checks"]["P3"]
    assert p3["reference"].endswith("rerank/val/base/ft-minilm.jsonl")
    assert all(b["rerank"] for p, b in api.calls if p == "/v1/search")
    assert p3["mismatch_ids"] == [QUERIES[0].query_id]
    assert p3["groups"]["qasper"]["match_rate"] == round(5 / 6, 4)
    assert p3["status"] == FAIL  # 83% < 97% on MPS


def test_run_parity_logs_to_mlflow(settings: Settings) -> None:
    import mlflow

    write_references(settings)
    api = FakeAPI(models_body(settings), rankings={q.query: ranking(q) for q in QUERIES})
    parity.run_parity(settings, "http://api", "p", transport=httpx.MockTransport(api))
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    runs = mlflow.search_runs(experiment_names=["serving"], output_format="list")
    assert len(runs) == 1
    run = runs[0]
    assert run.data.tags["protocol_commit"] == "feedbee"
    assert run.data.tags["embedder_digest"] == "sha256:embedder"
    assert run.data.params["check"] == "P1"
    assert run.data.metrics["passed"] == 1.0


# ---------- smoke ----------


def run(settings: Settings, handler: Callable[[httpx.Request], httpx.Response], **kw: Any) -> dict:
    checks = smoke.run_smoke(settings, "http://api", transport=httpx.MockTransport(handler), **kw)
    return {c.name: c for c in checks}


def test_smoke_passes_against_the_real_app(settings: Settings) -> None:
    service = make_service(settings, reranker=FakeReranker(), streaming_llm=FakeStreamLLM())
    headers = {"X-API-Key": "sk-secret-serve"}
    with TestClient(create_app(settings, service=service), headers=headers) as client:
        checks = smoke.run_smoke(settings, "http://testserver", client=client)
    assert [c.name for c in checks] == ["health", "ready", "models", "search", "ask_stream"]
    assert all(c.passed for c in checks), checks


def test_smoke_passes_with_fakes_and_no_llm(settings: Settings) -> None:
    api = FakeAPI(models_body(settings), stream=stream_events())
    assert all(c.passed for c in run(settings, api).values())
    no_llm = run(settings, FakeAPI(models_body(settings)), no_llm=True)
    assert set(no_llm) == {"health", "ready", "models", "search"}


def test_smoke_sends_the_api_key(settings: Settings) -> None:
    keys: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys.append(request.headers.get("X-API-Key"))
        return FakeAPI(models_body(settings), stream=stream_events())(request)

    run(settings, handler)
    assert set(keys) == {"sk-secret-serve"}


@pytest.mark.parametrize(
    ("events", "reason"),
    [
        (stream_events(cite_n=2), "no citation resolves"),
        (stream_events(cite_chunk="other#0001"), "no citation resolves"),
        ([e for e in stream_events() if e[0] != "passages"], "event order"),
        (stream_events()[:-1], "event order"),
        ([*stream_events()[:3], ("error", {"status": 504, "error": {"code": "llm_timeout"}})],
         "error event"),
        ([], "no events"),
    ],
)  # fmt: skip
def test_smoke_stream_failures(
    settings: Settings, events: list[tuple[str, Any]], reason: str
) -> None:
    checks = run(settings, FakeAPI(models_body(settings), stream=events))
    assert not checks["ask_stream"].passed
    assert reason in checks["ask_stream"].reason
    assert checks["search"].passed


def test_smoke_reports_http_failures(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ready":
            return httpx.Response(503, json={"ready": False, "problems": ["selfcheck failed"]})
        if request.url.path == "/v1/search":
            err = {"error": {"code": "unauthorized", "message": "x", "request_id": "r"}}
            return httpx.Response(401, json=err)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"nope": 1})
        return FakeAPI(models_body(settings), stream=stream_events())(request)

    checks = run(settings, handler)
    assert checks["health"].passed
    assert not checks["ready"].passed and "selfcheck failed" in checks["ready"].reason
    assert not checks["models"].passed and "unexpected body" in checks["models"].reason
    assert not checks["search"].passed and "401: unauthorized" in checks["search"].reason
    assert checks["ask_stream"].passed

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    assert not any(c.passed for c in run(settings, down).values())


def test_iter_sse_skips_comments_and_joins_data() -> None:
    lines = [": ping", "", "event: token", "data: a", "data: b", "", "data: orphan", "",
             "event: answer", "data: {}"]  # fmt: skip
    assert list(smoke.iter_sse(lines)) == [("token", "a\nb"), ("answer", "{}")]
