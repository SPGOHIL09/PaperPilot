"""Parity of the HTTP API with the committed eval rankings (P1-P3 in docs/parts/07-serving.md).

`run_parity` sends every val query (QASPER and synthetic, the query text as stored in
`data/eval/val.jsonl`, the format the evals searched with) to `POST /v1/search` with k=10 in
dense mode, and compares the served ranking with the committed one:

- P1 (embedded Qdrant, no reranker) vs `data/eval/rankings/val-base.jsonl`: same top-10 order
  on >= 99% of the queries and recall@5 equal;
- P2 (Qdrant server, no reranker) vs the same file: same top-5 set on >= 98% and recall@5
  within 0.005;
- P3 (reranker `ft-minilm` on `base`) vs `data/rerank/val/base/ft-minilm.jsonl`: same top-5 set
  on >= 97% (gated on MPS; on another device it is reported only).

The check is chosen from `/v1/models` (a reranker loaded: P3; else the Qdrant mode) unless
given. Pass/fail is decided on the QASPER queries (the protocol's "868 QASPER val queries");
synthetic and all queries are reported alongside. Served recall@5 (hit rate) uses the val
file's positives; the reference recall@5 is the one stored in the rankings file. Val only: any
other split is refused. Results go to `metrics/serving/parity-<profile>.json` (one entry per
check, merged with the profile's earlier checks of the same models), or with `out` to that file
alone (Part 8 D1 evidence), and to MLflow (`serving`).
"""

import logging
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from paperpilot.config import Settings
from paperpilot.evaluation.metrics import hit_at_k
from paperpilot.evaluation.pipeline import (
    RETRIEVE_K,
    SOURCES,
    _sha256,
    _write_metrics,
    rankings_path,
    read_eval_split,
    split_path,
)
from paperpilot.evaluation.schema import EvalQuery, Source, Split
from paperpilot.reranking.evaluate import rows_path
from paperpilot.serving.bench import (
    FAIL,
    PASS,
    PROTOCOL_DOC,
    REPORT,
    fetch_models,
    log_to_mlflow,
    metrics_name,
    metrics_path,
    partial_marker,
    read_previous,
    refuse_existing,
    require_protocol_commit,
    same_models,
    served_models,
    write_json,
)
from paperpilot.serving.smoke import error_code, make_client
from paperpilot.training.select import read_rankings

log = logging.getLogger(__name__)

Check = Literal["P1", "P2", "P3"]
SPLIT: Split = "val"
STAGE1 = "base"
P3_RERANKER = "ft-minilm"
GATE_SOURCE: Source = "qasper"
MODE = "dense"
MISMATCH_LIST = 20
_EPS = 1e-9


@dataclass(frozen=True)
class Rule:
    match: Literal["order", "set"]  # same top-k order, or same top-k set
    k: int
    min_rate: float
    recall_tol: float | None  # max |served - reference| recall@5; None: not checked
    qdrant: Literal["embedded", "server"] | None  # the Qdrant mode the check is for
    rerank: bool


RULES: dict[Check, Rule] = {
    "P1": Rule("order", 10, 0.99, 0.0, "embedded", rerank=False),
    "P2": Rule("set", 5, 0.98, 0.005, "server", rerank=False),
    "P3": Rule("set", 5, 0.97, None, None, rerank=True),
}


def check_split(split: str) -> None:
    if split != SPLIT:
        raise ValueError(
            f"parity runs on the val split only (got {split!r}): the test split is never "
            "touched in Part 7"
        )


def reference_path(settings: Settings, check: Check) -> Path:
    if check == "P3":
        return rows_path(settings, SPLIT, STAGE1, P3_RERANKER)
    return rankings_path(settings, SPLIT, STAGE1)


def choose_check(served: Mapping[str, Any]) -> Check:
    if served.get("reranker"):
        return "P3"
    return "P2" if served.get("qdrant") == "server" else "P1"


def check_served(check: Check, served: Mapping[str, Any]) -> None:
    """ValueError unless the served models are the ones the reference was computed with."""
    rule = RULES[check]
    problems = []
    if served.get("retriever") != STAGE1:
        problems.append(f"the retriever is {served.get('retriever')!r}, not {STAGE1!r}")
    if rule.qdrant is not None and served.get("qdrant") != rule.qdrant:
        problems.append(f"Qdrant is {served.get('qdrant')!r}, {check} needs {rule.qdrant!r}")
    if check == "P3" and served.get("reranker") != P3_RERANKER:
        problems.append(f"the reranker is {served.get('reranker')!r}, P3 needs {P3_RERANKER!r}")
    if problems:
        raise ValueError(f"{check} cannot run against this service: " + "; ".join(problems))


def matches(served: Sequence[str] | None, reference: Sequence[str], rule: Rule) -> bool:
    if served is None:
        return False
    if rule.match == "order":
        return list(served[: rule.k]) == list(reference[: rule.k])
    return set(served[: rule.k]) == set(reference[: rule.k])


def _group(
    queries: Sequence[EvalQuery],
    served: Mapping[str, list[str] | None],
    reference: Mapping[str, Mapping[str, Any]],
    rule: Rule,
) -> dict[str, Any]:
    if not queries:
        return {"queries": 0}
    hits = [matches(served[q.query_id], _ranked(reference[q.query_id]), rule) for q in queries]
    served_r5 = [hit_at_k(served[q.query_id] or [], q.positive_chunk_ids, 5) for q in queries]
    ref_r5 = [float(reference[q.query_id]["modes"][MODE]["scores"]["recall@5"]) for q in queries]
    s, r = statistics.fmean(served_r5), statistics.fmean(ref_r5)
    return {
        "queries": len(queries),
        "matches": sum(hits),
        "match_rate": round(sum(hits) / len(queries), 4),
        "errors": sum(served[q.query_id] is None for q in queries),
        "recall@5": {"served": round(s, 4), "reference": round(r, 4), "diff": round(s - r, 4)},
    }


def _ranked(row: Mapping[str, Any]) -> list[str]:
    return list(row["modes"][MODE]["ranked"])


def parity_stats(
    check: Check,
    queries: Sequence[EvalQuery],
    served: Mapping[str, list[str] | None],
    reference: Mapping[str, Mapping[str, Any]],
    device: str | None,
) -> dict[str, Any]:
    """Match rates and recall@5 per source and overall, the gate on GATE_SOURCE (status pass,
    fail or report-only) and the first mismatching gate query ids. `served[id]` is None for a
    failed request (a mismatch with recall 0)."""
    rule = RULES[check]
    missing = [q.query_id for q in queries if q.query_id not in reference]
    if missing:
        raise ValueError(
            f"{len(missing)} val queries are not in the reference rankings (e.g. {missing[0]}): "
            "the reference and the current val.jsonl differ"
        )
    groups: dict[str, dict[str, Any]] = {
        source: _group([q for q in queries if q.source == source], served, reference, rule)
        for source in SOURCES
    }
    groups["all"] = _group(queries, served, reference, rule)
    gate_queries = [q for q in queries if q.source == GATE_SOURCE]
    gate = groups[GATE_SOURCE]
    mismatched = [
        q.query_id
        for q in gate_queries
        if not matches(served[q.query_id], _ranked(reference[q.query_id]), rule)
    ]
    reasons = []
    if not gate_queries:
        reasons.append(f"no {GATE_SOURCE} queries")
    else:
        if gate["match_rate"] < rule.min_rate - _EPS:
            reasons.append(
                f"same top-{rule.k} {rule.match} on {gate['match_rate']:.2%} < {rule.min_rate:.0%}"
            )
        diff = abs(gate["recall@5"]["diff"])
        if rule.recall_tol is not None and diff > rule.recall_tol + _EPS:
            reasons.append(f"|recall@5 diff| {diff:.4f} > {rule.recall_tol}")
    status = PASS if not reasons else FAIL
    note = ""
    if check == "P3" and device != "mps":
        status, note = REPORT, f"device {device}: P3 is gated on MPS, reported only here"
    return {
        "check": check,
        "rule": {
            "match": f"same top-{rule.k} {rule.match}",
            "min_rate": rule.min_rate,
            "recall@5_tolerance": rule.recall_tol,
            "gate_queries": GATE_SOURCE,
        },
        "status": status,
        "reasons": reasons,
        "note": note,
        "groups": groups,
        "mismatches": len(mismatched),
        "mismatch_ids": mismatched[:MISMATCH_LIST],
    }


def search_all(
    client: httpx.Client, queries: Sequence[EvalQuery], rerank: bool
) -> tuple[dict[str, list[str] | None], dict[str, int]]:
    """{query_id: served chunk ids (None if the request failed)}, {error code: count}."""
    served: dict[str, list[str] | None] = {}
    errors: dict[str, int] = {}
    for q in queries:
        body = {"query": q.query, "k": RETRIEVE_K, "mode": MODE, "rerank": rerank}
        try:
            response = client.post("/v1/search", json=body)
        except httpx.HTTPError as e:
            code = type(e).__name__
        else:
            if response.status_code == 200:
                served[q.query_id] = [p["chunk_id"] for p in response.json()["passages"]]
                continue
            code = error_code(response)
        served[q.query_id] = None
        errors[code] = errors.get(code, 0) + 1
    return served, errors


def run_parity(
    settings: Settings,
    url: str,
    profile: str,
    *,
    check: Check | None = None,
    split: str = SPLIT,
    out: Path | None = None,
    log_mlflow: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Run the parity check (default: chosen from `/v1/models`) against the API at `url`;
    write `metrics/serving/parity-<profile>.json` (merged with the profile's other checks), or
    only this check to `out` (release evidence, never overwritten; `<out>.partial` marks the
    run until `out` is written and stays, marked aborted, if it dies), log to MLflow and
    return the file's stats."""
    check_split(split)
    path = metrics_path(settings, "parity", profile)
    refuse_existing(out)
    if check is not None and check not in RULES:
        raise ValueError(f"unknown check {check!r}; one of {', '.join(RULES)}")
    commit = require_protocol_commit(settings)
    queries = read_eval_split(settings, SPLIT)
    if not queries:
        raise ValueError(f"{split_path(settings, SPLIT)} is empty")

    with partial_marker(out, "parity", profile):
        with make_client(settings, url, transport, request_ids=profile) as client:
            served_info = served_models(fetch_models(client))
            chosen: Check = check or choose_check(served_info)
            check_served(chosen, served_info)
            ref_path = reference_path(settings, chosen)
            if not ref_path.is_file():
                raise FileNotFoundError(f"the {chosen} reference {ref_path} is missing")
            reference = {r["query_id"]: r for r in read_rankings(ref_path)}
            served, errors = search_all(client, queries, RULES[chosen].rerank)

        result = parity_stats(chosen, queries, served, reference, served_info.get("device"))
        result |= {
            "reference": str(ref_path),
            "error_codes": errors,
            "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "served": served_info,
            "digests": {
                "reference": _sha256([ref_path]),
                "split": _sha256([split_path(settings, SPLIT)]),
            },
        }
        previous = read_previous(path) if out is None else {}
        checks = {
            name: c
            for name, c in (previous.get("checks") or {}).items()
            if name != chosen and same_models(c.get("served", {}), served_info)
        }
        checks[chosen] = result
        stats = {
            "profile": profile,
            "split": SPLIT,
            "protocol_commit": commit,
            "protocol": str(PROTOCOL_DOC),
            "note": "val queries also used for model selection: a parity check, "
            "not a held-out claim",
            "checks": checks,
            "thresholds": [
                {"id": name, "status": c["status"], "reasons": c["reasons"], "note": c["note"]}
                for name, c in sorted(checks.items())
            ],
        }
        if out is None:
            written = _write_metrics(settings, metrics_name("parity", profile), stats)
        else:
            written = write_json(out, stats)
    if log_mlflow:
        log_to_mlflow(
            settings,
            f"parity-{profile}-{chosen}",
            {
                "profile": profile,
                "check": chosen,
                "split": SPLIT,
                "mode": MODE,
                "k": RETRIEVE_K,
                "device": served_info["device"],
                "retriever": served_info["retriever"],
                "reranker": served_info["reranker"],
                "qdrant": served_info["qdrant"],
            },
            served_info,
            commit,
            {"groups": result["groups"], "mismatches": result["mismatches"],
             "passed": float(result["status"] == PASS)},
            written,
        )  # fmt: skip
    return stats
