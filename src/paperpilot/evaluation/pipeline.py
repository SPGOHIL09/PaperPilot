"""Part 3 pipeline: QASPER + synthetic questions -> labelled eval splits -> retrieval metrics.

Stages (each a `paperpilot eval ...` command and a DVC stage):
1. `run_qasper_download`: QASPER JSON + `paper_ids.txt` (Part 1 ingests those papers too).
2. `run_qasper`: QASPER questions about papers in our corpus -> `qasper_questions.jsonl`.
3. `run_synth_export` / `run_import` / `run_synth`: one synthetic question per selected passage.
   LLM answers come from the cache (`data/eval/llm_cache/`), filled offline on Colab or with
   `--live`. Train questions pass the rule filters; val/test ones also need the LLM judge's yes.
4. `run_label`: evidence text -> positive chunk ids -> `data/eval/{train,val,test}.jsonl`.
5. `run_retrieval`: Recall@5 (hit rate), MRR@10, nDCG@10 per search mode, with paper-level CIs.
"""

import json
import logging
import math
import os
import random
import shutil
import statistics
import warnings
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel
from rich.progress import track

from paperpilot.config import Settings
from paperpilot.evaluation import judge, synth
from paperpilot.evaluation.align import PaperChunks, coverage, match_evidence, normalize
from paperpilot.evaluation.filters import dedup, evidence_in, has_deictic, lexical_overlap
from paperpilot.evaluation.llm import (
    JsonlCache,
    LiteLLMClient,
    LLMClient,
    LLMRequest,
    export_requests,
    import_responses,
)
from paperpilot.evaluation.metrics import (
    bootstrap_ci,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from paperpilot.evaluation.passages import Passage, select_passages
from paperpilot.evaluation.qasper import SPLIT_MAP, download_qasper, iter_qasper, qasper_questions
from paperpilot.evaluation.schema import EvalQuery, Question, Source, Split
from paperpilot.evaluation.splits import SPLITS, assign_split, check_disjoint
from paperpilot.indexing import retrievers
from paperpilot.indexing.schema import Chunk
from paperpilot.ingest.schema import Paper
from paperpilot.utils.hashing import sha256_files

log = logging.getLogger(__name__)

Kind = Literal["synth", "judge"]
SearchMode = Literal["dense", "bm25", "hybrid"]
SEARCH_MODES: tuple[SearchMode, ...] = ("dense", "bm25", "hybrid")
SOURCES: tuple[Source, ...] = ("qasper", "synthetic")
JUDGED_SPLITS: tuple[Split, ...] = ("val", "test")
MIN_QUESTION_WORDS, MAX_QUESTION_WORDS = 8, 30
REJECTION_REASONS = (
    "evidence_too_short",
    "evidence_not_in_passage",
    "deictic",
    "length",
    "overlap",
    "duplicate",
)
SAMPLES_PER_SPLIT = 20  # example queries logged to MLflow


# ---------- paths and files ----------


def qasper_dir(settings: Settings) -> Path:
    return settings.qasper_ids_path.parent


def qasper_questions_path(settings: Settings) -> Path:
    return settings.eval_dir / "qasper_questions.jsonl"


def synth_questions_path(settings: Settings) -> Path:
    return settings.eval_dir / "synth_questions.jsonl"


def partial_paths(settings: Settings) -> tuple[Path, Path]:
    """Where a blocked `eval synth` run writes its questions and stats (not the DVC outputs)."""
    return (
        settings.eval_dir / "synth_questions.partial.jsonl",
        settings.eval_dir / "eval_synth.partial.json",
    )


def cache_dir(settings: Settings) -> Path:
    return settings.eval_dir / "llm_cache"


def requests_path(settings: Settings, kind: Kind) -> Path:
    return settings.eval_dir / "batches" / f"{kind}_requests.jsonl"


def split_path(settings: Settings, split: Split) -> Path:
    return settings.eval_dir / f"{split}.jsonl"


def audit_path(settings: Settings) -> Path:
    return settings.eval_dir / "audit.jsonl"


def _read_papers(path: Path) -> Iterator[Paper]:
    with path.open() as f:
        for line in f:
            yield Paper.model_validate_json(line)


def _read_chunks(path: Path) -> Iterator[Chunk]:
    with path.open() as f:  # streamed: the corpus has 200k+ chunks
        for line in f:
            yield Chunk.model_validate_json(line)


def read_questions(path: Path) -> list[Question]:
    if not path.exists():
        log.warning("%s does not exist; no questions from it", path)
        return []
    with path.open() as f:
        return [Question.model_validate_json(line) for line in f if line.strip()]


def read_eval_split(settings: Settings, split: Split) -> list[EvalQuery]:
    with split_path(settings, split).open() as f:
        return [EvalQuery.model_validate_json(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: Iterable[BaseModel | dict[str, Any]]) -> int:
    """Write rows atomically (a crash never leaves a half-written file). Returns the count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    n = 0
    with tmp.open("w") as f:
        for row in rows:
            f.write(row.model_dump_json() if isinstance(row, BaseModel) else json.dumps(row))
            f.write("\n")
            n += 1
    tmp.replace(path)
    return n


def _write_metrics(settings: Settings, name: str, stats: dict[str, Any]) -> Path:
    path = settings.metrics_dir / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2) + "\n")
    return path


def keep_previous(path: Path, stamp: str) -> Path:
    """Copy `path` to `<name>.<stamp>.prev` (stamp e.g. 20261226T120000Z) and return the copy.

    Every reopened test run keeps its own copy, so no earlier result is ever overwritten."""
    previous = path.with_name(f"{path.name}.{stamp}.prev")
    n = 1
    while previous.exists():  # two reopens in the same second
        n += 1
        previous = path.with_name(f"{path.name}.{stamp}-{n}.prev")
    shutil.copyfile(path, previous)
    return previous


def prev_stamp(now: datetime) -> str:
    return now.strftime("%Y%m%dT%H%M%SZ")


def _p50(values: Sequence[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def _p95(values: Sequence[float]) -> float | None:
    """95th percentile (nearest rank: the smallest value >= 95% of the values)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


OVERLAP_NOTE = (
    "Tune synth_max_overlap against eval_dataset.json splits.<split>.overlap_p50.qasper: the "
    "overlap of the question with its positive chunks, measured the same way for both sources."
)


def _sha256(paths: Iterable[Path]) -> str:
    return sha256_files(paths)


# ---------- MLflow ----------


@contextmanager
def mlflow_run(settings: Settings, experiment: str, run_name: str) -> Iterator[Any]:
    """An MLflow run on `settings.mlflow_tracking_uri`; yields the `mlflow` module.

    Imported lazily (mlflow is slow to import). Tests point the URI at a tmp sqlite file.
    """
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        yield mlflow


def flatten_metrics(stats: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Numeric leaves of a nested dict as MLflow metrics ("val.queries", "dense.all.mrr_at_10")."""
    out: dict[str, float] = {}
    for key, value in stats.items():
        name = f"{prefix}{key}".replace("@", "_at_")  # "@" is not allowed in MLflow names
        if isinstance(value, dict):
            out |= flatten_metrics(value, f"{name}.")
        elif isinstance(value, int | float) and not isinstance(value, bool):
            out[name] = float(value)
    return out


# ---------- QASPER ----------


def run_qasper_download(settings: Settings) -> dict[str, Any]:
    """Download QASPER, write `paper_ids.txt` and `metrics/qasper_download.json`."""
    path = download_qasper(qasper_dir(settings), settings.qasper_splits)
    splits: dict[str, Any] = {}
    for qasper_split in settings.qasper_splits:
        records = [record for _, record in iter_qasper(qasper_dir(settings), qasper_split)]
        splits[qasper_split] = {
            "papers": len(records),
            "questions": sum(len(r.get("qas", [])) for r in records),
        }
    stats = {
        "paper_ids": len(path.read_text().split()),
        "splits": splits,
    }
    _write_metrics(settings, "qasper_download", stats)
    return {**stats, "path": str(path)}


def run_qasper(settings: Settings) -> dict[str, Any]:
    """QASPER questions about papers we ingested; the query uses OUR title of the paper."""
    titles = {p.paper_id: p.title for p in _read_papers(settings.papers_path)}
    questions: list[Question] = []
    by_split: dict[str, Any] = {}
    for qasper_split in settings.qasper_splits:
        split = SPLIT_MAP.get(qasper_split)
        if split is None:
            raise ValueError(f"QASPER split {qasper_split!r} is not used; use {sorted(SPLIT_MAP)}")
        reasons: Counter[str] = Counter()
        papers = in_corpus = n_questions = missing_questions = 0
        for paper_id, record in iter_qasper(qasper_dir(settings), qasper_split):
            papers += 1
            n_qas = len(record.get("qas", []))
            if paper_id not in titles:  # not ingested (no ar5iv/PDF text, or too short)
                missing_questions += n_qas
                continue
            in_corpus += 1
            n_questions += n_qas
            questions += qasper_questions(record, paper_id, titles[paper_id], split, reasons)
        kept = reasons.pop("kept", 0)
        by_split[split] = {
            "qasper_split": qasper_split,
            "papers_in_qasper": papers,
            "papers_in_corpus": in_corpus,
            "papers_not_in_corpus": papers - in_corpus,
            "questions": n_questions,
            "questions_of_papers_not_in_corpus": missing_questions,
            "kept": kept,
            "dropped": dict(sorted(reasons.items())),
        }
    _write_jsonl(qasper_questions_path(settings), questions)
    stats = {"questions_kept": len(questions), "splits": by_split}
    _write_metrics(settings, "eval_qasper", stats)
    return stats


# ---------- synthetic questions ----------


@dataclass
class Candidate:
    """A generated question that passed the rule filters, with the passage it was written from."""

    question: Question
    passage: Passage
    overlap: float  # lexical overlap of the question with its passage


def _qasper_paper_ids(settings: Settings) -> set[str]:
    """Ids of the QASPER papers, which get no synthetic questions.

    Raises if `paper_ids.txt` is missing while QASPER data is present: the QASPER papers would
    then get synthetic questions too (a leak between the two sources). Without any QASPER data,
    nothing needs excluding.
    """
    path = settings.qasper_ids_path
    if not path.exists():
        if qasper_questions_path(settings).exists() or any(qasper_dir(settings).glob("*.json")):
            raise FileNotFoundError(
                f"{path} is missing but QASPER data exists, so QASPER papers would get "
                "synthetic questions; run `paperpilot eval qasper-download` first"
            )
        log.warning("%s is missing (no QASPER data): no papers are excluded", path)
        return set()
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def plan_passages(
    settings: Settings,
    split: Split | None = None,
    limit: int | None = None,
    splits: Collection[Split] = SPLITS,
    stats: Counter[str] | None = None,
) -> Iterator[tuple[Passage, Split]]:
    """(passage, split) pairs to write questions about, in papers.jsonl order.

    QASPER papers are skipped (they have human questions). Each other paper's split comes
    from its id; it gets `synth_passages_per_paper[split]` passages. `limit` caps the PAPERS.
    """
    stats = stats if stats is not None else Counter()
    qasper_ids = _qasper_paper_ids(settings)
    n_papers = 0
    for paper in _read_papers(settings.papers_path):
        if paper.paper_id in qasper_ids:
            stats["qasper_papers_excluded"] += 1
            continue
        paper_split = assign_split(paper.paper_id, settings.eval_seed, settings.eval_split_ratios)
        if paper_split not in splits or (split is not None and paper_split != split):
            continue
        if limit is not None and n_papers >= limit:
            break
        n_papers += 1
        stats["papers"] += 1
        n = settings.synth_passages_per_paper[paper_split]
        for passage in select_passages(paper, n, settings.eval_seed):
            yield passage, paper_split


def _lookup(
    cache: JsonlCache, req: LLMRequest, client: LLMClient | None, stats: Counter[str], prefix: str
) -> str | None:
    """The cached response; on a miss, call `client` (and cache it) or count the miss."""
    text = cache.get(req.key)
    if text is not None:
        stats[f"{prefix}cache_hits"] += 1
        return text
    if client is None:
        stats[f"{prefix}cache_misses"] += 1
        return None
    text = client.complete(req)
    cache.put(req.key, req.model, text)
    stats[f"{prefix}live_calls"] += 1
    return text


def _rejection(
    question: Question,
    evidence: str,
    passage: Passage,
    overlap: float,
    settings: Settings,
) -> str | None:
    # Short evidence ("the model") matches many chunks: the positives would be noise.
    if len(normalize(evidence)) < settings.synth_min_evidence_words:
        return "evidence_too_short"
    if not evidence_in(evidence, passage.text):
        return "evidence_not_in_passage"
    if has_deictic(question.query):
        return "deictic"
    if not MIN_QUESTION_WORDS <= len(question.query.split()) <= MAX_QUESTION_WORDS:
        return "length"
    if overlap > settings.synth_max_overlap:
        return "overlap"
    return None


def build_candidates(
    settings: Settings,
    plan: Iterable[tuple[Passage, Split]],
    stats: Counter[str],
    client: LLMClient | None = None,
) -> tuple[list[Candidate], list[float]]:
    """Questions from the cached (or live) generator responses that pass every rule filter.

    Filters, in order: parse, skip, evidence too short, evidence in passage, deictic, 8-30
    words, lexical overlap, near-duplicates within a paper. Returns the candidates and the
    overlap of every generated question (before filtering), for the overlap median.
    """
    cache = JsonlCache(cache_dir(settings), synth.KIND)
    passed: list[Candidate] = []
    overlaps: list[float] = []
    for passage, split in plan:
        stats["passages"] += 1
        text = _lookup(cache, synth.build_request(passage, settings.qa_model), client, stats, "")
        if text is None:
            continue
        parsed = synth.parse_response(text)
        if parsed is None:
            stats["parse_errors"] += 1
            continue
        if parsed.get("skip"):
            stats["skipped"] += 1
            continue
        stats["generated"] += 1
        question = synth.make_question(passage, parsed, split)
        overlap = lexical_overlap(question.query, passage.text)
        overlaps.append(overlap)
        reason = _rejection(question, parsed["evidence"], passage, overlap, settings)
        if reason:
            stats[f"rejected_{reason}"] += 1
            continue
        passed.append(Candidate(question, passage, overlap))
    unique = dedup(passed, key=lambda c: c.question.query, group=lambda c: c.question.paper_id)
    stats["rejected_duplicate"] += len(passed) - len(unique)
    return unique, overlaps


def judge_candidates(
    settings: Settings,
    candidates: Iterable[Candidate],
    stats: Counter[str],
    client: LLMClient | None = None,
) -> dict[str, bool | None]:
    """The judge's verdict per val/test query_id: True/False, or None if missing/unparseable.

    One request per candidate (standalone); the judge_* stats count candidates.
    """
    cache = JsonlCache(cache_dir(settings), judge.KIND)
    verdicts: dict[str, bool | None] = {}
    parse_errors = 0
    for c in candidates:
        if c.question.split not in JUDGED_SPLITS:
            continue
        req = judge.build_judge_request(c.question, settings.judge_model)
        text = _lookup(cache, req, client, stats, "judge_")
        verdict = None if text is None else judge.parse_standalone(text, c.question.query)
        if text is not None:
            if verdict is None:
                stats["judge_parse_errors"] += 1
                parse_errors += 1
            else:
                stats["judge_accepted" if verdict else "judge_rejected"] += 1
        verdicts[c.question.query_id] = verdict
    if parse_errors:
        log.warning(
            "%d judge replies are unparseable: those val/test questions are dropped. The replies "
            "are cached; change the judge prompt version to redo them.",
            parse_errors,
        )
    return verdicts


def _requests(
    settings: Settings, kind: Kind, split: Split | None = None, limit: int | None = None
) -> list[LLMRequest]:
    """The LLM requests of the current plan (cached or not).

    synth: one request per selected passage. judge: one (standalone) per val/test candidate that
    passed the filters (so the synth responses must be imported first).
    """
    if kind == "synth":
        plan = plan_passages(settings, split, limit)
        return [synth.build_request(p, settings.qa_model) for p, _ in plan]
    if kind == "judge":
        if split == "train":  # the CLI checks this first (typer.BadParameter)
            raise ValueError("the judge only checks val and test questions")
        plan = plan_passages(settings, split, limit, splits=JUDGED_SPLITS)
        candidates, _ = build_candidates(settings, plan, Counter())
        return [judge.build_judge_request(c.question, settings.judge_model) for c in candidates]
    raise ValueError(f"kind must be synth or judge, got {kind!r}")


def run_synth_export(
    settings: Settings, kind: Kind = "synth", split: Split | None = None, limit: int | None = None
) -> dict[str, Any]:
    """Write the requests that are not cached yet to `data/eval/batches/<kind>_requests.jsonl`."""
    reqs = _requests(settings, kind, split, limit)
    cache = JsonlCache(cache_dir(settings), kind)
    todo = [r for r in reqs if r.key not in cache]
    path = requests_path(settings, kind)
    export_requests(todo, path)
    return {
        "kind": kind,
        "requests": len(reqs),
        "cached": len(reqs) - len(todo),
        "exported": len(todo),
        "path": str(path),
    }


def kind_from_filename(path: Path) -> Kind:
    kinds: tuple[Kind, ...] = ("synth", "judge")
    for kind in kinds:
        if path.name.startswith(kind):
            return kind
    raise ValueError(f"cannot tell the kind from {path.name!r}; pass --kind synth|judge")


def run_import(
    settings: Settings, responses_path: Path, kind: Kind | None = None
) -> dict[str, Any]:
    """Load Colab responses `{key, text}` into the cache, keeping only keys we would ask.

    Keys are checked against every request of the current plan (all papers and splits), not
    only the last export, so a responses file covering more than one export (e.g. a `--split
    val` export, then a full run) keeps all its answers. Keys of the last exported requests
    file are accepted too (e.g. exported with a model override). Without papers.jsonl the plan
    can't be rebuilt and only the requests file is used. Writes `metrics/eval_import_<kind>.json`.
    """
    kind = kind or kind_from_filename(responses_path)
    known: dict[str, LLMRequest] = {}
    sources = []
    if settings.papers_path.exists():
        known |= {r.key: r for r in _requests(settings, kind)}
        sources.append("plan")
    reqs_path = requests_path(settings, kind)
    if reqs_path.exists():
        with reqs_path.open() as f:
            exported = [LLMRequest.model_validate_json(line) for line in f if line.strip()]
        known |= {r.key: r for r in exported}
        sources.append("requests_file")
    if not sources:
        raise FileNotFoundError(
            f"neither {settings.papers_path} nor {reqs_path} exists: import needs the requests"
        )
    cache = JsonlCache(cache_dir(settings), kind)
    counts = import_responses(responses_path, cache, known.values())
    stats = {
        "kind": kind,
        "responses_file": str(responses_path),
        "known_keys_from": sources,
        "known_requests": len(known),
        **counts,
        "cache_size": len(cache),
    }
    _write_metrics(settings, f"eval_import_{kind}", stats)
    return stats


def _llm_client(settings: Settings, kind: Kind) -> LLMClient:
    """Generator: `qa_model` with `llm_api_key`; judge: `judge_model` with `judge_api_key`."""
    model, secret = (
        (settings.qa_model, settings.llm_api_key)
        if kind == "synth"
        else (settings.judge_model, settings.judge_api_key)
    )
    key = secret.get_secret_value() if secret else None
    return LiteLLMClient(model, settings.llm_rpm, api_key=key)


def missing_problems(settings: Settings, result: dict[str, Any]) -> tuple[list[str], float, bool]:
    """What a cache-only `run_synth` result lacks: (problems, missing rate, blocking).

    The missing rate is the share of LLM requests (generator + judge) without a usable answer:
    not run yet, or errored on Colab (error rows are not cached, so they are misses too). It
    blocks when no generator answer is cached or the rate exceeds `synth_max_missing_rate`;
    below that, the problems are only warnings.
    """
    misses, judge_missing = result["cache_misses"], result["judge"]["missing"]
    problems = []
    if result["cache_hits"] == 0:
        problems.append("no generator answer is cached")
    if misses:
        problems.append(f"{misses} generator answers are missing")
    if judge_missing:
        problems.append(f"{judge_missing} val/test questions are not judged yet")
    total = result["requests"] + result["judge"]["requests"]
    rate = (misses + judge_missing) / total if total else 0.0
    blocking = result["cache_hits"] == 0 or rate > settings.synth_max_missing_rate
    return problems, rate, blocking


def run_synth(
    settings: Settings, live: bool = False, limit: int | None = None, allow_partial: bool = False
) -> dict[str, Any]:
    """Build the synthetic questions from the cache (`live`: call the LLMs for cache misses).

    Without `live`, a run missing too many answers (`missing_problems`) is `blocked` unless
    `allow_partial`: it then writes to `partial_paths` instead, so the DVC outputs
    (synth_questions.jsonl, metrics/eval_synth.json) keep their last complete version.
    """
    stats: Counter[str] = Counter()
    qa_client = _llm_client(settings, "synth") if live else None
    judge_client = _llm_client(settings, "judge") if live else None

    plan = plan_passages(settings, limit=limit, stats=stats)
    candidates, overlaps = build_candidates(settings, plan, stats, qa_client)
    verdicts = judge_candidates(settings, candidates, stats, judge_client)
    kept = [
        c
        for c in candidates
        if c.question.split not in JUDGED_SPLITS or verdicts.get(c.question.query_id) is True
    ]

    kept_by_split = Counter(c.question.split for c in kept)
    result: dict[str, Any] = {
        "qa_model": settings.qa_model,
        "judge_model": settings.judge_model,
        "prompt_versions": {"synth": synth.PROMPT_VERSION, "judge": judge.JUDGE_PROMPT_VERSION},
        "papers": stats["papers"],
        "qasper_papers_excluded": stats["qasper_papers_excluded"],
        "passages": stats["passages"],
        "requests": stats["passages"],  # one generator request per passage
        "cache_hits": stats["cache_hits"],
        "cache_misses": stats["cache_misses"],  # not generated yet: export, run on Colab, import
        "live_calls": stats["live_calls"],
        "generated": stats["generated"],
        "skipped": stats["skipped"],
        "parse_errors": stats["parse_errors"],
        "rejected": {r: stats[f"rejected_{r}"] for r in REJECTION_REASONS},
        "passed_filters": len(candidates),
        "judge": {  # counts candidates (one LLM request each)
            "requests": sum(c.question.split in JUDGED_SPLITS for c in candidates),
            "cache_hits": stats["judge_cache_hits"],
            "missing": stats["judge_cache_misses"],  # excluded from val/test until judged
            "live_calls": stats["judge_live_calls"],
            "accepted": stats["judge_accepted"],
            "rejected": stats["judge_rejected"],
            "parse_errors": stats["judge_parse_errors"],
        },
        "kept": {**{str(s): kept_by_split[s] for s in SPLITS}, "total": len(kept)},
        "max_overlap": settings.synth_max_overlap,
        "overlap_p50": _p50(overlaps),  # all generated questions
        "overlap_p50_kept": _p50([c.overlap for c in kept]),
        "overlap_note": "overlap with the source passage. " + OVERLAP_NOTE,
    }
    problems, rate, blocking = missing_problems(settings, result)
    blocked = blocking and not live and not allow_partial
    questions_path, metrics_path = (
        partial_paths(settings)
        if blocked
        else (synth_questions_path(settings), settings.metrics_dir / "eval_synth.json")
    )
    result |= {
        "missing_rate": round(rate, 4),
        "max_missing_rate": settings.synth_max_missing_rate,
        "missing_problems": problems,
        "over_missing_limit": blocking,
        "blocked": blocked,  # written to partial_paths, not the DVC outputs
        "questions_path": str(questions_path),
        "metrics_path": str(metrics_path),
    }
    _write_jsonl(questions_path, (c.question for c in kept))
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


# ---------- labels: evidence -> chunk ids ----------


def run_label(settings: Settings) -> dict[str, Any]:
    """Map each question's evidence to chunk ids and write `data/eval/{train,val,test}.jsonl`.

    Questions whose evidence matches no chunk are dropped and counted (`unmapped_rate`).
    Fails if a paper ends up in two splits.
    """
    questions = read_questions(qasper_questions_path(settings))
    questions += read_questions(synth_questions_path(settings))
    if not questions:
        raise ValueError("no questions: run `paperpilot eval qasper` and `paperpilot eval synth`")
    by_paper: dict[str, list[Question]] = defaultdict(list)
    for q in questions:
        by_paper[q.paper_id].append(q)

    labelled: dict[str, tuple[EvalQuery, float]] = {}  # query_id -> (row, overlap)
    partial: set[str] = set()  # mapped, but some evidence items were not found
    ambiguous: Counter[tuple[Split, Source]] = Counter()  # evidence items in too many chunks
    seen: set[str] = set()
    chunks_by_paper = groupby(_read_chunks(settings.chunks_path), key=attrgetter("paper_id"))
    for paper_id, group in track(chunks_by_paper, description="Mapping evidence to chunks"):
        if paper_id in seen:
            raise ValueError(f"chunks of {paper_id} are not contiguous in {settings.chunks_path}")
        seen.add(paper_id)
        if paper_id not in by_paper:
            continue
        chunks = PaperChunks.build(list(group))  # normalized once per paper, not per question
        text_of = {c.chunk_id: c.text for c in chunks.chunks}
        order = {c.chunk_id: i for i, c in enumerate(chunks.chunks)}
        for q in by_paper[paper_id]:
            items = match_evidence(
                q,
                chunks,
                settings.label_min_coverage,
                settings.label_fallback_coverage,
                settings.label_max_chunks_per_evidence,
            )
            ambiguous[(q.split, q.source)] += sum(ids is None for ids in items)
            positives = sorted({c for ids in items for c in ids or []}, key=order.__getitem__)
            if not positives:
                continue
            if not all(items):  # an item not found ([]) or ambiguous (None)
                partial.add(q.query_id)
            row = EvalQuery(
                query_id=q.query_id,
                query=q.query,
                positive_chunk_ids=positives,
                answer=q.answer,
                source=q.source,
                paper_id=q.paper_id,
                evidence=q.evidence,
            )
            # The question as written (QASPER's query also names the paper) vs its positives.
            overlap = lexical_overlap(q.raw_question, "\n\n".join(text_of[c] for c in positives))
            labelled[q.query_id] = (row, overlap)

    rows: dict[Split, list[tuple[EvalQuery, float]]] = {s: [] for s in SPLITS}
    totals: Counter[tuple[Split, Source]] = Counter()
    unmapped: Counter[tuple[Split, Source]] = Counter()
    partially: Counter[tuple[Split, Source]] = Counter()
    for q in questions:
        totals[(q.split, q.source)] += 1
        if q.query_id in labelled:
            rows[q.split].append(labelled[q.query_id])
            partially[(q.split, q.source)] += q.query_id in partial
        else:
            unmapped[(q.split, q.source)] += 1
    check_disjoint({s: {r.paper_id for r, _ in rows[s]} for s in SPLITS})

    for split in SPLITS:
        _write_jsonl(split_path(settings, split), (r for r, _ in rows[split]))

    def rate(n: int, total: int) -> float | None:
        return round(n / total, 4) if total else None

    splits_stats: dict[str, Any] = {}
    for split in SPLITS:
        queries = [r for r, _ in rows[split]]
        n = len(queries)
        n_positives = [len(r.positive_chunk_ids) for r in queries]
        splits_stats[split] = {
            "queries": n,
            "papers": len({r.paper_id for r in queries}),
            "by_source": {src: sum(r.source == src for r in queries) for src in SOURCES},
            "avg_positives": round(statistics.fmean(n_positives), 3) if queries else None,
            "p95_positives": _p95(n_positives),
            "max_positives": max(n_positives, default=None),
            "multi_positive_share": rate(sum(k > 1 for k in n_positives), n),
            "unmapped": {src: unmapped[(split, src)] for src in SOURCES},
            # kept, but some evidence items matched no chunk (or too many)
            "partially_mapped": {src: partially[(split, src)] for src in SOURCES},
            "evidence_items_ambiguous": {src: ambiguous[(split, src)] for src in SOURCES},
            "unmapped_rate": {
                src: rate(unmapped[(split, src)], totals[(split, src)]) for src in SOURCES
            },
            "overlap_p50": {
                src: _p50([o for r, o in rows[split] if r.source == src]) for src in SOURCES
            },
        }
    stats: dict[str, Any] = {
        "queries": sum(len(r) for r in rows.values()),
        "questions": len(questions),
        "unmapped_rate": {
            src: rate(
                sum(unmapped[(s, src)] for s in SPLITS), sum(totals[(s, src)] for s in SPLITS)
            )
            for src in SOURCES
        },
        "papers_in_two_splits": 0,  # check_disjoint raised otherwise
        # positive_chunk_ids are only valid for these chunks (chunk ids are positions)
        "chunks_digest": _sha256([settings.chunks_path]),
        "label_max_chunks_per_evidence": settings.label_max_chunks_per_evidence,
        "overlap_note": "overlap_p50 = overlap of the question with its positives. " + OVERLAP_NOTE,
        "splits": splits_stats,
    }
    metrics_path = _write_metrics(settings, "eval_dataset", stats)
    _log_dataset_run(settings, stats, metrics_path, {s: [r for r, _ in rows[s]] for s in SPLITS})
    return stats


def _log_dataset_run(
    settings: Settings,
    stats: dict[str, Any],
    metrics_path: Path,
    rows: dict[Split, list[EvalQuery]],
) -> None:
    files = [split_path(settings, s) for s in SPLITS]
    digest = _sha256(files)
    with mlflow_run(settings, "eval-dataset", "label") as mlflow:
        mlflow.log_params(
            {
                "eval_seed": settings.eval_seed,
                "eval_split_ratios": settings.eval_split_ratios,
                "synth_passages_per_paper": settings.synth_passages_per_paper,
                "synth_max_overlap": settings.synth_max_overlap,
                "label_min_coverage": settings.label_min_coverage,
                "label_fallback_coverage": settings.label_fallback_coverage,
                "label_max_chunks_per_evidence": settings.label_max_chunks_per_evidence,
                "synth_min_evidence_words": settings.synth_min_evidence_words,
                "qasper_splits": settings.qasper_splits,
                "qa_model": settings.qa_model,
                "judge_model": settings.judge_model,
                "synth_prompt_version": synth.PROMPT_VERSION,
                "judge_prompt_version": judge.JUDGE_PROMPT_VERSION,
                "chunk_max_tokens": settings.chunk_max_tokens,
                "chunk_overlap_tokens": settings.chunk_overlap_tokens,
            }
        )
        mlflow.log_metrics(flatten_metrics(stats))
        mlflow.set_tag("dataset_digest", digest)
        mlflow.set_tag("chunks_digest", stats["chunks_digest"])
        mlflow.log_artifact(str(metrics_path))
        synth_metrics = settings.metrics_dir / "eval_synth.json"
        if synth_metrics.exists():  # how the synthetic questions were made and filtered
            mlflow.log_metrics(flatten_metrics(json.loads(synth_metrics.read_text()), "synth."))
            mlflow.log_artifact(str(synth_metrics))
        rng = random.Random(settings.eval_seed)
        for split, queries in rows.items():
            sample = rng.sample(queries, min(SAMPLES_PER_SPLIT, len(queries)))
            mlflow.log_dict([r.model_dump() for r in sample], f"samples/{split}.json")
        _log_inputs(mlflow, settings, rows)


def _log_inputs(mlflow: Any, settings: Settings, rows: dict[Split, list[EvalQuery]]) -> None:
    """Link the run to each split file (name + content digest) in MLflow's dataset tracking."""
    try:
        import pandas as pd

        for split, queries in rows.items():
            path = split_path(settings, split)
            frame = pd.DataFrame([r.model_dump() for r in queries])
            with warnings.catch_warnings():  # "source can be interpreted in multiple ways"
                warnings.simplefilter("ignore", UserWarning)
                dataset = mlflow.data.from_pandas(
                    frame, source=str(path), name=f"eval-{split}", digest=_sha256([path])[:16]
                )
            mlflow.log_input(dataset, context=split)
    except Exception as exc:  # the dataset_digest tag already identifies the data
        log.warning("Could not log the datasets as MLflow inputs: %s", exc)


# ---------- retrieval evaluation ----------

METRICS = ("recall@5", "recall_frac@5", "mrr@10", "ndcg@10")
RETRIEVE_K = 10


def score_query(ranked: Sequence[str], positives: Collection[str]) -> dict[str, float]:
    """Per-query scores. "recall@5" is the HIT rate (any positive in the top 5), our headline."""
    return {
        "recall@5": hit_at_k(ranked, positives, 5),
        "recall_frac@5": recall_at_k(ranked, positives, 5),
        "mrr@10": mrr_at_k(ranked, positives, 10),
        "ndcg@10": ndcg_at_k(ranked, positives, 10),
    }


def aggregate(
    queries: Sequence[EvalQuery],
    scores: Sequence[Mapping[str, float | None]],
    seed: int,
    metrics: Sequence[str] = METRICS,
    by_source: bool = True,
    with_counts: bool = False,
) -> dict[str, Any]:
    """Mean and 95% paper-level bootstrap CI of each metric, per source and over all queries.

    A None score means the metric does not apply to that query (e.g. faithfulness of an
    abstention): it is left out of that metric's mean. `with_counts` adds `n`, the number of
    scored queries, to each metric; a metric no query has gets null mean and CI.
    `by_source=False` returns only "all".
    """
    out: dict[str, Any] = {}
    for source in (*SOURCES, "all") if by_source else ("all",):
        idx = [i for i, q in enumerate(queries) if source == "all" or q.source == source]
        if not idx:
            continue
        groups = [queries[i].paper_id for i in idx]
        entry: dict[str, Any] = {"queries": len(idx), "papers": len(set(groups))}
        for name in metrics:
            scored = [i for i in idx if scores[i][name] is not None]
            values = [float(scores[i][name]) for i in scored]  # type: ignore[arg-type]
            stat: dict[str, Any] = {"n": len(scored)} if with_counts else {}
            if not scored:
                stat |= {"mean": None, "ci_low": None, "ci_high": None}
            else:
                paper_ids = [queries[i].paper_id for i in scored]
                mean, low, high = bootstrap_ci(values, paper_ids, seed=seed)
                stat |= {"mean": round(mean, 4), "ci_low": round(low, 4), "ci_high": round(high, 4)}
            entry[name] = stat
        out[source] = entry
    return out


class _ChunkLookup(Protocol):
    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]: ...


MAX_POSITIVE_TEXT_FAILURES = 0.01  # share of queries whose evidence is not in their positives


def check_chunks_digest(settings: Settings) -> str:
    """The digest of chunks.jsonl; raise if the labels or the index come from another version.

    Chunk ids are positions (`<paper_id>#<n>`), so re-chunking renumbers them: labels
    (`metrics/eval_dataset.json`) and the index of `settings.retriever` (its manifest; for a
    base index without one, `metrics/index.json` when it records the digest) must both have
    been built from the current chunks.jsonl. A non-base retriever shares the base BM25 index,
    so the base index is checked too.
    """
    dataset_metrics = settings.metrics_dir / "eval_dataset.json"
    for path, command in ((settings.chunks_path, "chunk"), (dataset_metrics, "eval label")):
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `paperpilot {command}` (dvc repro)")
    current = _sha256([settings.chunks_path])
    labelled = json.loads(dataset_metrics.read_text()).get("chunks_digest")
    if labelled != current:
        raise ValueError(
            f"the eval labels were made from another chunks.jsonl than {settings.chunks_path} "
            "(chunks_digest in eval_dataset.json differs); rerun `paperpilot eval label`"
        )
    base = settings.model_copy(update={"retriever": retrievers.BASE})
    checked = [base] if settings.retriever == retrievers.BASE else [settings, base]
    for s in checked:
        manifest = retrievers.read_manifest(s)
        if manifest is not None:
            source, indexed = "its manifest", manifest.get("chunks_digest")
        elif s.retriever != retrievers.BASE:
            raise FileNotFoundError(
                f"no index for retriever {s.retriever!r}; run "
                f"`paperpilot index --retriever {s.retriever}`"
            )
        else:
            index_metrics = settings.metrics_dir / "index.json"
            if not index_metrics.exists():
                continue
            source = "index.json"
            indexed = json.loads(index_metrics.read_text()).get("chunks_digest")
        if indexed is not None and indexed != current:
            raise ValueError(
                f"the {s.retriever!r} index was built from another chunks.jsonl than "
                f"{settings.chunks_path} (chunks_digest in {source} differs); rerun "
                f"`paperpilot index --retriever {s.retriever}`"
            )
    return current


def check_positives_indexed(
    retriever: _ChunkLookup, queries: Sequence[EvalQuery], split: str, batch: int = 1000
) -> dict[str, Chunk]:
    """The indexed positive chunks by id; raise if a positive chunk id is not in the index.

    Chunk ids are positions (`<paper_id>#<n>`): labels made from another chunks.jsonl than the
    index would score silently wrong, so fail loudly instead.
    """
    wanted = sorted({cid for q in queries for cid in q.positive_chunk_ids})
    found: dict[str, Chunk] = {}
    for start in range(0, len(wanted), batch):
        found |= retriever.get_chunks(wanted[start : start + batch])
    missing = [cid for cid in wanted if cid not in found]
    if missing:
        raise ValueError(
            f"{len(missing)} of the {len(wanted)} positive chunk ids in {split}.jsonl are not in "
            f"the index (e.g. {', '.join(missing[:5])}): the labels and the index come from "
            "different chunks.jsonl files; rerun `paperpilot index` / `eval label` (dvc repro)"
        )
    return found


def check_positives_text(
    queries: Sequence[EvalQuery], chunks: dict[str, Chunk], min_cov: float, split: str
) -> None:
    """Raise if, for more than 1% of the queries, no indexed positive holds the evidence.

    Same ids with other text (an index from another chunker run) pass the id check; this
    compares the indexed text itself: at least one positive must cover one evidence item
    at >= `min_cov` (`label_fallback_coverage`, the lowest coverage a label can have).
    """
    failed = [
        q.query_id
        for q in queries
        if not any(
            coverage(evidence, chunks[cid].text) >= min_cov
            for cid in q.positive_chunk_ids
            if cid in chunks
            for evidence in q.evidence
        )
    ]
    if len(failed) > MAX_POSITIVE_TEXT_FAILURES * len(queries):
        raise ValueError(
            f"{len(failed)} of the {len(queries)} queries in {split}.jsonl have no indexed "
            f"positive chunk holding their evidence (e.g. {', '.join(failed[:5])}): the index "
            "text differs from the chunks the labels were made from; rerun `paperpilot index` "
            "/ `eval label` (dvc repro)"
        )


def rankings_path(settings: Settings, split: Split, retriever: str) -> Path:
    """Per-query rankings of a retrieval eval, for paired comparisons between retrievers."""
    return settings.eval_dir / "rankings" / f"{split}-{retriever}.jsonl"


def retrieval_metrics_name(split: Split, retriever: str) -> str:
    """Where a retrieval eval's metrics go (under `metrics/`).

    - test (final runs only): `final_test-<name>`, so the base test run never overwrites the
      val DVC metric;
    - base: `eval_retrieval` (the DVC metric) on val, `eval_retrieval-<split>` on other splits;
    - other retrievers: `embedder/eval-<split>-<name>`.
    """
    if split == "test":
        return f"final_test-{retriever}"
    if retriever == retrievers.BASE:
        return "eval_retrieval" if split == "val" else f"eval_retrieval-{split}"
    return f"embedder/eval-{split}-{retriever}"


def run_retrieval(
    settings: Settings,
    split: Split = "val",
    modes: Sequence[SearchMode] = SEARCH_MODES,
    retriever: str | None = None,
    *,
    final: bool = False,
    reopen: bool = False,
) -> dict[str, Any]:
    """Score every search mode on a split with `retriever` (default: settings.retriever).

    Writes the metrics (`retrieval_metrics_name`: `metrics/eval_retrieval.json` for base on val),
    the per-query rankings and scores (`rankings_path`) and logs to MLflow. The test split is
    held out for the final evaluation: it needs `final=True`, and is scored once per retriever:
    if its test metrics or rankings exist, it needs `reopen=True` (the old files are kept as
    `<name>.<timestamp>.prev` and the new metrics record `reopened`).
    """
    from paperpilot.indexing import pipeline as indexing  # Qdrant + the embedding model

    if split == "test" and not final:
        raise ValueError("the test split is held out for the final evaluation: pass final=True")
    name = retrievers.check_name(retriever or settings.retriever)
    now = datetime.now(UTC)
    test_outputs = [
        settings.metrics_dir / f"{retrieval_metrics_name(split, name)}.json",
        rankings_path(settings, split, name),
    ]
    previous = [p for p in test_outputs if p.exists()] if split == "test" else []
    if previous and not reopen:
        raise FileExistsError(
            f"{previous[0]} exists: the test split is scored once. Pass --reopen to rerun it "
            "(recorded in the file; the old one is kept as .prev)"
        )
    unknown = set(modes) - set(SEARCH_MODES)
    if unknown:
        raise ValueError(f"unknown search modes: {sorted(unknown)}")
    settings = settings.model_copy(update={"retriever": name})
    queries = read_eval_split(settings, split)
    if not queries:
        raise ValueError(f"{split_path(settings, split)} is empty")
    chunks_digest = check_chunks_digest(settings)
    searcher = indexing.load_retriever(settings)
    positives = check_positives_indexed(searcher, queries, split)
    check_positives_text(queries, positives, settings.label_fallback_coverage, split)

    results: dict[str, Any] = {}
    rows: list[dict[str, Any]] = [
        {"query_id": q.query_id, "source": q.source, "paper_id": q.paper_id, "modes": {}}
        for q in queries
    ]
    for mode in modes:
        scores = []
        for q, row in zip(track(queries, description=f"Searching ({mode})"), rows, strict=True):
            hits = searcher.search(q.query, k=RETRIEVE_K, mode=mode)
            ranked = [h.chunk.chunk_id for h in hits]
            scores.append(score_query(ranked, q.positive_chunk_ids))
            row["modes"][mode] = {"ranked": ranked, "scores": scores[-1]}
        results[mode] = aggregate(queries, scores, settings.eval_seed)

    info = retrievers.retriever_info(settings)
    stats = {
        "split": split,
        "queries": len(queries),
        **info,
        "chunks_digest": chunks_digest,
        "note": "recall@5 = hit rate (any positive in the top 5); recall_frac@5 = share found",
        "modes": results,
    }
    if split == "test":
        stats["reopened"] = bool(previous)
        stats["reopened_at"] = now.isoformat(timespec="seconds") if previous else None
    for path in previous:
        keep_previous(path, prev_stamp(now))
    ranks_path = rankings_path(settings, split, name)
    _write_jsonl(ranks_path, rows)
    metrics_path = _write_metrics(settings, retrieval_metrics_name(split, name), stats)
    run_name = f"{split}-{'+'.join(modes)}" + ("" if name == retrievers.BASE else f"-ret_{name}")
    with mlflow_run(settings, "eval-retrieval", run_name) as mlflow:
        mlflow.log_params(
            {
                "split": split,
                "modes": ",".join(modes),
                "retriever": name,
                "embedding_model": info["embedding_model"],
                "search_candidates": settings.search_candidates,
                "rrf_k": settings.rrf_k,
                "bootstrap_seed": settings.eval_seed,
            }
        )
        mlflow.log_metrics(flatten_metrics(results))
        mlflow.set_tag("dataset_digest", _sha256([split_path(settings, split)]))
        mlflow.set_tag("chunks_digest", chunks_digest)
        if info["model_digest"]:
            mlflow.set_tag("model_digest", info["model_digest"])
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(ranks_path))
    return stats


# ---------- hand audit ----------


def audit_sample(settings: Settings, n: int) -> list[tuple[Candidate, bool]]:
    """n random judged val/test synthetic candidates (accepted AND rejected) with the verdict.

    Sampling both lets the audit measure agreement with the judge, not just its precision.
    """
    plan = plan_passages(settings, splits=JUDGED_SPLITS)
    candidates, _ = build_candidates(settings, plan, Counter())
    verdicts = judge_candidates(settings, candidates, Counter())
    judged = [
        (c, verdict)
        for c in candidates
        if (verdict := verdicts.get(c.question.query_id)) is not None
    ]
    return random.Random(settings.eval_seed).sample(judged, min(n, len(judged)))


def audit_row(candidate: Candidate, verdict: bool, human: bool, judge_model: str) -> dict[str, Any]:
    """One audit.jsonl row: the question, the human's answer and (for the record) the judge's.

    The summary compares the human with the CURRENT judge, not this saved verdict.
    """
    return {
        "query_id": candidate.question.query_id,
        "query": candidate.question.query,
        "paper_id": candidate.question.paper_id,
        "split": candidate.question.split,
        "passage_id": candidate.passage.passage_id,
        "judge": verdict,
        "judge_prompt_version": judge.JUDGE_PROMPT_VERSION,
        "judge_model": judge_model,
        "human": human,
    }


def read_audit_rows(path: Path) -> list[dict[str, Any]]:
    """Saved rows; unreadable lines (e.g. a truncated last one) are skipped with a warning."""
    if not path.exists():
        return []
    rows = []
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = None
        if not isinstance(row, dict) or "query_id" not in row:
            log.warning("%s line %d is unreadable; ignoring it", path, lineno)
            continue
        rows.append(row)
    return rows


def append_audit_row(path: Path, row: dict[str, Any]) -> None:
    """Append one row and flush it to disk now, so a crash or Ctrl-C loses no answer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0, 2)
        if f.tell() > 0:  # start on a fresh line if the last one was truncated
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write((json.dumps(row) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())


def audit_summary(
    rows: Iterable[dict[str, Any]], path: Path, current: dict[str, bool]
) -> dict[str, Any]:
    """Agreement of saved human answers with the CURRENT judge, and the human accept rate.

    `current` maps the current sample's query_ids to the current judge's verdicts; only rows for
    those ids count (latest row per query_id). A human answer belongs to its question (query_id
    hashes the text), so it is reused on resume even if the judge has changed since.
    """
    latest = {r["query_id"]: r for r in rows if r["query_id"] in current}
    kept = list(latest.values())
    n = len(kept)
    agree = sum(current[r["query_id"]] == r["human"] for r in kept)
    return {
        "items": n,
        "agreement": round(agree / n, 4) if n else None,
        "human_accept_rate": round(sum(bool(r["human"]) for r in kept) / n, 4) if n else None,
        "path": str(path),
    }
