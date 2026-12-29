"""Part 4 answer-quality eval: generate answers for sampled QASPER questions, then judge them.

Two contexts per question:
- `retrieved`: the RAG pipeline as users see it (top-k search, then the LLM).
- `oracle`: the gold positive chunks as the context. The gap oracle - retrieved is what better
  retrieval could still win; a low oracle score points at the generator or the prompt instead.

All generations run first, then all judging, so a local Ollama does not swap between the
generator and the judge model for every question. Results are split by retrieval hit / miss
(a positive chunk in the retrieved top-k), with paper-level bootstrap CIs.

Question sets over the eligible val questions (`select_questions`), so prompt tuning cannot
overfit the numbers it is judged on:
- `baseline`: the seeded sample of BASELINE_SIZE (200) questions, the reference. `--sample N`
  takes the first N of the same draw, so a smaller sample is always a subset of the baseline
  and never leaks into tune / confirm.
- `tune`: a seeded 200 of the other questions from the baseline's papers, for trying variants.
- `confirm`: every question from papers not in the baseline, for one final check of a winner.
Only the default run (`DEFAULT_RUN`: val, baseline, all 200 questions, both contexts, rag-v1,
k=5, dense, correct-v2, faithful-v2, the default generator and judge models, the base
retriever, no reranker) writes `metrics/eval_answers.json` and `data/rag/answers_val.jsonl`
(the DVC stage); any other run goes to `data/rag/runs/<run_name(...)>/`. Changing only a judge
version reuses the cached generations: only that judge is called again.

Primary metric: `correctness_strict`, the judge's score with abstentions forced to 0 (the judge
sometimes gives credit to "I don't know."). Citation, length and hedge metrics are computed on
answered (non-abstained) rows only.
"""

import json
import logging
import random
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from rich.progress import track

from paperpilot.config import Settings
from paperpilot.evaluation import answers
from paperpilot.evaluation.answers import (
    answer_words,
    clean_reference,
    is_hedge,
    is_yes_no_reference,
    opens_yes_no,
    token_f1,
    token_recall,
    yes_no_match,
)
from paperpilot.evaluation.llm import JsonlCache, LiteLLMClient, LLMClient
from paperpilot.evaluation.metrics import paired_bootstrap_diff
from paperpilot.evaluation.pipeline import (
    _ChunkLookup,
    _p50,
    _p95,
    _sha256,
    _write_jsonl,
    _write_metrics,
    aggregate,
    check_chunks_digest,
    check_positives_indexed,
    check_positives_text,
    flatten_metrics,
    mlflow_run,
    read_eval_split,
    split_path,
)
from paperpilot.evaluation.schema import EvalQuery, Split
from paperpilot.indexing.retrievers import BASE, check_name, retriever_info
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import SearchMode
from paperpilot.rag import pipeline as rag_pipeline
from paperpilot.rag.pipeline import ContextTooLongError, EmptyReplyError, RagPipeline
from paperpilot.rag.prompt import PROMPT_VERSION
from paperpilot.rag.schema import RagAnswer
from paperpilot.reranking import names as reranking_names
from paperpilot.reranking.names import NONE

log = logging.getLogger(__name__)

Context = Literal["retrieved", "oracle"]
CONTEXTS: tuple[Context, ...] = ("retrieved", "oracle")
SUBSETS = ("all", "retrieval_hit", "retrieval_miss")
QuestionSet = Literal["baseline", "tune", "confirm"]
QUESTION_SETS: tuple[QuestionSet, ...] = ("baseline", "tune", "confirm")
BASELINE_SIZE = 200  # questions in the baseline set (the DVC stage's --sample)
TUNE_SIZE = 200
# The models of the baseline run (the Settings defaults); other models go to a run dir.
DEFAULT_LLM_MODEL = "ollama_chat/qwen2.5:7b"
DEFAULT_JUDGE_MODEL = "ollama_chat/llama3.1:8b"
# Per-question metrics; None = does not apply (e.g. yes_no for a non yes/no reference).
METRICS = (
    "correctness_strict",  # primary: judge score, abstentions forced to 0
    "correctness",
    "faithfulness",
    "unsupported_answer",  # answered and judged not faithful (abstained: 0)
    "token_recall",
    "token_f1",
    "yes_no",  # yes/no questions: answer opens with the right yes/no
    "yes_no_opens",  # yes/no questions: answer opens with yes or no at all
    "yes_no_accuracy",  # yes/no questions whose answer opens with yes/no: right one?
    "has_citation",  # this and the rest: answered rows only
    "invalid_citation_rate",
    "cites_positive",
    "answer_words",
    "hedge",
    "abstained",
)
JUDGED = ("correctness", "faithfulness")
LOGGED_METRICS = (  # parts of the metrics JSON logged as MLflow metrics
    "sample",
    "retrieval_hit_rate",
    "contexts",
    "oracle_minus_retrieved",
    "abstention",
    "hedge",
    "latency",
    "generations",
    "unparseable",
    "judge_missing",
)


@dataclass(frozen=True)
class RunConfig:
    """What defines an answer-eval run. `DEFAULT_RUN` writes the DVC outputs."""

    split: Split = "val"
    question_set: str = "baseline"
    prompt_version: str = PROMPT_VERSION
    k: int = 5
    mode: str = "dense"
    correct_version: str = answers.CORRECT_PROMPT_VERSION
    faithful_version: str = answers.FAITHFUL_PROMPT_VERSION
    sample: int | None = BASELINE_SIZE  # baseline questions requested; None for tune / confirm
    contexts: tuple[str, ...] = CONTEXTS
    llm_model: str = DEFAULT_LLM_MODEL
    judge_model: str = DEFAULT_JUDGE_MODEL
    retriever: str = BASE  # settings.retriever: a fine-tuned embedder is never the default run
    reranker: str = NONE  # settings.reranker: a reranked run is never the default run (Part 6)


DEFAULT_RUN = RunConfig()
GenerationStatus = Literal["ok", "missing", "context_too_long", "error"]
GENERATION_STATUSES: tuple[GenerationStatus, ...] = ("ok", "missing", "context_too_long", "error")


@dataclass
class Generation:
    status: GenerationStatus
    chunks: list[Chunk]  # the context, in order ([1] first)
    answer: RagAnswer | None = None
    latency_s: float | None = None  # live LLM calls only (a cache hit takes no time)
    scores: dict[str, float | None] = field(default_factory=dict)


def answers_path(settings: Settings, split: Split) -> Path:
    return settings.rag_dir / f"answers_{split}.jsonl"


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "_", model)


def run_name(run: RunConfig) -> str:
    """`<split>-<set>-<prompt>-k<k>-<mode>`, plus whatever differs from `DEFAULT_RUN`: the judge
    versions, `n<sample>`, the contexts, `gen_<llm model>`, `judge_<judge model>` and
    `ret_<retriever>` and `rr_<reranker>`."""
    parts = [run.split, run.question_set, run.prompt_version, f"k{run.k}", run.mode]
    if run.correct_version != DEFAULT_RUN.correct_version:
        parts.append(run.correct_version)
    if run.faithful_version != DEFAULT_RUN.faithful_version:
        parts.append(run.faithful_version)
    if run.sample != (DEFAULT_RUN.sample if run.question_set == "baseline" else None):
        parts.append(f"n{run.sample}")
    if run.contexts != DEFAULT_RUN.contexts:
        parts.append("+".join(run.contexts))
    if run.llm_model != DEFAULT_RUN.llm_model:
        parts.append(f"gen_{_slug(run.llm_model)}")
    if run.judge_model != DEFAULT_RUN.judge_model:
        parts.append(f"judge_{_slug(run.judge_model)}")
    if run.retriever != DEFAULT_RUN.retriever:
        parts.append(f"ret_{run.retriever}")
    if run.reranker != DEFAULT_RUN.reranker:
        parts.append(f"rr_{run.reranker}")
    return "-".join(parts)


def run_dir(settings: Settings, name: str) -> Path:
    """Where a non-default run writes `metrics.json` and `answers.jsonl`."""
    return settings.rag_dir / "runs" / name


def is_default_run(run: RunConfig) -> bool:
    """True only for the run of the DVC stage (every field equal to `DEFAULT_RUN`)."""
    return run == DEFAULT_RUN


def eligible(queries: Sequence[EvalQuery]) -> list[EvalQuery]:
    """QASPER questions with a reference answer that has words left after cleaning."""
    return [
        q
        for q in queries
        if q.source == "qasper" and q.answer is not None and clean_reference(q.answer) is not None
    ]


def _draw(queries: Sequence[EvalQuery], n: int, seed: int) -> list[EvalQuery]:
    """n eligible questions in draw order (seeded, independent of file order)."""
    pool = sorted(eligible(queries), key=lambda q: q.query_id)
    return random.Random(seed).sample(pool, min(n, len(pool)))


def sample_queries(queries: Sequence[EvalQuery], n: int, seed: int) -> list[EvalQuery]:
    """n eligible questions, the same ones on every run (seeded, independent of file order)."""
    return sorted(_draw(queries, n, seed), key=lambda q: q.query_id)


def select_questions(
    queries: Sequence[EvalQuery],
    question_set: QuestionSet,
    baseline_size: int,
    seed: int,
    sample: int | None = None,
) -> list[EvalQuery]:
    """The questions of `question_set`, sorted by query_id; see the module docstring.

    `baseline_size` defines the baseline (and so tune / confirm); `sample` (the `--sample`
    option, baseline only) takes the first `sample` questions of the baseline's draw, so it is
    always a subset of the baseline (at most `baseline_size`).
    """
    if question_set == "baseline":
        if sample is not None and sample > baseline_size:
            raise ValueError(f"--sample must be at most the baseline's {baseline_size} questions")
        draw = _draw(queries, baseline_size, seed)
        picked = draw if sample is None else draw[:sample]
        return sorted(picked, key=lambda q: q.query_id)
    if sample is not None and sample != baseline_size:
        raise ValueError("--sample only applies to the baseline question set")
    if question_set not in QUESTION_SETS:
        raise ValueError(f"question set must be one of {QUESTION_SETS}, got {question_set!r}")
    baseline = sample_queries(queries, baseline_size, seed)
    ids = {q.query_id for q in baseline}
    papers = {q.paper_id for q in baseline}
    rest = [q for q in sorted(eligible(queries), key=lambda q: q.query_id) if q.query_id not in ids]
    if question_set == "confirm":
        return [q for q in rest if q.paper_id not in papers]
    pool = [q for q in rest if q.paper_id in papers]
    picked = random.Random(seed).sample(pool, min(TUNE_SIZE, len(pool)))
    return sorted(picked, key=lambda q: q.query_id)


def generate(rag: RagPipeline, query: str, chunks: list[Chunk], cache_only: bool) -> Generation:
    """One answer; a cache miss with `cache_only` or an overflowing prompt gives no answer."""
    if not chunks:  # nothing retrieved: the pipeline abstains without an LLM call
        return Generation("ok", chunks, rag.answer_from(query, chunks))
    try:
        req = rag.request(query, chunks)
    except ContextTooLongError as exc:
        log.warning("Skipping %r: %s", query, exc)
        return Generation("context_too_long", chunks)
    cached = rag.cached(req) is not None
    if cache_only and not cached:
        return Generation("missing", chunks)
    start = time.perf_counter()
    try:
        result = rag.answer_from(query, chunks)
    except EmptyReplyError as exc:
        log.warning("No answer for %r: %s", query, exc)
        return Generation("error", chunks)
    latency = None if cached else round(time.perf_counter() - start, 3)
    return Generation("ok", chunks, result, latency)


def _flag(value: bool | None) -> float | None:
    return None if value is None else float(value)


def deterministic_scores(q: EvalQuery, ans: RagAnswer) -> dict[str, float | None]:
    """The scores that need no judge. Citation, length and hedge scores are None for an
    abstention: an "I don't know." without citations is not a citation failure."""
    reference = cast(str, q.answer)
    text = ans.answer
    yes_no_question = is_yes_no_reference(reference)
    opens = opens_yes_no(text) if yes_no_question else None
    scores: dict[str, float | None] = {
        "token_recall": token_recall(reference, text),
        "token_f1": token_f1(reference, text),
        "yes_no": _flag(yes_no_match(reference, text)),
        "yes_no_opens": _flag(opens),
        "yes_no_accuracy": _flag(yes_no_match(reference, text)) if opens else None,
        "abstained": float(ans.abstained),
    }
    if ans.abstained:
        return scores | dict.fromkeys(
            ("has_citation", "invalid_citation_rate", "cites_positive", "answer_words", "hedge")
        )
    cited = len(ans.citations) + len(ans.invalid_citations)
    return scores | {
        "has_citation": float(bool(ans.citations)),
        "invalid_citation_rate": len(ans.invalid_citations) / cited if cited else None,
        "cites_positive": float(any(c.chunk_id in q.positive_chunk_ids for c in ans.citations)),
        "answer_words": float(answer_words(text)),
        "hedge": float(is_hedge(text)),
    }


def judged_scores(scores: dict[str, float | None]) -> dict[str, float | None]:
    """The scores derived from the judges' verdicts and the abstention flag.

    - correctness_strict: 0 for an abstention, else the judge's correctness.
    - unsupported_answer: 1 if answered and judged not faithful, 0 if abstained or faithful,
      None if answered without a verdict (no valid citation, or the verdict is missing).
    """
    abstained = scores["abstained"] == 1.0
    faithful = scores["faithfulness"]
    return {
        "correctness_strict": 0.0 if abstained else scores["correctness"],
        "unsupported_answer": 0.0 if abstained else (None if faithful is None else 1.0 - faithful),
    }


def _judge_options(settings: Settings) -> dict[str, Any]:
    """Ollama's context window for the judge (its small default silently cuts the prompt)."""
    return {"num_ctx": settings.llm_num_ctx} if settings.judge_model.startswith("ollama") else {}


def _judge_client(settings: Settings) -> LLMClient:
    key = settings.judge_api_key.get_secret_value() if settings.judge_api_key else None
    return LiteLLMClient(settings.judge_model, rpm=settings.llm_rpm, api_key=key)


def _summary(
    queries: Sequence[EvalQuery], scores: Sequence[dict[str, float | None]], seed: int
) -> dict[str, Any]:
    if not queries:
        return {"queries": 0, "papers": 0} | {
            name: {"n": 0, "mean": None, "ci_low": None, "ci_high": None} for name in METRICS
        }
    return aggregate(queries, scores, seed, METRICS, by_source=False, with_counts=True)["all"]


def _paired(
    queries: Sequence[EvalQuery],
    oracle: Sequence[dict[str, float | None]],
    retrieved: Sequence[dict[str, float | None]],
    seed: int,
) -> dict[str, Any]:
    """Oracle minus retrieved per metric, paired on the questions both scored."""
    out: dict[str, Any] = {}
    for name in METRICS:
        idx = [i for i in range(len(queries)) if None not in (oracle[i][name], retrieved[i][name])]
        if not idx:
            out[name] = {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
            continue
        mean, low, high = paired_bootstrap_diff(
            [cast(float, oracle[i][name]) for i in idx],
            [cast(float, retrieved[i][name]) for i in idx],
            [queries[i].paper_id for i in idx],
            seed=seed,
        )
        out[name] = {
            "n": len(idx),
            "mean": round(mean, 4),
            "ci_low": round(low, 4),
            "ci_high": round(high, 4),
        }
    return out


def _row(
    q: EvalQuery, retrieved_ids: list[str], hit: bool, gens: dict[Context, Generation]
) -> dict[str, Any]:
    contexts: dict[str, Any] = {}
    for mode, gen in gens.items():
        ans = gen.answer
        contexts[mode] = {
            "status": gen.status,
            "context_chunk_ids": [c.chunk_id for c in gen.chunks],
            "answer": ans.answer if ans else None,
            "cited_chunk_ids": [c.chunk_id for c in ans.citations] if ans else [],
            "invalid_citations": ans.invalid_citations if ans else [],
            "latency_s": gen.latency_s,
            "scores": gen.scores,
        }
    return {
        "query_id": q.query_id,
        "paper_id": q.paper_id,
        "query": q.query,
        "reference": q.answer,
        "positive_chunk_ids": q.positive_chunk_ids,
        "retrieved_chunk_ids": retrieved_ids,
        "retrieval_hit": hit,
        "contexts": contexts,
    }


def run_answer_eval(
    settings: Settings,
    split: Split = "val",
    sample: int | None = None,
    contexts: Sequence[Context] = CONTEXTS,
    cache_only: bool = False,
    rag: RagPipeline | None = None,
    judge_llm: LLMClient | None = None,
    question_set: QuestionSet = "baseline",
    k: int | None = None,
    search_mode: SearchMode | None = None,
    prompt_version: str | None = None,
    judge_version: str | None = None,
    faithful_version: str | None = None,
    *,
    final: bool = False,
) -> dict[str, Any]:
    """Generate and judge answers, write the metrics and rows, and log to MLflow.

    The default run (`DEFAULT_RUN`) writes `metrics/eval_answers.json` and
    `answers_<split>.jsonl`; any other writes to `run_dir(...)`. `k` / `search_mode` /
    `prompt_version` override the settings when the pipeline is loaded here; `judge_version`
    (correctness prompt) overrides `settings.judge_correct_version` and `faithful_version`
    `settings.judge_faithful_version`. The retriever is `settings.retriever` (a non-base one
    is never the default run) and the reranker `settings.reranker` (likewise, unless "none").
    `cache_only`: no LLM calls at all; generations and verdicts missing from the caches are
    None and counted.
    `rag` / `judge_llm` replace the real pipeline and judge (tests). The test split is held out
    for the final evaluation: it needs `final=True`.
    """
    if split == "test" and not final:
        raise ValueError("the test split is held out for the final evaluation: pass final=True")
    unknown = set(contexts) - set(CONTEXTS)
    if unknown or not contexts:
        raise ValueError(f"contexts must be among {CONTEXTS}, got {list(contexts)}")
    modes: list[Context] = [m for m in CONTEXTS if m in contexts]
    correct_version = judge_version or settings.judge_correct_version
    if correct_version not in answers.CORRECT_PROMPTS:
        raise ValueError(
            f"judge version must be one of {list(answers.CORRECT_PROMPTS)}, got {correct_version!r}"
        )
    faithful_prompt = faithful_version or settings.judge_faithful_version
    if faithful_prompt not in answers.FAITHFUL_PROMPTS:
        raise ValueError(
            f"faithful version must be one of {list(answers.FAITHFUL_PROMPTS)}, "
            f"got {faithful_prompt!r}"
        )
    retriever = check_name(settings.retriever)
    reranker = reranking_names.check_name(settings.reranker)
    seed = settings.eval_seed
    queries = select_questions(
        read_eval_split(settings, split), question_set, BASELINE_SIZE, seed, sample
    )
    if question_set != "baseline":
        n = len(queries)
    else:
        n = sample if sample is not None else BASELINE_SIZE
    if not queries:
        raise ValueError(f"{split_path(settings, split)} has no QASPER question with an answer")
    chunks_digest = check_chunks_digest(settings)
    if rag is None:
        rag = rag_pipeline.load_rag(settings, k=k, mode=search_mode, prompt_version=prompt_version)
    judge = settings.judge_model
    run = RunConfig(
        split=split,
        question_set=question_set,
        prompt_version=rag.prompt_version,
        k=rag.k,
        mode=rag.mode,
        correct_version=correct_version,
        faithful_version=faithful_prompt,
        sample=n if question_set == "baseline" else None,
        contexts=tuple(modes),
        llm_model=rag.model,
        judge_model=judge,
        retriever=retriever,
        reranker=reranker,
    )
    name = run_name(run)
    reranker_digest = reranking_names.reranker_digest(settings, reranker)
    default_run = is_default_run(run)
    positives = check_positives_indexed(cast(_ChunkLookup, rag.searcher), queries, split)
    check_positives_text(queries, positives, settings.label_fallback_coverage, split)

    # 1. Retrieval (always: it decides the hit / miss split) and all generations.
    retrieved: list[list[Chunk]] = []
    retrieval_latency: list[float] = []
    gens: list[dict[Context, Generation]] = []
    for q in track(queries, description="Generating answers"):
        start = time.perf_counter()
        chunks = rag.retrieve(q.query)
        retrieval_latency.append(time.perf_counter() - start)
        retrieved.append(chunks)
        oracle = [positives[cid] for cid in q.positive_chunk_ids]
        context = {"retrieved": chunks, "oracle": oracle}
        gens.append({m: generate(rag, q.query, context[m], cache_only) for m in modes})

    # 2. All judging, once the generator is done.
    client = None if cache_only else (judge_llm or _judge_client(settings))
    judge_options = _judge_options(settings)
    correct_cache = JsonlCache(settings.rag_dir / "llm_cache", answers.CORRECT_KIND)
    faithful_cache = JsonlCache(settings.rag_dir / "llm_cache", answers.FAITHFUL_KIND)
    unparseable: dict[str, dict[str, int]] = {name: dict.fromkeys(modes, 0) for name in JUDGED}
    judge_missing: dict[str, dict[str, int]] = {name: dict.fromkeys(modes, 0) for name in JUDGED}

    def missing(name: str, mode: Context, key: str, cache: JsonlCache) -> bool:
        if cache_only and key not in cache:
            judge_missing[name][mode] += 1
            return True
        return False

    for q, by_mode in track(list(zip(queries, gens, strict=True)), description="Judging"):
        reference = cast(str, q.answer)
        for mode, gen in by_mode.items():
            gen.scores = dict.fromkeys(METRICS)
            ans = gen.answer
            if ans is None:
                continue
            gen.scores |= deterministic_scores(q, ans)
            req = answers.build_correct_request(
                q.query_id, q.query, reference, ans.answer, judge, correct_version, judge_options
            )
            if not missing("correctness", mode, req.key, correct_cache):
                score = answers.judge_correct(
                    client,
                    q.query_id,
                    q.query,
                    reference,
                    ans.answer,
                    judge,
                    correct_cache,
                    correct_version,
                    judge_options,
                )
                unparseable["correctness"][mode] += score is None
                gen.scores["correctness"] = score
            if ans.abstained or not ans.citations:
                continue  # faithfulness does not apply
            # (n, text) in citation order: n is the number the answer cites the passage by.
            passages = [(c.n, gen.chunks[c.n - 1].text) for c in ans.citations]
            req = answers.build_faithful_request(
                q.query_id, ans.answer, passages, judge, faithful_prompt, judge_options
            )
            if not missing("faithfulness", mode, req.key, faithful_cache):
                verdict = answers.judge_faithful(
                    client,
                    q.query_id,
                    ans.answer,
                    passages,
                    judge,
                    faithful_cache,
                    faithful_prompt,
                    judge_options,
                )
                unparseable["faithfulness"][mode] += verdict is None
                gen.scores["faithfulness"] = None if verdict is None else float(verdict)
        for gen in by_mode.values():
            if gen.answer is not None:
                gen.scores |= judged_scores(gen.scores)

    # 3. Aggregate.
    hits = [
        any(c.chunk_id in q.positive_chunk_ids for c in chunks)
        for q, chunks in zip(queries, retrieved, strict=True)
    ]
    subsets = {
        "all": list(range(len(queries))),
        "retrieval_hit": [i for i, hit in enumerate(hits) if hit],
        "retrieval_miss": [i for i, hit in enumerate(hits) if not hit],
    }
    results: dict[str, Any] = {}
    generations: dict[str, Any] = {}
    abstention: dict[str, Any] = {}
    hedge: dict[str, Any] = {}
    latency: dict[str, Any] = {
        "retrieval": {"p50_s": _p50(retrieval_latency), "p95_s": _round(_p95(retrieval_latency))}
    }
    for mode in modes:
        scores = [g[mode].scores for g in gens]
        results[mode] = {
            subset: _summary([queries[i] for i in idx], [scores[i] for i in idx], seed)
            for subset, idx in subsets.items()
        }
        statuses = [g[mode].status for g in gens]
        generations[mode] = {s: statuses.count(s) for s in GENERATION_STATUSES}
        abstained = sum(s["abstained"] == 1.0 for s in scores)
        answered = generations[mode]["ok"]
        abstention[mode] = {
            "count": abstained,
            "rate": round(abstained / answered, 4) if answered else None,
        }
        hedged = sum(s["hedge"] == 1.0 for s in scores)
        non_abstained = answered - abstained
        hedge[mode] = {
            "count": hedged,
            "rate": round(hedged / non_abstained, 4) if non_abstained else None,
        }
        live = [s for g in gens if (s := g[mode].latency_s) is not None]
        latency[mode] = {"live_calls": len(live), "p50_s": _p50(live), "p95_s": _round(_p95(live))}

    stats: dict[str, Any] = {
        "split": split,
        "subset": question_set,
        "run": name,
        "sample": len(queries),
        "sample_requested": n,
        "seed": seed,
        "llm_model": rag.model,
        "judge_model": judge,
        "prompt_versions": {
            "rag": rag.prompt_version,
            "correct": correct_version,
            "faithful": faithful_prompt,
        },
        "k": rag.k,
        "search_mode": rag.mode,
        "retriever": retriever,
        "model_digest": retriever_info(settings)["model_digest"],
        "reranker": reranker,
        "reranker_digest": reranker_digest,
        # candidates the reranker sees (settings.rerank_candidates); None without a reranker
        "rerank_candidates": None if reranker == NONE else settings.rerank_candidates,
        "chunks_digest": chunks_digest,
        "cache_only": cache_only,
        "retrieval_hit_rate": round(sum(hits) / len(hits), 4),
        "contexts": results,
        "oracle_minus_retrieved": (
            _paired(
                queries,
                [g["oracle"].scores for g in gens],
                [g["retrieved"].scores for g in gens],
                seed,
            )
            if len(modes) == 2
            else None
        ),
        "abstention": abstention,
        "hedge": hedge,
        "latency": latency,
        "generations": generations,
        "unparseable": unparseable,
        "judge_missing": judge_missing,
    }
    if default_run:
        rows_path = answers_path(settings, split)
    else:  # never touch the DVC outputs
        out_dir = run_dir(settings, name)
        rows_path = out_dir / "answers.jsonl"
    _write_jsonl(
        rows_path,
        (
            _row(q, [c.chunk_id for c in chunks], hit, by_mode)
            for q, chunks, hit, by_mode in zip(queries, retrieved, hits, gens, strict=True)
        ),
    )
    if default_run:
        metrics_path = _write_metrics(settings, "eval_answers", stats)
    else:
        metrics_path = out_dir / "metrics.json"
        metrics_path.write_text(json.dumps(stats, indent=2) + "\n")
    mlflow_name = f"{split}-{'+'.join(modes)}" if default_run else name
    with mlflow_run(settings, "eval-answers", mlflow_name) as mlflow:
        mlflow.log_params(
            {
                "split": split,
                "subset": question_set,
                "prompt_version": rag.prompt_version,
                "contexts": ",".join(modes),
                "llm_model": rag.model,
                "judge_model": judge,
                "rag_prompt_version": rag.prompt_version,
                "correct_prompt_version": correct_version,
                "faithful_prompt_version": faithful_prompt,
                "k": rag.k,
                "mode": rag.mode,
                "num_ctx": rag.options.get("num_ctx"),
                "sample": len(queries),
                "seed": seed,
                "retriever": retriever,
                "embedding_model": retriever_info(settings)["embedding_model"],
                "reranker": reranker,
                "cache_only": cache_only,
            }
        )
        mlflow.log_metrics(flatten_metrics({k: stats[k] for k in LOGGED_METRICS}))
        mlflow.set_tag("dataset_digest", _sha256([split_path(settings, split)]))
        mlflow.set_tag("chunks_digest", chunks_digest)
        if stats["model_digest"]:
            mlflow.set_tag("model_digest", stats["model_digest"])
        if reranker_digest:
            mlflow.set_tag("reranker_digest", reranker_digest)
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(rows_path))
    return stats


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)
