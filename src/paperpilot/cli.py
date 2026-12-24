"""Command-line entry point. Each part adds its own sub-commands here."""

import logging
from pathlib import Path
from typing import Annotated, Any

import typer

from paperpilot import __version__
from paperpilot.config import get_settings
from paperpilot.utils.device import resolve_device

app = typer.Typer(help="PaperPilot - RAG over AI research papers.", no_args_is_help=True)


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    """PaperPilot command-line interface."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.command()
def info() -> None:
    """Show the version and the active configuration."""
    s = get_settings()
    typer.echo(f"paperpilot {__version__}")
    typer.echo(f"device:          {resolve_device(s.device)}")
    typer.echo(f"data_dir:        {s.data_dir}")
    typer.echo(f"embedding_model: {s.embedding_model}")
    typer.echo(f"llm_model:       {s.llm_model}")
    typer.echo(f"llm_api_key:     {'set' if s.llm_api_key else 'not set'}")
    typer.echo(f"mlflow:          {s.mlflow_tracking_uri}")


@app.command()
def ingest(
    max_papers: Annotated[
        int | None, typer.Option(help="Total papers, seeds included. Default: settings.")
    ] = None,
    refresh_metadata: Annotated[
        bool, typer.Option(help="Query arXiv again instead of using data/raw/metadata.jsonl.")
    ] = False,
) -> None:
    """Part 1: download arXiv papers and write data/processed/papers.jsonl."""
    from paperpilot.ingest.pipeline import run_ingest  # heavy imports only when needed

    settings = get_settings()
    if max_papers is not None:
        settings = settings.model_copy(update={"arxiv_max_papers": max_papers})
    stats = run_ingest(settings, refresh_metadata=refresh_metadata)
    typer.echo(
        f"Wrote {stats['papers_written']}/{stats['papers_requested']} papers to "
        f"{settings.papers_path} (sources: {stats['by_source']}, "
        f"no text: {stats['no_text']}, too short: {stats['too_short']})"
    )


@app.command()
def chunk() -> None:
    """Part 2: split papers.jsonl into chunks (data/processed/chunks.jsonl)."""
    from paperpilot.indexing import pipeline

    settings = get_settings()
    stats = pipeline.run_chunk(settings)
    typer.echo(
        f"Wrote {stats['chunks']} chunks from {stats['papers']} papers to {settings.chunks_path} "
        f"(median {stats['tokens_p50']} tokens; over the model limit: "
        f"{stats['embedding_over_limit']})"
    )


@app.command()
def index() -> None:
    """Part 2: embed the chunks into Qdrant and build the BM25 keyword index."""
    from paperpilot.indexing import pipeline

    stats = pipeline.run_index(get_settings())
    typer.echo(
        f"Indexed {stats['chunks_indexed']} chunks on {stats['device']} "
        f"(embedding took {stats['embed_seconds']} s)"
    )


@app.command()
def search(
    query: str,
    k: Annotated[int, typer.Option("-k", help="Number of results.")] = 5,
    mode: Annotated[
        str, typer.Option(help="dense (meaning), bm25 (keywords) or hybrid (both, fused).")
    ] = "hybrid",
) -> None:
    """Part 2: search the indexed chunks."""
    from paperpilot.indexing import pipeline

    if mode not in ("dense", "bm25", "hybrid"):
        raise typer.BadParameter("mode must be dense, bm25 or hybrid")
    retriever = pipeline.load_retriever(get_settings())
    for rank, hit in enumerate(retriever.search(query, k=k, mode=mode), start=1):  # type: ignore[arg-type]
        c = hit.chunk
        typer.echo(f"\n{rank}. [{hit.score:.4f}] {c.chunk_id}  {c.title}\n   § {c.section}")
        preview = " ".join(c.text.split())
        typer.echo(f"   {preview[:300]}{'...' if len(preview) > 300 else ''}")


PROMPT_VERSION_HELP = "RAG prompt version (rag-v1, rag-v2). Default: settings.rag_prompt_version."


def _check_mode(mode: str | None) -> None:
    if mode is not None and mode not in ("dense", "bm25", "hybrid"):
        raise typer.BadParameter("mode must be dense, bm25 or hybrid")


def _check_prompt_version(version: str | None) -> None:
    from paperpilot.rag.prompt import PROMPTS

    if version is not None and version not in PROMPTS:
        raise typer.BadParameter(f"prompt version must be one of {', '.join(PROMPTS)}")


@app.command()
def ask(
    query: str,
    k: Annotated[
        int | None,
        typer.Option("-k", min=1, help="Passages given to the LLM. Default: settings."),
    ] = None,
    mode: Annotated[
        str | None, typer.Option(help="dense, bm25 or hybrid. Default: settings.rag_search_mode.")
    ] = None,
    show_context: Annotated[
        bool, typer.Option("--show-context", help="Also print the passages given to the LLM.")
    ] = False,
    prompt_version: Annotated[str | None, typer.Option(help=PROMPT_VERSION_HELP)] = None,
) -> None:
    """Part 4: answer a question from the papers, citing the passages used as [n].

    Answers are not cached: the cache under data/rag/llm_cache belongs to the eval (DVC)."""
    from paperpilot.rag import pipeline

    _check_mode(mode)
    _check_prompt_version(prompt_version)
    rag = pipeline.load_rag(
        get_settings(),
        k=k,
        mode=mode,  # type: ignore[arg-type]
        use_cache=False,
        prompt_version=prompt_version,
    )
    chunks = rag.retrieve(query)
    try:
        result = rag.answer_from(query, chunks)
    except ValueError as exc:  # ContextTooLongError, EmptyReplyError
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from None
    if show_context:
        for n, c in enumerate(chunks, start=1):
            typer.echo(f"\n[{n}] {c.chunk_id}  {c.title}\n    § {c.section}")
            preview = " ".join(c.text.split())
            typer.echo(f"    {preview[:300]}{'...' if len(preview) > 300 else ''}")
        typer.echo("")
    typer.echo(result.answer)
    if result.citations:
        typer.echo("\nSources:")
        for cit in result.citations:
            typer.echo(f"  [{cit.n}] {cit.title} § {cit.section}  ({cit.chunk_id})")
    if result.invalid_citations:
        cited = ", ".join(f"[{n}]" for n in result.invalid_citations)
        typer.echo(f"Warning: cited passages that were not given: {cited}", err=True)


# ---------- Part 3: evaluation dataset ----------

eval_app = typer.Typer(
    help="Part 3: build the evaluation dataset (QASPER + synthetic) and score retrieval.",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")

SPLIT_HELP = "train, val or test."
MODELS_HELP = (
    "The generator default (settings.qa_model) is a hosted_vllm/... string for the Colab "
    "notebook; live calls to it also need HOSTED_VLLM_API_BASE (a running vLLM server). The "
    "judge default (settings.judge_model) runs locally with Ollama: `ollama pull llama3.1:8b`, "
    "then `paperpilot eval synth --live`. Override them with PAPERPILOT_QA_MODEL / "
    "PAPERPILOT_JUDGE_MODEL (e.g. ollama/qwen2.5:7b); the model is part of the cache key."
)
TUNING_HELP = (
    "Pilot tuning: set thresholds with PAPERPILOT_* env vars (e.g. PAPERPILOT_SYNTH_MAX_OVERLAP, "
    "PAPERPILOT_LABEL_MIN_COVERAGE, PAPERPILOT_SYNTH_MAX_MISSING_RATE), then put the final "
    "values in config.py in ONE edit before the full run (DVC reruns chunk and index on any "
    "config.py edit)."
)


def _check_split(split: str | None, allowed: tuple[str, ...] = ("train", "val", "test")) -> None:
    if split is not None and split not in allowed:
        raise typer.BadParameter(f"split must be one of {', '.join(allowed)}")


def _check_kind(kind: str | None) -> None:
    if kind is not None and kind not in ("synth", "judge"):
        raise typer.BadParameter("kind must be synth or judge")


@eval_app.command("qasper-download")
def eval_qasper_download() -> None:
    """Download QASPER and write data/external/qasper/paper_ids.txt (for ingest)."""
    from paperpilot.evaluation import pipeline

    stats = pipeline.run_qasper_download(get_settings())
    typer.echo(
        f"Wrote {stats['paper_ids']} QASPER paper ids to {stats['path']}; "
        "now rerun `paperpilot ingest`"
    )


@eval_app.command("qasper")
def eval_qasper() -> None:
    """QASPER questions about papers in our corpus -> data/eval/qasper_questions.jsonl."""
    from paperpilot.evaluation import pipeline

    stats = pipeline.run_qasper(get_settings())
    for split, s in stats["splits"].items():
        typer.echo(
            f"{split}: {s['papers_in_corpus']}/{s['papers_in_qasper']} QASPER papers in the "
            f"corpus, kept {s['kept']}/{s['questions']} questions (dropped: {s['dropped']})"
        )


@eval_app.command("synth-export", epilog=MODELS_HELP)
def eval_synth_export(
    kind: Annotated[str, typer.Option(help="synth (generator) or judge requests.")] = "synth",
    split: Annotated[str | None, typer.Option(help=f"Only this split: {SPLIT_HELP}")] = None,
    limit: Annotated[int | None, typer.Option(help="At most this many papers (pilots).")] = None,
) -> None:
    """Write the LLM requests not cached yet to data/eval/batches/<kind>_requests.jsonl.

    The judge only checks val and test questions, so --kind judge --split train is refused.
    """
    from paperpilot.evaluation import pipeline

    _check_kind(kind)
    _check_split(split)
    if kind == "judge" and split == "train":
        raise typer.BadParameter("the judge only checks val and test questions", param_hint="split")
    stats = pipeline.run_synth_export(get_settings(), kind, split, limit)  # type: ignore[arg-type]
    typer.echo(
        f"{stats['exported']} {kind} requests to run ({stats['cached']}/{stats['requests']} "
        f"already cached) -> {stats['path']}"
    )


@eval_app.command("import-responses")
def eval_import_responses(
    responses_file: Path,
    kind: Annotated[
        str | None, typer.Option(help="synth or judge. Default: from the file name.")
    ] = None,
) -> None:
    """Load a Colab responses file ({key, text} rows) into data/eval/llm_cache/<kind>.jsonl."""
    from paperpilot.evaluation import pipeline

    _check_kind(kind)
    stats = pipeline.run_import(get_settings(), responses_file, kind)  # type: ignore[arg-type]
    typer.echo(
        f"Imported {stats['imported']} {stats['kind']} responses; {stats['duplicates']} "
        f"duplicates, {stats['ignored_unknown_keys']} ignored (unknown keys), "
        f"{stats['unusable']} unusable (errored on Colab: still missing), "
        f"{stats['unreadable']} unreadable. Cache now {stats['cache_size']}"
    )


@eval_app.command("synth", epilog=f"{MODELS_HELP}\n\n{TUNING_HELP}")
def eval_synth(
    live: Annotated[
        bool,
        typer.Option(
            help="Call the LLMs for cache misses (pilots). Needs HOSTED_VLLM_API_BASE for the "
            "default hosted_vllm models, or PAPERPILOT_QA_MODEL / PAPERPILOT_JUDGE_MODEL "
            "overrides."
        ),
    ] = False,
    limit: Annotated[int | None, typer.Option(help="At most this many papers.")] = None,
    allow_partial: Annotated[
        bool, typer.Option(help="Write the outputs and exit 0 however many answers are missing.")
    ] = False,
) -> None:
    """Build synthetic questions from the LLM cache -> data/eval/synth_questions.jsonl.

    Without --live, fails (exit 1) when the cache is empty or more than
    settings.synth_max_missing_rate of the generator + judge requests have no usable answer;
    fewer misses only warn. A failing run writes data/eval/synth_questions.partial.jsonl and
    eval_synth.partial.json instead, so a DVC run never records a partial dataset by accident.
    """
    from paperpilot.evaluation import pipeline

    s = pipeline.run_synth(get_settings(), live=live, limit=limit, allow_partial=allow_partial)
    typer.echo(
        f"{s['passages']} passages: {s['cache_hits']} cached, {s['cache_misses']} not generated "
        f"yet; {s['generated']} questions, {s['skipped']} skipped, "
        f"{s['parse_errors']} unparseable; rejected {s['rejected']}"
    )
    typer.echo(
        f"Judge: {s['judge']['accepted']} accepted, {s['judge']['rejected']} rejected, "
        f"{s['judge']['missing']} missing. Kept {s['kept']} (overlap p50 {s['overlap_p50']})"
    )
    misses, judge_missing = s["cache_misses"], s["judge"]["missing"]
    typer.echo(f"Not in the cache: {misses} generator answers, {judge_missing} judge answers")
    if live or not s["missing_problems"]:
        return
    message = (
        "; ".join(s["missing_problems"])
        + f" ({s['missing_rate']:.2%} of the requests, limit {s['max_missing_rate']:.2%};"
        " export, run on Colab, import-responses)"
    )
    if s["blocked"]:
        typer.echo(
            f"Error: {message}. Wrote {s['questions_path']} and {s['metrics_path']} instead of "
            "the DVC outputs. Pass --allow-partial to accept this.",
            err=True,
        )
        raise typer.Exit(1)
    if s["over_missing_limit"]:  # with --allow-partial
        typer.echo(f"Warning: partial dataset: {message}.", err=True)
    else:
        typer.echo(f"Warning: continuing without them: {message}.", err=True)


@eval_app.command("label")
def eval_label() -> None:
    """Map evidence to chunk ids -> data/eval/{train,val,test}.jsonl."""
    from paperpilot.evaluation import pipeline

    stats = pipeline.run_label(get_settings())
    for split, s in stats["splits"].items():
        typer.echo(
            f"{split}: {s['queries']} queries on {s['papers']} papers {s['by_source']}, "
            f"unmapped {s['unmapped_rate']}"
        )


@eval_app.command("retrieval")
def eval_retrieval(
    split: Annotated[str, typer.Option(help=SPLIT_HELP)] = "val",
    mode: Annotated[str, typer.Option(help="dense, bm25, hybrid or all.")] = "all",
) -> None:
    """Score retrieval on a split: Recall@5 (hit rate), MRR@10, nDCG@10 with 95% CIs."""
    from rich.console import Console
    from rich.table import Table

    from paperpilot.evaluation import pipeline

    _check_split(split)
    if mode not in ("dense", "bm25", "hybrid", "all"):
        raise typer.BadParameter("mode must be dense, bm25, hybrid or all")
    modes = pipeline.SEARCH_MODES if mode == "all" else (mode,)
    stats = pipeline.run_retrieval(get_settings(), split, modes)  # type: ignore[arg-type]

    def cell(m: dict[str, Any]) -> str:
        return f"{m['mean']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"

    table = Table(title=f"Retrieval on {split} ({stats['queries']} queries, 95% paper-level CI)")
    for column in ("mode", "source", "n", "Recall@5 (hit)", "recall_frac@5", "MRR@10", "nDCG@10"):
        table.add_column(column)
    for mode_name, by_source in stats["modes"].items():
        for source, m in by_source.items():
            table.add_row(
                mode_name,
                source,
                str(m["queries"]),
                *(cell(m[name]) for name in pipeline.METRICS),
            )
    Console().print(table)


@eval_app.command("answers")
def eval_answers(
    split: Annotated[str, typer.Option(help=SPLIT_HELP)] = "val",
    sample: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Baseline questions to answer: the first N of the baseline's 200 (a subset of "
            "it). Default: all 200.",
        ),
    ] = None,
    contexts: Annotated[
        str, typer.Option(help="Comma-separated: retrieved (top-k search), oracle (gold chunks).")
    ] = "retrieved,oracle",
    cache_only: Annotated[
        bool,
        typer.Option("--cache-only", help="No LLM calls: answers and verdicts from the caches."),
    ] = False,
    subset: Annotated[
        str,
        typer.Option(
            help="Question set: baseline (the DVC sample), tune (other questions of the "
            "baseline's papers) or confirm (papers not in the baseline)."
        ),
    ] = "baseline",
    k: Annotated[
        int | None,
        typer.Option("-k", "--k", min=1, help="Passages given to the LLM. Default: settings."),
    ] = None,
    mode: Annotated[
        str | None, typer.Option(help="dense, bm25 or hybrid. Default: settings.rag_search_mode.")
    ] = None,
    prompt_version: Annotated[str | None, typer.Option(help=PROMPT_VERSION_HELP)] = None,
    judge_version: Annotated[
        str | None,
        typer.Option(
            help="Correctness judge prompt (correct-v1, correct-v2). "
            "Default: settings.judge_correct_version."
        ),
    ] = None,
    faithful_version: Annotated[
        str | None,
        typer.Option(
            help="Faithfulness judge prompt (faithful-v1, faithful-v2). "
            "Default: settings.judge_faithful_version."
        ),
    ] = None,
) -> None:
    """Part 4: answer quality (judge correctness, faithfulness, citations) with 95% CIs.

    Only the default run (val, baseline, 200 questions, both contexts, rag-v1, k=5, dense,
    correct-v2, faithful-v2, the default generator and judge models: the DVC stage) writes
    metrics/eval_answers.json and data/rag/answers_val.jsonl; any other goes to
    data/rag/runs/<split>-<subset>-<prompt>-k<k>-<mode>[-<what differs>]/. Changing only a judge
    version reuses the cached answers and only calls the judge.
    """
    from rich.console import Console
    from rich.table import Table

    from paperpilot.evaluation import answer_eval
    from paperpilot.evaluation.answers import CORRECT_PROMPTS, FAITHFUL_PROMPTS

    _check_split(split)
    _check_mode(mode)
    _check_prompt_version(prompt_version)
    if judge_version is not None and judge_version not in CORRECT_PROMPTS:
        raise typer.BadParameter(f"judge version must be one of {', '.join(CORRECT_PROMPTS)}")
    if faithful_version is not None and faithful_version not in FAITHFUL_PROMPTS:
        raise typer.BadParameter(f"faithful version must be one of {', '.join(FAITHFUL_PROMPTS)}")
    if subset not in answer_eval.QUESTION_SETS:
        raise typer.BadParameter(f"subset must be one of {', '.join(answer_eval.QUESTION_SETS)}")
    modes = [c.strip() for c in contexts.split(",") if c.strip()]
    if not modes or any(m not in answer_eval.CONTEXTS for m in modes):
        raise typer.BadParameter("contexts must be retrieved, oracle or retrieved,oracle")
    if sample is not None and subset != "baseline":
        raise typer.BadParameter("--sample only applies to the baseline subset")
    if sample is not None and sample > answer_eval.BASELINE_SIZE:
        raise typer.BadParameter(
            f"--sample must be at most the baseline's {answer_eval.BASELINE_SIZE} questions"
        )
    stats = answer_eval.run_answer_eval(
        get_settings(),
        split,  # type: ignore[arg-type]
        sample,
        modes,  # type: ignore[arg-type]
        cache_only=cache_only,
        question_set=subset,
        k=k,
        search_mode=mode,  # type: ignore[arg-type]
        prompt_version=prompt_version,
        judge_version=judge_version,
        faithful_version=faithful_version,
    )

    def cell(m: dict[str, Any]) -> str:
        if m["mean"] is None:
            return "-"
        return f"{m['mean']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}] n={m['n']}"

    shown = ("correctness_strict", "faithfulness", "token_f1", "cites_positive", "abstained")
    table = Table(
        title=f"Answers on {split}, run {stats['run']} ({stats['sample']} QASPER questions, "
        "95% paper-level CI)"
    )
    for column in ("context", "subset", "n", *shown):
        table.add_column(column)
    for mode, by_subset in stats["contexts"].items():
        for subset, m in by_subset.items():
            table.add_row(mode, subset, str(m["queries"]), *(cell(m[name]) for name in shown))
    Console().print(table)
    diff = stats["oracle_minus_retrieved"]
    if diff is not None:
        typer.echo(f"oracle - retrieved correctness_strict: {cell(diff['correctness_strict'])}")
    for mode, counts in stats["generations"].items():
        typer.echo(
            f"{mode}: {counts['ok']} answered, {counts['missing']} not in the cache, "
            f"{counts['context_too_long']} too long, {counts['error']} empty replies; "
            "unparseable verdicts: "
            f"{stats['unparseable']['correctness'][mode]} correctness, "
            f"{stats['unparseable']['faithfulness'][mode]} faithfulness"
        )


@eval_app.command("compare-answers")
def eval_compare_answers(
    run_a: Annotated[
        str,
        typer.Argument(
            help="Reference run: 'baseline', a run name under data/rag/runs/, a run directory "
            "or an answers JSONL."
        ),
    ],
    run_b: Annotated[str, typer.Argument(help="Candidate run, same forms as RUN_A.")],
    context: Annotated[str, typer.Option(help="retrieved or oracle.")] = "retrieved",
    dump_pairs: Annotated[
        Path | None,
        typer.Option(
            help="Write the questions whose answers differ here (JSONL), A/B order shuffled and "
            "hidden, for a blind audit; the key goes to <file>.key.json."
        ),
    ] = None,
    allow_judge_mismatch: Annotated[
        bool,
        typer.Option(
            "--allow-judge-mismatch",
            help="Compare runs judged with different judge models or prompt versions anyway.",
        ),
    ] = False,
) -> None:
    """Part 4: B - A on correctness_strict (paper-level paired bootstrap) plus guardrails."""
    import json

    from rich.console import Console
    from rich.table import Table

    from paperpilot.evaluation import answer_compare, answer_eval

    if context not in answer_eval.CONTEXTS:
        raise typer.BadParameter("context must be retrieved or oracle")
    settings = get_settings()
    try:
        path_a = answer_compare.resolve_run(settings, run_a)
        path_b = answer_compare.resolve_run(settings, run_b)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc
    try:
        warnings = answer_compare.check_comparable(
            answer_compare.read_metadata(settings, path_a),
            answer_compare.read_metadata(settings, path_b),
            allow_judge_mismatch,
        )
        rows_a = answer_compare.read_rows(path_a)
        rows_b = answer_compare.read_rows(path_b)
        result = answer_compare.compare_runs(rows_a, rows_b, context, seed=settings.eval_seed)
    except ValueError as exc:  # different judges, no common question, missing context
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from None
    for warning in warnings:
        typer.echo(f"WARNING: {warning}", err=True)

    def num(value: Any) -> str:
        return "-" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)

    table = Table(
        title=f"B - A on {result['questions']} questions ({result['papers']} papers, "
        f"{context} context, {result['resamples']} paper-level resamples)"
    )
    for column in ("metric", "n", "A", "B", "B - A", "95% CI"):
        table.add_column(column)
    for name, d in (result["primary"] | result["secondary"]).items():
        ci = "-" if d["ci_low"] is None else f"[{d['ci_low']:.3f}, {d['ci_high']:.3f}]"
        table.add_row(name, str(d["n"]), num(d["a"]), num(d["b"]), num(d["diff"]), ci)
    Console().print(table)

    guard = Table(title="Guardrails")
    for column in ("guardrail", "A", "B", "value", "rule", "status"):
        guard.add_column(column)
    for name, g in result["guardrails"].items():
        guard.add_row(name, num(g["a"]), num(g["b"]), num(g["value"]), g["rule"], g["status"])
    for name, y in result["yes_no"].items():
        guard.add_row(name, num(y["a"]), num(y["b"]), "-", f"n={y['n_a']} / {y['n_b']}", "info")
    Console().print(guard)
    typer.echo(f"guardrails passed: {result['guardrails_passed']}")
    typer.echo(json.dumps(result["primary"]))
    if dump_pairs is not None:
        n, key_path = answer_compare.dump_blind_pairs(
            rows_a, rows_b, dump_pairs, context, seed=settings.eval_seed
        )
        typer.echo(f"wrote {n} differing pairs to {dump_pairs} (key: {key_path})")


@eval_app.command("show")
def eval_show(
    split: Annotated[str, typer.Option(help=SPLIT_HELP)] = "val",
    n: Annotated[int, typer.Option("--n", help="Number of rows.")] = 5,
) -> None:
    """Print a few rows of data/eval/<split>.jsonl."""
    from paperpilot.evaluation import pipeline

    _check_split(split)
    for row in pipeline.read_eval_split(get_settings(), split)[:n]:  # type: ignore[arg-type]
        typer.echo(f"\n[{row.source}] {row.query_id}  paper {row.paper_id}")
        typer.echo(f"  Q: {row.query}")
        typer.echo(f"  A: {row.answer}")
        typer.echo(f"  positives: {', '.join(row.positive_chunk_ids)}")
        evidence = " | ".join(row.evidence)
        typer.echo(f"  evidence: {evidence[:300]}{'...' if len(evidence) > 300 else ''}")


@eval_app.command("audit")
def eval_audit(
    n: Annotated[int, typer.Option("--n", help="Questions to check.")] = 50,
    restart: Annotated[
        bool, typer.Option("--restart", help="Delete saved answers and start over.")
    ] = False,
) -> None:
    """Hand-check random judged val/test synthetic questions; measure agreement with the judge.

    Each answer is saved as soon as it is given; rerun to resume where you stopped.
    """
    from paperpilot.evaluation import pipeline

    settings = get_settings()
    path = pipeline.audit_path(settings)
    items = pipeline.audit_sample(settings, n)
    if not items:
        typer.echo("No judged val/test questions yet: run the judge first.")
        raise typer.Exit(1)
    if restart:
        path.unlink(missing_ok=True)
    current = {c.question.query_id: verdict for c, verdict in items}
    answered = {r["query_id"] for r in pipeline.read_audit_rows(path)} & current.keys()
    if answered:
        typer.echo(f"Resuming: {len(answered)}/{len(items)} already answered")
    for i, (candidate, verdict) in enumerate(items, start=1):
        if candidate.question.query_id in answered:
            continue
        p = candidate.passage
        typer.echo(f"\n--- {i}/{len(items)}  {p.title}  § {p.section}\n{p.text}\n")
        typer.echo(f"Q: {candidate.question.query}")
        try:
            human = typer.confirm(
                "Clear without the passage: would a researcher who sees only this question "
                "know what it is asking about?"
            )
        except (typer.Abort, KeyboardInterrupt):
            typer.echo(
                f"\nStopped: {len(answered)}/{len(items)} answers saved to {path}. "
                "Rerun `paperpilot eval audit` to continue."
            )
            raise typer.Exit(130) from None
        pipeline.append_audit_row(
            path, pipeline.audit_row(candidate, verdict, human, settings.judge_model)
        )
        answered.add(candidate.question.query_id)
    stats = pipeline.audit_summary(pipeline.read_audit_rows(path), path, current)
    typer.echo(
        f"Agreement with the judge: {stats['agreement']} on {stats['items']} questions "
        f"(you accepted {stats['human_accept_rate']}); saved to {stats['path']}"
    )


if __name__ == "__main__":
    app()
