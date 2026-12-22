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
