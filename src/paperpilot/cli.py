"""Command-line entry point. Each part adds its own sub-commands here."""

import logging
from typing import Annotated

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


if __name__ == "__main__":
    app()
