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


if __name__ == "__main__":
    app()
