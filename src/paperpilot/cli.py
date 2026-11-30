"""Command-line entry point. Each part adds its own sub-commands here."""

import typer

from paperpilot import __version__
from paperpilot.config import get_settings
from paperpilot.utils.device import resolve_device

app = typer.Typer(help="PaperPilot - RAG over AI research papers.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """PaperPilot command-line interface."""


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


if __name__ == "__main__":
    app()
