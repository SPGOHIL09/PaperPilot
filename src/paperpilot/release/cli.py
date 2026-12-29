"""`paperpilot release ...` (Part 8): the gate and the manifest view.

Light: no torch, no MLflow, no network. Paths are relative to the working directory (the repo
root, as for every DVC stage).
"""

from pathlib import Path
from typing import Annotated

import typer

from paperpilot.config import get_settings
from paperpilot.release import gate as gate_mod
from paperpilot.release.evidence import GitError, SubprocessGit
from paperpilot.release.runtime import production_release
from paperpilot.release.schema import ReleaseError, load_release_file

release_app = typer.Typer(
    help="Part 8: release manifest and the pre-registered evaluation gate.",
    no_args_is_help=True,
)


def _release_file() -> Path:
    path = get_settings().release_file
    if path is None:
        typer.echo("Error: settings.release_file is not set (PAPERPILOT_RELEASE_FILE)", err=True)
        raise typer.Exit(1)
    return path


@release_app.command("gate")
def gate(
    write: Annotated[
        bool, typer.Option("--write", help="Write the gate JSON instead of checking it.")
    ] = False,
    release: Annotated[
        str | None,
        typer.Option(help="Release id or pre-registered proposal. Default: production."),
    ] = None,
    base_release: Annotated[
        Path | None,
        typer.Option(help="Manifest from main for E5. Default: configs/release.json on main."),
    ] = None,
    summary: Annotated[
        Path | None, typer.Option(help="Append a markdown summary here ($GITHUB_STEP_SUMMARY).")
    ] = None,
) -> None:
    """Recompute the gate from the committed evidence. Exit 1 on fail, incomplete, or a
    committed gate file that differs from the recomputation (without --write)."""
    root = Path.cwd()
    try:
        result = gate_mod.evaluate(
            _release_file(), release, root, SubprocessGit(root), base_release
        )
    except (GitError, gate_mod.GateError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    for c in sorted(result.checks, key=lambda c: c.id):
        typer.echo(f"{c.id:3} {c.status:8} {c.detail}")
    typer.echo(f"verdict for {result.release}: {result.verdict}")
    if summary is not None:
        with summary.open("a", encoding="utf-8") as f:
            f.write(result.summary_markdown())
    text = result.to_json()
    drift = []
    for rel in result.outputs():
        path = root / rel
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            typer.echo(f"wrote {rel}")
        elif not path.is_file() or path.read_text(encoding="utf-8") != text:
            drift.append(rel)
    for rel in drift:
        typer.echo(f"Error: {rel} differs from the recomputed gate", err=True)
    if drift or result.verdict in ("fail", "incomplete"):
        raise typer.Exit(1)


@release_app.command("show")
def show() -> None:
    """Print the production release."""
    try:
        rf = load_release_file(_release_file())
    except ReleaseError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    rel = production_release(rf)
    typer.echo(f"production: {rf.production}")
    typer.echo(f"retriever:  {rel.retriever.name} ({rel.retriever.model_digest})")
    reranker = rel.reranker
    typer.echo(
        f"reranker:   {reranker.name} ({reranker.model_digest})" if reranker else "reranker:   none"
    )
    typer.echo(f"gate:       {rel.gate.verdict}")
    typer.echo(f"reason:     {rel.reason}")
