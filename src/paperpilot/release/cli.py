"""`paperpilot release ...` (Part 8): the gate and the manifest view.

Light: no torch, no MLflow, no network. The repository root comes from git
(`rev-parse --show-toplevel`); the manifest must be its configs/release.json.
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


def _sync(root: Path, results: list[gate_mod.GateResult], write: bool) -> list[str]:
    """Write each result's gate files, or return those that differ from the recomputation."""
    drift = []
    for result in results:
        text = result.to_json()
        for rel in result.outputs():
            path = root / rel
            if write:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
                typer.echo(f"wrote {rel}")
            elif not path.is_file() or path.read_text(encoding="utf-8") != text:
                drift.append(rel)
    return drift


@release_app.command("gate")
def gate(
    write: Annotated[
        bool, typer.Option("--write", help="Write the gate JSON instead of checking it.")
    ] = False,
    release: Annotated[
        str | None,
        typer.Option(help="Release id or pre-registered proposal. Default: production."),
    ] = None,
    all_releases: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Every release and proposal; fail on drift anywhere, on orphan gate files, and "
            "on a fail / incomplete verdict of the production release only.",
        ),
    ] = False,
    base_ref: Annotated[
        str | None,
        typer.Option(help="Git ref of the base for E5 (CI: the PR base or the push's before)."),
    ] = None,
    base_release: Annotated[
        Path | None,
        typer.Option(help="Base manifest file for E5 (instead of --base-ref)."),
    ] = None,
    summary: Annotated[
        Path | None, typer.Option(help="Append a markdown summary here ($GITHUB_STEP_SUMMARY).")
    ] = None,
) -> None:
    """Recompute the gate from the committed evidence. Exit 1 on fail or incomplete, or on a
    committed gate file that differs from the recomputation (without --write)."""
    if all_releases and release is not None:
        typer.echo("Error: --all and --release exclude each other", err=True)
        raise typer.Exit(1)
    configured = _release_file()
    try:
        root = SubprocessGit(Path.cwd()).toplevel()
        git = SubprocessGit(root)
        release_file = configured if configured.is_absolute() else root / configured
        if all_releases:
            results = gate_mod.evaluate_all(release_file, root, git, base_release, base_ref)
        else:
            one = gate_mod.evaluate(release_file, release, root, git, base_release, base_ref)
            results = [one]
    except (GitError, gate_mod.GateError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    for result in results:
        for c in sorted(result.checks, key=lambda c: c.id):
            typer.echo(f"{result.release} {c.id:3} {c.status:8} {c.detail}")
        typer.echo(f"verdict for {result.release}: {result.verdict}")
        if summary is not None:
            with summary.open("a", encoding="utf-8") as f:
                f.write(result.summary_markdown())
    drift = _sync(root, results, write)
    orphans = gate_mod.orphan_gate_files(root, results) if all_releases else []
    for rel in drift:
        typer.echo(f"Error: {rel} differs from the recomputed gate", err=True)
    for rel in orphans:
        typer.echo(f"Error: {rel} belongs to no release or proposal", err=True)
    judged = [r for r in results if r.production in (None, r.release)] if all_releases else results
    if drift or orphans or any(r.verdict in ("fail", "incomplete") for r in judged):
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
