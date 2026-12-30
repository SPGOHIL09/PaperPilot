"""`paperpilot release ...` (Part 8): the gate, promote / rollback, sync-registry and the
manifest view.

Light: no torch, no network; MLflow is imported only when `sync-registry` runs. The repository
root comes from git (`rev-parse --show-toplevel`); the manifest must be its configs/release.json.
"""

from pathlib import Path
from typing import Annotated

import typer

from paperpilot.config import get_settings
from paperpilot.release import gate as gate_mod
from paperpilot.release import promote as promote_mod
from paperpilot.release.evidence import GitError, SubprocessGit
from paperpilot.release.registry import MlflowRegistry, RegistryError, sync_registry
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


def _repo() -> tuple[Path, SubprocessGit, Path]:
    """(repository root, git on it, the manifest path)."""
    configured = _release_file()
    root = SubprocessGit(Path.cwd()).toplevel()
    return root, SubprocessGit(root), configured if configured.is_absolute() else root / configured


def _echo_checks(result: gate_mod.GateResult) -> None:
    for c in sorted(result.checks, key=lambda c: c.id):
        typer.echo(f"{result.release} {c.id:3} {c.status:8} {c.detail}")
    typer.echo(f"verdict for {result.release}: {result.verdict}")


BaseRef = Annotated[
    str | None,
    typer.Option(help="Git ref of the base for E5 (CI: the PR base or the push's before)."),
]
Reason = Annotated[str, typer.Option(help="Why (recorded in the release and the event).")]


def _sync(root: Path, results: list[gate_mod.GateResult], write: bool) -> list[str]:
    """Write each result's gate files, or return those that differ from the recomputation.
    With `write`, nothing is written when E5 is missing (no base): such gate files would differ
    from those CI computes against a base, so `dvc repro` must not leave them behind."""
    if write:
        e5 = next((c for r in results for c in r.checks if c.id == "E5"), None)
        if e5 is not None and e5.status == "missing":
            typer.echo(f"Error: E5 missing ({e5.detail}): nothing written", err=True)
            raise typer.Exit(1)
    drift = []
    for result in results:
        if write:
            for rel in gate_mod.write_outputs(root, result):
                typer.echo(f"wrote {rel}")
            continue
        text = result.to_json()
        for rel in result.outputs():
            path = root / rel
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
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
    base_ref: BaseRef = None,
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
    try:
        root, git, release_file = _repo()
        if all_releases:
            results = gate_mod.evaluate_all(release_file, root, git, base_release, base_ref)
        else:
            one = gate_mod.evaluate(release_file, release, root, git, base_release, base_ref)
            results = [one]
    except (GitError, gate_mod.GateError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    for result in results:
        _echo_checks(result)
        if summary is not None:
            with summary.open("a", encoding="utf-8") as f:
                f.write(result.summary_markdown())
    drift = _sync(root, results, write)  # exits 1 before writing anything if E5 is missing
    orphans = gate_mod.orphan_gate_files(root, results) if all_releases else []
    for rel in drift:
        typer.echo(f"Error: {rel} differs from the recomputed gate", err=True)
    for rel in orphans:
        typer.echo(f"Error: {rel} belongs to no release or proposal", err=True)
    judged = [r for r in results if r.production in (None, r.release)] if all_releases else results
    if drift or orphans or any(r.verdict in ("fail", "incomplete") for r in judged):
        raise typer.Exit(1)


@release_app.command("promote")
def promote(
    reranker: Annotated[str, typer.Option(help="Reranker of the proposal.")],
    release_id: Annotated[str, typer.Option("--id", help="The proposal's release id (rN).")],
    reason: Reason,
    retriever: Annotated[str, typer.Option(help="Retriever of the proposal.")] = "base",
    base_ref: BaseRef = None,
) -> None:
    """Gate a pre-registered proposal; only on pass append it to the manifest and make it
    production. Otherwise write only its null-result gate file and exit 1."""
    try:
        root, git, release_file = _repo()
        out = promote_mod.promote(
            release_file, release_id, retriever, reranker, reason, root, git, base_ref
        )
    except (ReleaseError, promote_mod.PromoteError, GitError, gate_mod.GateError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    _echo_checks(out.result)
    for rel in out.written:
        typer.echo(f"wrote {rel}")
    if not out.changed:
        blocking = [c for c in out.result.checks if c.blocking and c.status != "pass"]
        for c in sorted(blocking, key=lambda c: c.id):
            typer.echo(f"Error: {c.id} {c.status}: {c.detail}", err=True)
        typer.echo(f"Error: {release_id} not promoted ({out.result.verdict})", err=True)
        raise typer.Exit(1)
    typer.echo(f"promoted {release_id}: production is now {release_id}")


@release_app.command("rollback")
def rollback(
    to: Annotated[str, typer.Option(help="An existing release (baseline or a recorded pass).")],
    reason: Reason,
    base_ref: BaseRef = None,
) -> None:
    """Move production to an existing release, only if it still recomputes to baseline / pass;
    write its gate files and release_gate.json. Exit 1 otherwise (nothing written)."""
    try:
        root, git, release_file = _repo()
        out = promote_mod.rollback(release_file, to, reason, root, git, base_ref)
    except (ReleaseError, promote_mod.PromoteError, GitError, gate_mod.GateError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    for rel in out.written:
        typer.echo(f"wrote {rel}")
    typer.echo(f"rolled back: production is now {to}")


@release_app.command("sync-registry")
def sync_registry_cmd(base_ref: BaseRef = None) -> None:
    """Mirror the committed production release onto the MLflow registry (alias `production`)
    and log a run in experiment `release`; refused unless release_gate.json is the gate
    recomputed now."""
    try:
        root, git, release_file = _repo()
        client = MlflowRegistry(get_settings())
        report = sync_registry(release_file, root, client, git, base_ref)
    except (ReleaseError, RegistryError, GitError, gate_mod.GateError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    for action in report.actions:
        typer.echo(action)
    typer.echo(f"synced {report.release} (MLflow run {report.run_id})")


@release_app.command("show")
def show() -> None:
    """Print the production release."""
    try:
        _, _, release_file = _repo()
        rf = load_release_file(release_file)
    except (ReleaseError, GitError) as e:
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
