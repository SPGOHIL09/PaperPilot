"""Part 9 deploy sub-commands: `paperpilot deploy ...`."""

from typing import Annotated

import typer

deploy_app = typer.Typer(
    help="Part 9: checks of the cloud deployment (verify-image).",
    no_args_is_help=True,
)


@deploy_app.command("verify-image")
def deploy_verify_image(
    image: Annotated[str, typer.Argument(help="The image by digest: <repo>@sha256:<hex>.")],
    tag: Annotated[
        str | None,
        typer.Option(help="The sha-<short> tag to resolve (default: from the revision label)."),
    ] = None,
    fetch: Annotated[
        bool,
        typer.Option(
            help="Fetch origin/main first. --no-fetch uses the local origin/main as is: if it "
            "is stale, an image built from a commit later removed from main, or a release.json "
            "main has since changed, can pass."
        ),
    ] = True,
) -> None:
    """Refuse (exit 1) unless the sha- tag in the CI repository (PAPERPILOT_DEPLOY_CI_IMAGE_REPO)
    resolves to IMAGE's digest, its revision label is an ancestor of origin/main and its baked
    release.json equals main's (needs docker and git). IMAGE may be in another registry (e.g. an
    Artifact Registry copy): the digest is what is compared."""
    from paperpilot.config import get_settings
    from paperpilot.deploy.verify import DockerImages, GitCLI, verify_image

    checks = verify_image(
        image,
        ci_repo=get_settings().deploy_ci_image_repo,
        images=DockerImages(),
        git=GitCLI(),
        tag=tag,
        fetch=fetch,
    )
    for c in checks:
        typer.echo(f"{'PASS' if c.passed else 'FAIL'} {c.name}: {c.reason}")
    if not all(c.passed for c in checks):
        typer.echo("verify-image: REFUSED", err=True)
        raise typer.Exit(1)
    typer.echo("verify-image: all checks passed", err=True)
