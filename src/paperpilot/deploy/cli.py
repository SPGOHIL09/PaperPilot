"""Part 9 deploy sub-commands: `paperpilot deploy ...`."""

import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

if TYPE_CHECKING:
    from paperpilot.config import Settings
    from paperpilot.deploy.record import DeployRecord
    from paperpilot.deploy.records import RecordStore
    from paperpilot.deploy.rollout import Rollout

deploy_app = typer.Typer(
    help="Part 9: the cloud deployment (verify-image, rollout, rollback, pause, marker, smoke).",
    no_args_is_help=True,
)

ReadyTimeoutOption = Annotated[
    float,
    typer.Option(min=1, help="Seconds each smoke test waits for the service (a cold start)."),
]
ResumeOption = Annotated[
    bool,
    typer.Option(help="Allow this on a paused service, and resume it once the tag smoke passed."),
]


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


@contextlib.contextmanager
def _failures(action: str) -> Iterator[None]:
    """Print an expected failure of `action` and exit 1."""
    from paperpilot.deploy.config import DeployConfigError
    from paperpilot.deploy.record import DeployRecordError
    from paperpilot.deploy.rollout import RolloutError
    from paperpilot.deploy.verify import CommandError
    from paperpilot.release.schema import ReleaseError

    expected = (DeployConfigError, DeployRecordError, RolloutError, CommandError, ReleaseError)
    try:
        yield
    except (*expected, ValueError, OSError) as e:
        typer.echo(f"{action} failed: {e}")
        raise typer.Exit(1) from None


def _rollout(settings: "Settings", ready_timeout: float) -> "Rollout":
    from paperpilot.deploy import rollout
    from paperpilot.deploy.cloudrun import CloudRun, Skopeo
    from paperpilot.deploy.config import load_deploy_config
    from paperpilot.deploy.verify import DockerImages, GitCLI, run_command
    from paperpilot.serving.smoke import Expectations, SmokeCheck

    if settings.deploy_image_repo is None:
        raise ValueError("set PAPERPILOT_DEPLOY_IMAGE_REPO to the Artifact Registry repository")
    no_llm = settings.serve_api_key is None
    if no_llm:
        typer.echo("no PAPERPILOT_SERVE_API_KEY: the smoke tests skip the streamed answer")

    def smoke(url: str, expect: Expectations) -> list[SmokeCheck]:
        return rollout.smoke_url(settings, url, expect, no_llm=no_llm, ready_timeout=ready_timeout)

    return rollout.Rollout(
        cloud=CloudRun(load_deploy_config(settings.deploy_config_file), run_command),
        registry=Skopeo(run_command),
        images=DockerImages(run_command),
        git=GitCLI(run_command),
        ci_repo=settings.deploy_ci_image_repo,
        image_repo=settings.deploy_image_repo,
        smoke=smoke,
        report=typer.echo,
    )


def _store(settings: "Settings") -> "RecordStore | None":
    """The bucket of the deploy records, if one is set."""
    from paperpilot.deploy.records import RecordStore
    from paperpilot.deploy.verify import run_command

    if settings.deploy_records_uri is None:
        return None
    return RecordStore(settings.deploy_records_uri, settings.deploy_records_dir, run_command)


def _save(settings: "Settings", record: "DeployRecord") -> None:
    """Print the record before writing it: the deploy is live, a full disk must not lose it."""
    from paperpilot.deploy.record import dumps_deploy_record, write_record
    from paperpilot.deploy.rollout import RolloutError
    from paperpilot.deploy.verify import CommandError

    typer.echo(dumps_deploy_record(record), nl=False)
    path = write_record(settings.deploy_records_dir, record)
    typer.echo(f"record: {path}")
    if store := _store(settings):
        try:
            store.upload(path)
        except CommandError as e:
            raise RolloutError(
                f"{record.revision} IS LIVE, but its record was not uploaded; save the JSON above "
                f"as {store.uri}/{path.name} by hand: {e}"
            ) from None
        typer.echo(f"uploaded to {store.uri}")


@deploy_app.command("rollout")
def deploy_rollout(
    digest: Annotated[
        str, typer.Argument(help="sha256:<hex> of an image in PAPERPILOT_DEPLOY_CI_IMAGE_REPO.")
    ],
    drill: Annotated[
        bool,
        typer.Option(
            help="Q5b: smoke the new revision with a wrong expected bundle sha256. Passes only "
            "if that one check fails and the traffic stays where it is. Writes no record."
        ),
    ] = False,
    resume: ResumeOption = False,
    ready_timeout: ReadyTimeoutOption = 180,
) -> None:
    """Deploy an image CI tested: verify, copy to Artifact Registry, smoke a revision without
    traffic, shift 100%, smoke the public URL (shift back if that fails), write a record. Needs
    gcloud, skopeo, docker and git, and PAPERPILOT_SERVE_API_KEY for the streamed answer check."""
    from paperpilot.config import get_settings

    if drill and resume:
        raise typer.BadParameter("a drill never takes traffic, so it cannot resume the service")
    settings = get_settings()
    with _failures("rollout"):
        rollout = _rollout(settings, ready_timeout)
        if drill:
            rollout.drill(digest)
        else:
            if store := _store(settings):  # an unreachable bucket stops the deploy here
                store.download()
            _save(settings, rollout.deploy(digest, resume=resume))


@deploy_app.command("rollback")
def deploy_rollback(resume: ResumeOption = False, ready_timeout: ReadyTimeoutOption = 180) -> None:
    """Return to the previous revision of the newest deploy record (PAPERPILOT_DEPLOY_RECORDS_DIR),
    with the same smoke tests. Refused if that would change the production release."""
    from paperpilot.config import get_settings
    from paperpilot.deploy.record import read_records

    settings = get_settings()
    with _failures("rollback"):
        rollout = _rollout(settings, ready_timeout)
        if store := _store(settings):
            store.download()
        records = read_records(settings.deploy_records_dir)
        _save(settings, rollout.rollback(records, resume=resume))


@deploy_app.command("pause")
def deploy_pause() -> None:
    """Take the service offline: scale it to 0 and remove every revision tag."""
    from paperpilot.config import get_settings
    from paperpilot.deploy.cloudrun import CloudRun
    from paperpilot.deploy.config import load_deploy_config
    from paperpilot.deploy.rollout import pause
    from paperpilot.deploy.verify import run_command

    with _failures("pause"):
        config = load_deploy_config(get_settings().deploy_config_file)
        pause(CloudRun(config, run_command), typer.echo)


@deploy_app.command("marker")
def deploy_marker(
    out: Annotated[Path, typer.Option(help="Directory for marker.json and record.json.")],
) -> None:
    """Write what the scheduled smoke needs: whether the service is paused now, and the newest
    deploy record. Holds no secret."""
    from paperpilot.config import get_settings
    from paperpilot.deploy.cloudrun import CloudRun
    from paperpilot.deploy.config import load_deploy_config
    from paperpilot.deploy.record import read_records
    from paperpilot.deploy.records import write_marker
    from paperpilot.deploy.verify import run_command

    settings = get_settings()
    with _failures("marker"):
        if store := _store(settings):
            store.download()
        records = read_records(settings.deploy_records_dir)
        cloud = CloudRun(load_deploy_config(settings.deploy_config_file), run_command)
        paused = cloud.describe().paused
        write_marker(out, records[-1] if records else None, paused=paused)
    typer.echo(f"marker: {out} (paused: {paused})")


@deploy_app.command("smoke")
def deploy_smoke(
    record: Annotated[Path, typer.Option(help="The deploy record (JSON) to check against.")],
    no_llm: Annotated[bool, typer.Option(help="Skip the streamed answer check.")] = False,
    ready_timeout: ReadyTimeoutOption = 180,
) -> None:
    """Smoke-test the deployed URL of a record with its frozen expectations. Reads only the
    record: no cloud login."""
    from paperpilot.config import get_settings
    from paperpilot.deploy.record import read_record
    from paperpilot.deploy.rollout import report_checks, smoke_url

    with _failures("smoke"):
        rec = read_record(record)
        checks = smoke_url(
            get_settings(), rec.url, rec.expectations, no_llm=no_llm, ready_timeout=ready_timeout
        )
    report_checks(checks, typer.echo)
    if not all(c.passed for c in checks):
        raise typer.Exit(1)
