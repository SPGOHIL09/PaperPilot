"""`paperpilot deploy verify-image` with fake registry, docker and git (no network, no docker)."""

import io
import json
import subprocess
import tarfile
from collections.abc import Iterator, Sequence
from typing import Any

import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.config import get_settings
from paperpilot.deploy import verify
from paperpilot.deploy.verify import CommandError, DockerImages, GitCLI

REPO = "ghcr.io/owner/paperpilot-api"  # the CI repository in these tests
DIGEST = "sha256:" + "a" * 64
OTHER = "sha256:" + "b" * 64
REV = "1234567" + "c" * 33
RELEASE = b'{"schema": "release-v1", "production": "r1"}\n'
IMAGE = f"{REPO}@{DIGEST}"


class FakeImages:
    def __init__(
        self,
        tags: dict[str, str] | None = None,
        labels: dict[str, str] | None = None,
        release: bytes = RELEASE,
        fail: str | None = None,
    ) -> None:
        self.tags = {f"{REPO}:sha-1234567": DIGEST} if tags is None else tags
        self.label_map = {verify.REVISION_LABEL: REV} if labels is None else labels
        self.release = release
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    def resolve(self, ref: str) -> str:
        self.calls.append(("resolve", ref))
        if self.fail == "resolve" or ref not in self.tags:
            raise CommandError(f"{ref}: not found", 1)
        return self.tags[ref]

    def labels(self, ref: str) -> dict[str, str]:
        self.calls.append(("labels", ref))
        if self.fail == "labels":
            raise CommandError("pull failed", 1)
        return self.label_map

    def read_file(self, ref: str, path: str) -> bytes:
        self.calls.append(("read_file", f"{ref}:{path}"))
        return self.release


class FakeGit:
    def __init__(self, ancestor: bool = True, main_release: bytes = RELEASE) -> None:
        self.ancestor = ancestor
        self.main_release = main_release
        self.calls: list[tuple[str, ...]] = []

    def fetch(self) -> None:
        self.calls.append(("fetch",))

    def is_ancestor(self, commit: str, ref: str) -> bool:
        self.calls.append(("is_ancestor", commit, ref))
        return self.ancestor

    def show(self, ref: str, path: str) -> bytes:
        self.calls.append(("show", ref, path))
        return self.main_release


def by_name(checks: list[verify.Check]) -> dict[str, verify.Check]:
    return {c.name: c for c in checks}


def verify_image(image: str, **kw: Any) -> list[verify.Check]:
    return verify.verify_image(image, ci_repo=kw.pop("ci_repo", REPO), **kw)


def test_all_checks_pass() -> None:
    images, git = FakeImages(), FakeGit()
    checks = by_name(verify_image(IMAGE, images=images, git=git))
    assert list(checks) == ["digest", "revision_label", "tag", "ancestor", "release"]
    assert all(c.passed for c in checks.values()), checks
    assert ("resolve", f"{REPO}:sha-1234567") in images.calls
    assert ("read_file", f"{IMAGE}:/app/configs/release.json") in images.calls
    assert git.calls == [
        ("fetch",),
        ("is_ancestor", REV, "origin/main"),
        ("show", "origin/main", "configs/release.json"),
    ]


def test_no_fetch() -> None:
    git = FakeGit()
    verify_image(IMAGE, images=FakeImages(), git=git, fetch=False)
    assert ("fetch",) not in git.calls


def test_tag_resolving_to_another_digest_is_refused() -> None:
    images = FakeImages(tags={f"{REPO}:sha-1234567": OTHER})
    checks = by_name(verify_image(IMAGE, images=images, git=FakeGit()))
    assert not checks["tag"].passed and OTHER in checks["tag"].reason
    assert checks["ancestor"].passed and checks["release"].passed  # every check still runs


def test_missing_tag_is_refused() -> None:
    checks = by_name(verify_image(IMAGE, images=FakeImages(tags={}), git=FakeGit()))
    assert not checks["tag"].passed and "not found" in checks["tag"].reason


def test_explicit_tag_must_be_the_revision_tag() -> None:
    checks = by_name(verify_image(IMAGE, images=FakeImages(), git=FakeGit(), tag="sha-7654321"))
    assert not checks["tag"].passed and "not the image's revision tag" in checks["tag"].reason
    ok = by_name(verify_image(IMAGE, images=FakeImages(), git=FakeGit(), tag="sha-1234567"))
    assert ok["tag"].passed


def test_revision_not_on_main_is_refused() -> None:
    checks = by_name(verify_image(IMAGE, images=FakeImages(), git=FakeGit(ancestor=False)))
    assert not checks["ancestor"].passed and "not an ancestor of origin/main" in (
        checks["ancestor"].reason
    )


def test_release_differing_from_main_is_refused() -> None:
    main = b'{"schema": "release-v1", "production": "r2"}\n'
    checks = by_name(verify_image(IMAGE, images=FakeImages(), git=FakeGit(main_release=main)))
    assert not checks["release"].passed
    assert "'r1'" in checks["release"].reason and "'r2'" in checks["release"].reason
    # byte-identical, not just the same production
    same_id = RELEASE.replace(b"\n", b" \n")
    assert not by_name(verify_image(IMAGE, images=FakeImages(), git=FakeGit(main_release=same_id)))[
        "release"
    ].passed


@pytest.mark.parametrize(
    ("labels", "fail"), [({}, None), ({verify.REVISION_LABEL: "unknown"}, None), (None, "labels")]
)
def test_missing_or_bad_revision_label_fails_the_dependent_checks(
    labels: dict[str, str] | None, fail: str | None
) -> None:
    images = FakeImages(labels=labels, fail=fail)
    checks = by_name(verify_image(IMAGE, images=images, git=FakeGit()))
    assert not checks["revision_label"].passed
    assert not checks["tag"].passed and not checks["ancestor"].passed
    assert checks["release"].passed  # independent of the label


@pytest.mark.parametrize(
    "image",
    [
        f"{REPO}:sha-1234567", f"{REPO}@sha256:abc", f"{REPO}:tag@{DIGEST}", f"@{DIGEST}", REPO,
        f"--help@{DIGEST}", f"-x/y@{DIGEST}", f"ghcr.io/Owner/X@{DIGEST}", f"a//b@{DIGEST}",
    ],
)  # fmt: skip
def test_image_must_be_by_digest(image: str) -> None:
    images = FakeImages()
    checks = verify_image(image, images=images, git=FakeGit())
    assert [c.name for c in checks] == ["digest"] and not checks[0].passed
    assert images.calls == []


def test_failed_fetch_fails_both_git_checks() -> None:
    class BrokenGit(FakeGit):
        def fetch(self) -> None:
            self.calls.append(("fetch",))
            raise CommandError("could not read from remote", 128)

    git = BrokenGit()
    checks = by_name(verify_image(IMAGE, images=FakeImages(), git=git))
    for name in ("ancestor", "release"):
        assert not checks[name].passed
        assert "git fetch of origin/main failed: could not read" in checks[name].reason
    assert checks["tag"].passed
    assert git.calls == [("fetch",)]  # fetched once; no git check ran on a stale ref


def test_invalid_ci_repo_is_refused() -> None:
    checks = verify_image(IMAGE, images=FakeImages(), git=FakeGit(), ci_repo="-oops")
    assert [c.name for c in checks] == ["digest"] and not checks[0].passed


# ---------- B1: the tag is resolved in the CI repository only ----------


def test_an_image_tagged_outside_the_ci_repo_is_refused() -> None:
    evil = "evil.io/x"
    images = FakeImages(
        tags={
            f"{evil}:sha-1234567": DIGEST,  # the attacker's own tag points at the image
            f"{REPO}:sha-1234567": OTHER,  # CI tagged another image for that commit
        }
    )
    checks = by_name(verify_image(f"{evil}@{DIGEST}", images=images, git=FakeGit()))
    assert not checks["tag"].passed
    assert f"{REPO}:sha-1234567 resolves to {OTHER}" in checks["tag"].reason
    assert ("resolve", f"{evil}:sha-1234567") not in images.calls
    untagged = FakeImages(tags={f"{evil}:sha-1234567": DIGEST})  # never published by CI
    assert not by_name(verify_image(f"{evil}@{DIGEST}", images=untagged, git=FakeGit()))[
        "tag"
    ].passed


def test_a_copy_in_another_registry_with_the_same_digest_passes() -> None:
    copy = "us-docker.pkg.dev/project/repo/paperpilot-api"
    images = FakeImages()  # only the CI repository has the tag
    checks = by_name(verify_image(f"{copy}@{DIGEST}", images=images, git=FakeGit()))
    assert all(c.passed for c in checks.values()), checks
    assert ("resolve", f"{REPO}:sha-1234567") in images.calls
    assert ("labels", f"{copy}@{DIGEST}") in images.calls  # the copy itself is inspected


# ---------- the docker and git CLIs, through a fake runner ----------


def tar_of(name: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeRunner:
    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.commands: list[list[str]] = []

    def __call__(self, cmd: Sequence[str]) -> bytes:
        self.commands.append(list(cmd))
        key = " ".join(cmd[:3])
        answer = self.answers.get(key, b"")
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, bytes) else json.dumps(answer).encode()


def test_docker_images_commands() -> None:
    run = FakeRunner(
        {
            "docker buildx imagetools": {"digest": DIGEST, "mediaType": "index"},
            "docker image inspect": {verify.REVISION_LABEL: REV},
            "docker create --platform": b"cid123\n",
            "docker cp cid123:/app/configs/release.json": tar_of("release.json", RELEASE),
        }
    )
    images = DockerImages(run)
    assert images.resolve(f"{REPO}:sha-1234567") == DIGEST
    assert images.labels(IMAGE) == {verify.REVISION_LABEL: REV}
    assert images.read_file(IMAGE, "/app/configs/release.json") == RELEASE
    assert run.commands[0][:5] == [
        "docker",
        "buildx",
        "imagetools",
        "inspect",
        f"{REPO}:sha-1234567",
    ]
    pulls = [c for c in run.commands if c[:2] == ["docker", "pull"]]
    assert pulls == [["docker", "pull", "--quiet", "--platform", "linux/amd64", IMAGE]]  # once
    assert run.commands[-1] == ["docker", "rm", "-f", "cid123"]  # the container is removed


def test_docker_removes_the_container_when_the_copy_fails() -> None:
    run = FakeRunner(
        {
            "docker create --platform": b"cid9\n",
            "docker cp cid9:/nope": CommandError("no such file", 1),
            "docker rm -f": CommandError("daemon gone", 1),  # must not hide the copy error
        }
    )
    with pytest.raises(CommandError, match="no such file"):
        DockerImages(run).read_file(IMAGE, "/nope")
    assert run.commands[-1] == ["docker", "rm", "-f", "cid9"]


# ---------- S1: malformed docker output fails one check ----------


@pytest.mark.parametrize("out", [b"[1, 2]", b'"text"', b"{not json", b"\xff\xfe\x00garbage", b"42"])
def test_malformed_docker_json_is_a_command_error(out: bytes) -> None:
    with pytest.raises(CommandError):
        DockerImages(FakeRunner({"docker buildx imagetools": out})).resolve("x:y")
    with pytest.raises(CommandError):
        DockerImages(FakeRunner({"docker image inspect": out})).labels(IMAGE)


def test_labels_null_is_no_labels() -> None:
    assert DockerImages(FakeRunner({"docker image inspect": b"null"})).labels(IMAGE) == {}


@pytest.mark.parametrize("created", [b"\xff\xfe", b"", b"--rm\n", b"two words\n"])
def test_unexpected_container_id_is_a_command_error(created: bytes) -> None:
    run = FakeRunner({"docker create --platform": created})
    with pytest.raises(CommandError, match="docker create"):
        DockerImages(run).read_file(IMAGE, "/x")
    assert not any(c[:2] == ["docker", "cp"] for c in run.commands)


def test_non_tar_archive_is_a_command_error() -> None:
    with pytest.raises(CommandError, match="not a tar archive"):
        verify.single_file(b"this is not a tar archive at all" * 20)


def test_malformed_docker_output_fails_one_check_not_the_run() -> None:
    run = FakeRunner(
        {
            "docker buildx imagetools": b"[]",
            "docker image inspect": {verify.REVISION_LABEL: REV},
            "docker create --platform": b"cid\n",
            "docker cp cid:/app/configs/release.json": b"not a tar",
        }
    )
    checks = by_name(verify_image(IMAGE, images=DockerImages(run), git=FakeGit()))
    assert checks["revision_label"].passed and checks["ancestor"].passed
    assert not checks["tag"].passed and "expected a JSON object" in checks["tag"].reason
    assert not checks["release"].passed and "not a tar archive" in checks["release"].reason


def test_docker_resolve_without_a_digest() -> None:
    with pytest.raises(CommandError, match="no digest"):
        DockerImages(FakeRunner({"docker buildx imagetools": {}})).resolve("x:y")


def test_single_file_refuses_other_archives() -> None:
    assert verify.single_file(tar_of("a", b"x")) == b"x"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name in ("a", "b"):
            info = tarfile.TarInfo(name)
            tar.addfile(info, io.BytesIO(b""))
    with pytest.raises(CommandError, match="expected one file"):
        verify.single_file(buf.getvalue())


def test_git_cli_commands() -> None:
    run = FakeRunner({"git show origin/main:configs/release.json": RELEASE})
    git = GitCLI(run)
    git.fetch()
    assert git.is_ancestor(REV, "origin/main")
    assert git.show("origin/main", "configs/release.json") == RELEASE
    assert run.commands[:2] == [
        ["git", "fetch", "--no-tags", "origin", "+refs/heads/main:refs/remotes/origin/main"],
        ["git", "merge-base", "--is-ancestor", REV, "origin/main"],
    ]


def test_git_is_ancestor_exit_codes() -> None:
    not_ancestor = FakeRunner({"git merge-base --is-ancestor": CommandError("", 1)})
    assert GitCLI(not_ancestor).is_ancestor(REV, "origin/main") is False
    unknown = FakeRunner({"git merge-base --is-ancestor": CommandError("bad object", 128)})
    with pytest.raises(CommandError, match="bad object"):
        GitCLI(unknown).is_ancestor(REV, "origin/main")


def test_run_command(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[bytes]:
        code = 0 if cmd[0] == "ok" else 3
        return subprocess.CompletedProcess(cmd, code, b"out", b"boom")

    monkeypatch.setattr(verify.subprocess, "run", fake_run)
    assert verify.run_command(["ok"]) == b"out"
    with pytest.raises(CommandError, match="exited 3: boom") as e:
        verify.run_command(["bad", "x"])
    assert e.value.returncode == 3

    def missing(cmd: list[str], **kw: Any) -> None:
        raise FileNotFoundError("docker")

    monkeypatch.setattr(verify.subprocess, "run", missing)
    with pytest.raises(CommandError, match="FileNotFoundError") as e:
        verify.run_command(["docker"])
    assert e.value.returncode is None


# ---------- the CLI ----------


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    state: dict[str, Any] = {"images": FakeImages(), "git": FakeGit()}
    monkeypatch.setattr(verify, "DockerImages", lambda: state["images"])
    monkeypatch.setattr(verify, "GitCLI", lambda: state["git"])
    monkeypatch.setenv("PAPERPILOT_DEPLOY_CI_IMAGE_REPO", REPO)
    get_settings.cache_clear()
    yield state
    get_settings.cache_clear()


def test_cli_verify_image_passes(fakes: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["deploy", "verify-image", IMAGE])
    assert result.exit_code == 0, result.output
    assert result.output.count("PASS") == 5


def test_cli_verify_image_refuses(fakes: dict[str, Any]) -> None:
    fakes["git"] = FakeGit(ancestor=False)
    result = CliRunner().invoke(app, ["deploy", "verify-image", IMAGE, "--no-fetch"])
    assert result.exit_code == 1
    assert "FAIL ancestor" in result.output and "REFUSED" in result.output
    assert ("fetch",) not in fakes["git"].calls


def test_cli_verify_image_by_tag_is_refused(fakes: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["deploy", "verify-image", f"{REPO}:sha-1234567"])
    assert result.exit_code == 1 and "FAIL digest" in result.output


def test_cli_resolves_the_tag_in_the_configured_ci_repo(fakes: dict[str, Any]) -> None:
    copy = "us-docker.pkg.dev/project/repo/paperpilot-api"
    result = CliRunner().invoke(app, ["deploy", "verify-image", f"{copy}@{DIGEST}"])
    assert result.exit_code == 0, result.output
    assert ("resolve", f"{REPO}:sha-1234567") in fakes["images"].calls


def test_default_ci_repo_is_the_one_ci_publishes_to() -> None:
    from pathlib import Path

    from paperpilot.config import Settings

    ci = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
    assert 'repo="ghcr.io/${GITHUB_REPOSITORY_OWNER,,}/paperpilot-api"' in ci
    assert 'sha_tag=$repo:sha-${GITHUB_SHA::7}"' in ci
    default = Settings(_env_file=None).deploy_ci_image_repo  # type: ignore[call-arg]
    assert default == "ghcr.io/spgohil09/paperpilot-api"
    with pytest.raises(ValueError, match="not a docker repository name"):
        Settings(_env_file=None, deploy_ci_image_repo="ghcr.io/x/y:latest")  # type: ignore[call-arg]
