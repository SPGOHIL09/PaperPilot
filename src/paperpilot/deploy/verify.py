"""`paperpilot deploy verify-image`: refuse an image that is not the one CI tested from `main`
(Part 9 protocol, "The deploy pipeline"; rule Q5(a)).

Given `repo@sha256:<digest>` (GHCR, or a copy such as Artifact Registry: a digest names the
same content in every registry), every check runs and is reported (no early stop, except that a
malformed reference stops everything):

- `digest`: the reference is `<repo>@sha256:<64 hex>` with a valid repository name;
- `revision_label`: the image's `org.opencontainers.image.revision` label is a full commit;
- `tag`: `<ci repo>:sha-<first 7 of the revision>` resolves to the given digest. The tag is
  always resolved in the CI repository (`settings.deploy_ci_image_repo`, where CI's publish job
  tags an image only after its e2e passed), never in the repository the image was given in, so
  an image pushed elsewhere with a matching tag is refused. An explicit `--tag` must be that
  same tag;
- `ancestor`: the revision is an ancestor of `origin/main`;
- `release`: the image's baked `/app/configs/release.json` is byte-identical to `main`'s
  `configs/release.json`.

`origin/main` is fetched once up front (`+refs/heads/main:refs/remotes/origin/main`); if that
fails, both git checks fail. Without the fetch (`fetch=False`) a stale local `origin/main` is
used as is.

Malformed docker or git output fails the one check that needed it (`CommandError`), never the
whole run.

The registry, docker and git calls go through `Images` and `Git`, whose default
implementations run the `docker` and `git` CLIs through an injectable `Runner`, so tests run
offline with fakes. `docker buildx imagetools inspect` resolves a tag without pulling; reading
the label and the file pulls the image (linux/amd64, the platform CI publishes).
"""

import contextlib
import io
import json
import re
import subprocess
import tarfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

REVISION_LABEL = "org.opencontainers.image.revision"
IMAGE_RELEASE_PATH = "/app/configs/release.json"  # docker/api.Dockerfile copies it there
REPO_RELEASE_PATH = "configs/release.json"
REMOTE, BRANCH = "origin", "main"
MAIN_REF = f"{REMOTE}/{BRANCH}"
PLATFORM = "linux/amd64"  # the platform CI's publish job builds
TAG_PREFIX = "sha-"
SHORT_SHA = 7  # CI tags `sha-${GITHUB_SHA::7}`
COMMAND_TIMEOUT_S = 600.0
MAIN_REFSPEC = f"+refs/heads/{BRANCH}:refs/remotes/{REMOTE}/{BRANCH}"
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
# The docker reference grammar (distribution/reference): [domain[:port]/]component(/component)*
_LABEL = r"[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?"
_DOMAIN = rf"{_LABEL}(?:\.{_LABEL})*(?::[0-9]+)?"
_COMPONENT = r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
_REPO = re.compile(rf"(?:{_DOMAIN}/)?{_COMPONENT}(?:/{_COMPONENT})*")
_TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
REPO_MAX = 255
_COMMIT = re.compile(r"[0-9a-f]{40}")


class CommandError(RuntimeError):
    """A command failed; `returncode` is its exit status (None: it could not run)."""

    def __init__(self, message: str, returncode: int | None = None) -> None:
        super().__init__(message)
        self.returncode = returncode


Runner = Callable[[Sequence[str]], bytes]  # runs a command, returns stdout or raises


def run_command(cmd: Sequence[str]) -> bytes:
    """Run `cmd` and return its stdout; CommandError with the end of stderr on failure."""
    try:
        out = subprocess.run(list(cmd), capture_output=True, check=False, timeout=COMMAND_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as e:
        raise CommandError(f"{cmd[0]}: {type(e).__name__}: {e}") from None
    if out.returncode != 0:
        err = out.stderr.decode(errors="replace").strip()[-500:]
        raise CommandError(
            f"`{' '.join(cmd[:3])} ...` exited {out.returncode}: {err}", out.returncode
        )
    return out.stdout


# ---------- references ----------


def check_repo(repo: str) -> str:
    """`repo` if it is a docker repository name (no tag, no digest, not an option such as
    `--help`), else ValueError."""
    if len(repo) > REPO_MAX or not _REPO.fullmatch(repo):
        raise ValueError(f"{repo!r} is not a docker repository name (e.g. ghcr.io/owner/name)")
    return repo


def parse_image(image: str) -> tuple[str, str]:
    """(repo, digest) of `repo@sha256:<hex>`; ValueError otherwise (an image by tag is refused:
    the deploy is by digest)."""
    repo, sep, digest = image.partition("@")
    if not sep or not _DIGEST.fullmatch(digest):
        raise ValueError(f"{image!r} is not <repo>@sha256:<64 hex digits>")
    return check_repo(repo), digest


def _json_object(out: bytes, what: str) -> dict[str, Any]:
    """`out` parsed as a JSON object (`null`: {}); CommandError for anything else."""
    try:
        data = json.loads(out)
    except ValueError as e:  # also UnicodeDecodeError
        raise CommandError(f"{what}: not JSON ({type(e).__name__})") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise CommandError(f"{what}: expected a JSON object, got {type(data).__name__}")
    return data


# ---------- the registry / docker side ----------


class Images(Protocol):
    def resolve(self, ref: str) -> str:
        """The digest `ref` (repo:tag) points at."""
        ...

    def labels(self, ref: str) -> dict[str, str]:
        """The image config's labels."""
        ...

    def read_file(self, ref: str, path: str) -> bytes:
        """The bytes of one file inside the image."""
        ...


class DockerImages:
    """`Images` through the docker CLI (buildx for tag resolution)."""

    def __init__(self, run: Runner = run_command) -> None:
        self.run = run
        self._pulled: set[str] = set()

    def resolve(self, ref: str) -> str:
        out = self.run(
            ["docker", "buildx", "imagetools", "inspect", ref, "--format", "{{json .Manifest}}"]
        )
        digest = _json_object(out, f"the manifest of {ref}").get("digest")
        if not isinstance(digest, str):
            raise CommandError(f"no digest in the manifest of {ref}")
        return digest

    def _pull(self, ref: str) -> None:
        if ref not in self._pulled:
            self.run(["docker", "pull", "--quiet", "--platform", PLATFORM, ref])
            self._pulled.add(ref)

    def labels(self, ref: str) -> dict[str, str]:
        self._pull(ref)
        out = self.run(["docker", "image", "inspect", "--format", "{{json .Config.Labels}}", ref])
        labels = _json_object(out, f"the labels of {ref}")
        return {str(k): str(v) for k, v in labels.items()}

    def read_file(self, ref: str, path: str) -> bytes:
        self._pull(ref)
        out = self.run(["docker", "create", "--platform", PLATFORM, ref])
        try:
            container = out.decode().strip()
        except UnicodeDecodeError:
            raise CommandError("docker create: the container id is not text") from None
        if not container or container.startswith("-") or any(c.isspace() for c in container):
            raise CommandError(f"docker create: unexpected container id {container[:80]!r}")
        try:
            archive = self.run(["docker", "cp", f"{container}:{path}", "-"])
        except BaseException:
            with contextlib.suppress(CommandError):  # a failing cleanup must not hide the error
                self.run(["docker", "rm", "-f", container])
            raise
        self.run(["docker", "rm", "-f", container])
        return single_file(archive)


def single_file(archive: bytes) -> bytes:
    """The content of the one regular file in a tar stream (what `docker cp ... -` writes);
    CommandError for anything else."""
    try:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            files = [m for m in tar.getmembers() if m.isfile()]
            if len(files) != 1:
                raise CommandError(f"expected one file in the copied archive, found {len(files)}")
            f = tar.extractfile(files[0])
            if f is None:
                raise CommandError("cannot read the copied file")
            return f.read()
    except tarfile.TarError as e:
        raise CommandError(f"the copied file is not a tar archive ({e})") from None


# ---------- the git side ----------


class Git(Protocol):
    def fetch(self) -> None:
        """Bring `origin/main` up to date."""
        ...

    def is_ancestor(self, commit: str, ref: str) -> bool: ...

    def show(self, ref: str, path: str) -> bytes: ...


class GitCLI:
    """`Git` through the git CLI in the current directory."""

    def __init__(self, run: Runner = run_command) -> None:
        self.run = run

    def fetch(self) -> None:
        self.run(["git", "fetch", "--no-tags", REMOTE, MAIN_REFSPEC])

    def is_ancestor(self, commit: str, ref: str) -> bool:
        try:
            self.run(["git", "merge-base", "--is-ancestor", commit, ref])
        except CommandError as e:
            if e.returncode == 1:  # git's answer "not an ancestor"; other codes are errors
                return False
            raise
        return True

    def show(self, ref: str, path: str) -> bytes:
        return self.run(["git", "show", f"{ref}:{path}"])


# ---------- the checks ----------


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    reason: str


def _failed(name: str, e: Exception) -> Check:
    return Check(name, False, f"{type(e).__name__}: {e}")


def verify_image(
    image: str,
    *,
    ci_repo: str,
    images: Images,
    git: Git,
    tag: str | None = None,
    fetch: bool = True,
) -> list[Check]:
    """The checks of the module docstring for `image` (`repo@sha256:...`); the sha- tag is
    resolved in `ci_repo`."""
    try:
        repo, digest = parse_image(image)
        ci_repo = check_repo(ci_repo)
    except ValueError as e:
        return [Check("digest", False, str(e))]
    checks = [Check("digest", True, digest)]
    ref = f"{repo}@{digest}"

    revision: str | None = None
    try:
        label = images.labels(ref).get(REVISION_LABEL)
    except (CommandError, ValueError) as e:
        checks.append(_failed("revision_label", e))
    else:
        if label is not None and _COMMIT.fullmatch(label):
            revision = label
            checks.append(Check("revision_label", True, label))
        else:
            checks.append(Check("revision_label", False, f"{REVISION_LABEL} is {label!r}"))

    checks.append(_tag_check(images, ci_repo, digest, revision, tag))
    fetch_error: CommandError | None = None
    if fetch:
        try:
            git.fetch()
        except CommandError as e:
            fetch_error = e
    checks.append(_ancestor_check(git, revision, fetch_error))
    checks.append(_release_check(images, git, ref, fetch_error))
    return checks


def _tag_check(
    images: Images, ci_repo: str, digest: str, revision: str | None, tag: str | None
) -> Check:
    expected = f"{TAG_PREFIX}{revision[:SHORT_SHA]}" if revision else None
    if tag is not None and not _TAG.fullmatch(tag):
        return Check("tag", False, f"--tag {tag!r} is not a docker tag")
    if tag is not None and expected is not None and tag != expected:
        return Check("tag", False, f"--tag {tag} is not the image's revision tag {expected}")
    tag = tag or expected
    if tag is None:
        return Check("tag", False, "no revision label to name the sha- tag (and no --tag)")
    try:
        resolved = images.resolve(f"{ci_repo}:{tag}")
    except (CommandError, ValueError) as e:
        return _failed("tag", e)
    if resolved != digest:
        return Check("tag", False, f"{ci_repo}:{tag} resolves to {resolved}, not {digest}")
    return Check("tag", True, f"{ci_repo}:{tag} -> {digest}")


def _fetch_failed(name: str, e: CommandError) -> Check:
    return Check(name, False, f"git fetch of {MAIN_REF} failed: {e}")


def _ancestor_check(git: Git, revision: str | None, fetch_error: CommandError | None) -> Check:
    if fetch_error is not None:
        return _fetch_failed("ancestor", fetch_error)
    if revision is None:
        return Check("ancestor", False, "no revision label to check")
    try:
        ok = git.is_ancestor(revision, MAIN_REF)
    except CommandError as e:
        return _failed("ancestor", e)
    if not ok:
        return Check("ancestor", False, f"{revision} is not an ancestor of {MAIN_REF}")
    return Check("ancestor", True, f"{revision} is on {MAIN_REF}")


def _release_check(images: Images, git: Git, ref: str, fetch_error: CommandError | None) -> Check:
    if fetch_error is not None:
        return _fetch_failed("release", fetch_error)
    try:
        baked = images.read_file(ref, IMAGE_RELEASE_PATH)
        main = git.show(MAIN_REF, REPO_RELEASE_PATH)
    except CommandError as e:
        return _failed("release", e)
    if baked != main:
        return Check(
            "release",
            False,
            f"the image's {IMAGE_RELEASE_PATH} ({_production(baked)}) differs from "
            f"{MAIN_REF}:{REPO_RELEASE_PATH} ({_production(main)})",
        )
    return Check("release", True, f"identical to {MAIN_REF} ({_production(main)})")


def _production(data: bytes) -> str:
    try:
        parsed: Any = json.loads(data)
        return f"production {parsed.get('production')!r}"
    except (ValueError, AttributeError):
        return "unreadable"
