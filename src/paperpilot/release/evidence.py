"""Evidence files and git facts for the release gate (rules E1, E3-E6; E2 is in rules.py).

The evidence of a release lives at fixed per-release paths, `metrics/release/<id>/...`, next to
its gate file `metrics/release/<id>/gate.json`. Every file read is hashed (sha256), so the gate
output names the exact bytes it judged; a symlink or a path outside the repository is refused.
Git facts go through the `GitRunner` protocol so tests use a fake; `SubprocessGit` shells out
to git with the caller's `GIT_*` variables removed, and fails closed on any unexpected error.

The protocol commit is the commit that first added docs/parts/08-promotion-ci.md (found with
`git log --topo-order --diff-filter=A`), so later edits to that doc do not move it. A shallow
clone cannot see it reliably and is refused. Rewriting history (a squash or rebase merge)
changes it.
"""

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import ValidationError

from paperpilot.release.rules import Check, Doc, make_check
from paperpilot.release.schema import ReleaseFile, file_sha256

PROTOCOL_DOC = "docs/parts/08-promotion-ci.md"
RELEASE_FILE = "configs/release.json"  # the only manifest the gate reads (E5 reads it on the base)
EVIDENCE_DIR = "metrics/release"
GATE_NAME = "gate.json"  # metrics/release/<id>/gate.json
RERANKER_SELECTION = "metrics/reranker_selection.json"  # M1 (Part 6)
RERANKER_FINAL_TEST = "metrics/reranker/final_test.json"  # M2 (Part 6; a summary, not the split)
FROZEN = (RERANKER_SELECTION, RERANKER_FINAL_TEST)  # E3: unchanged since the protocol commit
# E5 without --base-ref: the first that resolves (if it is HEAD itself: HEAD^1, see gate._base)
BASE_REFS = ("origin/main", "main")
# E6: test-split files tracked in git (git pathspecs) and the DVC lock entry of the split.
TEST_SPLIT_PATHSPECS = (
    "data/eval/test.jsonl",
    "metrics/final_test*",
    "metrics/reranker/final_test*",
    "metrics/reranker/test",
)
TEST_SPLIT_LOCK = "data/eval/test.jsonl"
DVC_LOCK = "dvc.lock"


@dataclass(frozen=True)
class EvidencePaths:
    """The Part 8 evidence files of one release (repo-relative)."""

    confirm: str  # `eval compare-answers --out` (R0-R2)
    parity: str  # D1
    bench: str  # D2 (three runs back to back)
    threads: str  # T0

    @property
    def all(self) -> tuple[str, str, str, str]:
        return (self.confirm, self.parity, self.bench, self.threads)


def evidence_paths(release_id: str) -> EvidencePaths:
    base = f"{EVIDENCE_DIR}/{release_id}"
    return EvidencePaths(
        confirm=f"{base}/confirm_answers.json",
        parity=f"{base}/parity-docker-cpu-release.json",
        bench=f"{base}/bench-docker-cpu-release.json",
        threads=f"{base}/diag-threads.json",
    )


def gate_path(release_id: str) -> str:
    return f"{EVIDENCE_DIR}/{release_id}/{GATE_NAME}"


class GitError(RuntimeError):
    """git failed, or the repository cannot answer (shallow clone, no protocol commit)."""


class GitRunner(Protocol):
    def toplevel(self) -> Path: ...

    def first_added(self, path: str) -> str | None:
        """The oldest commit in HEAD's history that added `path`; None if never committed."""
        ...

    def is_ancestor(self, ancestor: str, descendant: str) -> bool: ...

    def changed_since(self, rev: str, pathspecs: Sequence[str]) -> list[str]:
        """Files matching `pathspecs` that differ between `rev` and the working tree."""
        ...

    def show(self, rev: str, path: str) -> str | None:
        """`path` at `rev`; None only if `rev` exists and has no such path."""
        ...

    def resolve(self, rev: str) -> str | None:
        """The commit sha of `rev`; None if it does not exist."""
        ...

    def is_shallow(self) -> bool: ...


def git_env() -> dict[str, str]:
    """The environment without `GIT_*` variables (a hook's GIT_DIR / GIT_INDEX_FILE would
    otherwise point git at another repository)."""
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


class SubprocessGit:
    """`GitRunner` on the git command line, in `repo_root`."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def _run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        cmd = ["git", "-c", "commit.gpgsign=false", *args]
        try:
            proc = subprocess.run(
                cmd, cwd=self.repo_root, capture_output=True, text=True, check=False, env=git_env()
            )
        except FileNotFoundError as e:
            raise GitError("git is not installed") from e
        if check and proc.returncode != 0:
            raise GitError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
        return proc

    def toplevel(self) -> Path:
        return Path(self._run("rev-parse", "--show-toplevel").stdout.strip())

    def first_added(self, path: str) -> str | None:
        out = self._run("log", "--topo-order", "--diff-filter=A", "--format=%H", "--", path)
        commits = out.stdout.split()
        return commits[-1] if commits else None

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        proc = self._run("merge-base", "--is-ancestor", ancestor, descendant, check=False)
        if proc.returncode not in (0, 1):
            raise GitError(f"git merge-base failed: {proc.stderr.strip()}")
        return proc.returncode == 0

    def changed_since(self, rev: str, pathspecs: Sequence[str]) -> list[str]:
        out = self._run("diff", "--name-only", rev, "--", *pathspecs).stdout
        return sorted(line for line in out.splitlines() if line)

    def show(self, rev: str, path: str) -> str | None:
        commit = self.resolve(rev)
        if commit is None:
            raise GitError(f"git: no revision {rev!r}")
        if not self._run("ls-tree", "--name-only", commit, "--", path).stdout.strip():
            return None
        return self._run("show", f"{commit}:{path}").stdout

    def resolve(self, rev: str) -> str | None:
        proc = self._run("rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}", check=False)
        return proc.stdout.strip() if proc.returncode == 0 else None

    def is_shallow(self) -> bool:
        return self._run("rev-parse", "--is-shallow-repository").stdout.strip() == "true"


def protocol_commit(git: GitRunner) -> str:
    """The commit that first added the protocol doc (see the module docstring)."""
    if git.is_shallow():
        raise GitError("shallow clone: the protocol commit needs the full history (fetch-depth 0)")
    commit = git.first_added(PROTOCOL_DOC)
    if commit is None:
        raise GitError(f"{PROTOCOL_DOC} was never committed: no protocol commit")
    return commit


def _no_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name}")


def read_doc(repo_root: Path, path: str) -> Doc:
    """An evidence file as a `Doc`: absent -> no sha, no error; a symlink, a path outside the
    repository, invalid JSON (NaN / Infinity included) or not an object -> an error."""
    root = repo_root.resolve()
    full = root / path
    if full.is_symlink() or (full.exists() and full.resolve() != full):
        return Doc(path, None, None, f"{path} is a symlink or leaves the repository: refused")
    if not full.is_file():
        return Doc(path)
    sha = file_sha256(full)
    try:
        data = json.loads(full.read_text(encoding="utf-8"), parse_constant=_no_constant)
    except (ValueError, UnicodeDecodeError) as e:  # JSONDecodeError is a ValueError
        return Doc(path, sha, None, f"{path} is not valid JSON: {e}")
    if not isinstance(data, dict):
        return Doc(path, sha, None, f"{path} is not a JSON object")
    return Doc(path, sha, data)


def check_e1(ok: bool, detail: str) -> Check:
    """E1: the manifest matches its schema and `production` names a release."""
    return make_check("E1", "pass" if ok else "fail", detail, limit="release-v1 schema")


def check_e3(git: GitRunner, protocol: str, docs: Sequence[Doc], recorded: str | None) -> Check:
    """E3: each Part 8 evidence file was first committed after the protocol commit, which is an
    ancestor of HEAD; the Part 6 files behind M1 / M2 are unchanged since the protocol commit.
    `recorded` is the release's protocol commit (None for a proposal)."""
    limit = "Part 8 evidence first committed after the protocol commit; M1 / M2 files frozen"
    present = [d for d in docs if d.sha256 is not None]
    problems = []
    if recorded is not None and recorded != protocol:
        problems.append(f"the release records protocol commit {recorded}, not {protocol}")
    if not git.is_ancestor(protocol, "HEAD"):
        problems.append("the protocol commit is not an ancestor of HEAD")
    changed = git.changed_since(protocol, FROZEN)
    if changed:
        problems.append(f"M1 / M2 files changed since the protocol commit: {changed}")
    absent = [p for p in FROZEN if git.show(protocol, p) is None]
    if absent:
        problems.append(f"M1 / M2 files not in the protocol commit: {absent}")
    uncommitted = []
    for doc in present:
        added = git.first_added(doc.path)
        if added is None:
            uncommitted.append(doc.path)
        elif added == protocol or not git.is_ancestor(protocol, added):
            problems.append(f"{doc.path} was first committed before the protocol commit")
    if problems:
        return make_check("E3", "fail", "; ".join(problems), protocol, limit)
    if uncommitted:
        detail = f"not committed yet (commit the evidence, then rerun the gate): {uncommitted}"
        return make_check("E3", "missing", detail, protocol, limit)
    detail = (
        f"{len(present)} evidence files first committed after the protocol commit; "
        "M1 / M2 files unchanged since it"
    )
    return make_check("E3", "pass", detail, protocol, limit)


def check_e4(recorded: Mapping[str, str] | None, docs: Sequence[Doc]) -> Check:
    """E4: the sha256 recorded in the release for every evidence file matches the file, and
    every file the gate read is recorded. `recorded` None: a proposal, nothing recorded yet."""
    limit = "recorded sha256 = file sha256"
    read = {d.path: d.sha256 for d in docs if d.sha256 is not None}
    if recorded is None:
        detail = f"proposal: {len(read)} files hashed; they become the release's evidence"
        return make_check("E4", "n_a", detail, len(read), limit)
    problems = []
    for path in sorted(set(recorded) | set(read)):
        want, got = recorded.get(path), read.get(path)
        if want is None:
            problems.append(f"{path} was read but is not recorded")
        elif got is None:
            problems.append(f"{path} is recorded but missing")
        elif want != got:
            problems.append(f"{path} sha256 {got} != recorded {want}")
    detail = "; ".join(problems) or f"{len(read)} evidence files match their recorded sha256"
    return make_check("E4", "fail" if problems else "pass", detail, len(read), limit)


BaseState = Literal["found", "none", "head"]
E5_PASS = "no release or event on the base was changed or removed"


def check_e5(current: ReleaseFile, base_text: str | None, state: BaseState) -> Check:
    """E5: releases and events are append-only relative to the base (main): every base release
    is unchanged and they stay first and in order; the base events are a prefix of the events.
    `state`: "none" (no base ref) or "head" (the base is HEAD itself: nothing to compare) is
    `missing`. A base without a manifest passes with the same output as an unchanged one."""
    limit = "releases and events append-only relative to main"
    if state == "none":
        return make_check("E5", "missing", "no base (main) to compare with", None, limit)
    if state == "head":
        detail = "the base resolves to HEAD: pass --base-ref (the PR base or the push's before)"
        return make_check("E5", "missing", detail, None, limit)
    if base_text is None:
        return make_check("E5", "pass", E5_PASS, None, limit)
    try:
        base = ReleaseFile.model_validate(json.loads(base_text))
    except (json.JSONDecodeError, ValidationError) as e:
        return make_check("E5", "fail", f"the base manifest is invalid: {e}", None, limit)
    problems = [
        f"{rid} changed or removed"
        for rid, rel in base.releases.items()
        if current.releases.get(rid) != rel
    ]
    if not problems and list(current.releases)[: len(base.releases)] != list(base.releases):
        problems.append("the base releases are no longer first and in order")
    if current.events[: len(base.events)] != base.events:
        problems.append("the base events are not a prefix of the events")
    detail = "; ".join(problems) or E5_PASS
    return make_check("E5", "fail" if problems else "pass", detail, None, limit)


def lock_md5s(text: str | None, path: str) -> set[str]:
    """The md5s that `dvc.lock` records for `path` (as a dep or an out of any stage)."""
    if text is None:
        return set()
    import yaml  # lazy: PyYAML comes with DVC (dev); only E6 needs it

    data = yaml.safe_load(text) or {}
    found = set()
    for stage in (data.get("stages") or {}).values():
        for entry in [*(stage.get("deps") or []), *(stage.get("outs") or [])]:
            if entry.get("path") == path and entry.get("md5"):
                found.add(str(entry["md5"]))
    return found


def check_e6(git: GitRunner, protocol: str, lock_now: str | None) -> Check:
    """E6: no test-split file changed since the protocol commit (committed or not), and the
    DVC lock records the same test split as at the protocol commit."""
    limit = "no test-split change since the protocol commit"
    changed = git.changed_since(protocol, TEST_SPLIT_PATHSPECS)
    problems = [f"changed: {changed}"] if changed else []
    then = lock_md5s(git.show(protocol, DVC_LOCK), TEST_SPLIT_LOCK)
    now = lock_md5s(lock_now, TEST_SPLIT_LOCK)
    if not then or then != now:
        problems.append(
            f"{DVC_LOCK} records {TEST_SPLIT_LOCK} as {sorted(now)}, was {sorted(then)}"
        )
    detail = "; ".join(problems) or "no test-split file changed since the protocol commit"
    return make_check("E6", "fail" if problems else "pass", detail, None, limit)
