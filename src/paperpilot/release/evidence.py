"""Evidence files and git facts for the release gate (rules E1-E6 except E2).

The evidence lives at fixed paths (below). Every file read is hashed (sha256), so the gate
output names the exact bytes it judged. Git facts go through the `GitRunner` protocol so tests
use a fake; `SubprocessGit` shells out to git.

The protocol commit is the commit that first added docs/parts/08-promotion-ci.md (found with
`git log --diff-filter=A`), so later edits to that doc do not move it. A shallow clone cannot
see it reliably and is refused. Rewriting history (a squash or rebase merge) changes it.
"""

import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from paperpilot.release.rules import Check, Doc, make_check
from paperpilot.release.schema import ReleaseFile, file_sha256

PROTOCOL_DOC = "docs/parts/08-promotion-ci.md"
RELEASE_FILE = "configs/release.json"  # its path in git (E5 reads the base copy from here)
EVIDENCE_DIR = "metrics/release"
CONFIRM_ANSWERS = f"{EVIDENCE_DIR}/confirm_answers.json"  # `eval compare-answers --out`
PARITY = f"{EVIDENCE_DIR}/parity-docker-cpu-release.json"  # D1
BENCH = f"{EVIDENCE_DIR}/bench-docker-cpu-release.json"  # D2 (three runs back to back)
THREADS = f"{EVIDENCE_DIR}/diag-threads.json"  # T0
PART8_EVIDENCE = (CONFIRM_ANSWERS, PARITY, BENCH, THREADS)  # E3: committed after the protocol
RERANKER_SELECTION = "metrics/reranker_selection.json"  # M1 (Part 6)
RERANKER_FINAL_TEST = "metrics/reranker/final_test.json"  # M2 (Part 6; a summary, not the split)
BASE_REFS = ("origin/main", "main")  # E5: the first that exists is the base
# E6: test-split files tracked in git (git pathspecs) and the DVC lock entry of the split.
TEST_SPLIT_PATHSPECS = (
    "data/eval/test.jsonl",
    "metrics/final_test*",
    "metrics/reranker/final_test*",
    "metrics/reranker/test",
)
TEST_SPLIT_LOCK = "data/eval/test.jsonl"
DVC_LOCK = "dvc.lock"


class GitError(RuntimeError):
    """git failed, or the repository cannot answer (shallow clone, no protocol commit)."""


class GitRunner(Protocol):
    def first_added(self, path: str) -> str | None:
        """The oldest commit in HEAD's history that added `path`; None if never committed."""
        ...

    def is_ancestor(self, ancestor: str, descendant: str) -> bool: ...

    def changed_since(self, rev: str, pathspecs: Sequence[str]) -> list[str]:
        """Files matching `pathspecs` that differ between `rev` and the working tree."""
        ...

    def show(self, rev: str, path: str) -> str | None:
        """`path` at `rev`; None if it does not exist there."""
        ...

    def rev_exists(self, rev: str) -> bool: ...

    def is_shallow(self) -> bool: ...


class SubprocessGit:
    """`GitRunner` on the git command line, in `repo_root`."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def _run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        try:
            proc = subprocess.run(
                ["git", *args], cwd=self.repo_root, capture_output=True, text=True, check=False
            )
        except FileNotFoundError as e:
            raise GitError("git is not installed") from e
        if check and proc.returncode != 0:
            raise GitError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
        return proc

    def first_added(self, path: str) -> str | None:
        out = self._run("log", "--diff-filter=A", "--format=%H", "--", path).stdout.split()
        return out[-1] if out else None

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        proc = self._run("merge-base", "--is-ancestor", ancestor, descendant, check=False)
        if proc.returncode not in (0, 1):
            raise GitError(f"git merge-base failed: {proc.stderr.strip()}")
        return proc.returncode == 0

    def changed_since(self, rev: str, pathspecs: Sequence[str]) -> list[str]:
        out = self._run("diff", "--name-only", rev, "--", *pathspecs).stdout
        return sorted(line for line in out.splitlines() if line)

    def show(self, rev: str, path: str) -> str | None:
        proc = self._run("show", f"{rev}:{path}", check=False)
        return proc.stdout if proc.returncode == 0 else None

    def rev_exists(self, rev: str) -> bool:
        proc = self._run("rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}", check=False)
        return proc.returncode == 0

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


def read_doc(repo_root: Path, path: str) -> Doc:
    """An evidence file as a `Doc`: absent -> no sha; not a JSON object -> sha and an error."""
    full = repo_root / path
    if not full.is_file():
        return Doc(path)
    sha = file_sha256(full)
    try:
        data = json.loads(full.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        return Doc(path, sha, None, f"{path} is not valid JSON: {e}")
    if not isinstance(data, dict):
        return Doc(path, sha, None, f"{path} is not a JSON object")
    return Doc(path, sha, data)


def check_e1(ok: bool, detail: str) -> Check:
    """E1: the manifest matches its schema and `production` names a release."""
    return make_check("E1", "pass" if ok else "fail", detail, limit="release-v1 schema")


def check_e3(git: GitRunner, protocol: str, docs: Sequence[Doc], recorded: str | None) -> Check:
    """E3: each Part 8 evidence file was first committed after the protocol commit, which is an
    ancestor of HEAD. `recorded` is the release's protocol commit (None for a proposal)."""
    limit = "evidence first committed after the protocol commit"
    present = [d for d in docs if d.sha256 is not None]
    problems = []
    if recorded is not None and recorded != protocol:
        problems.append(f"the release records protocol commit {recorded}, not {protocol}")
    if not git.is_ancestor(protocol, "HEAD"):
        problems.append("the protocol commit is not an ancestor of HEAD")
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
    detail = f"{len(present)} evidence files first committed after the protocol commit"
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


def check_e5(current: ReleaseFile, base_text: str | None, base_found: bool) -> Check:
    """E5: no release present on the base (main) is changed or removed, and the base releases
    stay in their order at the start. `base_found` False: no base ref to compare with."""
    limit = "releases append-only relative to main"
    if not base_found:
        return make_check("E5", "missing", "no base manifest (main) to compare with", None, limit)
    if base_text is None:
        return make_check("E5", "pass", "no release on the base was changed or removed", 0, limit)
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
    detail = "; ".join(problems) or "no release on the base was changed or removed"
    return make_check("E5", "fail" if problems else "pass", detail, None, limit)


_LOCK_ENTRY = re.compile(r"- path: (\S+)\n(?:\s+\w+: .*\n)*?\s+md5: ([0-9a-f]+)")


def lock_md5s(text: str | None, path: str) -> set[str]:
    """The md5s that `dvc.lock` records for `path` (as a dep or an out of any stage)."""
    if text is None:
        return set()
    return {md5 for p, md5 in _LOCK_ENTRY.findall(text) if p == path}


def check_e6(git: GitRunner, protocol: str, lock_now: str | None) -> Check:
    """E6: no test-split file changed since the protocol commit (committed or not), and the
    DVC lock records the same test split as at the protocol commit."""
    limit = "no test-split change since the protocol commit"
    changed = git.changed_since(protocol, TEST_SPLIT_PATHSPECS)
    problems = [f"changed: {changed}"] if changed else []
    then = lock_md5s(git.show(protocol, DVC_LOCK), TEST_SPLIT_LOCK)
    now = lock_md5s(lock_now, TEST_SPLIT_LOCK)
    if then != now:
        problems.append(
            f"{DVC_LOCK} records {TEST_SPLIT_LOCK} as {sorted(now)}, was {sorted(then)}"
        )
    detail = "; ".join(problems) or "no test-split file changed since the protocol commit"
    return make_check("E6", "fail" if problems else "pass", detail, None, limit)
