"""Part 8 release gate: evidence, git facts (a fake `GitRunner`), verdicts, JSON and CLI.

No network, no GPU; the `SubprocessGit` tests use a throwaway local git repository."""

import json
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.config import Settings
from paperpilot.release import cli as release_cli
from paperpilot.release import evidence as ev
from paperpilot.release import gate
from paperpilot.release.schema import file_sha256

FIX = Path(__file__).parent / "fixtures" / "release"
PROTO = "1" * 40
EVID = "2" * 40
OLD = "0" * 40
D = "d" * 64
LOCK = (
    "schema: '2.0'\nstages:\n  eval_dataset:\n    outs:\n"
    "    - path: data/eval/test.jsonl\n      hash: md5\n"
    "      md5: 416e010140c92218ea6879952fa9428f\n"
    "      size: 1787839\n    - path: data/eval/val.jsonl\n      hash: md5\n      md5: abc\n"
)
LAYOUT = {
    "reranker_selection.json": ev.RERANKER_SELECTION,
    "final_test.json": ev.RERANKER_FINAL_TEST,
    "confirm_answers.json": ev.CONFIRM_ANSWERS,
    "parity-docker-cpu-release.json": ev.PARITY,
    "bench-docker-cpu-release.json": ev.BENCH,
    "diag-threads.json": ev.THREADS,
}
BASELINE: dict[str, Any] = {
    "retriever": {"name": "base", "model_digest": "BAAI/bge-small-en-v1.5", "registry": None},
    "reranker": None,
    "evaluated_with": None,
    "gate": {"verdict": "baseline", "protocol_commit": None, "evidence": {}},
    "created_at": None,
    "reason": "Parts 4-7 baseline",
}


@dataclass
class FakeGit:
    added: dict[str, str] = field(default_factory=dict)
    ancestors: set[tuple[str, str]] = field(
        default_factory=lambda: {(PROTO, EVID), (PROTO, "HEAD"), (OLD, PROTO), (OLD, "HEAD")}
    )
    changed: list[str] = field(default_factory=list)
    files: dict[tuple[str, str], str] = field(default_factory=lambda: {(PROTO, ev.DVC_LOCK): LOCK})
    refs: set[str] = field(default_factory=lambda: {"origin/main"})
    shallow: bool = False

    def first_added(self, path: str) -> str | None:
        if path == ev.PROTOCOL_DOC:
            return self.added.get(path, PROTO)
        return self.added.get(path, EVID if path in ev.PART8_EVIDENCE else None)

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        return ancestor == descendant or (ancestor, descendant) in self.ancestors

    def changed_since(self, rev: str, pathspecs: Sequence[str]) -> list[str]:
        return list(self.changed)

    def show(self, rev: str, path: str) -> str | None:
        return self.files.get((rev, path))

    def rev_exists(self, rev: str) -> bool:
        return rev in self.refs

    def is_shallow(self) -> bool:
        return self.shallow


def manifest(**releases: dict[str, Any]) -> dict[str, Any]:
    rels = {"r1": json.loads(json.dumps(BASELINE)), **releases}
    return {"schema": "release-v1", "production": list(rels)[-1], "releases": rels, "events": []}


def write_manifest(root: Path, data: dict[str, Any]) -> Path:
    path = root / ev.RELEASE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    for name, rel in LAYOUT.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FIX / name, tmp_path / rel)
    (tmp_path / ev.DVC_LOCK).write_text(LOCK)
    write_manifest(tmp_path, manifest())
    return tmp_path


def passed_release(root: Path, **gate_over: Any) -> dict[str, Any]:
    evidence = {rel: file_sha256(root / rel) for rel in LAYOUT.values()}
    return {
        "retriever": dict(BASELINE["retriever"]),
        "reranker": {"name": "ft-minilm", "model_digest": D, "registry": None},
        "evaluated_with": {"prompt": "rag-v1", "k": 5},
        "gate": {"verdict": "pass", "protocol_commit": PROTO, "evidence": evidence} | gate_over,
        "created_at": "2026-12-29T00:00:00Z",
        "reason": "gate passed",
    }


def run(root: Path, rid: str | None = "r2", git: FakeGit | None = None) -> gate.GateResult:
    return gate.evaluate(root / ev.RELEASE_FILE, rid, root, git or FakeGit())


def edit(root: Path, rel: str, fn: Any) -> None:
    data = json.loads((root / rel).read_text())
    fn(data)
    (root / rel).write_text(json.dumps(data, indent=2) + "\n")


def statuses(result: gate.GateResult) -> dict[str, str]:
    return {c.id: c.status for c in result.checks}


# ---------- baseline ----------


def test_baseline_checks_integrity_only(repo: Path) -> None:
    result = run(repo, None)
    assert result.verdict == "baseline"
    assert statuses(result) == {"E1": "pass", "E5": "pass"}
    data = json.loads(result.to_json())
    assert list(data) == sorted(data)  # sorted keys
    assert data["schema"] == "gate-v1" and data["protocol_commit"] == PROTO
    assert data["known_before_protocol"] == ["M1", "M2"] and data["failed"] == []
    assert data["components"]["reranker"] is None
    assert result.outputs() == ["metrics/release/r1-gate.json", gate.GATE_FILE]
    assert result.to_json() == run(repo, "r1").to_json()  # deterministic


def test_baseline_e5_states(repo: Path) -> None:
    assert run(repo, None, FakeGit(refs=set())).verdict == "incomplete"  # no main to compare
    changed = manifest()
    changed["releases"]["r1"]["reason"] = "edited"
    git = FakeGit(files={("origin/main", ev.RELEASE_FILE): json.dumps(changed)})
    result = run(repo, None, git)
    assert result.verdict == "fail" and result.failed == ["E5"]
    same = FakeGit(refs={"main"}, files={("main", ev.RELEASE_FILE): json.dumps(manifest())})
    assert run(repo, None, same).verdict == "baseline"


# ---------- E1 / errors ----------


def test_invalid_manifest_fails_e1(repo: Path) -> None:
    (repo / ev.RELEASE_FILE).write_text("{not json")
    result = run(repo, None)
    assert result.verdict == "fail" and result.failed == ["E1"] and result.outputs() == []


def test_unknown_release_shallow_and_unknown_protocol(repo: Path) -> None:
    with pytest.raises(gate.GateError, match="neither"):
        run(repo, "r9")
    with pytest.raises(ev.GitError, match="shallow"):
        run(repo, None, FakeGit(shallow=True))
    with pytest.raises(ev.GitError, match="never committed"):
        run(repo, None, NoProtocolGit())
    with pytest.raises(gate.GateError, match="base release"):
        gate.evaluate(repo / ev.RELEASE_FILE, None, repo, FakeGit(), repo / "nope.json")


class NoProtocolGit(FakeGit):
    def first_added(self, path: str) -> str | None:
        return None


def test_base_release_file_option(repo: Path, tmp_path: Path) -> None:
    base = repo / "base.json"
    base.write_text(json.dumps(manifest()))
    result = gate.evaluate(repo / ev.RELEASE_FILE, None, repo, FakeGit(refs=set()), base)
    assert result.verdict == "baseline"
    base.write_text("{}")
    bad = gate.evaluate(repo / ev.RELEASE_FILE, None, repo, FakeGit(refs=set()), base)
    assert bad.verdict == "fail" and "invalid" in bad.checks[1].detail


def test_e5_append_only(repo: Path) -> None:
    current = manifest(r2=passed_release(repo))
    write_manifest(repo, current)
    removed = manifest(r2=passed_release(repo))
    removed["releases"]["r0"] = removed["releases"].pop("r1")  # r0 is gone now
    git = FakeGit(files={("origin/main", ev.RELEASE_FILE): json.dumps(removed)})
    assert "r0 changed or removed" in statuses_detail(run(repo, "r2", git), "E5")
    reordered = {**current, "releases": dict(reversed(list(current["releases"].items())))}
    write_manifest(repo, reordered | {"production": "r2"})
    git = FakeGit(files={("origin/main", ev.RELEASE_FILE): json.dumps(manifest())})
    assert "order" in statuses_detail(run(repo, "r2", git), "E5")


def statuses_detail(result: gate.GateResult, rid: str) -> str:
    return next(c.detail for c in result.checks if c.id == rid)


# ---------- the proposal ----------


def test_proposal_passes_on_fixture_evidence_and_matches_golden(repo: Path) -> None:
    result = run(repo)
    assert result.verdict == "pass", result.summary_markdown()
    assert statuses(result)["E4"] == "n_a" and statuses(result)["T0"] == "pass"
    assert result.components["reranker"] == {"name": "ft-minilm", "model_digest": D}
    assert set(result.evidence) == set(LAYOUT.values())
    assert result.outputs() == ["metrics/release/r2-gate.json"]  # r1 is production
    assert result.to_json() == (FIX / "r2-gate.golden.json").read_text()


def test_missing_evidence_is_incomplete_not_pass(repo: Path) -> None:
    (repo / ev.CONFIRM_ANSWERS).unlink()
    result = run(repo)
    assert result.verdict == "incomplete"
    assert {statuses(result)[r] for r in ("R0", "R1", "R2")} == {"missing"}
    (repo / ev.PARITY).write_text("not json")
    assert "not valid JSON" in statuses_detail(run(repo), "D1")
    (repo / ev.PARITY).write_text("[1]")
    assert "not a JSON object" in statuses_detail(run(repo), "D1")


def test_t0_missing_does_not_block(repo: Path) -> None:
    (repo / ev.THREADS).unlink()
    result = run(repo)
    assert statuses(result)["T0"] == "missing" and result.verdict == "pass"


def test_fail_wins_over_missing(repo: Path) -> None:
    (repo / ev.PARITY).unlink()
    edit(repo, ev.BENCH, lambda d: d["back_to_back"][0]["runs"]["search"].update(n=10))
    result = run(repo)
    assert result.verdict == "fail" and "D2" in result.failed


def test_digest_chain(repo: Path) -> None:
    edit(
        repo,
        ev.PARITY,
        lambda d: d["checks"]["P3"]["served"]["digests"].update(reranker="0" * 64),
    )
    result = run(repo)
    assert result.failed == ["E2"] and "D1=" in statuses_detail(result, "E2")
    edit(repo, ev.BENCH, lambda d: d.update(back_to_back=None))
    assert statuses(run(repo))["E2"] in ("fail", "missing")
    edit(repo, ev.BENCH, lambda d: d.update(back_to_back="x"))
    assert "D2" in statuses_detail(run(repo), "E2")


def test_evidence_committed_before_protocol(repo: Path) -> None:
    git = FakeGit(added={ev.BENCH: OLD})
    result = run(repo, git=git)
    assert result.failed == ["E3"] and "before the protocol" in statuses_detail(result, "E3")
    git = FakeGit(added={ev.BENCH: PROTO})  # in the protocol commit itself
    assert run(repo, git=git).failed == ["E3"]


def test_uncommitted_evidence_is_incomplete(repo: Path) -> None:
    git = NotCommittedGit()
    result = run(repo, git=git)
    assert statuses(result)["E3"] == "missing" and result.verdict == "incomplete"


class NotCommittedGit(FakeGit):
    def first_added(self, path: str) -> str | None:
        return PROTO if path == ev.PROTOCOL_DOC else None


def test_protocol_not_an_ancestor_of_head(repo: Path) -> None:
    git = FakeGit(ancestors={(PROTO, EVID)})
    assert "ancestor of HEAD" in statuses_detail(run(repo, git=git), "E3")


def test_test_split_changed_after_protocol(repo: Path) -> None:
    result = run(repo, git=FakeGit(changed=["metrics/reranker/final_test.json"]))
    assert result.failed == ["E6"]
    (repo / ev.DVC_LOCK).write_text(LOCK.replace("416e01", "999999"))
    assert "dvc.lock records" in statuses_detail(run(repo), "E6")
    (repo / ev.DVC_LOCK).unlink()
    assert run(repo).failed == ["E6"]


def test_lock_md5s() -> None:
    assert ev.lock_md5s(LOCK, "data/eval/test.jsonl") == {"416e010140c92218ea6879952fa9428f"}
    assert ev.lock_md5s(None, "data/eval/test.jsonl") == set()


def test_non_base_retriever_is_not_supported(repo: Path) -> None:
    rel = passed_release(repo)
    rel["retriever"] = {"name": "qtr-hn", "model_digest": "c" * 64, "registry": None}
    write_manifest(repo, manifest(r3=rel))
    result = run(repo, "r3")
    assert {statuses(result)[r] for r in ("M1", "M2", "E2")} == {"missing"}
    assert result.verdict == "fail" and "R0" in result.failed  # not a pre-registered proposal


# ---------- a pass release in the manifest ----------


def test_pass_release_recomputes_to_pass(repo: Path) -> None:
    write_manifest(repo, manifest(r2=passed_release(repo)))
    result = run(repo, None)
    assert result.release == "r2" and result.verdict == "pass"
    assert statuses(result)["E4"] == "pass"
    assert result.outputs() == ["metrics/release/r2-gate.json", gate.GATE_FILE]


def test_broken_sha_fails_e4(repo: Path) -> None:
    write_manifest(repo, manifest(r2=passed_release(repo)))
    edit(repo, ev.CONFIRM_ANSWERS, lambda d: d.update(note="edited after the fact"))
    result = run(repo, None)
    assert result.failed == ["E4"] and "!= recorded" in statuses_detail(result, "E4")


def test_e4_recorded_set_must_equal_read_set(repo: Path) -> None:
    rel = passed_release(repo)
    del rel["gate"]["evidence"][ev.THREADS]
    rel["gate"]["evidence"]["metrics/release/extra.json"] = "a" * 64
    write_manifest(repo, manifest(r2=rel))
    detail = statuses_detail(run(repo, None), "E4")
    assert "read but is not recorded" in detail and "recorded but missing" in detail


def test_recorded_protocol_commit_must_match(repo: Path) -> None:
    write_manifest(repo, manifest(r2=passed_release(repo, protocol_commit="bf66913")))
    assert "records protocol commit" in statuses_detail(run(repo, None), "E3")


def test_summary_markdown(repo: Path) -> None:
    edit(repo, ev.BENCH, lambda d: d["back_to_back"][0].update(profile="a|b"))
    md = run(repo).summary_markdown()
    assert md.startswith("### Release gate: r2 -> **fail**")
    assert "| D2 | yes | yes | fail |" in md and "a\\|b" in md and "Failed: D2" in md


# ---------- SubprocessGit on a throwaway repository ----------


def git(root: Path, *args: str) -> str:
    cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args]
    return subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def test_subprocess_git(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "docs/parts").mkdir(parents=True)
    (tmp_path / ev.PROTOCOL_DOC).write_text("protocol\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "protocol")
    proto = git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / ev.PROTOCOL_DOC).write_text("protocol, edited\n")
    (tmp_path / "metrics/release").mkdir(parents=True)
    (tmp_path / ev.BENCH).write_text("{}\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "evidence")
    head = git(tmp_path, "rev-parse", "HEAD")
    g = ev.SubprocessGit(tmp_path)
    assert ev.protocol_commit(g) == proto  # the edit does not move it
    assert g.first_added(ev.BENCH) == head and g.first_added(ev.THREADS) is None
    assert g.is_ancestor(proto, head) and not g.is_ancestor(head, proto)
    assert g.changed_since(proto, ["metrics"]) == [ev.BENCH]
    assert g.show(proto, ev.PROTOCOL_DOC) == "protocol\n" and g.show(proto, ev.BENCH) is None
    assert g.rev_exists("main") and not g.rev_exists("origin/main")
    assert not g.is_shallow()
    with pytest.raises(ev.GitError, match="merge-base"):
        g.is_ancestor("nope", head)
    with pytest.raises(ev.GitError, match="failed"):
        g.changed_since("nope", ["metrics"])


def test_subprocess_git_not_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(ev.subprocess, "run", boom)
    with pytest.raises(ev.GitError, match="not installed"):
        ev.SubprocessGit(tmp_path).is_shallow()


# ---------- CLI ----------


@pytest.fixture
def cli_repo(repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(repo)
    monkeypatch.setattr(release_cli, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(release_cli, "SubprocessGit", lambda root: FakeGit())
    return repo


def test_cli_registered() -> None:
    group = typer.main.get_command(app)
    release = group.commands["release"]  # type: ignore[attr-defined]
    assert set(release.commands) == {"gate", "show"}


def test_cli_gate_write_then_check(cli_repo: Path) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["release", "gate"]).exit_code == 1  # nothing committed yet
    summary = cli_repo / "summary.md"
    wrote = runner.invoke(app, ["release", "gate", "--write", "--summary", str(summary)])
    assert wrote.exit_code == 0, wrote.output
    assert "Release gate: r1" in summary.read_text()
    first = (cli_repo / gate.GATE_FILE).read_bytes()
    assert first == (cli_repo / "metrics/release/r1-gate.json").read_bytes()
    assert runner.invoke(app, ["release", "gate"]).exit_code == 0  # no drift
    (cli_repo / gate.GATE_FILE).write_bytes(first.replace(b"baseline", b"pass"))
    drift = runner.invoke(app, ["release", "gate"])
    assert drift.exit_code == 1 and "differs" in drift.output


def test_cli_gate_exit_codes(cli_repo: Path) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["release", "gate", "--release", "r2", "--write"]).exit_code == 0
    assert runner.invoke(app, ["release", "gate", "--release", "r2"]).exit_code == 0
    (cli_repo / ev.CONFIRM_ANSWERS).unlink()
    incomplete = runner.invoke(app, ["release", "gate", "--release", "r2", "--write"])
    assert incomplete.exit_code == 1 and "incomplete" in incomplete.output
    edit(cli_repo, ev.BENCH, lambda d: d.update(back_to_back=[]))
    assert runner.invoke(app, ["release", "gate", "--release", "r2"]).exit_code == 1
    unknown = runner.invoke(app, ["release", "gate", "--release", "r9"])
    assert unknown.exit_code == 1 and "neither" in unknown.output


def test_cli_show(cli_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    shown = runner.invoke(app, ["release", "show"])
    assert shown.exit_code == 0 and "production: r1" in shown.output
    assert "reranker:   none" in shown.output
    write_manifest(cli_repo, manifest(r2=passed_release(cli_repo)))
    assert "ft-minilm" in runner.invoke(app, ["release", "show"]).output
    (cli_repo / ev.RELEASE_FILE).write_text("{")
    assert runner.invoke(app, ["release", "show"]).exit_code == 1
    unset = Settings(_env_file=None, release_file=None)
    monkeypatch.setattr(release_cli, "get_settings", lambda: unset)
    assert runner.invoke(app, ["release", "show"]).exit_code == 1
    assert runner.invoke(app, ["release", "gate"]).exit_code == 1
