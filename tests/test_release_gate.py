"""Part 8 release gate: evidence, git facts (a fake `GitRunner`), verdicts, JSON and CLI.

No network, no GPU; the `SubprocessGit` tests use a throwaway local git repository."""

import json
import os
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
BASE = "b" * 40
HEAD = "e" * 40
D = "d" * 64
LOCK = (
    "schema: '2.0'\nstages:\n  eval_dataset:\n    outs:\n"
    "    - path: data/eval/test.jsonl\n      hash: md5\n"
    "      md5: 416e010140c92218ea6879952fa9428f\n"
    "      size: 1787839\n    - path: data/eval/val.jsonl\n      hash: md5\n      md5: abc\n"
)
P2 = ev.evidence_paths("r2")
LAYOUT = {
    "reranker_selection.json": ev.RERANKER_SELECTION,
    "final_test.json": ev.RERANKER_FINAL_TEST,
    "confirm_answers.json": P2.confirm,
    "parity-docker-cpu-release.json": P2.parity,
    "bench-docker-cpu-release.json": P2.bench,
    "diag-threads.json": P2.threads,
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
    root: Path = Path(".")
    added: dict[str, str | None] = field(default_factory=dict)
    ancestors: set[tuple[str, str]] = field(
        default_factory=lambda: {(PROTO, EVID), (PROTO, "HEAD"), (OLD, PROTO), (OLD, "HEAD")}
    )
    changed: list[str] = field(default_factory=list)
    files: dict[tuple[str, str], str] = field(
        default_factory=lambda: {
            (PROTO, ev.DVC_LOCK): LOCK,
            (PROTO, ev.RERANKER_SELECTION): "{}",
            (PROTO, ev.RERANKER_FINAL_TEST): "{}",
        }
    )
    refs: dict[str, str] = field(default_factory=lambda: {"origin/main": BASE, "HEAD": HEAD})
    shallow: bool = False

    def toplevel(self) -> Path:
        return self.root

    def first_added(self, path: str) -> str | None:
        if path in self.added:
            return self.added[path]
        if path == ev.PROTOCOL_DOC:
            return PROTO
        return EVID if path.startswith(ev.EVIDENCE_DIR + "/") else None

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        return ancestor == descendant or (ancestor, descendant) in self.ancestors

    def changed_since(self, rev: str, pathspecs: Sequence[str]) -> list[str]:
        return [c for c in self.changed if any(c.startswith(p.rstrip("*")) for p in pathspecs)]

    def show(self, rev: str, path: str) -> str | None:
        if rev not in (PROTO, *self.refs.values()):
            raise ev.GitError(f"no revision {rev}")
        return self.files.get((rev, path))

    def resolve(self, rev: str) -> str | None:
        return self.refs.get(rev, rev if rev in (BASE, PROTO) else None)

    def is_shallow(self) -> bool:
        return self.shallow


class NoProtocolGit(FakeGit):
    def first_added(self, path: str) -> str | None:
        return None


PROMOTED_AT = "2026-12-29T00:00:00Z"


def manifest(**releases: dict[str, Any]) -> dict[str, Any]:
    """r1 (baseline) and `releases`; production is the last, reached by one promote event."""
    rels = {"r1": json.loads(json.dumps(BASELINE)), **releases}
    production = list(rels)[-1]
    events = [
        {"at": PROMOTED_AT, "action": "promote", "from": "r1", "to": production, "reason": "x"}
    ]
    return {
        "schema": "release-v1",
        "production": production,
        "releases": rels,
        "events": events if production != "r1" else [],
    }


def write_manifest(root: Path, data: dict[str, Any]) -> Path:
    path = root / ev.RELEASE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path.resolve()
    for name, rel in LAYOUT.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FIX / name, root / rel)
    (root / ev.DVC_LOCK).write_text(LOCK)
    write_manifest(root, manifest())
    return root


def passed_release(root: Path, **gate_over: Any) -> dict[str, Any]:
    evidence = {rel: file_sha256(root / rel) for rel in LAYOUT.values()}
    return {
        "retriever": dict(BASELINE["retriever"]),
        "reranker": {"name": "ft-minilm", "model_digest": D, "registry": None},
        "evaluated_with": {"prompt": "rag-v1", "k": 5, "rerank_candidates": 50},
        "gate": {"verdict": "pass", "protocol_commit": PROTO, "evidence": evidence} | gate_over,
        "created_at": "2026-12-29T00:00:00Z",
        "reason": "gate passed",
    }


def run(root: Path, rid: str | None = "r2", git: FakeGit | None = None, **kw: Any) -> Any:
    return gate.evaluate(root / ev.RELEASE_FILE, rid, root, git or FakeGit(root), **kw)


def edit(root: Path, rel: str, fn: Any) -> None:
    data = json.loads((root / rel).read_text())
    fn(data)
    (root / rel).write_text(json.dumps(data, indent=2) + "\n")


def statuses(result: gate.GateResult) -> dict[str, str]:
    return {c.id: c.status for c in result.checks}


def detail(result: gate.GateResult, rid: str) -> str:
    return next(c.detail for c in result.checks if c.id == rid)


def base_git(root: Path, text: str | None) -> FakeGit:
    git = FakeGit(root)
    if text is not None:
        git.files[(BASE, ev.RELEASE_FILE)] = text
    return git


# ---------- baseline and E5 ----------


def test_baseline_checks_integrity_only(repo: Path) -> None:
    result = run(repo, None)
    assert result.verdict == "baseline"
    assert statuses(result) == {"E1": "pass", "E5": "pass"}
    data = json.loads(result.to_json())
    assert list(data) == sorted(data)  # sorted keys
    assert data["schema"] == "gate-v1" and data["protocol_commit"] == PROTO
    assert data["known_before_protocol"] == ["M1", "M2"] and data["failed"] == []
    assert data["components"]["reranker"] is None
    assert result.outputs() == ["metrics/release/r1/gate.json", gate.GATE_FILE]
    assert result.to_json() == run(repo, "r1").to_json()  # deterministic


def test_e5_output_is_the_same_whether_base_lacks_or_equals_the_manifest(repo: Path) -> None:
    without = run(repo, None, base_git(repo, None)).to_json()
    equal = run(repo, None, base_git(repo, json.dumps(manifest()))).to_json()
    assert without == equal


def test_e5_states(repo: Path) -> None:
    assert run(repo, None, FakeGit(repo, refs={"HEAD": HEAD})).verdict == "incomplete"
    head = run(repo, None, FakeGit(repo, refs={"origin/main": HEAD, "HEAD": HEAD}))
    assert head.verdict == "incomplete" and "resolves to HEAD" in detail(head, "E5")
    changed = manifest()
    changed["releases"]["r1"]["reason"] = "edited"
    result = run(repo, None, base_git(repo, json.dumps(changed)))
    assert result.verdict == "fail" and result.failed == ["E5"]
    main = FakeGit(repo, refs={"main": BASE, "HEAD": HEAD})
    main.files[(BASE, ev.RELEASE_FILE)] = json.dumps(manifest())
    assert run(repo, None, main).verdict == "baseline"
    bad = run(repo, None, base_git(repo, "{}"))
    assert bad.verdict == "fail" and "invalid" in detail(bad, "E5")


def test_e5_events_append_only(repo: Path) -> None:
    event = {"at": "t", "action": "promote", "from": "r1", "to": "r1", "reason": "x"}
    base = manifest() | {"events": [event]}
    result = run(repo, None, base_git(repo, json.dumps(base)))
    assert "events are not a prefix" in detail(result, "E5")
    write_manifest(repo, base | {"events": [event, event]})
    assert run(repo, None, base_git(repo, json.dumps(base))).verdict == "baseline"


def test_e5_releases_append_only(repo: Path) -> None:
    current = manifest(r2=passed_release(repo))
    write_manifest(repo, current)
    removed = manifest(r2=passed_release(repo))
    removed["releases"]["r0"] = removed["releases"].pop("r1")
    removed["events"][0]["from"] = "r0"
    assert "r0 changed or removed" in detail(
        run(repo, "r2", base_git(repo, json.dumps(removed))), "E5"
    )
    reordered = {**current, "releases": dict(reversed(list(current["releases"].items())))}
    write_manifest(repo, reordered | {"production": "r2"})
    assert "order" in detail(run(repo, "r2", base_git(repo, json.dumps(manifest()))), "E5")


def test_base_ref_and_base_release_options(repo: Path) -> None:
    git = FakeGit(repo, refs={"HEAD": HEAD, "pr-base": BASE})
    git.files[(BASE, ev.RELEASE_FILE)] = json.dumps(manifest())
    assert run(repo, None, git, base_ref="pr-base").verdict == "baseline"
    with pytest.raises(gate.GateError, match="does not resolve"):
        run(repo, None, git, base_ref="nope")
    base = repo / "base.json"
    base.write_text(json.dumps(manifest()))
    assert run(repo, None, FakeGit(repo, refs={}), base_release=base).verdict == "baseline"
    with pytest.raises(gate.GateError, match="base release"):
        run(repo, None, base_release=repo / "nope.json")


def test_default_base_at_head_falls_back_to_the_first_parent(repo: Path) -> None:
    git = FakeGit(repo, refs={"origin/main": HEAD, "HEAD": HEAD, "HEAD^1": BASE})
    git.files[(BASE, ev.RELEASE_FILE)] = json.dumps(manifest())
    merged = run(repo, None, git)
    assert merged.verdict == "baseline" and detail(merged, "E5") == ev.E5_PASS
    assert merged.to_json() == run(repo, None, git, base_ref="HEAD^1").to_json()
    explicit = run(repo, None, git, base_ref="HEAD")  # an explicit HEAD is still refused
    assert explicit.verdict == "incomplete" and "resolves to HEAD" in detail(explicit, "E5")


# ---------- E1 / errors ----------


def test_invalid_manifest_fails_e1(repo: Path) -> None:
    (repo / ev.RELEASE_FILE).write_text("{not json")
    result = run(repo, None)
    assert result.verdict == "fail" and result.failed == ["E1"] and result.outputs() == []
    (all_results,) = gate.evaluate_all(repo / ev.RELEASE_FILE, repo, FakeGit(repo))
    assert all_results.failed == ["E1"]


def test_gate_errors(repo: Path) -> None:
    with pytest.raises(gate.GateError, match="neither"):
        run(repo, "r9")
    with pytest.raises(ev.GitError, match="shallow"):
        run(repo, None, FakeGit(repo, shallow=True))
    with pytest.raises(ev.GitError, match="never committed"):
        run(repo, None, NoProtocolGit(repo))
    other = repo / "elsewhere.json"
    shutil.copy(repo / ev.RELEASE_FILE, other)
    with pytest.raises(gate.GateError, match="reads only"):
        gate.evaluate(other, None, repo, FakeGit(repo))
    with pytest.raises(gate.GateError, match="reads only"):
        gate.evaluate_all(other, repo, FakeGit(repo))


# ---------- the proposal ----------


def test_proposal_passes_on_fixture_evidence_and_matches_golden(repo: Path) -> None:
    result = run(repo)
    assert result.verdict == "pass", result.summary_markdown()
    assert statuses(result)["E4"] == "n_a" and statuses(result)["T0"] == "pass"
    assert result.components["reranker"] == {"name": "ft-minilm", "model_digest": D}
    assert set(result.evidence) == set(LAYOUT.values())
    assert result.outputs() == ["metrics/release/r2/gate.json"]  # r1 is production
    assert "not pinned" in detail(result, "E2")
    assert result.to_json() == (FIX / "r2-gate.golden.json").read_text()


def test_missing_evidence_is_incomplete_not_pass(repo: Path) -> None:
    (repo / P2.confirm).unlink()
    result = run(repo)
    assert result.verdict == "incomplete"
    assert {statuses(result)[r] for r in ("R0", "R1", "R2")} == {"missing"}


@pytest.mark.parametrize(
    ("content", "needle"),
    [
        ("not json", "not valid JSON"),
        ("[1]", "not a JSON object"),
        ('{"checks": {"P3": {"x": NaN}}}', "non-finite"),
        ('{"a": Infinity}', "non-finite"),
    ],
)
def test_unusable_evidence_fails(repo: Path, content: str, needle: str) -> None:
    (repo / P2.parity).write_text(content)
    result = run(repo)
    assert statuses(result)["D1"] == "fail" and needle in detail(result, "D1")
    assert result.verdict == "fail"


def test_symlinked_evidence_is_refused(
    repo: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    outside = tmp_path_factory.mktemp("outside") / "parity.json"
    shutil.copy(repo / P2.parity, outside)
    (repo / P2.parity).unlink()
    (repo / P2.parity).symlink_to(outside)
    result = run(repo)
    assert statuses(result)["D1"] == "fail" and "symlink" in detail(result, "D1")


def test_t0_missing_does_not_block(repo: Path) -> None:
    (repo / P2.threads).unlink()
    result = run(repo)
    assert statuses(result)["T0"] == "missing" and result.verdict == "pass"


def test_fail_wins_over_missing(repo: Path) -> None:
    (repo / P2.parity).unlink()
    edit(repo, P2.bench, lambda d: d["back_to_back"][0]["runs"]["search"].update(n=10))
    result = run(repo)
    assert result.verdict == "fail" and "D2" in result.failed


def set_served(key: str, value: Any) -> Any:
    def fn(d: dict[str, Any]) -> None:
        d["checks"]["P3"]["served"]["digests"][key] = value

    return fn


@pytest.mark.parametrize(
    ("path", "fn", "needle"),
    [
        (P2.parity, set_served("reranker", "0" * 64), "reranker: D1="),
        (P2.parity, set_served("chunks", "9" * 64), "chunks:"),
        (P2.parity, set_served("embedder", "BAAI/other@unpinned"), "retriever: D1="),
        (
            P2.confirm,
            lambda d: d["runs"]["b"].update(reranker_digest="0" * 64),
            "reranker: confirm B=",
        ),
        (P2.confirm, lambda d: d["runs"]["a"].update(chunks_digest="9" * 64), "chunks: "),
    ],
)
def test_digest_chain(repo: Path, path: str, fn: Any, needle: str) -> None:
    edit(repo, path, fn)
    result = run(repo)
    assert result.failed == ["E2"] and needle in detail(result, "E2")


def test_digest_chain_gaps(repo: Path) -> None:
    edit(repo, P2.parity, set_served("chunks", None))
    assert statuses(run(repo))["E2"] == "missing"
    edit(repo, P2.bench, lambda d: d.update(back_to_back="x"))
    assert "D2" in detail(run(repo), "E2")


def test_evidence_committed_before_protocol(repo: Path) -> None:
    result = run(repo, git=FakeGit(repo, added={P2.bench: OLD}))
    assert result.failed == ["E3"] and "before the protocol" in detail(result, "E3")
    assert run(repo, git=FakeGit(repo, added={P2.bench: PROTO})).failed == ["E3"]


def test_uncommitted_evidence_is_incomplete(repo: Path) -> None:
    result = run(repo, git=FakeGit(repo, added={P2.confirm: None}))
    assert statuses(result)["E3"] == "missing" and result.verdict == "incomplete"


def test_protocol_not_an_ancestor_of_head(repo: Path) -> None:
    git = FakeGit(repo, ancestors={(PROTO, EVID)})
    assert "ancestor of HEAD" in detail(run(repo, git=git), "E3")


def test_m1_m2_files_are_frozen_since_the_protocol(repo: Path) -> None:
    result = run(repo, git=FakeGit(repo, changed=[ev.RERANKER_SELECTION]))
    assert result.failed == ["E3"] and "changed since" in detail(result, "E3")
    git = FakeGit(repo)
    del git.files[(PROTO, ev.RERANKER_FINAL_TEST)]
    assert "not in the protocol commit" in detail(run(repo, git=git), "E3")


def test_test_split_changed_after_protocol(repo: Path) -> None:
    result = run(repo, git=FakeGit(repo, changed=["metrics/reranker/final_test.json"]))
    assert "E6" in result.failed
    (repo / ev.DVC_LOCK).write_text(LOCK.replace("416e01", "999999"))
    assert "dvc.lock records" in detail(run(repo), "E6")
    (repo / ev.DVC_LOCK).unlink()
    assert run(repo).failed == ["E6"]


def test_e6_fails_without_a_lock_at_the_protocol(repo: Path) -> None:
    git = FakeGit(repo)
    del git.files[(PROTO, ev.DVC_LOCK)]
    assert run(repo, git=git).failed == ["E6"]


def test_lock_md5s() -> None:
    assert ev.lock_md5s(LOCK, "data/eval/test.jsonl") == {"416e010140c92218ea6879952fa9428f"}
    assert ev.lock_md5s(None, "data/eval/test.jsonl") == set()
    assert ev.lock_md5s("", "data/eval/test.jsonl") == set()
    deps = "stages:\n  s:\n    deps:\n    - path: data/eval/test.jsonl\n      md5: f00\n"
    assert ev.lock_md5s(deps, "data/eval/test.jsonl") == {"f00"}


def test_non_base_retriever_is_not_supported(repo: Path) -> None:
    rel = passed_release(repo)
    rel["retriever"] = {"name": "qtr-hn", "model_digest": "c" * 64, "registry": None}
    write_manifest(repo, manifest(r3=rel))
    result = run(repo, "r3")
    assert {statuses(result)[r] for r in ("M1", "M2", "E2")} == {"missing"}
    assert result.verdict == "fail"  # r3 has no evidence of its own; its recorded files differ


# ---------- a pass release in the manifest ----------


def test_pass_release_recomputes_to_pass(repo: Path) -> None:
    write_manifest(repo, manifest(r2=passed_release(repo)))
    result = run(repo, None)
    assert result.release == "r2" and result.verdict == "pass"
    assert statuses(result)["E4"] == "pass"
    assert result.outputs() == ["metrics/release/r2/gate.json", gate.GATE_FILE]


def test_manifest_r2_must_be_the_proposal(repo: Path) -> None:
    rel = passed_release(repo)
    rel["evaluated_with"] = {"k": 5}
    write_manifest(repo, manifest(r2=rel))
    result = run(repo, None)
    assert result.failed == ["R0"] and "rerank_candidates" in detail(result, "R0")


def test_broken_sha_fails_e4(repo: Path) -> None:
    write_manifest(repo, manifest(r2=passed_release(repo)))
    edit(repo, P2.confirm, lambda d: d.update(note="edited after the fact"))
    result = run(repo, None)
    assert result.failed == ["E4"] and "!= recorded" in detail(result, "E4")


def test_e4_recorded_set_must_equal_read_set(repo: Path) -> None:
    rel = passed_release(repo)
    del rel["gate"]["evidence"][P2.threads]
    rel["gate"]["evidence"]["metrics/release/r2/extra.json"] = "a" * 64
    write_manifest(repo, manifest(r2=rel))
    text = detail(run(repo, None), "E4")
    assert "read but is not recorded" in text and "recorded but missing" in text


def test_recorded_protocol_commit_must_match(repo: Path) -> None:
    write_manifest(repo, manifest(r2=passed_release(repo, protocol_commit="bf66913")))
    assert "records protocol commit" in detail(run(repo, None), "E3")


def test_summary_markdown(repo: Path) -> None:
    edit(repo, P2.bench, lambda d: d["back_to_back"][0].update(profile="a|b"))
    md = run(repo).summary_markdown()
    assert md.startswith("### Release gate: r2 -> **fail**")
    assert "| D2 | yes | yes | fail |" in md and "a\\|b" in md and "Failed: D2" in md


# ---------- every release (--all) ----------


def test_evaluate_all_and_orphans(repo: Path) -> None:
    results = gate.evaluate_all(repo / ev.RELEASE_FILE, repo, FakeGit(repo))
    assert [(r.release, r.verdict) for r in results] == [("r1", "baseline"), ("r2", "pass")]
    for rel in ("metrics/release/r1/gate.json", "metrics/release/r9/gate.json"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("{}")
    (repo / "metrics/release/r1-gate.json").write_text("{}")  # the old layout
    assert gate.orphan_gate_files(repo, results) == [
        "metrics/release/r1-gate.json",
        "metrics/release/r9/gate.json",
    ]


# ---------- SubprocessGit on a throwaway repository ----------


def git(root: Path, *args: str) -> str:
    cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    cmd += ["-c", "commit.gpgsign=false", *args]
    out = subprocess.run(
        cmd, cwd=root, check=True, capture_output=True, text=True, env=ev.git_env()
    )
    return out.stdout.strip()


def test_subprocess_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path.resolve()
    git(root, "init", "-q", "-b", "main")
    (root / "docs/parts").mkdir(parents=True)
    (root / ev.PROTOCOL_DOC).write_text("protocol\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "protocol")
    proto = git(root, "rev-parse", "HEAD")
    (root / ev.PROTOCOL_DOC).write_text("protocol, edited\n")
    (root / "metrics/release/r2").mkdir(parents=True)
    (root / P2.bench).write_text("{}\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "evidence")
    head = git(root, "rev-parse", "HEAD")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "not-a-repo"))  # stripped by SubprocessGit
    g = ev.SubprocessGit(root)
    assert g.toplevel().resolve() == root
    assert ev.protocol_commit(g) == proto  # the edit does not move it
    assert g.first_added(P2.bench) == head and g.first_added(P2.threads) is None
    assert g.is_ancestor(proto, head) and not g.is_ancestor(head, proto)
    assert g.changed_since(proto, ["metrics"]) == [P2.bench]
    assert g.show(proto, ev.PROTOCOL_DOC) == "protocol\n" and g.show(proto, P2.bench) is None
    assert g.resolve("main") == head and g.resolve("origin/main") is None
    assert not g.is_shallow()
    with pytest.raises(ev.GitError, match="no revision"):
        g.show("nope", ev.PROTOCOL_DOC)
    with pytest.raises(ev.GitError, match="merge-base"):
        g.is_ancestor("nope", head)
    with pytest.raises(ev.GitError, match="failed"):
        g.changed_since("nope", ["metrics"])
    assert "GIT_DIR" not in ev.git_env() and os.environ["GIT_DIR"]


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
    monkeypatch.setattr(release_cli, "SubprocessGit", lambda root: FakeGit(repo))
    return repo


def invoke(*args: str) -> Any:
    return CliRunner().invoke(app, ["release", *args])


def test_cli_registered() -> None:
    group = typer.main.get_command(app)
    release = group.commands["release"]  # type: ignore[attr-defined]
    assert set(release.commands) == {"gate", "promote", "rollback", "sync-registry", "show"}


def test_cli_gate_write_then_check(cli_repo: Path) -> None:
    assert invoke("gate").exit_code == 1  # nothing committed yet
    summary = cli_repo / "summary.md"
    wrote = invoke("gate", "--write", "--summary", str(summary))
    assert wrote.exit_code == 0, wrote.output
    assert "Release gate: r1" in summary.read_text()
    first = (cli_repo / gate.GATE_FILE).read_bytes()
    assert first == (cli_repo / "metrics/release/r1/gate.json").read_bytes()
    assert invoke("gate").exit_code == 0  # no drift
    (cli_repo / gate.GATE_FILE).write_bytes(first.replace(b"baseline", b"pass"))
    drift = invoke("gate")
    assert drift.exit_code == 1 and "differs" in drift.output


def test_cli_gate_single_release_exit_codes(cli_repo: Path) -> None:
    assert invoke("gate", "--release", "r2", "--write").exit_code == 0
    assert invoke("gate", "--release", "r2").exit_code == 0
    (cli_repo / P2.confirm).unlink()
    incomplete = invoke("gate", "--release", "r2", "--write")
    assert incomplete.exit_code == 1 and "incomplete" in incomplete.output
    unknown = invoke("gate", "--release", "r9")
    assert unknown.exit_code == 1 and "neither" in unknown.output
    assert invoke("gate", "--all", "--release", "r2").exit_code == 1


def test_cli_gate_all(cli_repo: Path) -> None:
    assert invoke("gate", "--all").exit_code == 1  # no gate files yet: drift
    assert invoke("gate", "--all", "--write").exit_code == 0
    assert (cli_repo / "metrics/release/r2/gate.json").is_file()
    assert invoke("gate", "--all").exit_code == 0
    # a recorded null result of the non-production proposal stays valid
    edit(cli_repo, P2.confirm, lambda d: d["guardrails"]["unsupported_answer"].update(value=0.07))
    assert invoke("gate", "--all", "--write").exit_code == 0
    assert '"verdict": "fail"' in (cli_repo / "metrics/release/r2/gate.json").read_text()
    assert invoke("gate", "--all").exit_code == 0
    # ... but not a hand edit of it
    path = cli_repo / "metrics/release/r2/gate.json"
    path.write_text(path.read_text().replace('"verdict": "fail"', '"verdict": "pass"'))
    assert invoke("gate", "--all").exit_code == 1
    assert invoke("gate", "--all", "--write").exit_code == 0
    # an orphan gate file fails
    (cli_repo / "metrics/release/r7").mkdir()
    (cli_repo / "metrics/release/r7/gate.json").write_text("{}")
    orphan = invoke("gate", "--all")
    assert orphan.exit_code == 1 and "belongs to no release" in orphan.output


def test_cli_gate_all_fails_on_a_failing_production_release(cli_repo: Path) -> None:
    write_manifest(cli_repo, manifest(r2=passed_release(cli_repo)))
    assert invoke("gate", "--all", "--write").exit_code == 0
    (cli_repo / P2.bench).write_text('{"back_to_back": []}\n')
    assert invoke("gate", "--all", "--write").exit_code == 1  # production r2 now fails
    (cli_repo / ev.RELEASE_FILE).write_text("{")
    assert invoke("gate", "--all").exit_code == 1


@pytest.mark.parametrize("refs", [{"HEAD": HEAD}, {"origin/main": HEAD, "HEAD": HEAD}])
def test_cli_gate_write_writes_nothing_when_e5_is_missing(
    cli_repo: Path, monkeypatch: pytest.MonkeyPatch, refs: dict[str, str]
) -> None:
    monkeypatch.setattr(release_cli, "SubprocessGit", lambda root: FakeGit(cli_repo, refs=refs))
    for args in (["--all"], ["--release", "r2"], []):
        result = invoke("gate", "--write", *args)
        assert result.exit_code == 1 and "E5 missing" in result.output
        assert "nothing written" in result.output and "wrote" not in result.output
    assert not (cli_repo / gate.GATE_FILE).exists()
    assert not (cli_repo / "metrics/release/r1/gate.json").exists()
    assert not (cli_repo / "metrics/release/r2/gate.json").exists()


def merged_main(root: Path) -> str:
    """Commit `root` on main, merge a feature branch into it with --no-ff (main after a PR
    merge: origin/main absent, main == HEAD); return main's commit before the merge."""
    (root / ev.PROTOCOL_DOC).parent.mkdir(parents=True, exist_ok=True)
    (root / ev.PROTOCOL_DOC).write_text("protocol\n")
    git(root, "init", "-q", "-b", "main")
    git(root, "add", ".")
    git(root, "commit", "-qm", "protocol and evidence")
    before = git(root, "rev-parse", "HEAD")
    git(root, "checkout", "-qb", "feature")
    (root / "notes.txt").write_text("feature\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "feature")
    git(root, "checkout", "-q", "main")
    git(root, "merge", "-q", "--no-ff", "-m", "merge feature", "feature")
    assert git(root, "rev-parse", "HEAD^1") == before
    return before


def test_cli_gate_files_identical_for_every_base_of_a_merge(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = merged_main(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(release_cli, "get_settings", lambda: Settings(_env_file=None))
    wrote = invoke("gate", "--all", "--write", "--base-ref", before)
    assert wrote.exit_code == 0, wrote.output
    files = [gate.GATE_FILE, "metrics/release/r1/gate.json", "metrics/release/r2/gate.json"]
    written = {rel: (repo / rel).read_bytes() for rel in files}
    for base in (["--base-ref", before], ["--base-ref", "HEAD^1"], []):  # [] : default base
        assert invoke("gate", "--all", *base).exit_code == 0  # no drift
        assert invoke("gate", "--all", "--write", *base).exit_code == 0
        assert {rel: (repo / rel).read_bytes() for rel in files} == written
    head = invoke("gate", "--all", "--write", "--base-ref", "HEAD")
    assert head.exit_code == 1 and "resolves to HEAD" in head.output
    assert {rel: (repo / rel).read_bytes() for rel in files} == written


def test_cli_gate_git_error(cli_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(release_cli, "SubprocessGit", lambda root: FakeGit(cli_repo, shallow=True))
    result = invoke("gate")
    assert result.exit_code == 1 and "shallow" in result.output


def test_cli_show(cli_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shown = invoke("show")
    assert shown.exit_code == 0 and "production: r1" in shown.output
    assert "reranker:   none" in shown.output
    write_manifest(cli_repo, manifest(r2=passed_release(cli_repo)))
    assert "ft-minilm" in invoke("show").output
    (cli_repo / ev.RELEASE_FILE).write_text("{")
    assert invoke("show").exit_code == 1
    absolute = Settings(_env_file=None, release_file=cli_repo / ev.RELEASE_FILE)
    monkeypatch.setattr(release_cli, "get_settings", lambda: absolute)
    assert invoke("gate").exit_code == 1  # absolute path accepted, manifest invalid
    unset = Settings(_env_file=None, release_file=None)
    monkeypatch.setattr(release_cli, "get_settings", lambda: unset)
    assert invoke("show").exit_code == 1
    assert invoke("gate").exit_code == 1
