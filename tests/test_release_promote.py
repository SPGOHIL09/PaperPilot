"""Part 8 promote / rollback / sync-registry: manifest changes, gate files, a fake registry, CLI.

No network, no GPU. The gate's git facts come from the `FakeGit` of test_release_gate.py, the
round trip from a throwaway local git repository; the MLflow adapter test uses a tmp sqlite
store."""

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.config import Settings
from paperpilot.release import cli as release_cli
from paperpilot.release import evidence as ev
from paperpilot.release import gate
from paperpilot.release import promote as pm
from paperpilot.release import registry as reg
from paperpilot.release.schema import file_sha256, load_release_file
from paperpilot.reranking import pipeline as reranking_pipeline
from paperpilot.training import pipeline as training_pipeline
from test_release_gate import (
    BASELINE,
    FIX,
    HEAD,
    LAYOUT,
    LOCK,
    P2,
    PROMOTED_AT,
    PROTO,
    D,
    FakeGit,
    edit,
    git,
    manifest,
    passed_release,
    write_manifest,
)

NOW = "2026-12-29T00:00:00Z"
LATER = "2026-12-30T00:00:00Z"
RERANKER = reg.REGISTERED_MODELS["reranker"]
EMBEDDER = reg.REGISTERED_MODELS["retriever"]


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path.resolve()
    for name, rel in LAYOUT.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FIX / name, root / rel)
    (root / ev.DVC_LOCK).write_text(LOCK)
    write_manifest(root, manifest())
    edit(root, ev.RERANKER_SELECTION, lambda d: d.update(registered_version="1"))
    return root


def do_promote(root: Path, git_: FakeGit | None = None, **kw: Any) -> pm.Outcome:
    args: dict[str, Any] = {"release_id": "r2", "retriever": "base", "reranker": "ft-minilm"}
    args |= {"reason": "gate passed", "now": NOW} | kw
    return pm.promote(root / ev.RELEASE_FILE, repo_root=root, git=git_ or FakeGit(root), **args)


def do_rollback(root: Path, to: str = "r1", **kw: Any) -> pm.Outcome:
    args: dict[str, Any] = {"reason": "roll back", "now": LATER} | kw
    return pm.rollback(root / ev.RELEASE_FILE, to, repo_root=root, git=FakeGit(root), **args)


def gate_json(root: Path, rid: str) -> str:
    return gate.evaluate(root / ev.RELEASE_FILE, rid, root, FakeGit(root)).to_json()


# ---------- promote ----------


def test_promote_on_pass_writes_release_event_and_gate_files(repo: Path) -> None:
    out = do_promote(repo)
    assert out.changed and out.result.verdict == "pass"
    assert out.written == ("metrics/release/r2/gate.json", gate.GATE_FILE)
    evidence = {rel: file_sha256(repo / rel) for rel in LAYOUT.values()}
    expected = {
        "schema": "release-v1",
        "production": "r2",
        "releases": {
            "r1": BASELINE,
            "r2": {
                "retriever": {
                    "name": "base",
                    "model_digest": "BAAI/bge-small-en-v1.5",
                    "registry": None,
                },
                "reranker": {
                    "name": "ft-minilm",
                    "model_digest": D,
                    "registry": {"model": RERANKER, "version": 1},
                },
                "evaluated_with": {
                    "llm_model": "ollama_chat/qwen2.5:7b",
                    "prompt_version": "rag-v1",
                    "k": 5,
                    "mode": "dense",
                    "rerank_candidates": 50,
                },
                "gate": {
                    "verdict": "pass",
                    "protocol_commit": PROTO,
                    "evidence": dict(sorted(evidence.items())),
                },
                "created_at": NOW,
                "reason": "gate passed",
            },
        },
        "events": [
            {"at": NOW, "action": "promote", "from": "r1", "to": "r2", "reason": "gate passed"}
        ],
    }
    text = (repo / ev.RELEASE_FILE).read_text()
    assert text == json.dumps(expected, indent=2) + "\n"
    # the gate files are the recomputation of r2 as a release of the new manifest
    r2 = gate_json(repo, "r2")
    assert '"E4"' in r2 and (repo / "metrics/release/r2/gate.json").read_text() == r2
    assert (repo / gate.GATE_FILE).read_text() == r2
    assert out.result.to_json() == r2


def test_promote_without_a_registered_version_has_no_registry_ref(repo: Path) -> None:
    edit(repo, ev.RERANKER_SELECTION, lambda d: d.update(registered_version=None))
    do_promote(repo)
    rel = load_release_file(repo / ev.RELEASE_FILE).releases["r2"]
    assert rel.reranker is not None and rel.reranker.registry is None


@pytest.mark.parametrize(
    ("break_it", "verdict"),
    [
        (
            lambda r: edit(
                r, P2.confirm, lambda d: d["guardrails"]["unsupported_answer"].update(value=0.07)
            ),
            "fail",
        ),
        (lambda r: (r / P2.confirm).unlink(), "incomplete"),
    ],
)
def test_promote_on_fail_or_incomplete_writes_only_the_null_result(
    repo: Path, break_it: Any, verdict: str
) -> None:
    break_it(repo)
    before = (repo / ev.RELEASE_FILE).read_bytes()
    out = do_promote(repo)
    assert not out.changed and out.result.verdict == verdict
    assert out.written == ("metrics/release/r2/gate.json",)
    assert (repo / ev.RELEASE_FILE).read_bytes() == before
    assert (repo / "metrics/release/r2/gate.json").read_text() == gate_json(repo, "r2")
    assert not (repo / gate.GATE_FILE).exists()


def test_promote_refusals(repo: Path) -> None:
    write_manifest(repo, manifest(r2=passed_release(repo)))
    with pytest.raises(pm.PromoteError, match="already exists"):
        do_promote(repo)
    write_manifest(repo, manifest())
    with pytest.raises(pm.PromoteError, match="not a pre-registered proposal"):
        do_promote(repo, release_id="r5")
    with pytest.raises(pm.PromoteError, match="not base \\+ ms-minilm"):
        do_promote(repo, reranker="ms-minilm")
    with pytest.raises(pm.PromoteError, match="reason"):
        do_promote(repo, reason="  ")
    assert not (repo / "metrics/release/r2/gate.json").exists()


def test_promote_is_append_only(repo: Path) -> None:
    before = load_release_file(repo / ev.RELEASE_FILE)
    do_promote(repo)
    after = load_release_file(repo / ev.RELEASE_FILE)
    assert after.releases["r1"] == before.releases["r1"]
    assert list(after.releases) == ["r1", "r2"]


def written_files(root: Path) -> dict[str, bytes]:
    """Every file under configs/ and metrics/ (temp files included)."""
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for top in ("configs", "metrics")
        for p in sorted((root / top).rglob("*"))
        if p.is_file()
    }


def test_promote_writes_nothing_if_the_release_does_not_regate(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = gate.evaluate_manifest
    before = written_files(repo)

    def failing(rf: Any, *args: Any, **kw: Any) -> gate.GateResult:
        result = real(rf, *args, **kw)
        if "r2" not in rf.releases:  # the proposal (via `evaluate`) still passes
            return result
        return gate.GateResult("r2", PROTO, {}, result.checks, "fail", {}, "r2")

    monkeypatch.setattr(pm.gate_mod, "evaluate_manifest", failing)
    with pytest.raises(pm.PromoteError, match="re-gates to fail"):
        do_promote(repo)
    assert written_files(repo) == before

    def broken(rf: Any, *args: Any, **kw: Any) -> gate.GateResult:
        if "r2" not in rf.releases:
            return real(rf, *args, **kw)
        raise ev.GitError("boom")

    monkeypatch.setattr(pm.gate_mod, "evaluate_manifest", broken)
    with pytest.raises(ev.GitError, match="boom"):
        do_promote(repo)
    assert written_files(repo) == before


def test_promote_regate_in_memory_equals_the_gate_on_disk(repo: Path) -> None:
    out = do_promote(repo)
    assert out.result.to_json() == gate_json(repo, "r2")


@pytest.mark.parametrize("refs", [{"HEAD": HEAD}, {"origin/main": HEAD, "HEAD": HEAD}])
def test_promote_without_a_base_is_refused_before_writing(repo: Path, refs: dict[str, str]) -> None:
    before = written_files(repo)
    with pytest.raises(pm.PromoteError, match=r"E5 has no base .*pass --base-ref"):
        do_promote(repo, FakeGit(repo, refs=refs))
    assert written_files(repo) == before


def test_promote_needs_the_t0_sweep(repo: Path) -> None:
    (repo / P2.threads).unlink()
    before = written_files(repo)
    with pytest.raises(pm.PromoteError, match=r"diag-threads\.json .*T0.* is missing"):
        do_promote(repo)
    assert written_files(repo) == before


def test_interrupted_writes_never_move_production_alone(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    real = os.replace
    before = written_files(repo)
    manifest_bytes = (repo / ev.RELEASE_FILE).read_bytes()

    def no_replace(src: Any, dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", no_replace)
    with pytest.raises(OSError, match="disk full"):
        do_promote(repo)
    assert written_files(repo) == before  # no temp file left, nothing replaced

    def manifest_fails(src: Any, dst: Any) -> None:
        if Path(dst).name == "release.json":
            raise OSError("interrupted")
        real(src, dst)

    monkeypatch.setattr(os, "replace", manifest_fails)
    with pytest.raises(OSError, match="interrupted"):
        do_promote(repo)
    # the gate files went first; the manifest (last) is untouched and no temp file is left
    assert (repo / ev.RELEASE_FILE).read_bytes() == manifest_bytes
    assert (repo / gate.GATE_FILE).is_file()
    assert not list((repo / "configs").glob(".*.tmp"))
    monkeypatch.setattr(os, "replace", real)
    assert do_promote(repo).changed  # a rerun completes it


def test_write_outputs_only_one_of_them(repo: Path) -> None:
    result = gate.evaluate(repo / ev.RELEASE_FILE, None, repo, FakeGit(repo))  # production r1
    assert gate.write_outputs(repo, result, only=gate.GATE_FILE) == [gate.GATE_FILE]
    assert not (repo / "metrics/release/r1/gate.json").exists()


def test_atomic_write_keeps_the_mode(tmp_path: Path) -> None:
    from paperpilot.release.schema import atomic_write_text

    path = tmp_path / "x.json"
    atomic_write_text(path, "a")
    assert path.stat().st_mode & 0o777 == 0o644
    path.chmod(0o600)
    atomic_write_text(path, "b")
    assert path.read_text() == "b" and path.stat().st_mode & 0o777 == 0o600


def test_utc_now_format() -> None:
    now = pm.utc_now()
    assert len(now) == 20 and now.endswith("Z") and now[10] == "T"


# ---------- rollback ----------


def test_rollback_moves_production_and_regenerates_the_gate_file(repo: Path) -> None:
    do_promote(repo)
    r2_gate = (repo / "metrics/release/r2/gate.json").read_bytes()
    out = do_rollback(repo)
    assert out.changed and out.written == ("metrics/release/r1/gate.json", gate.GATE_FILE)
    rf = load_release_file(repo / ev.RELEASE_FILE)
    assert rf.production == "r1" and list(rf.releases) == ["r1", "r2"]
    assert [e.model_dump(by_alias=True) for e in rf.events][-1] == {
        "at": LATER,
        "action": "rollback",
        "from": "r2",
        "to": "r1",
        "reason": "roll back",
    }
    assert (repo / gate.GATE_FILE).read_text() == gate_json(repo, "r1")
    assert (repo / "metrics/release/r1/gate.json").read_text() == gate_json(repo, "r1")
    assert (repo / "metrics/release/r2/gate.json").read_bytes() == r2_gate  # untouched
    # forward again to a recorded pass that no longer recomputes to pass: refused, no writes
    edit(repo, P2.bench, lambda d: d.update(back_to_back=[]))
    before = written_files(repo)
    with pytest.raises(pm.PromoteError, match=r"r2 recomputes to fail .*nothing written"):
        do_rollback(repo, "r2")
    assert written_files(repo) == before
    assert load_release_file(repo / ev.RELEASE_FILE).production == "r1"


def test_rollback_forward_to_a_recorded_pass(repo: Path) -> None:
    do_promote(repo)
    do_rollback(repo)
    out = do_rollback(repo, "r2", now="2026-12-31T00:00:00Z")
    assert out.result.verdict == "pass"
    assert out.written == ("metrics/release/r2/gate.json", gate.GATE_FILE)
    assert (repo / gate.GATE_FILE).read_text() == gate_json(repo, "r2")
    rf = load_release_file(repo / ev.RELEASE_FILE)
    assert rf.production == "r2" and [e.action for e in rf.events][-1] == "rollback"


def test_rollback_without_a_base_is_refused(repo: Path) -> None:
    do_promote(repo)
    before = written_files(repo)
    with pytest.raises(pm.PromoteError, match="pass --base-ref"):
        pm.rollback(
            repo / ev.RELEASE_FILE, "r1", "x", repo, FakeGit(repo, refs={"HEAD": HEAD}), now=LATER
        )
    assert written_files(repo) == before


def test_rollback_guards(repo: Path) -> None:
    before = (repo / ev.RELEASE_FILE).read_bytes()
    with pytest.raises(pm.PromoteError, match="not a release"):
        do_rollback(repo, "r9")
    with pytest.raises(pm.PromoteError, match="already production"):
        do_rollback(repo, "r1")
    do_promote(repo)
    with pytest.raises(pm.PromoteError, match="reason"):
        do_rollback(repo, reason="")
    assert (repo / ev.RELEASE_FILE).read_bytes() != before  # only the promote changed it


# ---------- sync-registry (a fake client) ----------


@dataclass
class FakeRegistry:
    versions: dict[tuple[str, int], dict[str, str]] = field(default_factory=dict)
    aliases: dict[tuple[str, str], int] = field(default_factory=dict)
    runs: list[reg.ReleaseRun] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)

    def alias_version(self, model: str, alias: str) -> int | None:
        return self.aliases.get((model, alias))

    def version_tags(self, model: str, version: int) -> dict[str, str] | None:
        tags = self.versions.get((model, version))
        return None if tags is None else dict(tags)

    def set_alias(self, model: str, alias: str, version: int) -> None:
        self.calls.append(f"set {model} {version}")
        self.aliases[(model, alias)] = version

    def delete_alias(self, model: str, alias: str) -> None:
        self.calls.append(f"delete {model}")
        del self.aliases[(model, alias)]

    def set_version_tag(self, model: str, version: int, key: str, value: str) -> None:
        self.versions[(model, version)][key] = value

    def log_run(self, run: reg.ReleaseRun) -> str:
        self.runs.append(run)
        return f"run{len(self.runs)}"


def fake(**aliases: int) -> FakeRegistry:
    return FakeRegistry(
        versions={(RERANKER, 1): {"model_digest": D}, (RERANKER, 2): {"model_digest": "x"}},
        aliases={
            (RERANKER if k == "reranker" else EMBEDDER, "production"): v for k, v in aliases.items()
        },
    )


def sync(root: Path, client: FakeRegistry, git_: FakeGit | None = None) -> reg.SyncReport:
    return reg.sync_registry(root / ev.RELEASE_FILE, root, client, git_ or FakeGit(root))


def test_sync_sets_the_alias_tags_the_version_and_logs_a_run(repo: Path) -> None:
    do_promote(repo)
    client = fake(reranker=2, retriever=3)
    report = sync(repo, client)
    assert client.aliases == {(RERANKER, "production"): 1}  # moved; embedder alias removed
    assert client.calls == [f"delete {EMBEDDER}", f"set {RERANKER} 1"]  # set_alias moves it
    assert client.versions[(RERANKER, 1)] == {
        "model_digest": D,
        "release_id": "r2",
        "released_at": NOW,
    }
    assert report.release == "r2" and report.run_id == "run1"
    assert report.actions == (
        f"removed {EMBEDDER}@production (was version 3)",
        f"set {RERANKER}@production -> version 1 (was version 2)",
        f"tagged {RERANKER} version 1 release_id=r2",
    )
    (run,) = client.runs
    assert run.run_name == "sync-r2"
    assert run.params == {
        "release_id": "r2",
        "retriever": "base",
        "retriever_digest": "BAAI/bge-small-en-v1.5",
        "reranker": "ft-minilm",
        "reranker_digest": D,
    }
    assert run.tags == {
        "release_id": "r2",
        "verdict": "pass",
        "protocol_commit": PROTO,
        "git_commit": HEAD,
        "released_at": NOW,
    }
    assert run.metrics["rule.R1.diff"] == 0.05 and run.metrics["rule.D2.median_p95_ms"] > 0
    assert run.artifacts == (repo / gate.GATE_FILE, repo / ev.RELEASE_FILE)
    # idempotent: a second sync changes no alias
    client.calls.clear()
    sync(repo, client)
    assert client.calls == []


def test_sync_refuses_a_digest_mismatch_before_changing_anything(repo: Path) -> None:
    do_promote(repo)
    client = fake(reranker=2)
    client.versions[(RERANKER, 1)]["model_digest"] = "0" * 64
    with pytest.raises(reg.RegistryError, match="refused"):
        sync(repo, client)
    assert client.aliases == {(RERANKER, "production"): 2} and not client.runs
    del client.versions[(RERANKER, 1)]
    with pytest.raises(reg.RegistryError, match="does not exist"):
        sync(repo, client)


def test_sync_refuses_a_component_without_a_registry_ref(repo: Path) -> None:
    edit(repo, ev.RERANKER_SELECTION, lambda d: d.pop("registered_version"))
    do_promote(repo)
    with pytest.raises(reg.RegistryError, match="no registry ref"):
        sync(repo, fake())


def test_sync_baseline_removes_the_alias(repo: Path) -> None:
    do_promote(repo)
    do_rollback(repo)
    client = fake(reranker=1)
    report = sync(repo, client)
    assert client.aliases == {} and client.calls == [f"delete {RERANKER}"]
    (run,) = client.runs
    assert run.params["reranker"] == "none" and run.params["reranker_digest"] == "none"
    assert run.tags["verdict"] == "baseline" and run.tags["released_at"] == LATER
    assert run.metrics == {} and report.actions == (
        f"removed {RERANKER}@production (was version 1)",
    )


def test_sync_sets_a_missing_alias(repo: Path) -> None:
    do_promote(repo)
    client = fake()
    report = sync(repo, client)
    assert client.calls == [f"set {RERANKER} 1"]
    assert report.actions[0] == f"set {RERANKER}@production -> version 1"


def test_sync_refuses_an_uncommitted_manifest(repo: Path) -> None:
    do_promote(repo)
    client = fake(reranker=2)
    with pytest.raises(reg.RegistryError, match="uncommitted changes"):
        sync(repo, client, FakeGit(repo, changed=[ev.RELEASE_FILE]))
    assert client.calls == [] and not client.runs


def test_sync_refuses_a_gate_file_that_is_not_the_recomputation(repo: Path) -> None:
    do_promote(repo)
    client = fake(reranker=2)
    edit(repo, gate.GATE_FILE, lambda d: d.update(failed=["edited"]))
    with pytest.raises(reg.RegistryError, match="differs from the gate recomputed for r2"):
        sync(repo, client)
    gate.write_outputs(repo, gate.evaluate(repo / ev.RELEASE_FILE, None, repo, FakeGit(repo)))
    no_base = FakeGit(repo, refs={"origin/main": HEAD, "HEAD": HEAD})
    with pytest.raises(reg.RegistryError, match="E5 has no base: pass --base-ref"):
        sync(repo, client, no_base)
    assert client.calls == [] and not client.runs
    report = reg.sync_registry(repo / ev.RELEASE_FILE, repo, client, FakeGit(repo), "origin/main")
    assert report.release == "r2"


def test_sync_refuses_a_stale_or_failing_gate_file(repo: Path) -> None:
    with pytest.raises(reg.RegistryError, match="not found"):
        sync(repo, fake())
    (repo / gate.GATE_FILE).write_text(json.dumps({"release": "r2", "verdict": "pass"}))
    with pytest.raises(reg.RegistryError, match="production is 'r1'"):
        sync(repo, fake())
    (repo / gate.GATE_FILE).write_text(json.dumps({"release": "r1", "verdict": "fail"}))
    with pytest.raises(reg.RegistryError, match="'fail'"):
        sync(repo, fake())


@pytest.mark.parametrize(
    ("content", "needle"),
    [(b'{"release": "r1"', "not valid JSON"), (b"\xff\xfe", "not valid JSON"), (b"[]", "object")],
)
def test_sync_refuses_a_corrupt_gate_file(repo: Path, content: bytes, needle: str) -> None:
    (repo / gate.GATE_FILE).write_bytes(content)
    client = fake()
    with pytest.raises(reg.RegistryError, match=needle):
        sync(repo, client)
    assert client.calls == [] and not client.runs


def test_cli_sync_registry_corrupt_gate_file(
    cli_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(release_cli, "MlflowRegistry", lambda settings: fake())
    (cli_repo / gate.GATE_FILE).write_text("{")
    result = invoke("sync-registry")
    assert result.exit_code == 1 and "Error:" in result.output and "not valid JSON" in result.output
    assert isinstance(result.exception, SystemExit)  # a clean exit, not a traceback


def test_released_at_falls_back_to_created_at(repo: Path) -> None:
    rf = load_release_file(repo / ev.RELEASE_FILE)
    assert reg.released_at(rf) == "unknown"
    data = manifest()
    data["releases"]["r1"]["created_at"] = NOW  # production r1, no event moved to it
    write_manifest(repo, data)
    assert reg.released_at(load_release_file(repo / ev.RELEASE_FILE)) == NOW
    write_manifest(repo, manifest(r2=passed_release(repo)))
    assert reg.released_at(load_release_file(repo / ev.RELEASE_FILE)) == PROMOTED_AT


def test_rule_metrics() -> None:
    gate_doc = {
        "checks": [
            {"id": "D1", "value": {"match_rate": 0.98, "x": {"recall@5": 1}}},
            {"id": "M2", "value": 0.26},
            {"id": "E1", "value": None},
            {"id": "X", "value": True},
            {"id": "Y", "value": float("nan")},
        ]
    }
    assert reg._rule_metrics(gate_doc) == {
        "rule.D1.match_rate": 0.98,
        "rule.D1.x.recall_at_5": 1.0,
        "rule.M2": 0.26,
    }
    assert reg._rule_metrics({}) == {}


def test_registered_model_names_match_the_pipelines() -> None:
    assert reg.REGISTERED_MODELS["reranker"] == reranking_pipeline.REGISTERED_MODEL
    assert reg.REGISTERED_MODELS["retriever"] == training_pipeline.REGISTERED_MODEL


def test_mlflow_registry_adapter(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    settings = Settings(_env_file=None, mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    client.create_registered_model(RERANKER)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    client.create_model_version(RERANKER, source=str(model_dir), tags={"model_digest": D})
    adapter = reg.MlflowRegistry(settings)
    assert adapter.alias_version(RERANKER, "production") is None
    assert adapter.alias_version("no-such-model", "production") is None
    assert adapter.version_tags(RERANKER, 1) == {"model_digest": D}
    assert adapter.version_tags(RERANKER, 9) is None
    adapter.set_alias(RERANKER, "production", 1)
    adapter.set_version_tag(RERANKER, 1, "release_id", "r2")
    assert adapter.alias_version(RERANKER, "production") == 1
    assert adapter.version_tags(RERANKER, 1) == {"model_digest": D, "release_id": "r2"}
    adapter.delete_alias(RERANKER, "production")
    assert adapter.alias_version(RERANKER, "production") is None
    # only RESOURCE_DOES_NOT_EXIST means "none": any other MLflow error is raised
    from mlflow.exceptions import MlflowException

    def denied(*args: Any) -> Any:
        raise MlflowException("denied", error_code="PERMISSION_DENIED")

    adapter._client.get_registered_model = denied
    adapter._client.get_model_version = denied
    with pytest.raises(MlflowException, match="denied"):
        adapter.alias_version(RERANKER, "production")
    with pytest.raises(MlflowException, match="denied"):
        adapter.version_tags(RERANKER, 1)
    adapter._client = client
    artifact = tmp_path / "gate.json"
    artifact.write_text("{}")
    for metrics in ({"rule.M2": 0.26}, {}):
        run = reg.ReleaseRun(
            "sync-r2", {"release_id": "r2"}, metrics, {"verdict": "pass"}, (artifact,)
        )
        run_id = adapter.log_run(run)
        logged = client.get_run(run_id)
        assert logged.data.params == {"release_id": "r2"} and logged.data.tags["verdict"] == "pass"
        assert logged.data.metrics == metrics
    assert client.get_experiment_by_name(reg.EXPERIMENT) is not None


# ---------- CLI ----------


@pytest.fixture
def cli_repo(repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(repo)
    monkeypatch.setattr(release_cli, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(release_cli, "SubprocessGit", lambda root: FakeGit(repo))
    return repo


def invoke(*args: str) -> Any:
    return CliRunner().invoke(app, ["release", *args])


PROMOTE = ("promote", "--reranker", "ft-minilm", "--id", "r2", "--reason", "gate passed")


def test_cli_promote_and_rollback(cli_repo: Path) -> None:
    done = invoke(*PROMOTE)
    assert done.exit_code == 0, done.output
    assert "promoted r2" in done.output and "wrote metrics/release_gate.json" in done.output
    again = invoke(*PROMOTE)
    assert again.exit_code == 1 and "already exists" in again.output
    back = invoke("rollback", "--to", "r1", "--reason", "roll back")
    assert back.exit_code == 0 and "production is now r1" in back.output
    assert "Warning" not in back.output
    same = invoke("rollback", "--to", "r1", "--reason", "x")
    assert same.exit_code == 1 and "already production" in same.output
    edit(cli_repo, P2.bench, lambda d: d.update(back_to_back=[]))
    refused = invoke("rollback", "--to", "r2", "--reason", "forward")
    assert refused.exit_code == 1 and "r2 recomputes to fail" in refused.output
    assert load_release_file(cli_repo / ev.RELEASE_FILE).production == "r1"


def test_cli_promote_fail_prints_the_failed_checks(cli_repo: Path) -> None:
    edit(cli_repo, P2.confirm, lambda d: d["guardrails"]["unsupported_answer"].update(value=0.07))
    before = (cli_repo / ev.RELEASE_FILE).read_bytes()
    result = invoke(*PROMOTE)
    assert result.exit_code == 1
    assert "Error: R2 fail" in result.output and "r2 not promoted (fail)" in result.output
    assert (cli_repo / ev.RELEASE_FILE).read_bytes() == before


def test_cli_sync_registry(cli_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = fake(reranker=2)
    monkeypatch.setattr(release_cli, "MlflowRegistry", lambda settings: client)
    assert invoke(*PROMOTE).exit_code == 0
    done = invoke("sync-registry")
    assert done.exit_code == 0, done.output
    assert f"set {RERANKER}@production -> version 1" in done.output
    assert "synced r2 (MLflow run run1)" in done.output
    client.versions[(RERANKER, 1)]["model_digest"] = "0" * 64
    refused = invoke("sync-registry")
    assert refused.exit_code == 1 and "refused" in refused.output


# ---------- round trip on a real git repository ----------


def test_round_trip_promote_rollback_gate_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path.resolve()
    git(root, "init", "-q", "-b", "main")
    (root / "docs/parts").mkdir(parents=True)
    (root / ev.PROTOCOL_DOC).write_text("protocol\n")
    for name in ("reranker_selection.json", "final_test.json"):
        (root / LAYOUT[name]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FIX / name, root / LAYOUT[name])
    (root / ev.DVC_LOCK).write_text(LOCK)
    write_manifest(root, manifest())
    git(root, "add", ".")
    git(root, "commit", "-qm", "protocol")
    git(root, "checkout", "-qb", "part-8")
    for name in ("confirm_answers.json", "parity-docker-cpu-release.json"):
        (root / LAYOUT[name]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FIX / name, root / LAYOUT[name])
    for name in ("bench-docker-cpu-release.json", "diag-threads.json"):
        shutil.copy(FIX / name, root / LAYOUT[name])
    git(root, "add", ".")
    git(root, "commit", "-qm", "evidence")
    monkeypatch.chdir(root)
    monkeypatch.setattr(release_cli, "get_settings", lambda: Settings(_env_file=None))

    assert invoke("gate", "--all", "--write").exit_code == 0
    promoted = invoke(*PROMOTE)
    assert promoted.exit_code == 0, promoted.output
    assert invoke("gate", "--all").exit_code == 0  # r2 production, no drift
    rolled = invoke("rollback", "--to", "r1", "--reason", "roll back")
    assert rolled.exit_code == 0, rolled.output
    final = invoke("gate", "--all")
    assert final.exit_code == 0, final.output
    rf = load_release_file(root / ev.RELEASE_FILE)
    assert rf.production == "r1" and [e.action for e in rf.events] == ["promote", "rollback"]
    assert json.loads((root / gate.GATE_FILE).read_text())["release"] == "r1"
