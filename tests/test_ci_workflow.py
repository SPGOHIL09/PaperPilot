"""Static checks of the CI workflow (Part 8): permissions, job graph, gate and publish rules."""

import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
MAIN_PUSH = "github.event_name == 'push' && github.ref == 'refs/heads/main'"


@pytest.fixture(scope="module")
def workflow() -> dict[str, Any]:
    yaml = pytest.importorskip("yaml")
    data: dict[str, Any] = yaml.safe_load(WORKFLOW.read_text())
    return data


def _triggers(wf: dict[str, Any]) -> dict[str, Any]:
    # PyYAML (YAML 1.1) reads the bare key `on` as True.
    triggers: dict[str, Any] = wf.get("on", wf.get(True))
    return triggers


def _runs(job: dict[str, Any]) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    return next(s for s in job["steps"] if s.get("name", "").startswith(name))


def _norm(cond: str) -> str:
    return " ".join(cond.split())


def test_triggers_and_default_permissions(workflow: dict[str, Any]) -> None:
    triggers = _triggers(workflow)
    assert triggers["push"]["branches"] == ["main"]
    assert "pull_request" in triggers and "workflow_dispatch" in triggers
    assert "pull_request_target" not in triggers
    assert "pull_request_target" not in WORKFLOW.read_text()
    assert workflow["permissions"] == {"contents": "read"}
    assert "github.ref" in workflow["concurrency"]["group"]


def test_packages_write_only_in_publish(workflow: dict[str, Any]) -> None:
    jobs = workflow["jobs"]
    assert set(jobs) == {"check", "gate", "docker", "publish"}
    for name, job in jobs.items():
        perms = job.get("permissions", {})
        if name == "publish":
            assert perms == {"contents": "read", "packages": "write"}
        else:
            assert "packages" not in perms, name
            assert perms.get("contents", "read") == "read", name
    code = [line.split("#", 1)[0] for line in WORKFLOW.read_text().splitlines()]
    assert sum("packages: write" in line for line in code) == 1


def test_only_the_builtin_token_is_used() -> None:
    secrets = set(re.findall(r"secrets\.(\w+)", WORKFLOW.read_text()))
    assert secrets <= {"GITHUB_TOKEN"}


def test_no_event_payload_interpolated_into_shell(workflow: dict[str, Any]) -> None:
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            assert "github.event" not in step.get("run", ""), step.get("name")


def test_gate_job(workflow: dict[str, Any]) -> None:
    gate = workflow["jobs"]["gate"]
    checkout = next(s for s in gate["steps"] if s.get("uses", "").startswith("actions/checkout"))
    assert checkout["with"]["fetch-depth"] == 0
    runs = _runs(gate)
    assert "uv sync --locked" in runs and "--extra" not in runs  # dev deps, no ml extra
    assert "release gate --all" in runs
    assert "--base-ref" in runs and "$GITHUB_STEP_SUMMARY" in runs
    base_env = _step(gate, "Base ref")["env"]
    assert "pull_request.base.sha" in base_env["PR_BASE_SHA"]
    assert "github.event.before" in base_env["PUSH_BEFORE"]
    base_run = _step(gate, "Base ref")["run"]
    assert "HEAD^1" in base_run
    # workflow_dispatch: the merge base with origin/main, failing closed without one
    dispatch = base_run.split("*)", 1)[1].split("esac", 1)[0]
    assert "base=$(git merge-base HEAD origin/main) || {" in dispatch
    assert "exit 1" in dispatch and "base= ;;" not in base_run


def test_docker_job_keeps_c1_checks_and_runs_e2e(workflow: dict[str, Any]) -> None:
    docker = workflow["jobs"]["docker"]
    assert docker["env"]["MAX_BYTES"] == "2000000000"
    assert docker["env"]["HEALTH_MAX_S"] == "15"
    runs = _runs(docker)
    assert '"$size" -gt "$MAX_BYTES"' in runs
    assert 'test "$uid" = "10001"' in runs
    assert 'test "$ready" = "503"' in runs
    assert "docker compose config -q" in runs
    assert "bash docker/ci-e2e.sh" in runs
    build = next(s for s in docker["steps"] if "build-push-action" in s.get("uses", ""))
    assert build["with"]["platforms"] == "linux/amd64"
    assert "push" not in build["with"]
    assert "GIT_COMMIT=${{ github.sha }}" in build["with"]["build-args"]
    assert "IMAGE_SOURCE=" in build["with"]["build-args"]


def test_publish_job(workflow: dict[str, Any]) -> None:
    publish = workflow["jobs"]["publish"]
    assert set(publish["needs"]) >= {"check", "gate", "docker"}
    cond = _norm(publish["if"])
    assert MAIN_PUSH in cond and "github.event_name == 'workflow_dispatch'" in cond
    login = next(s for s in publish["steps"] if "login-action" in s.get("uses", ""))
    assert login["with"]["registry"] == "ghcr.io"
    assert login["with"]["password"] == "${{ secrets.GITHUB_TOKEN }}"
    build = _step(publish, "Build and push")
    # Pushed by digest only: no tag (sha- or :main) exists before the e2e passes.
    assert "push" not in build["with"] and "tags" not in build["with"]
    outputs = build["with"]["outputs"]
    for part in ("type=image", "push-by-digest=true", "name-canonical=true", "push=true"):
        assert part in outputs, part
    assert "name=${{ steps.name.outputs.repo }}" in outputs
    assert build["with"]["provenance"] is True and build["with"]["sbom"] is True
    assert build["with"]["platforms"] == "linux/amd64"
    assert "IMAGE_SOURCE=" in build["with"]["build-args"]
    assert "sha-" in _step(publish, "Image name")["run"]
    assert ",," in _step(publish, "Image name")["run"]  # owner lowercased for GHCR
    e2e = _step(publish, "End-to-end")
    assert e2e["run"] == "bash docker/ci-e2e.sh"
    assert "@${{ steps.build.outputs.digest }}" in e2e["env"]["IMAGE"]


def test_main_retag_only_after_e2e_on_push_to_main(workflow: dict[str, Any]) -> None:
    steps = workflow["jobs"]["publish"]["steps"]
    names = [s.get("name", "") for s in steps]
    e2e = next(i for i, n in enumerate(names) if n.startswith("End-to-end"))
    retag = _step(workflow["jobs"]["publish"], "Retag :main")
    assert _norm(retag["if"]) == MAIN_PUSH  # never on workflow_dispatch, even from main
    assert "imagetools create" in retag["run"] and '"$REPO:main"' in retag["run"]
    assert '"$REPO@$DIGEST"' in retag["run"]
    assert names.index("Retag :main") > e2e
    # Retag only while main still points at this run's commit.
    run = retag["run"]
    assert "git ls-remote origin refs/heads/main" in run
    assert '"$head" != "$GITHUB_SHA"' in run
    assert run.index("ls-remote") < run.index("imagetools create")
    assert "exit 0" in run[: run.index("imagetools create")]


def test_sha_tag_added_only_after_e2e(workflow: dict[str, Any]) -> None:
    publish = workflow["jobs"]["publish"]
    names = [s.get("name", "") for s in publish["steps"]]
    e2e = next(i for i, n in enumerate(names) if n.startswith("End-to-end"))
    tag_step = _step(publish, "Tag sha-")
    assert "if" not in tag_step  # every publish run (main push or manual) gets its sha- tag
    assert names.index(tag_step["name"]) > e2e
    assert 'imagetools create -t "$SHA_TAG" "$REPO@$DIGEST"' in tag_step["run"]
    assert tag_step["env"]["SHA_TAG"] == "${{ steps.name.outputs.sha_tag }}"
    # No step before the e2e writes a tag.
    for step in publish["steps"][:e2e]:
        assert "imagetools" not in step.get("run", ""), step.get("name")


def test_every_job_has_a_timeout(workflow: dict[str, Any]) -> None:
    want = {"check": 15, "gate": 10, "docker": 40, "publish": 50}
    assert {name: job.get("timeout-minutes") for name, job in workflow["jobs"].items()} == want


def test_publish_actions_are_pinned_by_sha() -> None:
    text = WORKFLOW.read_text()
    publish = text[text.index("\n  publish:\n") :]
    uses = re.findall(r"uses:\s*(\S+)(.*)", publish)
    assert len(uses) == 4
    for ref, comment in uses:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", ref), ref
        assert re.search(r"#\s*v\d+", comment), ref


def test_docker_job_curls_have_timeouts(workflow: dict[str, Any]) -> None:
    runs = _runs(workflow["jobs"]["docker"])
    calls = re.findall(r"\bcurl\b[^\n]*", runs)
    assert calls
    for call in calls:
        assert "--connect-timeout 5 --max-time 30" in call, call
