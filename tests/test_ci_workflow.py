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
    assert "HEAD^1" in _step(gate, "Base ref")["run"]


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
    assert build["with"]["push"] is True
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
    retag = _step(workflow["jobs"]["publish"], "Retag :main")
    assert _norm(retag["if"]) == MAIN_PUSH
    assert "imagetools create" in retag["run"] and '"$REPO:main"' in retag["run"]
    assert '"$REPO@$DIGEST"' in retag["run"]
    assert names.index("Retag :main") > next(
        i for i, n in enumerate(names) if n.startswith("End-to-end")
    )
    # :main is written by the retag step only, never at build time.
    build = _step(workflow["jobs"]["publish"], "Build and push")
    assert ":main" not in build["with"]["tags"]
