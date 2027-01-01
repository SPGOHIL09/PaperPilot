"""Static checks of deploy.yml and smoke.yml (Part 9): who may do what, and no injection."""

import re
from pathlib import Path
from typing import Any

import pytest

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
NAMES = ("deploy.yml", "smoke.yml")


def _load(name: str) -> dict[str, Any]:
    yaml = pytest.importorskip("yaml")
    data: dict[str, Any] = yaml.safe_load((WORKFLOWS / name).read_text())
    return data


def _triggers(wf: dict[str, Any]) -> dict[str, Any]:
    # PyYAML (YAML 1.1) reads the bare key `on` as True.
    triggers: dict[str, Any] = wf.get("on", wf.get(True))
    return triggers


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    return next(s for s in job["steps"] if s.get("name", "").startswith(name))


def _uses(job: dict[str, Any], action: str) -> dict[str, Any]:
    return next(s for s in job["steps"] if s.get("uses", "").startswith(f"{action}@"))


@pytest.fixture(scope="module")
def deploy() -> dict[str, Any]:
    return _load("deploy.yml")


@pytest.fixture(scope="module")
def smoke() -> dict[str, Any]:
    return _load("smoke.yml")


# ---------- both ----------


@pytest.mark.parametrize("name", NAMES)
def test_actions_are_pinned_by_sha(name: str) -> None:
    uses = re.findall(r"uses:\s*(\S+)(.*)", (WORKFLOWS / name).read_text())
    assert uses
    for ref, comment in uses:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", ref), ref
        assert re.search(r"#\s*v\d+", comment), ref


@pytest.mark.parametrize("name", NAMES)
def test_no_expression_in_shell(name: str) -> None:
    """Stricter than inputs and github.event: every value reaches a script through `env`."""
    for job in _load(name)["jobs"].values():
        for step in job["steps"]:
            assert "${{" not in step.get("run", ""), step.get("name")


@pytest.mark.parametrize("name", NAMES)
def test_only_the_builtin_token_is_used(name: str) -> None:
    text = (WORKFLOWS / name).read_text()
    used = [e for e in re.findall(r"\$\{\{(.*?)\}\}", text) if "secrets" in e]
    assert {e.strip() for e in used} == {"secrets.GITHUB_TOKEN"}
    assert "credentials_json" not in text


@pytest.mark.parametrize("name", NAMES)
def test_default_permissions_and_timeouts(name: str) -> None:
    wf = _load(name)
    assert wf["permissions"] == {"contents": "read"}
    assert all(job["timeout-minutes"] <= 45 for job in wf["jobs"].values())


# ---------- deploy.yml ----------


def test_deploy_is_manual_with_fixed_inputs(deploy: dict[str, Any]) -> None:
    triggers = _triggers(deploy)
    assert set(triggers) == {"workflow_dispatch"}
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"action", "digest", "resume", "drill"}
    assert inputs["action"]["options"] == ["deploy", "rollback", "pause"]
    for flag in ("resume", "drill"):
        assert inputs[flag]["type"] == "boolean" and inputs[flag]["default"] is False


def test_deploy_jobs_run_from_main_only(deploy: dict[str, Any]) -> None:
    conditions = {name: job["if"] for name, job in deploy["jobs"].items()}
    assert conditions == {
        "traffic": "github.ref == 'refs/heads/main' && inputs.action != 'pause'",
        "pause": "github.ref == 'refs/heads/main' && inputs.action == 'pause'",
    }


def test_deploy_permissions(deploy: dict[str, Any]) -> None:
    jobs = deploy["jobs"]
    pause = {"contents": "read", "id-token": "write"}
    assert jobs["pause"]["permissions"] == pause
    assert jobs["traffic"]["permissions"] == {**pause, "packages": "read"}


def test_pause_does_not_wait_for_a_deploy(deploy: dict[str, Any]) -> None:
    group = deploy["concurrency"]["group"]
    assert group == "${{ inputs.action == 'pause' && 'deploy-pause' || 'deploy-traffic' }}"
    assert deploy["concurrency"]["cancel-in-progress"] is False


def test_deploy_has_the_full_git_history(deploy: dict[str, Any]) -> None:
    assert _uses(deploy["jobs"]["traffic"], "actions/checkout")["with"]["fetch-depth"] == 0


def test_cloud_login_is_federated(deploy: dict[str, Any]) -> None:
    for job in deploy["jobs"].values():
        assert _uses(job, "google-github-actions/auth")["with"] == {
            "project_id": "${{ vars.GCP_PROJECT_ID }}",
            "workload_identity_provider": "${{ vars.GCP_WIF_PROVIDER }}",
            "service_account": "${{ vars.GCP_DEPLOY_SA }}",
        }


def test_visitor_key_is_masked_and_stays_in_its_step(deploy: dict[str, Any]) -> None:
    run = _step(deploy["jobs"]["traffic"], "Deploy or roll back")["run"]
    read, mask = run.index("gcloud secrets versions access"), run.index("::add-mask::")
    assert read < mask < run.index("export PAPERPILOT_SERVE_API_KEY=") < run.index("uv run")
    assert "GITHUB_ENV" not in run and "GITHUB_OUTPUT" not in run
    for line in run.splitlines():  # never an argument of a command
        if "$key" in line or "${key" in line:
            assert line.split()[0] in {"if", "echo", "export"}, line
    text = (WORKFLOWS / "deploy.yml").read_text()
    assert text.count("PAPERPILOT_SERVE_API_KEY") == 1


def test_deploy_calls_the_cli(deploy: dict[str, Any]) -> None:
    jobs = deploy["jobs"]
    run = _step(jobs["traffic"], "Deploy or roll back")["run"]
    assert 'paperpilot deploy rollout "$DIGEST" "${args[@]}"' in run
    assert 'paperpilot deploy rollback "${args[@]}"' in run
    assert _step(jobs["pause"], "Pause")["run"] == "uv run paperpilot deploy pause"


def test_only_the_marker_is_published(deploy: dict[str, Any]) -> None:
    for job in deploy["jobs"].values():
        uploads = [s for s in job["steps"] if "upload-artifact" in s.get("uses", "")]
        assert [u["with"]["path"] for u in uploads] == ["${{ runner.temp }}/smoke-marker/*.json"]
        assert uploads[0]["with"]["name"] == "smoke-marker"
        assert '"$RUNNER_TEMP/smoke-marker"' in _step(job, "Write the smoke marker")["run"]
    for name in ("Write the smoke marker", "Publish the smoke marker"):
        assert _step(deploy["jobs"]["traffic"], name)["if"] == "${{ !inputs.drill }}"


# ---------- smoke.yml ----------


def test_smoke_schedule_and_switch(smoke: dict[str, Any]) -> None:
    triggers = _triggers(smoke)
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert triggers["schedule"] == [{"cron": "17 */6 * * *"}]
    assert smoke["jobs"]["smoke"]["if"] == "vars.SMOKE_ENABLED == 'true'"


def test_smoke_has_no_cloud_identity_and_no_key(smoke: dict[str, Any]) -> None:
    assert smoke["jobs"]["smoke"]["permissions"] == {"contents": "read", "actions": "read"}
    text = (WORKFLOWS / "smoke.yml").read_text()
    for part in ("id-token", "google-github-actions", "gcloud", "API_KEY", "vars.GCP"):
        assert part not in text, part


def test_smoke_trusts_only_markers_from_main(smoke: dict[str, Any]) -> None:
    run = _step(smoke["jobs"]["smoke"], "Newest smoke marker")["run"]
    assert "artifacts?name=smoke-marker" in run
    assert '.workflow_run.head_branch == "main"' in run
    assert ".workflow_run.head_repository_id == .workflow_run.repository_id" in run


def test_smoke_skips_a_paused_service(smoke: dict[str, Any]) -> None:
    marker, *rest = smoke["jobs"]["smoke"]["steps"]
    assert marker["id"] == "marker" and "if" not in marker
    assert all(s["if"] == "steps.marker.outputs.paused == 'false'" for s in rest)
    assert _step(smoke["jobs"]["smoke"], "Smoke")["run"] == (
        'uv run paperpilot deploy smoke --record "$RUNNER_TEMP/marker/record.json" '
        "--no-llm --ready-timeout 180"
    )
