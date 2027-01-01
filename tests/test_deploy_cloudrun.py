"""gcloud and skopeo argument lists and JSON parsing (`deploy.cloudrun`). Offline."""

import json
from typing import Any

import pytest

from deploy_fakes import (
    AR_REPO,
    CHILD,
    CI_REPO,
    DIGEST,
    INDEX,
    NEW,
    OLD,
    URL,
    FakeCloud,
    deploy_config,
    tag_url,
)
from paperpilot.config import Settings
from paperpilot.deploy import cloudrun
from paperpilot.deploy.cloudrun import CloudRun, Skopeo, parse_revision_digest, parse_service
from paperpilot.deploy.config import DeployConfig
from paperpilot.deploy.verify import CommandError

MODE, COUNT = cloudrun.SCALING_MODE, cloudrun.MANUAL_COUNT


def service(**status: Any) -> dict[str, Any]:
    traffic = [
        {"revisionName": OLD, "percent": 100, "latestRevision": True},
        {"revisionName": NEW, "tag": "sha-1234567", "url": tag_url("sha-1234567")},
    ]
    return {
        "metadata": {"name": "s", "annotations": {}},
        "status": {"url": URL, "traffic": traffic} | status,
    }


def test_parse_service() -> None:
    state = parse_service(json.dumps(service()).encode())
    assert state.url == URL and not state.paused
    assert state.serving == {OLD: 100}
    assert list(state.tags) == ["sha-1234567"]
    assert state.tags["sha-1234567"].revision == NEW
    assert state.tags["sha-1234567"].url == tag_url("sha-1234567")


@pytest.mark.parametrize(
    ("annotations", "paused"),
    [
        (None, False),
        ({MODE: "automatic"}, False),
        ({MODE: "manual", COUNT: "0"}, True),
        ({MODE: "manual", COUNT: "2"}, False),
    ],
)
def test_parse_paused(annotations: dict[str, str] | None, paused: bool) -> None:
    data = service()
    data["metadata"]["annotations"] = annotations
    assert parse_service(json.dumps(data).encode()).paused is paused


@pytest.mark.parametrize("annotations", [{MODE: "manual"}, {MODE: "new-mode", COUNT: "0"}])
def test_unreadable_scaling_is_an_error(annotations: dict[str, str]) -> None:
    data = service()
    data["metadata"]["annotations"] = annotations
    with pytest.raises(CommandError, match="cannot read the scaling"):
        parse_service(json.dumps(data).encode())


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"status": {}},
        {"status": service()["status"]},  # no metadata
        service(url=None),
        service(traffic=None),
        service(traffic=["x"]),
        service(traffic=[{"percent": 100}]),
        service(traffic=[{"revisionName": OLD, "percent": "100"}]),
    ],
)
def test_incomplete_service_json_is_an_error(data: dict[str, Any]) -> None:
    with pytest.raises(CommandError, match="services describe"):
        parse_service(json.dumps(data).encode())


def test_parse_revision_digest() -> None:
    for value in (DIGEST, f"{AR_REPO}@{DIGEST}"):
        assert parse_revision_digest(json.dumps({"status": {"imageDigest": value}}).encode()) == (
            DIGEST
        )
    for status in ({}, {"imageDigest": f"{AR_REPO}:latest"}):
        with pytest.raises(CommandError, match="imageDigest"):
            parse_revision_digest(json.dumps({"status": status}).encode())


def test_deploy_arguments() -> None:
    run = FakeCloud()
    CloudRun(deploy_config(), run).deploy(f"{AR_REPO}@{DIGEST}", "sha-1234567")
    [cmd] = run.commands
    assert cmd[:4] == ["gcloud", "run", "deploy", "example-service"]
    assert {
        f"--image={AR_REPO}@{DIGEST}",
        "--no-traffic",
        "--tag=sha-1234567",
        "--port=8000",
        "--cpu=2",
        "--memory=2Gi",
        "--min-instances=0",
        "--max-instances=1",
        "--region=example-region1",
        "--quiet",
        "--set-secrets=PAPERPILOT_QDRANT_API_KEY=example-qdrant-key:1,"
        "PAPERPILOT_LLM_API_KEY=example-deepinfra-key:1,"
        "PAPERPILOT_SERVE_API_KEY=example-visitor-key:1",
        "--add-volume=name=bundle,type=cloud-storage,bucket=example-bucket,readonly=true,"
        "mount-options=only-dir=example-bundle",
        "--add-volume-mount=volume=bundle,mount-path=/bundle",
    } <= set(cmd)


def test_container_env_sets_settings_fields() -> None:
    env = cloudrun.container_env(deploy_config())
    assert env["PAPERPILOT_LLM_MODEL"] == "example-provider/example-model"
    assert env["PAPERPILOT_SERVE_ANSWER_BUDGET_PER_DAY"] == "1"
    assert env["PAPERPILOT_SERVE_PUBLIC_SEARCH"] == "true"
    assert {k.removeprefix("PAPERPILOT_").lower() for k in env} <= set(Settings.model_fields)


def test_env_flag_picks_a_free_delimiter() -> None:
    assert cloudrun.env_flag({"A": "1,2", "B": "x"}) == "^|^A=1,2|B=x"
    assert cloudrun.env_flag({"A": "1|2", "B": "x"}) == "^;^A=1|2;B=x"
    with pytest.raises(ValueError, match="delimiter"):
        cloudrun.env_flag({"A": "|;~@#"})


def with_bundle(**kw: str) -> DeployConfig:
    return deploy_config().model_copy(update=kw)


def test_volume_args() -> None:
    [volume, _] = cloudrun.volume_args(with_bundle(bundle_uri="gs://bucket"))
    assert volume == "--add-volume=name=bundle,type=cloud-storage,bucket=bucket,readonly=true"
    with pytest.raises(ValueError, match="characters"):
        cloudrun.volume_args(with_bundle(bundle_uri="gs://bucket/a,readonly=false"))
    with pytest.raises(ValueError, match="not supported by the rollout"):
        cloudrun.volume_args(
            with_bundle(bundle_delivery="serve_fetch", bundle_uri="https://host.invalid/b.tar")
        )


def test_copy_keeps_every_platform_and_checks_the_digest() -> None:
    run = FakeCloud()
    Skopeo(run).copy(CI_REPO, AR_REPO, DIGEST, "sha-1234567")
    assert run.commands == [
        [
            "skopeo", "copy", "--all", "--preserve-digests",
            f"docker://{CI_REPO}@{DIGEST}", f"docker://{AR_REPO}:sha-1234567",
        ],
        ["skopeo", "inspect", "--raw", f"docker://{AR_REPO}:sha-1234567"],
    ]  # fmt: skip
    run.copied = INDEX + b" "
    with pytest.raises(CommandError, match=f"not {DIGEST}"):
        Skopeo(run).copy(CI_REPO, AR_REPO, DIGEST, "sha-1234567")


def test_children_are_the_runnable_images_of_the_index() -> None:
    assert Skopeo(FakeCloud()).children(AR_REPO, DIGEST) == {CHILD}  # not the attestation
    assert Skopeo(lambda cmd: b'{"config": {}}').children(AR_REPO, DIGEST) == set()
    with pytest.raises(CommandError, match="not a list"):
        Skopeo(lambda cmd: b'{"manifests": {"a": 1}}').children(AR_REPO, DIGEST)


def test_port_and_mount_match_the_image() -> None:
    from deploy_fakes import CONFIGS

    dockerfile = (CONFIGS.parent / "docker" / "api.Dockerfile").read_text()
    assert f"PAPERPILOT_SERVE_PORT={cloudrun.CONTAINER_PORT}" in dockerfile
    assert f"PAPERPILOT_DATA_DIR={cloudrun.BUNDLE_MOUNT}/data" in dockerfile
