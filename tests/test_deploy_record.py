"""Deploy records and the frozen smoke expectations, with a fake `git show`. Offline."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from paperpilot.deploy.config import DeployConfig, load_deploy_config
from paperpilot.deploy.record import (
    DeployRecord,
    DeployRecordError,
    dumps_deploy_record,
    frozen_expectations,
    loads_deploy_record,
)
from paperpilot.deploy.verify import CommandError, GitCLI
from paperpilot.release.schema import ReleaseError
from paperpilot.serving.smoke import Expectations

CONFIGS = Path(__file__).parents[1] / "configs"
COMMIT = "1234567" + "c" * 33
DIGEST = "sha256:" + "a" * 64
RELEASE: dict[str, Any] = {
    "schema": "release-v1",
    "production": "r1",
    "releases": {
        "r1": {
            "retriever": {"name": "base", "model_digest": "m"},
            "gate": {"verdict": "baseline"},
            "reason": "baseline",
        }
    },
}


class FakeRun:
    """A Runner that answers `git show` with `out`."""

    def __init__(self, out: bytes) -> None:
        self.out = out
        self.calls: list[list[str]] = []

    def __call__(self, cmd: Sequence[str]) -> bytes:
        self.calls.append(list(cmd))
        return self.out


@pytest.fixture
def config() -> DeployConfig:
    return load_deploy_config(CONFIGS / "deploy.example.json").model_copy(
        update={"points": 232_670, "chunks_digest": "d" * 64, "bundle_sha256": "b" * 64}
    )


def expectations(config: DeployConfig) -> Expectations:
    return frozen_expectations(COMMIT, config, GitCLI(FakeRun(json.dumps(RELEASE).encode())))


def record(config: DeployConfig, **kw: Any) -> DeployRecord:
    values: dict[str, Any] = {
        "digest": DIGEST,
        "commit": COMMIT,
        "revision": "example-service-00002-abc",
        "url": "https://example-service.a.run.app",
        "expectations": expectations(config),
        "previous_revision": "example-service-00001-xyz",
        "created_at": datetime(2026, 12, 31, 12, 0, tzinfo=UTC),
    }
    return DeployRecord(**(values | kw))


def test_expectations_from_git_show_and_config(config: DeployConfig) -> None:
    raw = json.dumps(RELEASE, indent=3).encode() + b"\n\n"  # hashed as is, not re-serialised
    run = FakeRun(raw)
    expect = frozen_expectations(COMMIT, config, GitCLI(run))
    assert run.calls == [["git", "show", f"{COMMIT}:configs/release.json"]]
    assert expect == Expectations(
        revision=COMMIT,
        release="r1",
        release_sha=hashlib.sha256(raw).hexdigest(),
        no_overrides=True,
        reranker="none",
        points=232_670,
        chunks_digest="d" * 64,
        bundle_sha="b" * 64,
        public_search=True,
    )
    # a new smoke expectation must be frozen too
    assert all(getattr(expect, f.name) is not None for f in fields(expect))


def test_expectations_name_the_production_reranker(config: DeployConfig) -> None:
    r2 = {
        "retriever": {"name": "base", "model_digest": "m"},
        "reranker": {"name": "ft-minilm", "model_digest": "n"},
        "gate": {"verdict": "pass", "protocol_commit": "p", "evidence": {"e.json": "e" * 64}},
        "reason": "better",
    }
    event = {"at": "2026-12-31", "action": "promote", "from": "r1", "to": "r2", "reason": "x"}
    manifest = RELEASE | {
        "production": "r2",
        "releases": RELEASE["releases"] | {"r2": r2},
        "events": [event],
    }
    git = GitCLI(FakeRun(json.dumps(manifest).encode()))
    expect = frozen_expectations(COMMIT, config, git)
    assert (expect.release, expect.reranker) == ("r2", "ft-minilm")


@pytest.mark.parametrize("commit", ["main", COMMIT[:7], COMMIT + "\n", "--output=x"])
def test_expectations_need_a_full_commit(config: DeployConfig, commit: str) -> None:
    run = FakeRun(b"")
    with pytest.raises(ValueError, match="not a full commit id"):
        frozen_expectations(commit, config, GitCLI(run))
    assert run.calls == []


def test_expectations_errors(config: DeployConfig) -> None:
    for raw in (b"", b"{}", b"\xff"):
        with pytest.raises(ReleaseError, match=r"configs/release\.json is invalid"):
            frozen_expectations(COMMIT, config, GitCLI(FakeRun(raw)))

    def fail(cmd: Sequence[str]) -> bytes:
        raise CommandError("no such commit", 128)

    with pytest.raises(CommandError):
        frozen_expectations(COMMIT, config, GitCLI(fail))


def test_record_round_trip(config: DeployConfig) -> None:
    for rec in (record(config), record(config, previous_revision=None)):
        text = dumps_deploy_record(rec)
        loaded = loads_deploy_record(text)
        assert loaded == rec
        assert isinstance(loaded.expectations, Expectations)
        assert dumps_deploy_record(loaded) == text
    data = json.loads(text)
    assert data["schema"] == "deploy-record-v1"
    assert data["created_at"] == "2026-12-31T12:00:00Z"
    assert set(data["expectations"]) == {f.name for f in fields(Expectations)}


def test_record_holds_no_secret_or_reference(
    config: DeployConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = ["qdrant-hunter2", "llm-hunter2", "visitor-hunter2"]
    names = ("QDRANT_API_KEY", "LLM_API_KEY", "SERVE_API_KEY")
    for name, value in zip(names, values, strict=True):
        monkeypatch.setenv(f"PAPERPILOT_{name}", value)
    text = dumps_deploy_record(record(config))
    refs = (config.secrets.qdrant_api_key, config.secrets.llm_api_key, config.secrets.serve_api_key)
    for hidden in (*values, *(ref.name for ref in refs), *config.env.values()):
        if hidden != "true":  # also a plain JSON literal
            assert hidden not in text


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("digest", "a" * 64),
        ("commit", "d" * 40),  # not the commit the expectations are about
        ("revision", "--to-latest"),
        ("url", "http://example.invalid"),
        ("url", "https://example.invalid/#key=hunter2"),
        ("created_at", datetime(2026, 12, 31)),  # no time zone
    ],
)
def test_bad_record_is_refused(config: DeployConfig, name: str, value: Any) -> None:
    with pytest.raises(ValueError, match="DeployRecord") as e:
        record(config, **{name: value})
    assert "hunter2" not in str(e.value)


def test_record_refuses_an_unset_expectation(config: DeployConfig) -> None:
    with pytest.raises(ValueError, match="expectations not set: points"):
        record(config, expectations=replace(expectations(config), points=None))


def test_loading_a_bad_record(config: DeployConfig) -> None:
    data = json.loads(dumps_deploy_record(record(config)))
    missing = data | {
        "expectations": {k: v for k, v in data["expectations"].items() if k != "points"}
    }
    extra = data | {"expectations": data["expectations"] | {"pionts": 1}}
    for bad in ("{", "[]", json.dumps(missing), json.dumps(extra), json.dumps(data | {"x": 1})):
        with pytest.raises(DeployRecordError, match="invalid deploy record"):
            loads_deploy_record(bad)
