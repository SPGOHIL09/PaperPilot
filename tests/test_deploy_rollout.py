"""Deploy, drill, rollback and pause (`deploy.rollout`) against a fake cloud. Offline."""

import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from deploy_fakes import (
    AR_REPO,
    ATTESTATION,
    BUCKET,
    CHILD,
    CI_REPO,
    COMMIT,
    DIGEST,
    NEW,
    OLD,
    OLD_COMMIT,
    URL,
    FakeCloud,
    deploy_config,
    release_json,
    tag_url,
)
from paperpilot.cli import app
from paperpilot.config import Settings, get_settings
from paperpilot.deploy import rollout, verify
from paperpilot.deploy.cloudrun import CloudRun, Skopeo
from paperpilot.deploy.record import (
    DeployRecord,
    DeployRecordError,
    dumps_deploy_record,
    frozen_expectations,
    read_record,
    read_records,
    write_record,
)
from paperpilot.deploy.rollout import Rollout, RolloutError, SmokeFailed, pause, smoke_url
from paperpilot.deploy.verify import CommandError, DockerImages, GitCLI
from paperpilot.serving.smoke import Expectations, SmokeCheck

NOW = datetime(2026, 12, 31, 12, tzinfo=UTC)
TAG = "sha-1234567"
KEY = "visitor-hunter2"


class FakeSmoke:
    """Answers from the fake cloud's state; `bad` maps a URL to the checks that fail there."""

    def __init__(self, cloud: FakeCloud, bundle_sha: str | None) -> None:
        self.cloud = cloud
        self.bundle_sha = bundle_sha
        self.bad: dict[str, list[str]] = {}
        self.calls: list[tuple[str, Expectations, dict[str, int], str]] = []

    def __call__(self, url: str, expect: Expectations) -> list[SmokeCheck]:
        self.calls.append((url, expect, dict(self.cloud.serving), self.cloud.scaling))
        failed = list(self.bad.get(url, []))
        if expect.bundle_sha != self.bundle_sha:
            failed.append("expect_bundle_sha")
        return [SmokeCheck("health", True, "200"), *(SmokeCheck(n, False, "bad") for n in failed)]

    @property
    def urls(self) -> list[str]:
        return [c[0] for c in self.calls]


class Env:
    def __init__(self) -> None:
        self.cloud = FakeCloud()
        self.log: list[str] = []
        self.smoke = FakeSmoke(self.cloud, deploy_config().bundle_sha256)
        self.rollout = Rollout(
            cloud=CloudRun(deploy_config(), self.cloud),
            registry=Skopeo(self.cloud),
            images=DockerImages(self.cloud),
            git=GitCLI(self.cloud),
            ci_repo=CI_REPO,
            image_repo=AR_REPO,
            smoke=self.smoke,
            report=self.log.append,
            now=lambda: NOW,
        )


@pytest.fixture
def env() -> Env:
    return Env()


def expectations(commit: str) -> Expectations:
    return frozen_expectations(commit, deploy_config(), GitCLI(FakeCloud()))


def record(revision: str, commit: str, previous: str | None, hours: int = 0) -> DeployRecord:
    return DeployRecord(
        digest=DIGEST,
        commit=commit,
        revision=revision,
        url=URL,
        expectations=expectations(commit),
        previous_revision=previous,
        created_at=NOW + timedelta(hours=hours),
    )


# ---------- deploy ----------


def test_deploy(env: Env) -> None:
    rec = env.rollout.deploy(DIGEST)
    assert rec == record(NEW, COMMIT, OLD)
    assert env.smoke.urls == [tag_url(TAG), URL]
    assert env.smoke.calls[0][2] == {OLD: 100}  # the tag smoke ran before the shift
    assert env.smoke.calls[1][2] == {NEW: 100}
    assert env.cloud.shifts == [NEW]
    assert env.cloud.tags == {}
    order = [
        next(i for i, c in enumerate(env.cloud.commands) if part in " ".join(c))
        for part in ("merge-base", "skopeo copy", "run deploy", "--to-revisions")
    ]
    assert order == sorted(order)


def test_failed_tag_smoke_never_shifts(env: Env) -> None:
    env.smoke.bad = {tag_url(TAG): ["search"]}
    with pytest.raises(SmokeFailed, match="tag URL failed: search"):
        env.rollout.deploy(DIGEST)
    assert env.cloud.shifts == [] and env.cloud.serving == {OLD: 100}
    assert env.cloud.tags == {}  # the bad revision is not left reachable


def test_a_smoke_without_checks_is_a_failure(env: Env) -> None:
    bare = replace(env.rollout, smoke=lambda url, expect: [])
    with pytest.raises(SmokeFailed, match="no checks ran"):
        bare.deploy(DIGEST)
    assert env.cloud.shifts == []


def test_failed_public_smoke_reverts(env: Env) -> None:
    env.smoke.bad = {URL: ["ask_stream"]}
    with pytest.raises(SmokeFailed, match="public URL failed: ask_stream"):
        env.rollout.deploy(DIGEST)
    assert env.cloud.shifts == [NEW, OLD] and env.cloud.serving == {OLD: 100}
    assert env.cloud.tags == {}
    assert any(line.startswith(f"reverted: {OLD}") for line in env.log)


def test_any_error_after_the_shift_reverts(env: Env) -> None:
    def interrupted(url: str, expect: Expectations) -> list[SmokeCheck]:
        if url == URL:
            raise KeyboardInterrupt
        return [SmokeCheck("health", True, "200")]

    with pytest.raises(KeyboardInterrupt):
        replace(env.rollout, smoke=interrupted).deploy(DIGEST)
    assert env.cloud.serving == {OLD: 100}


def test_failed_shift_command_reverts(env: Env) -> None:
    env.cloud.fail = {f"--to-revisions={NEW}": 1}
    with pytest.raises(CommandError, match="broke"):
        env.rollout.deploy(DIGEST)
    assert env.cloud.shifts == [NEW, OLD] and env.cloud.serving == {OLD: 100}


def test_failed_revert_says_so(env: Env) -> None:
    env.smoke.bad = {URL: ["search"]}
    env.cloud.fail = {f"--to-revisions={OLD}": 1}
    with pytest.raises(RolloutError, match="REVERT FAILED"):
        env.rollout.deploy(DIGEST)


def test_refused_image_is_not_copied(env: Env) -> None:
    env.cloud.fail = {"merge-base": 1}  # exit 1: not an ancestor
    with pytest.raises(RolloutError, match="verify-image failed"):
        env.rollout.deploy(DIGEST)
    assert not env.cloud.texts("skopeo") and not env.cloud.texts("run deploy")
    with pytest.raises(ValueError, match="sha256"):
        env.rollout.deploy("sha-1234567")


def test_changed_copy_is_not_deployed(env: Env) -> None:
    env.cloud.copied = b"{}"
    with pytest.raises(CommandError, match="has digest"):
        env.rollout.deploy(DIGEST)
    assert not env.cloud.texts("run deploy")


def test_revision_may_report_the_index_or_its_own_image(env: Env) -> None:
    env.cloud.new_digest = CHILD
    assert env.rollout.deploy(DIGEST).digest == DIGEST


@pytest.mark.parametrize("digest", ["sha256:" + "9" * 64, ATTESTATION])
def test_revision_with_another_image_gets_no_traffic(env: Env, digest: str) -> None:
    env.cloud.new_digest = digest
    with pytest.raises(RolloutError, match="neither"):
        env.rollout.deploy(DIGEST)
    assert env.smoke.calls == [] and env.cloud.shifts == [] and env.cloud.tags == {}


def test_split_traffic_is_refused(env: Env) -> None:
    env.cloud.serving = {OLD: 50, "other": 50}
    with pytest.raises(RolloutError, match="one revision with 100%"):
        env.rollout.deploy(DIGEST)


def test_deploy_without_a_new_revision_or_tag_url(env: Env) -> None:
    env.cloud.new_revision = OLD
    with pytest.raises(RolloutError, match="no new revision"):
        env.rollout.deploy(DIGEST)
    with pytest.raises(RolloutError, match="no URL for the tag"):
        env.rollout._tagged("gone", env.rollout.cloud.describe(), DIGEST)


def test_tag_cleanup_failure_is_a_warning(env: Env) -> None:
    env.cloud.fail = {"--remove-tags": 1}
    assert env.rollout.deploy(DIGEST).revision == NEW
    assert any("WARNING: could not remove the tag" in line for line in env.log)


# ---------- paused ----------


def test_paused_service_is_refused(env: Env) -> None:
    env.cloud.scaling = "0"
    for action in (
        lambda: env.rollout.deploy(DIGEST),
        lambda: env.rollout.drill(DIGEST),
        lambda: env.rollout.rollback(history()),
    ):
        with pytest.raises(RolloutError, match="paused"):
            action()
    assert len(env.cloud.commands) == len(env.cloud.texts("services describe"))  # only reads


def test_resume_only_after_the_tag_smoke(env: Env) -> None:
    env.cloud.scaling = "0"
    env.rollout.deploy(DIGEST, resume=True)
    assert [c[3] for c in env.smoke.calls] == ["0", "auto"]
    assert env.cloud.serving == {NEW: 100} and env.cloud.scaling == "auto"


@pytest.mark.parametrize("bad", [tag_url(TAG), URL])
def test_failed_resume_stays_paused(env: Env, bad: str) -> None:
    env.cloud.scaling = "0"
    env.smoke.bad = {bad: ["search"]}
    with pytest.raises(SmokeFailed):
        env.rollout.deploy(DIGEST, resume=True)
    assert env.cloud.scaling == "0" and env.cloud.serving == {OLD: 100}
    assert bool(env.cloud.texts("--scaling=auto")) == (bad == URL)


def test_pause_removes_every_tag(env: Env) -> None:
    env.cloud.tags = {"a": OLD, "b": NEW}
    pause(env.rollout.cloud, env.log.append)
    assert env.cloud.scaling == "0" and env.cloud.tags == {}
    pause(env.rollout.cloud, env.log.append)  # again: nothing left to clear
    assert len(env.cloud.texts("--clear-tags")) == 1


def test_pause_that_does_not_take_is_an_error(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CloudRun, "scale_to_zero", lambda self: None)
    with pytest.raises(RolloutError, match="not fully paused"):
        pause(env.rollout.cloud, env.log.append)


# ---------- drill ----------


def test_drill_passes_when_only_the_bundle_check_fails(env: Env) -> None:
    env.rollout.drill(DIGEST)
    assert env.smoke.urls == [tag_url("drill-1234567")]
    assert env.cloud.shifts == [] and env.cloud.serving == {OLD: 100} and env.cloud.tags == {}


@pytest.mark.parametrize("also", [["search"], ["ready_wait"]])
def test_drill_fails_when_something_else_fails_too(env: Env, also: list[str]) -> None:
    env.smoke.bad = {tag_url("drill-1234567"): also}
    with pytest.raises(RolloutError, match="drill failed"):
        env.rollout.drill(DIGEST)
    assert env.cloud.shifts == []


def test_drill_fails_when_nothing_fails(env: Env) -> None:
    blind = replace(env.rollout, smoke=lambda url, expect: [SmokeCheck("health", True, "200")])
    with pytest.raises(RolloutError, match="failed: nothing"):
        blind.drill(DIGEST)


def test_drill_fails_when_the_traffic_moved(env: Env) -> None:
    def moves(url: str, expect: Expectations) -> list[SmokeCheck]:
        env.cloud.serving = {NEW: 100}
        return [SmokeCheck("expect_bundle_sha", False, "bad")]

    with pytest.raises(RolloutError, match="the traffic is"):
        replace(env.rollout, smoke=moves).drill(DIGEST)


# ---------- rollback ----------


def history() -> list[DeployRecord]:
    """NEW replaced OLD, which has its own record (given out of order)."""
    return [record(NEW, COMMIT, OLD, 1), record(OLD, OLD_COMMIT, None, -5)]


@pytest.fixture
def deployed(env: Env) -> Env:
    env.cloud.serving = {NEW: 100}
    env.cloud.running[NEW] = DIGEST
    return env


def test_rollback(deployed: Env) -> None:
    rec = deployed.rollout.rollback(history())
    assert rec == record(OLD, OLD_COMMIT, NEW)
    tag = tag_url("rollback-7654321")
    assert deployed.smoke.urls == [tag, URL]
    assert all(c[1] == expectations(OLD_COMMIT) for c in deployed.smoke.calls)  # its own values
    assert deployed.cloud.serving == {OLD: 100} and deployed.cloud.tags == {}
    assert not deployed.cloud.texts("imagetools")  # verify-image is skipped
    assert not deployed.cloud.texts("run deploy")


@pytest.mark.parametrize(("bad", "shifts"), [("tag", []), ("public", [OLD, NEW])])
def test_rollback_smoke_failures(deployed: Env, bad: str, shifts: list[str]) -> None:
    url = URL if bad == "public" else tag_url("rollback-7654321")
    deployed.smoke.bad = {url: ["search"]}
    with pytest.raises(SmokeFailed):
        deployed.rollout.rollback(history())
    assert deployed.cloud.shifts == shifts and deployed.cloud.serving == {NEW: 100}


def test_rollback_to_another_release_is_refused(deployed: Env) -> None:
    deployed.cloud.releases["origin/main"] = release_json("r2")
    with pytest.raises(RolloutError, match="release r1, main's production release is r2"):
        deployed.rollout.rollback(history())
    assert deployed.cloud.texts("git fetch")
    assert deployed.cloud.shifts == [] and not deployed.cloud.texts("--update-tags")


def test_rollback_needs_a_target(deployed: Env) -> None:
    for records, message in (
        ([], "no deploy record to roll back from"),
        ([record(NEW, COMMIT, None)], "no previous revision"),
        ([record(NEW, COMMIT, OLD)], f"no deploy record of {OLD}"),
    ):
        with pytest.raises(RolloutError, match=message):
            deployed.rollout.rollback(records)
    assert deployed.cloud.commands == []


def test_rollback_with_stale_records_is_refused(env: Env) -> None:
    with pytest.raises(RolloutError, match=f"{OLD} is serving, but the newest record"):
        env.rollout.rollback(history())


def test_rollback_tag_on_another_revision(deployed: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    def wrong(self: CloudRun, tag: str, revision: str) -> None:
        deployed.cloud.tags[tag] = NEW

    monkeypatch.setattr(CloudRun, "add_tag", wrong)
    with pytest.raises(RolloutError, match="is on"):
        deployed.rollout.rollback(history())


def test_record_files(tmp_path: Path) -> None:
    newest, oldest = history()
    assert read_records(tmp_path / "none") == []
    path = write_record(tmp_path / "records", newest)
    write_record(tmp_path / "records", oldest)
    assert read_records(tmp_path / "records") == [oldest, newest]
    with pytest.raises(FileExistsError):
        write_record(tmp_path / "records", newest)
    path.write_text("{")
    with pytest.raises(DeployRecordError, match=path.name):
        read_records(tmp_path / "records")


# ---------- the smoke test of a URL ----------


def settings(**kw: Any) -> Settings:
    return Settings(_env_file=None, **kw)  # type: ignore[call-arg]


def test_smoke_url_that_never_gets_ready() -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(503))
    checks = smoke_url(
        settings(), URL, expectations(COMMIT), no_llm=True, ready_timeout=0.01, transport=transport
    )
    assert [(c.name, c.passed) for c in checks] == [("ready_wait", False)]
    assert "status 503" in checks[0].reason


def test_smoke_url_hides_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[Any] = []

    def leaky(s: Settings, url: str, no_llm: bool, **kw: Any) -> list[SmokeCheck]:
        return [SmokeCheck("search", False, f"Illegal header value b'{KEY}\\n'")]

    monkeypatch.setattr(rollout, "wait_ready", lambda c, t, **kw: waits.append((t, kw)) or 0.0)
    monkeypatch.setattr(rollout, "run_smoke", leaky)
    args: dict[str, Any] = {"no_llm": False, "ready_timeout": 9}
    [check] = smoke_url(settings(serve_api_key=f"{KEY}\n"), URL, expectations(COMMIT), **args)
    assert KEY not in check.reason and "***" in check.reason
    assert waits == [(9, {"expect_revision": COMMIT})]
    assert KEY in smoke_url(settings(), URL, expectations(COMMIT), **args)[0].reason  # no key set


# ---------- the CLI ----------


class Cli:
    def __init__(self, records: Path) -> None:
        self.cloud = FakeCloud()
        self.records = records
        self.smokes: list[tuple[str, bool, float]] = []
        self.failed: list[str] = []

    def smoke(
        self, s: Settings, url: str, expect: Expectations, *, no_llm: bool, ready_timeout: float
    ) -> list[SmokeCheck]:
        self.smokes.append((url, no_llm, ready_timeout))
        failed = [*self.failed]
        if expect.bundle_sha != deploy_config().bundle_sha256:
            failed.append("expect_bundle_sha")
        return [SmokeCheck("health", True, "200"), *(SmokeCheck(n, False, "bad") for n in failed)]

    def __call__(self, *args: str) -> Any:
        return CliRunner().invoke(app, ["deploy", *args])


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Cli]:
    fake = Cli(tmp_path / "records")
    monkeypatch.setattr(verify, "run_command", fake.cloud)
    monkeypatch.setattr(rollout, "smoke_url", fake.smoke)
    example = Path(__file__).parents[1] / "configs" / "deploy.example.json"
    for name, value in {
        "DEPLOY_CI_IMAGE_REPO": CI_REPO,
        "DEPLOY_IMAGE_REPO": AR_REPO,
        "DEPLOY_CONFIG_FILE": str(example),
        "DEPLOY_RECORDS_DIR": str(fake.records),
        "SERVE_API_KEY": KEY,
        "QDRANT_API_KEY": "qdrant-hunter2",
        "LLM_API_KEY": "llm-hunter2",
    }.items():
        monkeypatch.setenv(f"PAPERPILOT_{name}", value)
    get_settings.cache_clear()
    yield fake
    get_settings.cache_clear()


def test_cli_rollout_then_rollback(cli: Cli) -> None:
    write_record(cli.records, record(OLD, OLD_COMMIT, None, -5).model_copy(
        update={"created_at": datetime(2020, 1, 1, tzinfo=UTC)}
    ))  # fmt: skip
    result = cli("rollout", DIGEST, "--ready-timeout", "30")
    assert result.exit_code == 0, result.output
    assert cli.smokes == [(tag_url(TAG), False, 30), (URL, False, 30)]
    newest = read_records(cli.records)[-1]
    assert (newest.revision, newest.previous_revision) == (NEW, OLD)
    back = cli("rollback")
    assert back.exit_code == 0, back.output
    assert read_records(cli.records)[-1].revision == OLD
    assert cli.cloud.serving == {OLD: 100}
    # no secret value in any argument list, in the output or in a record
    texts = [result.output, back.output, json.dumps(cli.cloud.commands)]
    texts += [p.read_text() for p in cli.records.iterdir()]
    assert not any("hunter2" in t for t in texts)


def test_cli_rollout_failure_writes_no_record(cli: Cli) -> None:
    cli.failed = ["search"]
    result = cli("rollout", DIGEST)
    assert result.exit_code == 1
    assert "FAIL search: bad" in result.output and "rollout failed" in result.output
    assert not cli.records.exists() and cli.cloud.shifts == []


def test_cli_without_a_key_skips_the_answer(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_SERVE_API_KEY", "")
    get_settings.cache_clear()
    result = cli("rollout", DIGEST)
    assert result.exit_code == 0 and "skip the streamed answer" in result.output
    assert all(no_llm for _, no_llm, _ in cli.smokes)


def test_cli_drill(cli: Cli) -> None:
    result = cli("rollout", DIGEST, "--drill")
    assert result.exit_code == 0, result.output
    assert "drill passed" in result.output and not cli.records.exists()
    assert cli("rollout", DIGEST, "--drill", "--resume").exit_code == 2


def test_cli_pause_and_resume(cli: Cli) -> None:
    assert cli("pause").exit_code == 0
    assert cli.cloud.scaling == "0"
    refused = cli("rollout", DIGEST)
    assert refused.exit_code == 1 and "paused" in refused.output
    assert cli("rollout", DIGEST, "--resume").exit_code == 0
    assert cli.cloud.scaling == "auto"


def test_cli_needs_the_image_repo(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_DEPLOY_IMAGE_REPO", "")
    get_settings.cache_clear()
    result = cli("rollout", DIGEST)
    assert result.exit_code == 1 and "PAPERPILOT_DEPLOY_IMAGE_REPO" in result.output
    assert cli.cloud.commands == []


def test_cli_smoke_reads_only_the_record(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_DEPLOY_CONFIG_FILE", "/nowhere.json")
    get_settings.cache_clear()
    path = write_record(cli.records, record(NEW, COMMIT, OLD))
    result = cli("smoke", "--record", str(path), "--no-llm", "--ready-timeout", "60")
    assert result.exit_code == 0, result.output
    assert cli.smokes == [(URL, True, 60)] and cli.cloud.commands == []
    cli.failed = ["search"]
    assert cli("smoke", "--record", str(path)).exit_code == 1
    missing = cli("smoke", "--record", str(path.with_name("none.json")))
    assert missing.exit_code == 1 and "cannot read" in missing.output


# ---------- the record bucket and the smoke marker ----------


@pytest.fixture
def bucket(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> Cli:
    """The CLI with a bucket that holds the record of the serving revision; nothing is local."""
    monkeypatch.setenv("PAPERPILOT_DEPLOY_RECORDS_URI", BUCKET)
    get_settings.cache_clear()
    old = _in_2020(record(OLD, OLD_COMMIT, None))
    cli.cloud.bucket = {"old.json": dumps_deploy_record(old).encode()}
    return cli


def _in_2020(rec: DeployRecord) -> DeployRecord:
    return rec.model_copy(update={"created_at": datetime(2020, 1, 1, tzinfo=UTC)})


def forget_local_records(cli: Cli) -> None:
    """The next workflow run starts on a new machine."""
    for path in cli.records.glob("*.json"):
        path.unlink()


def test_bucket_carries_the_history_between_runs(bucket: Cli) -> None:
    result = bucket("rollout", DIGEST)
    assert result.exit_code == 0, result.output
    assert len(bucket.cloud.bucket) == 2
    forget_local_records(bucket)
    back = bucket("rollback")
    assert back.exit_code == 0, back.output
    assert len(bucket.cloud.bucket) == 3 and bucket.cloud.serving == {OLD: 100}
    assert "hunter2" not in json.dumps(bucket.cloud.commands)
    assert not any(b"hunter2" in content for content in bucket.cloud.bucket.values())


def test_first_deploy_finds_an_empty_bucket(bucket: Cli) -> None:
    bucket.cloud.bucket = {}
    assert bucket("rollout", DIGEST).exit_code == 0
    assert len(bucket.cloud.bucket) == 1


def test_unreadable_bucket_stops_before_any_change(bucket: Cli) -> None:
    for args in (("rollout", DIGEST), ("rollback",)):
        bucket.cloud.fail = {"storage rsync": 1}
        assert bucket(*args).exit_code == 1
    assert bucket.cloud.texts("gcloud run") == []


def test_failed_upload_says_the_deploy_is_live(bucket: Cli) -> None:
    bucket.cloud.fail = {"storage cp": 1}
    result = bucket("rollout", DIGEST)
    assert result.exit_code == 1
    assert f"{NEW} IS LIVE" in result.output and '"deploy-record-v1"' in result.output
    assert bucket.cloud.serving == {NEW: 100}


def test_drill_does_not_touch_the_bucket(bucket: Cli) -> None:
    assert bucket("rollout", DIGEST, "--drill").exit_code == 0
    assert bucket.cloud.texts("gcloud storage") == []


def test_marker_follows_pause_and_resume(bucket: Cli, tmp_path: Path) -> None:
    def marker() -> tuple[bool, str]:
        forget_local_records(bucket)
        result = bucket("marker", "--out", str(tmp_path / "marker"))
        assert result.exit_code == 0, result.output
        data = json.loads((tmp_path / "marker" / "marker.json").read_text())
        return data["paused"], read_record(tmp_path / "marker" / "record.json").revision

    assert marker() == (False, OLD)
    assert bucket("pause").exit_code == 0
    assert marker() == (True, OLD)
    assert bucket("rollout", DIGEST, "--resume").exit_code == 0
    assert marker() == (False, NEW)


def test_marker_without_a_record(bucket: Cli, tmp_path: Path) -> None:
    bucket.cloud.bucket = {}
    out = tmp_path / "marker"
    refused = bucket("marker", "--out", str(out))
    assert refused.exit_code == 1 and "no deploy record" in refused.output
    assert bucket("pause").exit_code == 0
    assert bucket("marker", "--out", str(out)).exit_code == 0
    assert [p.name for p in out.iterdir()] == ["marker.json"]


@pytest.mark.parametrize("uri", ["bucket", "gs://bucket/folder", "gs://", "gs://a b", "--help"])
def test_records_uri_is_a_bucket(uri: str) -> None:
    with pytest.raises(ValueError, match="deploy_records_uri"):
        settings(deploy_records_uri=uri)
    assert settings(deploy_records_uri="").deploy_records_uri is None
