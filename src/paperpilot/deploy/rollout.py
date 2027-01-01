"""Deploy, drill, rollback and pause of the Cloud Run service (Part 9 protocol, "The deploy
pipeline"; rule Q5).

The one path to traffic is `_go_live`, and it is only reached after the revision passed its smoke
test on its tag URL with the frozen expectations. If the smoke test of the public URL then fails
(or anything else goes wrong after the shift), the previous revision gets its traffic back.

- deploy: verify-image, copy to Artifact Registry, a tagged revision without traffic, tag smoke,
  shift, public smoke.
- drill (Q5b): the same up to the tag smoke, with a deliberately wrong expected bundle sha256. It
  succeeds only if that is the sole failing check and the serving traffic did not change.
- rollback: the same from the tag smoke on, for the `previous_revision` of the newest record,
  against the expectations frozen in that revision's own record. Refused if it would change the
  production release: that is `paperpilot release rollback` plus a deploy.
- pause: scale the service to 0, then remove every tag (a tagged revision still answers at its
  tag URL on a paused service, which is also why a paused service can be smoke-tested before it
  is resumed). The next deploy or rollback needs `resume=True`; if it fails, the service is
  paused again.

The temporary tag is removed on every way out. Failures raise `RolloutError` or `CommandError`.
"""

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime

import httpx

from paperpilot.config import Settings
from paperpilot.deploy.cloudrun import CloudRun, ServiceState, Skopeo
from paperpilot.deploy.record import DeployRecord, frozen_expectations, release_at
from paperpilot.deploy.verify import (
    MAIN_REF,
    REVISION_LABEL,
    SHORT_SHA,
    TAG_PREFIX,
    CommandError,
    Git,
    Images,
    parse_image,
    verify_image,
)
from paperpilot.serving.smoke import (
    SMOKE_PROFILE,
    Expectations,
    SmokeCheck,
    make_client,
    run_smoke,
    wait_ready,
)

READY_TIMEOUT_S = 180.0  # a cold start is a normal case (the wait of protocol rule Q6)
DRILL_CHECK = "expect_bundle_sha"

Smoke = Callable[[str, Expectations], list[SmokeCheck]]
Report = Callable[[str], None]


class RolloutError(RuntimeError):
    """The action was refused or failed; the message says what state the service is in."""


class SmokeFailed(RolloutError):
    def __init__(self, where: str, failed: list[str]) -> None:
        super().__init__(f"the smoke test of the {where} failed: {', '.join(failed)}")
        self.failed = failed


def smoke_url(
    settings: Settings,
    url: str,
    expect: Expectations,
    *,
    no_llm: bool,
    ready_timeout: float = READY_TIMEOUT_S,
    transport: httpx.BaseTransport | None = None,
) -> list[SmokeCheck]:
    """Wait for the API at `url` to be ready with the expected commit, then `run_smoke`. The
    visitor key is `settings.serve_api_key` (from the environment); it is cut out of the reasons,
    since an HTTP library error can quote a malformed header."""
    try:
        with make_client(settings, url, transport, request_ids=SMOKE_PROFILE) as client:
            wait_ready(client, ready_timeout, expect_revision=expect.revision)
    except TimeoutError as e:
        return [SmokeCheck("ready_wait", False, str(e))]
    checks = run_smoke(settings, url, no_llm, expect=expect, transport=transport)
    key = settings.serve_api_key.get_secret_value().strip() if settings.serve_api_key else ""
    return [replace(c, reason=c.reason.replace(key, "***")) if key else c for c in checks]


def report_checks(checks: Sequence[SmokeCheck], report: Report) -> None:
    for c in checks:
        report(f"{'PASS' if c.passed else 'FAIL'} {c.name}" + ("" if c.passed else f": {c.reason}"))


def pause(cloud: CloudRun, report: Report) -> None:
    """Scale the service to 0 and remove all tags; RolloutError unless both are then visible."""
    cloud.scale_to_zero()
    if cloud.describe().tags:
        cloud.clear_tags()
    state = cloud.describe()
    if not state.paused or state.tags:
        raise RolloutError(
            f"the service is not fully paused (scaled to 0: {state.paused}, "
            f"tags left: {sorted(state.tags)})"
        )
    report("paused: scaled to 0, no revision tags")


@dataclass(frozen=True)
class Rollout:
    cloud: CloudRun
    registry: Skopeo
    images: Images
    git: Git
    ci_repo: str  # where CI published the image
    image_repo: str  # the Artifact Registry copy
    smoke: Smoke
    report: Report
    now: Callable[[], datetime] = lambda: datetime.now(UTC)

    # ---------- actions ----------

    def deploy(self, digest: str, *, resume: bool = False) -> DeployRecord:
        before, old = self._start(resume)
        commit, expect = self._verified_copy(digest)
        tag = f"{TAG_PREFIX}{commit[:SHORT_SHA]}"
        with self._temporary_tag(tag):
            revision, url = self._deploy_tagged(digest, tag, before)
            record = self._record(digest, commit, revision, before, expect, old)
            self._require_smoke("tag URL", url, expect)
            self._go_live(record, before, old)
        return record

    def drill(self, digest: str) -> None:
        """Q5b; never shifts traffic and writes no record."""
        before, _ = self._start(resume=False)
        commit, expect = self._verified_copy(digest)
        wrong = "0" * 64 if expect.bundle_sha != "0" * 64 else "f" * 64
        tag = f"drill-{commit[:SHORT_SHA]}"
        failed: list[str] = []
        with self._temporary_tag(tag):
            _, url = self._deploy_tagged(digest, tag, before)
            try:
                self._require_smoke("tag URL", url, replace(expect, bundle_sha=wrong))
            except SmokeFailed as e:
                failed = e.failed
            self._require_serving(self.cloud.describe(), before.serving)
        if failed != [DRILL_CHECK]:
            raise RolloutError(
                f"drill failed: expected only {DRILL_CHECK} to fail, failed: {failed or 'nothing'}"
            )
        self.report(f"drill passed: only {DRILL_CHECK} failed, traffic unchanged {before.serving}")

    def rollback(self, records: Sequence[DeployRecord], *, resume: bool = False) -> DeployRecord:
        newest, target = rollback_target(records)
        before, old = self._start(resume)
        if old != newest.revision:
            raise RolloutError(
                f"refused: {old} is serving, but the newest record is of {newest.revision}"
            )
        self._require_same_release(target.commit)
        tag = f"rollback-{target.commit[:SHORT_SHA]}"
        with self._temporary_tag(tag):
            self.cloud.add_tag(tag, target.revision)
            revision, url = self._tagged(tag, before, target.digest)
            if revision != target.revision:
                raise RolloutError(f"tag {tag} is on {revision}, not on {target.revision}")
            record = self._record(
                target.digest, target.commit, revision, before, target.expectations, old
            )
            self._require_smoke("tag URL", url, target.expectations)
            self._go_live(record, before, old)
        return record

    # ---------- steps ----------

    def _start(self, resume: bool) -> tuple[ServiceState, str]:
        """The state to come back to, and the one revision that serves."""
        state = self.cloud.describe()
        if state.paused and not resume:
            raise RolloutError("refused: the service is paused (resume it explicitly)")
        if list(state.serving.values()) != [100]:
            raise RolloutError(
                f"refused: expected one revision with 100% of the traffic, found {state.serving}"
            )
        [revision] = state.serving
        return state, revision

    def _verified_copy(self, digest: str) -> tuple[str, Expectations]:
        """verify-image, then the copy; the image's commit and its expectations."""
        source = f"{self.ci_repo}@{digest}"
        parse_image(source)
        checks = verify_image(source, ci_repo=self.ci_repo, images=self.images, git=self.git)
        for c in checks:
            self.report(f"{'PASS' if c.passed else 'FAIL'} verify-image {c.name}: {c.reason}")
        if not all(c.passed for c in checks):
            raise RolloutError("refused: verify-image failed")
        commit = self.images.labels(source)[REVISION_LABEL]
        expect = frozen_expectations(commit, self.cloud.config, self.git)
        self.registry.copy(
            self.ci_repo, self.image_repo, digest, f"{TAG_PREFIX}{commit[:SHORT_SHA]}"
        )
        self.report(f"copied to {self.image_repo}, digest unchanged")
        return commit, expect

    def _deploy_tagged(self, digest: str, tag: str, before: ServiceState) -> tuple[str, str]:
        self.cloud.deploy(f"{self.image_repo}@{digest}", tag)
        revision, url = self._tagged(tag, before, digest)
        if revision in before.serving:
            raise RolloutError(f"the deploy made no new revision ({revision} is already serving)")
        return revision, url

    def _tagged(self, tag: str, before: ServiceState, digest: str) -> tuple[str, str]:
        """(revision, URL) of the tag, after checking that the traffic did not move and that the
        revision runs the image `digest`: the index itself, or its own linux/amd64 image."""
        state = self.cloud.describe()
        self._require_serving(state, before.serving)
        target = state.tags.get(tag)
        if target is None or target.url is None:
            raise RolloutError(f"the service reports no URL for the tag {tag}")
        running = self.cloud.revision_digest(target.revision)
        if running != digest and running not in self.registry.children(self.image_repo, digest):
            raise RolloutError(
                f"{target.revision} runs {running}, which is neither {digest} nor an image in it"
            )
        self.report(f"{target.revision} is up without traffic at {target.url} ({running})")
        return target.revision, target.url

    def _record(
        self,
        digest: str,
        commit: str,
        revision: str,
        before: ServiceState,
        expect: Expectations,
        previous: str,
    ) -> DeployRecord:
        """Built before the shift, so that an invalid record cannot fail a live deploy."""
        return DeployRecord(
            digest=digest,
            commit=commit,
            revision=revision,
            url=before.url,
            expectations=expect,
            previous_revision=previous,
            created_at=self.now(),
        )

    def _require_smoke(self, where: str, url: str, expect: Expectations) -> None:
        self.report(f"smoke test of the {where} {url}")
        checks = self.smoke(url, expect)
        report_checks(checks, self.report)
        failed = [c.name for c in checks if not c.passed]
        if failed or not checks:
            raise SmokeFailed(where, failed or ["no checks ran"])

    def _require_serving(self, state: ServiceState, serving: dict[str, int]) -> None:
        if state.serving != serving:
            raise RolloutError(f"the traffic is {state.serving}, expected {serving}")

    def _require_same_release(self, commit: str) -> None:
        self.git.fetch()
        there = release_at(commit, self.git)[1].production
        main = release_at(MAIN_REF, self.git)[1].production
        if there != main:
            raise RolloutError(
                f"refused: the target serves release {there}, main's production release is "
                f"{main}; change the release in git (`paperpilot release rollback`) and deploy"
            )

    def _go_live(self, record: DeployRecord, before: ServiceState, old: str) -> None:
        """Shift, resume if paused, smoke the public URL; on any failure restore `before`."""
        try:
            self.cloud.shift(record.revision)
            if before.paused:
                self.cloud.scale_auto()
            state = self.cloud.describe()
            self._require_serving(state, {record.revision: 100})
            if state.paused:
                raise RolloutError("the service is still paused")
            self.report(f"{record.revision} has 100% of the traffic")
            self._require_smoke("public URL", before.url, record.expectations)
        except BaseException as e:
            self._revert(before, old, e)
            raise

    def _revert(self, before: ServiceState, old: str, cause: BaseException) -> None:
        self.report(f"reverting to {old}: {cause or type(cause).__name__}")
        problems: list[str] = []
        steps = [self.cloud.scale_to_zero] if before.paused else []
        for step in (*steps, lambda: self.cloud.shift(old)):  # try each, whatever the other did
            try:
                step()
            except CommandError as e:
                problems.append(str(e))
        try:
            state = self.cloud.describe()
            self._require_serving(state, before.serving)
            if state.paused != before.paused:
                problems.append(f"paused is {state.paused}, it was {before.paused}")
        except (CommandError, RolloutError) as e:
            problems.append(str(e))
        if problems:
            raise RolloutError(
                f"REVERT FAILED, check the service by hand: {'; '.join(problems)} (after: {cause})"
            ) from cause
        self.report(f"reverted: {old} has 100% of the traffic" + (", paused" * before.paused))

    @contextlib.contextmanager
    def _temporary_tag(self, tag: str) -> Iterator[None]:
        """Remove `tag` on the way out; a failure to is reported and does not hide the outcome."""
        try:
            yield
        finally:
            try:
                if tag in self.cloud.describe().tags:
                    self.cloud.remove_tag(tag)
            except CommandError as e:
                self.report(f"WARNING: could not remove the tag {tag}, remove it by hand: {e}")


def rollback_target(records: Sequence[DeployRecord]) -> tuple[DeployRecord, DeployRecord]:
    """(newest record, newest record of its `previous_revision`)."""
    if not records:
        raise RolloutError("refused: no deploy record to roll back from")
    ordered = sorted(records, key=lambda r: r.created_at)
    newest = ordered[-1]
    if newest.previous_revision is None:
        raise RolloutError(f"refused: {newest.revision} has no previous revision")
    targets = [r for r in ordered if r.revision == newest.previous_revision]
    if not targets:
        raise RolloutError(
            f"refused: no deploy record of {newest.previous_revision}, so nothing says what its "
            "smoke test must see"
        )
    return newest, targets[-1]
