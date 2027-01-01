"""The record of one deploy: what was deployed, and what its smoke test must see.

`frozen_expectations` turns a commit and the deploy config into the `serve smoke --expect-*`
values (rule Q0 of docs/parts/09-cloud-deploy.md). They are frozen into the `DeployRecord` at
deploy time, so a later smoke or a rollback checks that revision against its own values and not
against whatever `main` says by then. A record holds no secret and no secret reference.
"""

import hashlib
import re
from dataclasses import fields
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from paperpilot.deploy.config import DeployConfig
from paperpilot.deploy.verify import REPO_RELEASE_PATH, Git
from paperpilot.release.runtime import NO_RERANKER, production_release
from paperpilot.release.schema import ReleaseError, ReleaseFile
from paperpilot.serving.smoke import Expectations

_COMMIT = re.compile(r"[0-9a-f]{40}")
RevisionName = Annotated[str, StringConstraints(pattern=r"^[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?$")]


class DeployRecordError(RuntimeError):
    """A deploy record is not JSON or breaks the schema."""


class DeployRecord(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, populate_by_name=True, hide_input_in_errors=True
    )

    schema_: Literal["deploy-record-v1"] = Field(default="deploy-record-v1", alias="schema")
    digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")  # of the image
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")  # the image's revision label
    revision: RevisionName  # the Cloud Run revision
    url: str = Field(pattern=r"^https://[A-Za-z0-9.-]+/?$")
    expectations: Expectations
    previous_revision: RevisionName | None  # what a rollback restores; None: first deploy
    created_at: AwareDatetime

    @model_validator(mode="after")
    def _complete(self) -> Self:
        """Every expectation is set (None would silently skip its check) and is about `commit`."""
        missing = [
            f.name for f in fields(Expectations) if getattr(self.expectations, f.name) is None
        ]
        if missing:
            raise ValueError(f"expectations not set: {', '.join(missing)}")
        if self.expectations.revision != self.commit:
            raise ValueError("expectations.revision is not the record's commit")
        return self


def frozen_expectations(commit: str, config: DeployConfig, git: Git) -> Expectations:
    """What `/v1/models` must report for an image built from `commit` (its revision label): the
    release from `git show <commit>:configs/release.json`, the data pins from `config`, no model
    overrides, public search on.

    ValueError for a malformed commit, CommandError if git fails, ReleaseError for a bad file."""
    if not _COMMIT.fullmatch(commit):
        raise ValueError(f"{commit!r} is not a full commit id")
    raw = git.show(commit, REPO_RELEASE_PATH)
    try:
        manifest = ReleaseFile.model_validate_json(raw)
    except ValidationError as e:
        raise ReleaseError(f"{commit}:{REPO_RELEASE_PATH} is invalid:\n{e}") from e
    reranker = production_release(manifest).reranker
    return Expectations(
        revision=commit,
        release=manifest.production,
        release_sha=hashlib.sha256(raw).hexdigest(),
        no_overrides=True,
        reranker=reranker.name if reranker else NO_RERANKER,
        points=config.points,
        chunks_digest=config.chunks_digest,
        bundle_sha=config.bundle_sha256,
        public_search=True,
    )


def dumps_deploy_record(record: DeployRecord) -> str:
    return record.model_dump_json(by_alias=True, indent=2) + "\n"


def loads_deploy_record(text: str | bytes) -> DeployRecord:
    """The record in `text`; DeployRecordError if it is not one."""
    try:
        return DeployRecord.model_validate_json(text)
    except ValidationError as e:
        raise DeployRecordError(f"invalid deploy record:\n{e}") from None
