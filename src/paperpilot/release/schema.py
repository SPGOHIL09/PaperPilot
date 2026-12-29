"""The release manifest `configs/release.json` (Part 8): schema, load and dump.

Protocol: docs/parts/08-promotion-ci.md. The manifest is the source of truth for what runs in
production: append-only releases, a `production` pointer to one of them, and a list of events
(promotions and rollbacks). MLflow is a view of it, never the other way round. `production` must
be where the events lead, starting from the lowest-numbered release (`ReleaseFile._history`).

The dump is deterministic (field order of the models, insertion order of `releases`, 2-space
indent, trailing newline), so load -> dump is byte-stable and the file diffs cleanly in git.
"""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SCHEMA_VERSION = "release-v1"
BASELINE_RETRIEVER = "base"  # the only component a baseline release may name
RELEASE_ID = re.compile(r"^r[0-9]+$")
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class ReleaseError(RuntimeError):
    """The release manifest is missing, is not JSON, or breaks the schema."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class RegistryRef(_Frozen):
    """An MLflow registered model version (a view of the release, rebuilt by `sync-registry`)."""

    model: str = Field(min_length=1)
    version: int = Field(ge=1)


class ComponentRef(_Frozen):
    """A retriever or reranker: its config name and the digest of its weights."""

    name: str = Field(min_length=1)
    model_digest: str = Field(min_length=1)  # a HF model id for stock weights, else a sha256
    registry: RegistryRef | None = None


class GateRef(_Frozen):
    """Why the release is allowed: `baseline` (no evidence) or a `pass` of the Part 8 gate."""

    verdict: Literal["baseline", "pass"]
    protocol_commit: str | None = None
    evidence: dict[str, str] = Field(default_factory=dict)  # path -> sha256 of the file


class Release(_Frozen):
    retriever: ComponentRef
    reranker: ComponentRef | None = None  # None: no reranking ("none")
    evaluated_with: dict[str, object] | None = None
    gate: GateRef
    created_at: str | None = None
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _gate_rules(self) -> "Release":
        gate = self.gate
        if gate.verdict == "baseline":
            if gate.evidence:
                raise ValueError("a baseline release carries no evidence")
            if self.retriever.name != BASELINE_RETRIEVER or self.reranker is not None:
                raise ValueError(
                    f"a baseline release names only the {BASELINE_RETRIEVER!r} retriever "
                    "and no reranker"
                )
        else:
            if not gate.protocol_commit:
                raise ValueError("a pass verdict needs the protocol commit")
            if not gate.evidence:
                raise ValueError("a pass verdict needs at least one evidence file")
        for path, digest in gate.evidence.items():
            if not SHA256_HEX.match(digest):
                raise ValueError(f"evidence {path!r}: {digest!r} is not a sha256 hex digest")
        return self


class Event(_Frozen):
    at: str = Field(min_length=1)
    action: Literal["promote", "rollback"]
    from_id: str = Field(alias="from")
    to: str
    reason: str = Field(min_length=1)


class ReleaseFile(_Frozen):
    schema_: Literal["release-v1"] = Field(alias="schema")
    production: str
    releases: dict[str, Release]
    events: list[Event] = Field(default_factory=list)

    @model_validator(mode="after")
    def _references(self) -> "ReleaseFile":
        bad = [rid for rid in self.releases if not RELEASE_ID.match(rid)]
        if bad:
            raise ValueError(f"release ids must match {RELEASE_ID.pattern}: {bad}")
        if self.production not in self.releases:
            raise ValueError(f"production {self.production!r} is not a release")
        for i, event in enumerate(self.events):
            if event.to not in self.releases:
                raise ValueError(f"event {i}: target {event.to!r} is not a release")
        self._history()
        return self

    def first_release(self) -> str:
        """The lowest-numbered release (r1 in practice): the first production, before any event.
        By number, not by position, so a reordered file is still judged (E5 reports order)."""
        return min(self.releases, key=lambda rid: int(rid[1:]))

    def _history(self) -> None:
        """`production` follows from the events: the first event starts at the first release,
        each event starts where the previous one ended, and production is where the last one
        ended (the first release when there are none)."""
        current = self.first_release()
        for i, event in enumerate(self.events):
            if event.from_id != current:
                raise ValueError(
                    f"event {i}: from {event.from_id!r}, but production was {current!r} "
                    "(the first release, then each event's target)"
                )
            current = event.to
        if self.production != current:
            raise ValueError(
                f"production {self.production!r} is not where the events lead ({current!r})"
            )


def load_release_file(path: Path) -> ReleaseFile:
    """Read and validate the manifest; any problem is a `ReleaseError` naming the file."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError as e:
        raise ReleaseError(f"release manifest not found: {path}") from e
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ReleaseError(f"release manifest {path} is not valid JSON: {e}") from e
    try:
        return ReleaseFile.model_validate(data)
    except ValidationError as e:
        raise ReleaseError(f"release manifest {path} is invalid:\n{e}") from e


def dumps_release_file(rf: ReleaseFile) -> str:
    data = rf.model_dump(mode="json", by_alias=True)
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def atomic_write_text(path: Path, text: str) -> None:
    """Write `text` to a temporary file in `path`'s folder, then `os.replace` it onto `path`:
    an interruption leaves either the old file or the new one, never half of it. The mode of
    an existing file is kept (else 0644)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def dump_release_file(rf: ReleaseFile, path: Path) -> None:
    """Write the manifest deterministically (see the module docstring), atomically."""
    atomic_write_text(path, dumps_release_file(rf))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()
