"""`release promote` and `release rollback` (Part 8): move `production` in configs/release.json.

Protocol: docs/parts/08-promotion-ci.md. Light: no torch, no MLflow.

- `promote` gates a pre-registered proposal (`rules.PROPOSALS`). Only on `pass` does it append
  the release (append-only: an existing id is refused), move `production` to it, append a
  `promote` event, re-gate it as a release of the new manifest (which must still pass, else the
  manifest is restored) and write its gate files (`metrics/release/<id>/gate.json` and
  `metrics/release_gate.json`). On `fail` / `incomplete` it writes only the null-result record
  `metrics/release/<id>/gate.json` and leaves the manifest untouched.
- `rollback` moves `production` to an existing release (the baseline or a recorded pass; not
  re-gated), appends a `rollback` event and rewrites `metrics/release_gate.json` for it.

Timestamps (`created_at`, the event's `at`) are passed in as `now`, so tests are deterministic.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from paperpilot.release import evidence as ev
from paperpilot.release import gate as gate_mod
from paperpilot.release import rules
from paperpilot.release.registry import REGISTERED_MODELS
from paperpilot.release.schema import (
    ComponentRef,
    Event,
    GateRef,
    RegistryRef,
    Release,
    ReleaseFile,
    dumps_release_file,
    load_release_file,
)


class PromoteError(RuntimeError):
    """The promotion or rollback is refused before anything is written."""


@dataclass(frozen=True)
class Outcome:
    """What `promote` / `rollback` did: the gate result behind it and the files written."""

    release: str
    result: gate_mod.GateResult
    changed: bool  # the manifest was changed (production moved)
    written: tuple[str, ...]  # repo-relative files written


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _registry_ref(repo_root: Path, name: str) -> RegistryRef | None:
    """The Part 6 registered version of reranker `name`: `registered_version` of the selection
    file when `name` is its winner (None if it was not registered)."""
    doc = ev.read_doc(repo_root, ev.RERANKER_SELECTION)
    data = doc.data or {}
    version = data.get("registered_version")
    if data.get("winner") != name or not str(version or "").isdigit():
        return None
    return RegistryRef(model=REGISTERED_MODELS["reranker"], version=int(str(version)))


def _component(raw: Any, registry: RegistryRef | None = None) -> ComponentRef:
    return ComponentRef(name=raw["name"], model_digest=raw["model_digest"], registry=registry)


def _new_release(
    repo_root: Path, rid: str, result: gate_mod.GateResult, reason: str, now: str
) -> Release:
    proposal = rules.PROPOSALS[rid]
    reranker = result.components["reranker"]
    return Release(
        retriever=_component(result.components["retriever"]),
        reranker=_component(reranker, _registry_ref(repo_root, reranker["name"])),
        evaluated_with={
            "llm_model": rules.CONFIRM_GENERATOR,
            "prompt_version": rules.CONFIRM_PROMPTS["rag"],
            "k": rules.CONFIRM_K,
            "mode": rules.CONFIRM_MODE,
            "rerank_candidates": proposal.rerank_candidates,
        },
        gate=GateRef(
            verdict="pass",
            protocol_commit=result.protocol_commit,
            evidence=dict(sorted(result.evidence.items())),
        ),
        created_at=now,
        reason=reason,
    )


def _with(rf: ReleaseFile, production: str, event: Event, release: Release | None) -> ReleaseFile:
    releases = dict(rf.releases)
    if release is not None:
        releases[event.to] = release
    return ReleaseFile.model_validate(
        {
            "schema": rf.schema_,
            "production": production,
            "releases": releases,
            "events": [*rf.events, event],
        }
    )


def _commit(
    release_file: Path,
    new: ReleaseFile,
    regate: Callable[[], gate_mod.GateResult],
    accept: Callable[[gate_mod.GateResult], str | None],
) -> gate_mod.GateResult:
    """Write `new`, re-gate it; restore the old manifest on an error or a refusal by `accept`
    (which returns the reason)."""
    old = release_file.read_text(encoding="utf-8")
    release_file.write_text(dumps_release_file(new), encoding="utf-8")
    try:
        result = regate()
        problem = accept(result)
    except BaseException:
        release_file.write_text(old, encoding="utf-8")
        raise
    if problem is not None:
        release_file.write_text(old, encoding="utf-8")
        raise PromoteError(problem)
    return result


def promote(
    release_file: Path,
    release_id: str,
    retriever: str,
    reranker: str,
    reason: str,
    repo_root: Path,
    git: ev.GitRunner,
    base_ref: str | None = None,
    now: str | None = None,
) -> Outcome:
    """Gate proposal `release_id` (`retriever` + `reranker`) and promote it only on `pass`."""
    rf = load_release_file(release_file)
    if release_id in rf.releases:
        raise PromoteError(f"release {release_id!r} already exists: releases are append-only")
    proposal = rules.PROPOSALS.get(release_id)
    if proposal is None:
        raise PromoteError(f"{release_id!r} is not a pre-registered proposal")
    if (retriever, reranker) != (proposal.retriever, proposal.reranker):
        raise PromoteError(
            f"{release_id} is {proposal.retriever} + {proposal.reranker}, "
            f"not {retriever} + {reranker}"
        )
    if not reason.strip():
        raise PromoteError("a reason is required")
    result = gate_mod.evaluate(release_file, release_id, repo_root, git, base_ref=base_ref)
    if result.verdict != "pass":
        written = gate_mod.write_outputs(repo_root, result, only=ev.gate_path(release_id))
        return Outcome(release_id, result, False, tuple(written))

    at = now or utc_now()
    event = Event.model_validate(
        {"at": at, "action": "promote", "from": rf.production, "to": release_id, "reason": reason}
    )
    new = _with(rf, release_id, event, _new_release(repo_root, release_id, result, reason, at))

    def regate() -> gate_mod.GateResult:
        return gate_mod.evaluate(release_file, release_id, repo_root, git, base_ref=base_ref)

    def accept(r: gate_mod.GateResult) -> str | None:
        if r.verdict == "pass":
            return None
        return f"{release_id} as a release re-gates to {r.verdict} ({r.failed}): not promoted"

    final = _commit(release_file, new, regate, accept)
    return Outcome(release_id, final, True, tuple(gate_mod.write_outputs(repo_root, final)))


def rollback(
    release_file: Path,
    to: str,
    reason: str,
    repo_root: Path,
    git: ev.GitRunner,
    base_ref: str | None = None,
    now: str | None = None,
) -> Outcome:
    """Move `production` to release `to` (the baseline or a recorded pass; not re-gated) and
    rewrite metrics/release_gate.json for it."""
    rf = load_release_file(release_file)
    target = rf.releases.get(to)
    if target is None:
        raise PromoteError(f"{to!r} is not a release of {release_file}")
    if to == rf.production:
        raise PromoteError(f"{to} is already production")
    # every release of a valid manifest is the baseline or a recorded pass (GateRef.verdict)
    if not reason.strip():
        raise PromoteError("a reason is required")
    event = Event.model_validate(
        {
            "at": now or utc_now(),
            "action": "rollback",
            "from": rf.production,
            "to": to,
            "reason": reason,
        }
    )
    new = _with(rf, to, event, None)

    def regate() -> gate_mod.GateResult:
        return gate_mod.evaluate(release_file, to, repo_root, git, base_ref=base_ref)

    result = _commit(release_file, new, regate, lambda r: None)
    written = gate_mod.write_outputs(repo_root, result, only=gate_mod.GATE_FILE)
    return Outcome(to, result, True, tuple(written))
