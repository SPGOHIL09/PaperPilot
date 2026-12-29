"""`release sync-registry` (Part 8): mirror the production release onto the MLflow registry.

The manifest is the authority; MLflow is a view of it, rebuilt here, never read back into it.

- Each non-baseline component of the production release has a registry ref (Part 6 registered
  version). Its version must exist and carry a `model_digest` tag equal to the release's digest
  (refused otherwise); it gets the alias `production` and the tags `release_id`, `released_at`.
- A baseline component (the `base` retriever, no reranker) has no version: the alias
  `production` is removed from its registered model if present. So is an alias left on a
  version that is no longer production (e.g. after a rollback).
- One MLflow run in experiment `release` records the release (params: id, names, digests;
  metrics: the numeric rule values of metrics/release_gate.json; tags: verdict, protocol
  commit, git commit; artifacts: the gate file and the manifest).

Everything is checked before anything is changed. MLflow is behind `RegistryClient`, so tests
use a fake; `MlflowRegistry` imports mlflow lazily (never at CLI import time).
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from paperpilot.config import Settings
from paperpilot.release.evidence import RELEASE_FILE
from paperpilot.release.gate import GATE_FILE
from paperpilot.release.schema import BASELINE_RETRIEVER, ReleaseFile

ALIAS = "production"
EXPERIMENT = "release"
# role -> registered model (Part 5 training/pipeline.py, Part 6 reranking/pipeline.py)
REGISTERED_MODELS = {"retriever": "paperpilot-embedder", "reranker": "paperpilot-reranker"}
DIGEST_TAG = "model_digest"  # the tag Parts 5 and 6 set on a registered version


class RegistryError(RuntimeError):
    """The registry cannot mirror the release (no ref, no version, digest mismatch)."""


@dataclass(frozen=True)
class ReleaseRun:
    run_name: str
    params: dict[str, str]
    metrics: dict[str, float]
    tags: dict[str, str]
    artifacts: tuple[Path, ...]


class RegistryClient(Protocol):
    def alias_version(self, model: str, alias: str) -> int | None:
        """The version under `model@alias`; None if the model or the alias does not exist."""
        ...

    def version_tags(self, model: str, version: int) -> dict[str, str] | None:
        """The tags of a version; None if it does not exist."""
        ...

    def set_alias(self, model: str, alias: str, version: int) -> None: ...

    def delete_alias(self, model: str, alias: str) -> None: ...

    def set_version_tag(self, model: str, version: int, key: str, value: str) -> None: ...

    def log_run(self, run: ReleaseRun) -> str:
        """Log `run` in experiment `release`; return its run id."""
        ...


@dataclass(frozen=True)
class SyncReport:
    release: str
    actions: tuple[str, ...]
    run_id: str


@dataclass
class _Plan:
    desired: dict[str, int] = field(default_factory=dict)  # model -> version under `production`
    actions: list[str] = field(default_factory=list)


def released_at(rf: ReleaseFile) -> str:
    """When production became production: the last event moving to it, else its created_at."""
    at = next((e.at for e in reversed(rf.events) if e.to == rf.production), None)
    return at or rf.releases[rf.production].created_at or "unknown"


def _plan(rf: ReleaseFile, client: RegistryClient) -> _Plan:
    rel = rf.releases[rf.production]
    plan = _Plan()
    for role, comp in (("retriever", rel.retriever), ("reranker", rel.reranker)):
        if comp is None or (role == "retriever" and comp.name == BASELINE_RETRIEVER):
            continue  # a baseline component: no version, the alias is removed
        ref = comp.registry
        if ref is None:
            raise RegistryError(f"{role} {comp.name} of {rf.production} has no registry ref")
        tags = client.version_tags(ref.model, ref.version)
        if tags is None:
            raise RegistryError(f"{ref.model} version {ref.version} does not exist")
        if tags.get(DIGEST_TAG) != comp.model_digest:
            raise RegistryError(
                f"{ref.model} version {ref.version} has {DIGEST_TAG} {tags.get(DIGEST_TAG)!r}, "
                f"the release has {comp.model_digest!r}: refused"
            )
        plan.desired[ref.model] = ref.version
    return plan


def _models(rf: ReleaseFile) -> list[str]:
    """Every registered model a release can name: the two roles and every registry ref."""
    names = set(REGISTERED_MODELS.values())
    for rel in rf.releases.values():
        names |= {c.registry.model for c in (rel.retriever, rel.reranker) if c and c.registry}
    return sorted(names)


def _rule_metrics(gate: Mapping[str, Any]) -> dict[str, float]:
    """Numeric rule values of the gate JSON as `rule.<id>[.<key>]` (bools and NaN skipped)."""
    out: dict[str, float] = {}

    def add(name: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for k, v in value.items():
                add(f"{name}.{k}", v)
        elif isinstance(value, int | float) and not isinstance(value, bool) and value == value:
            out[name.replace("@", "_at_")] = float(value)

    for check in gate.get("checks") or []:
        add(f"rule.{check.get('id')}", check.get("value"))
    return out


def _run(
    rf: ReleaseFile, gate: Mapping[str, Any], repo_root: Path, commit: str | None
) -> ReleaseRun:
    rid = rf.production
    rel = rf.releases[rid]
    reranker = rel.reranker
    return ReleaseRun(
        run_name=f"sync-{rid}",
        params={
            "release_id": rid,
            "retriever": rel.retriever.name,
            "retriever_digest": rel.retriever.model_digest,
            "reranker": reranker.name if reranker else "none",
            "reranker_digest": reranker.model_digest if reranker else "none",
        },
        metrics=_rule_metrics(gate),
        tags={
            "release_id": rid,
            "verdict": str(gate.get("verdict")),
            "protocol_commit": str(gate.get("protocol_commit")),
            "git_commit": commit or "unknown",
            "released_at": released_at(rf),
        },
        artifacts=(repo_root / GATE_FILE, repo_root / RELEASE_FILE),
    )


def sync_registry(
    rf: ReleaseFile, repo_root: Path, client: RegistryClient, commit: str | None
) -> SyncReport:
    """Mirror `rf.production` onto the registry (see the module docstring)."""
    gate_path = repo_root / GATE_FILE
    if not gate_path.is_file():
        raise RegistryError(f"{GATE_FILE} not found: run `paperpilot release gate --write`")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("release") != rf.production:
        raise RegistryError(
            f"{GATE_FILE} is the gate of {gate.get('release')!r}, production is "
            f"{rf.production!r}: regenerate it first"
        )
    if gate.get("verdict") not in ("baseline", "pass"):
        raise RegistryError(f"the gate of {rf.production} is {gate.get('verdict')!r}: refused")
    plan = _plan(rf, client)  # every check before any change
    for model in _models(rf):
        current = client.alias_version(model, ALIAS)
        want = plan.desired.get(model)
        if current is not None and current != want:
            client.delete_alias(model, ALIAS)
            plan.actions.append(f"removed {model}@{ALIAS} (was version {current})")
        if want is not None and current != want:
            client.set_alias(model, ALIAS, want)
            plan.actions.append(f"set {model}@{ALIAS} -> version {want}")
    at = released_at(rf)
    for model, version in sorted(plan.desired.items()):
        client.set_version_tag(model, version, "release_id", rf.production)
        client.set_version_tag(model, version, "released_at", at)
        plan.actions.append(f"tagged {model} version {version} release_id={rf.production}")
    run_id = client.log_run(_run(rf, gate, repo_root, commit))
    return SyncReport(rf.production, tuple(plan.actions), run_id)


class MlflowRegistry:
    """`RegistryClient` on MLflow at `settings.mlflow_tracking_uri` (mlflow imported lazily)."""

    def __init__(self, settings: Settings) -> None:
        import mlflow
        from mlflow.exceptions import MlflowException

        self.settings = settings
        self._missing = MlflowException
        self._client = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

    def alias_version(self, model: str, alias: str) -> int | None:
        try:
            return int(self._client.get_model_version_by_alias(model, alias).version)
        except self._missing:
            return None

    def version_tags(self, model: str, version: int) -> dict[str, str] | None:
        try:
            mv = self._client.get_model_version(model, str(version))
        except self._missing:
            return None
        return dict(mv.tags or {})

    def set_alias(self, model: str, alias: str, version: int) -> None:
        self._client.set_registered_model_alias(model, alias, str(version))

    def delete_alias(self, model: str, alias: str) -> None:
        self._client.delete_registered_model_alias(model, alias)

    def set_version_tag(self, model: str, version: int, key: str, value: str) -> None:
        self._client.set_model_version_tag(model, str(version), key, value)

    def log_run(self, run: ReleaseRun) -> str:
        from paperpilot.evaluation.pipeline import mlflow_run

        with mlflow_run(self.settings, EXPERIMENT, run.run_name) as mlflow:
            mlflow.log_params(run.params)
            if run.metrics:
                mlflow.log_metrics(run.metrics)
            mlflow.set_tags(run.tags)
            for path in run.artifacts:
                mlflow.log_artifact(str(path))
            return str(mlflow.active_run().info.run_id)
