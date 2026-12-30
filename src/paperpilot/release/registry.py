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

Refused before anything is changed: configs/release.json with uncommitted changes, a
metrics/release_gate.json that is not byte-equal to the gate recomputed now for production
(`gate.evaluate`; E5 needs a base, `--base-ref`), and the registry checks above. The alias is
moved with `set_alias` (no delete first) and deleted only where no version should carry it.
Only MLflow's RESOURCE_DOES_NOT_EXIST means "no alias" / "no version"; other errors are raised.

Everything is checked before anything is changed. MLflow is behind `RegistryClient`, so tests
use a fake; `MlflowRegistry` imports mlflow lazily (never at CLI import time).
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from paperpilot.config import Settings
from paperpilot.release import gate as gate_mod
from paperpilot.release.evidence import RELEASE_FILE, GitRunner
from paperpilot.release.gate import GATE_FILE
from paperpilot.release.schema import BASELINE_RETRIEVER, ReleaseFile, load_release_file

ALIAS = "production"
EXPERIMENT = "release"
# role -> registered model (Part 5 training/pipeline.py, Part 6 reranking/pipeline.py)
REGISTERED_MODELS = {"retriever": "paperpilot-embedder", "reranker": "paperpilot-reranker"}
DIGEST_TAG = "model_digest"  # the tag Parts 5 and 6 set on a registered version
NOT_FOUND = "RESOURCE_DOES_NOT_EXIST"  # MlflowException.error_code of a missing alias / version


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


def _check_gate_file(
    release_file: Path,
    rf: ReleaseFile,
    repo_root: Path,
    git: GitRunner,
    base_ref: str | None,
) -> dict[str, Any]:
    """The committed manifest's production gate file, refused unless it is exactly the gate
    recomputed now (so MLflow never mirrors a stale or hand-edited verdict)."""
    if git.changed_since("HEAD", [RELEASE_FILE]):
        raise RegistryError(
            f"{RELEASE_FILE} has uncommitted changes: commit it first (MLflow mirrors a "
            "committed release)"
        )
    gate_path = repo_root / GATE_FILE
    if not gate_path.is_file():
        raise RegistryError(f"{GATE_FILE} not found: run `paperpilot release gate --write`")
    try:
        text = gate_path.read_text(encoding="utf-8")
        gate = json.loads(text)
    except ValueError as e:  # JSONDecodeError, UnicodeDecodeError
        raise RegistryError(f"{GATE_FILE} is not valid JSON ({e}): regenerate it") from None
    if not isinstance(gate, dict):
        raise RegistryError(f"{GATE_FILE} is not a JSON object: regenerate it")
    if gate.get("release") != rf.production:
        raise RegistryError(
            f"{GATE_FILE} is the gate of {gate.get('release')!r}, production is "
            f"{rf.production!r}: regenerate it first"
        )
    if gate.get("verdict") not in ("baseline", "pass"):
        raise RegistryError(f"the gate of {rf.production} is {gate.get('verdict')!r}: refused")
    result = gate_mod.evaluate(release_file, rf.production, repo_root, git, base_ref=base_ref)
    if result.to_json() != text:
        e5 = next((c for c in result.checks if c.id == "E5"), None)
        hint = (
            "; E5 has no base: pass --base-ref" if e5 is not None and e5.status == "missing" else ""
        )
        raise RegistryError(
            f"{GATE_FILE} differs from the gate recomputed for {rf.production} "
            f"({result.verdict}){hint}: refused"
        )
    return dict(gate)


def sync_registry(
    release_file: Path,
    repo_root: Path,
    client: RegistryClient,
    git: GitRunner,
    base_ref: str | None = None,
) -> SyncReport:
    """Mirror the production release of `release_file` onto the registry (see the module
    docstring). `base_ref` is the base for E5 when the gate is recomputed."""
    rf = load_release_file(release_file)
    gate = _check_gate_file(release_file, rf, repo_root, git, base_ref)
    plan = _plan(rf, client)  # every check before any change
    for model in _models(rf):
        current = client.alias_version(model, ALIAS)
        want = plan.desired.get(model)
        if want is not None and current != want:
            client.set_alias(model, ALIAS, want)  # moves the alias: no delete first
            was = f" (was version {current})" if current is not None else ""
            plan.actions.append(f"set {model}@{ALIAS} -> version {want}{was}")
        elif want is None and current is not None:
            client.delete_alias(model, ALIAS)
            plan.actions.append(f"removed {model}@{ALIAS} (was version {current})")
    at = released_at(rf)
    for model, version in sorted(plan.desired.items()):
        client.set_version_tag(model, version, "release_id", rf.production)
        client.set_version_tag(model, version, "released_at", at)
        plan.actions.append(f"tagged {model} version {version} release_id={rf.production}")
    run_id = client.log_run(_run(rf, gate, repo_root, git.resolve("HEAD")))
    return SyncReport(rf.production, tuple(plan.actions), run_id)


class MlflowRegistry:
    """`RegistryClient` on MLflow at `settings.mlflow_tracking_uri` (mlflow imported lazily)."""

    def __init__(self, settings: Settings) -> None:
        import mlflow
        from mlflow.exceptions import MlflowException

        self.settings = settings
        self._error = MlflowException
        self._client = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

    def _not_found(self, exc: Exception) -> bool:
        return getattr(exc, "error_code", None) == NOT_FOUND

    def alias_version(self, model: str, alias: str) -> int | None:
        # The model's alias map, not `get_model_version_by_alias`: MLflow reports a missing
        # alias there as INVALID_PARAMETER_VALUE, which cannot be told from a real error.
        try:
            registered = self._client.get_registered_model(model)
        except self._error as exc:  # only "does not exist" means no alias; the rest is raised
            if self._not_found(exc):
                return None
            raise
        version = (registered.aliases or {}).get(alias)
        return None if version is None else int(version)

    def version_tags(self, model: str, version: int) -> dict[str, str] | None:
        try:
            mv = self._client.get_model_version(model, str(version))
        except self._error as exc:
            if self._not_found(exc):
                return None
            raise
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
