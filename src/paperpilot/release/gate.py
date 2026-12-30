"""The release gate (Part 8): recompute the verdict of a release from the committed evidence.

Protocol: docs/parts/08-promotion-ci.md. `evaluate` returns a `GateResult`; its JSON (`gate-v1`,
sorted keys, no timestamps) is deterministic, so CI reruns the gate and fails on any byte of
difference from the committed file (`metrics/release/<id>/gate.json`, and
`metrics/release_gate.json` for the production release). `evaluate_all` does it for every
release of the manifest and every pre-registered proposal.

- A **baseline** release (r1) carries no evidence: only E1 (schema) and E5 (append-only) are
  checked; verdict `baseline`.
- A **proposal** (a pre-registered id in `rules.PROPOSALS`, not yet in the manifest) and a
  **pass** release are judged on every rule. A blocking rule failing -> `fail`; else a blocking
  rule without evidence -> `incomplete`; else `pass`. T0 is report-only.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from paperpilot.release import evidence as ev
from paperpilot.release import rules
from paperpilot.release.rules import Chain, Check, Component, Doc, Target
from paperpilot.release.schema import (
    Release,
    ReleaseError,
    ReleaseFile,
    atomic_write_text,
    load_release_file,
)

SCHEMA = "gate-v1"
KNOWN_BEFORE_PROTOCOL = ("M1", "M2")
GATE_FILE = "metrics/release_gate.json"  # the production release's gate
Verdict = Literal["baseline", "pass", "fail", "incomplete"]
UNPINNED_NOTE = "retriever weights are not pinned: its id is compared without '@unpinned'"


class GateError(RuntimeError):
    """The gate cannot run: an unknown release id, a manifest other than configs/release.json,
    or a base that cannot be read."""


@dataclass(frozen=True)
class GateResult:
    release: str
    protocol_commit: str | None
    components: dict[str, Any]
    checks: tuple[Check, ...]
    verdict: Verdict
    evidence: dict[str, str] = field(default_factory=dict)  # path -> sha256 of every file read
    production: str | None = None  # not in the JSON: where `outputs` writes

    @property
    def failed(self) -> list[str]:
        return sorted(c.id for c in self.checks if c.status == "fail")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "release": self.release,
            "protocol_commit": self.protocol_commit,
            "components": self.components,
            "checks": [c.to_dict() for c in sorted(self.checks, key=lambda c: c.id)],
            "verdict": self.verdict,
            "failed": self.failed,
            "known_before_protocol": list(KNOWN_BEFORE_PROTOCOL),
            "evidence": dict(sorted(self.evidence.items())),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    def outputs(self) -> list[str]:
        """Repo-relative files this result is written to (empty if the manifest is invalid)."""
        if self.production is None:
            return []
        paths = [ev.gate_path(self.release)]
        return [*paths, GATE_FILE] if self.release == self.production else paths

    def summary_markdown(self) -> str:
        """For $GITHUB_STEP_SUMMARY."""
        lines = [
            f"### Release gate: {self.release} -> **{self.verdict}**",
            "",
            f"Protocol commit: `{self.protocol_commit}`",
            "",
            "| rule | blind | blocking | status | detail |",
            "|---|---|---|---|---|",
        ]
        for c in sorted(self.checks, key=lambda c: c.id):
            detail = c.detail.replace("|", "\\|")
            lines.append(
                f"| {c.id} | {'yes' if c.blind else 'no'} | {'yes' if c.blocking else 'no'} "
                f"| {c.status} | {detail} |"
            )
        if self.failed:
            lines += ["", f"Failed: {', '.join(self.failed)}"]
        return "\n".join(lines) + "\n"


def _components(target: Target) -> dict[str, Any]:
    def ref(c: Component | None) -> dict[str, str] | None:
        return None if c is None else {"name": c.name, "model_digest": c.digest}

    return {"retriever": ref(target.retriever), "reranker": ref(target.reranker)}


def _target(rid: str, rel: Release) -> Target:
    reranker = rel.reranker
    return Target(
        rid,
        Component(rel.retriever.name, rel.retriever.model_digest),
        Component(reranker.name, reranker.model_digest) if reranker else None,
    )


def _proposal_target(rid: str, rf: ReleaseFile, selection: Doc) -> Target:
    """A pre-registered proposal: the reranker digest comes from its Part 6 selection entry,
    the retriever digest from release A when the retriever is the same."""
    proposal = rules.PROPOSALS[rid]
    a = rf.releases.get(proposal.compare_with)
    same = a is not None and a.retriever.name == proposal.retriever
    retriever = Component(proposal.retriever, a.retriever.model_digest if a and same else "")
    digest = rules.get(selection.data, "rerankers", proposal.reranker, "model_digest")
    return Target(rid, retriever, Component(proposal.reranker, str(digest or "")))


def _reference(rid: str, rf: ReleaseFile) -> Target | None:
    proposal = rules.PROPOSALS.get(rid)
    if proposal is None or proposal.compare_with not in rf.releases:
        return None
    return _target(proposal.compare_with, rf.releases[proposal.compare_with])


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _unpinned(value: Any) -> str | None:
    text = _str(value)
    return text.removesuffix(rules.UNPINNED) if text else None


def _served(target: Target, parity: Doc, bench: Doc) -> list[tuple[str, Any]]:
    """(label, served block) for D1 and each D2 run without errors."""
    check = rules.parity_check(parity.data, rules.d1_reference(target))
    served: list[tuple[str, Any]] = [("D1", rules.get(check, "served"))]
    runs = rules.get(bench.data, "back_to_back")
    if not isinstance(runs, list):
        return [*served, ("D2", None)]
    for i, run in enumerate(runs, start=1):
        if rules.bench_errors(run) == 0:
            served.append((f"D2 run {i}", rules.bench_served(run)))
    return served


def _chains(target: Target, docs: dict[str, Doc], paths: ev.EvidencePaths) -> list[Chain]:
    """E2: the reranker digest, the retriever id and the chunks digest across the evidence."""
    comp = target.reranker
    assert comp is not None
    selection, final, cmp = (
        docs[ev.RERANKER_SELECTION],
        docs[ev.RERANKER_FINAL_TEST],
        docs[paths.confirm],
    )
    served = _served(target, docs[paths.parity], docs[paths.bench])
    run_b, run_a = rules.get(cmp.data, "runs", "b"), rules.get(cmp.data, "runs", "a")
    reranker = Chain(
        "reranker",
        comp.digest,
        (
            ("release", comp.digest),
            ("selection", _str(rules.get(selection.data, "rerankers", comp.name, "model_digest"))),
            ("final test", _str(rules.get(final.data, "rerankers", comp.name, "model_digest"))),
            ("confirm B", _str(rules.get(run_b, "reranker_digest"))),
            *((label, _str(rules.get(s, "digests", "reranker"))) for label, s in served),
        ),
    )
    retriever = Chain(
        "retriever",
        target.retriever.digest,
        (
            ("release", target.retriever.digest),
            *((label, _unpinned(rules.get(s, "digests", "embedder"))) for label, s in served),
        ),
    )
    chunks = Chain(
        "chunks",
        None,
        (
            ("confirm A", _str(rules.get(run_a, "chunks_digest"))),
            ("confirm B", _str(rules.get(run_b, "chunks_digest"))),
            *((label, _str(rules.get(s, "digests", "chunks"))) for label, s in served),
        ),
    )
    return [reranker, retriever, chunks]


def _component_checks(target: Target, docs: dict[str, Doc], paths: ev.EvidencePaths) -> list[Check]:
    """M1, M2 and E2 for the non-baseline component (the reranker in Part 8)."""
    comp = target.reranker
    if target.retriever.name != rules.BASE_RETRIEVER or comp is None:
        detail = "only a base retriever with a Part 6 reranker is supported by this gate"
        return [rules.make_check(r, "missing", detail) for r in ("M1", "M2", "E2")]
    return [
        rules.check_m1(comp, docs[ev.RERANKER_SELECTION]),
        rules.check_m2(comp, docs[ev.RERANKER_FINAL_TEST]),
        rules.check_e2(_chains(target, docs, paths), UNPINNED_NOTE),
    ]


def _verdict(checks: list[Check]) -> Verdict:
    blocking = [c for c in checks if c.blocking]
    if any(c.status == "fail" for c in blocking):
        return "fail"
    if any(c.status == "missing" for c in blocking):
        return "incomplete"
    return "pass"


def _base(
    git: ev.GitRunner, base_release: Path | None, base_ref: str | None
) -> tuple[str | None, ev.BaseState]:
    """(base manifest text, None if the base has none; and how the base was found).

    Without `base_ref`, the base is the first of `ev.BASE_REFS` that resolves; when that is HEAD
    itself (main after a merge), it is HEAD's first parent (what CI uses on a push). An explicit
    `base_ref` that resolves to HEAD stays "head" (E5 missing)."""
    if base_release is not None:
        if not base_release.is_file():
            raise GateError(f"base release file not found: {base_release}")
        return base_release.read_text(encoding="utf-8"), "found"
    head = git.resolve("HEAD")
    if base_ref is not None:
        commit = git.resolve(base_ref)
        if commit is None:
            raise GateError(f"base ref {base_ref!r} does not resolve to a commit")
    else:
        commit = next((c for r in ev.BASE_REFS if (c := git.resolve(r)) is not None), None)
        if commit is None:
            return None, "none"
        if commit == head:
            commit = git.resolve("HEAD^1") or commit  # no parent: stays HEAD ("head")
    if commit == head:
        return None, "head"
    return git.show(commit, ev.RELEASE_FILE), "found"


def _check_release_file(release_file: Path, repo_root: Path) -> None:
    if release_file.resolve() != (repo_root / ev.RELEASE_FILE).resolve():
        raise GateError(f"the gate reads only {repo_root / ev.RELEASE_FILE}, not {release_file}")


def _gate_one(
    rf: ReleaseFile,
    rid: str,
    repo_root: Path,
    git: ev.GitRunner,
    protocol: str,
    e5: Check,
) -> GateResult:
    e1 = ev.check_e1(True, "the manifest matches release-v1 and production names a release")
    release = rf.releases.get(rid)
    if release is not None and release.gate.verdict == "baseline":
        checks = [e1, e5]
        verdict: Verdict = "baseline" if _verdict(checks) == "pass" else _verdict(checks)
        components = _components(_target(rid, release))
        return GateResult(rid, protocol, components, tuple(checks), verdict, {}, rf.production)

    paths = ev.evidence_paths(rid)
    docs = {p: ev.read_doc(repo_root, p) for p in (*ev.FROZEN, *paths.all)}
    proposal = rules.PROPOSALS.get(rid)
    if release is not None:
        target = _target(rid, release)
        recorded: dict[str, str] | None = dict(release.gate.evidence)
        recorded_protocol = release.gate.protocol_commit
        release_problems = rules.proposal_problems(proposal, target, release.evaluated_with)
    else:
        target = _proposal_target(rid, rf, docs[ev.RERANKER_SELECTION])
        recorded, recorded_protocol, release_problems = None, None, []
    cmp = docs[paths.confirm]
    lock = repo_root / ev.DVC_LOCK
    checks = [
        e1,
        e5,
        *_component_checks(target, docs, paths),
        rules.check_r0(target, _reference(rid, rf), cmp, release_problems),
        rules.check_r1(cmp),
        rules.check_r2(cmp),
        rules.check_t0(docs[paths.threads]),
        rules.check_d1(target, docs[paths.parity]),
        rules.check_d2(target, docs[paths.bench]),
        ev.check_e3(git, protocol, [docs[p] for p in paths.all], recorded_protocol),
        ev.check_e4(recorded, list(docs.values())),
        ev.check_e6(git, protocol, lock.read_text(encoding="utf-8") if lock.is_file() else None),
    ]
    read = {d.path: d.sha256 for d in docs.values() if d.sha256 is not None}
    return GateResult(
        rid, protocol, _components(target), tuple(checks), _verdict(checks), read, rf.production
    )


def _load(release_file: Path, label: str) -> ReleaseFile | GateResult:
    try:
        return load_release_file(release_file)
    except ReleaseError as e:
        return GateResult(label, None, {}, (ev.check_e1(False, str(e)),), "fail")


def evaluate(
    release_file: Path,
    release_id: str | None,
    repo_root: Path,
    git: ev.GitRunner,
    base_release: Path | None = None,
    base_ref: str | None = None,
) -> GateResult:
    """Gate `release_id` (None: the production release) of `release_file`, which must be the
    repository's configs/release.json. `release_id` is a release of the manifest or a
    pre-registered proposal (`rules.PROPOSALS`)."""
    _check_release_file(release_file, repo_root)
    rf = _load(release_file, release_id or "?")
    if isinstance(rf, GateResult):
        return rf
    return evaluate_manifest(rf, release_id, repo_root, git, base_release, base_ref)


def evaluate_manifest(
    rf: ReleaseFile,
    release_id: str | None,
    repo_root: Path,
    git: ev.GitRunner,
    base_release: Path | None = None,
    base_ref: str | None = None,
) -> GateResult:
    """`evaluate` on a manifest that is valid and not (yet) on disk: what `evaluate` returns
    once `rf` is written to configs/release.json (promote / rollback gate before writing)."""
    rid = release_id or rf.production
    if rid not in rf.releases and rid not in rules.PROPOSALS:
        raise GateError(f"{rid!r} is neither a release of {ev.RELEASE_FILE} nor a proposal")
    protocol = ev.protocol_commit(git)
    e5 = ev.check_e5(rf, *_base(git, base_release, base_ref))
    return _gate_one(rf, rid, repo_root, git, protocol, e5)


def evaluate_all(
    release_file: Path,
    repo_root: Path,
    git: ev.GitRunner,
    base_release: Path | None = None,
    base_ref: str | None = None,
) -> list[GateResult]:
    """Every release of the manifest, then every proposal not in it (an invalid manifest: one
    E1 failure)."""
    _check_release_file(release_file, repo_root)
    rf = _load(release_file, "?")
    if isinstance(rf, GateResult):
        return [rf]
    protocol = ev.protocol_commit(git)
    e5 = ev.check_e5(rf, *_base(git, base_release, base_ref))
    ids = [*rf.releases, *(p for p in rules.PROPOSALS if p not in rf.releases)]
    return [_gate_one(rf, rid, repo_root, git, protocol, e5) for rid in ids]


def write_outputs(repo_root: Path, result: GateResult, only: str | None = None) -> list[str]:
    """Write `result.to_json()` to its outputs (or only to `only`, one of them), each file
    atomically; return the repo-relative paths written."""
    written = []
    for rel in result.outputs():
        if only is not None and rel != only:
            continue
        atomic_write_text(repo_root / rel, result.to_json())
        written.append(rel)
    return written


def orphan_gate_files(repo_root: Path, results: list[GateResult]) -> list[str]:
    """Gate files under metrics/release/ that belong to no evaluated release or proposal."""
    expected = {p for r in results for p in r.outputs()}
    found = {
        p.relative_to(repo_root).as_posix()
        for pattern in (f"**/{ev.GATE_NAME}", "**/*-gate.json")
        for p in (repo_root / ev.EVIDENCE_DIR).glob(pattern)
    }
    return sorted(found - expected)
