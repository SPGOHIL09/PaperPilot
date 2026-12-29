"""The release gate (Part 8): recompute the verdict of a release from the committed evidence.

Protocol: docs/parts/08-promotion-ci.md. `evaluate` returns a `GateResult`; its JSON (`gate-v1`,
sorted keys, no timestamps) is deterministic, so CI reruns the gate and fails on any byte of
difference from the committed file (`metrics/release/<id>-gate.json`, and
`metrics/release_gate.json` for the production release).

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
from paperpilot.release.rules import Check, Component, Doc, Target
from paperpilot.release.schema import Release, ReleaseError, ReleaseFile, load_release_file

SCHEMA = "gate-v1"
KNOWN_BEFORE_PROTOCOL = ("M1", "M2")
GATE_FILE = "metrics/release_gate.json"  # the production release's gate
Verdict = Literal["baseline", "pass", "fail", "incomplete"]


class GateError(RuntimeError):
    """The gate cannot run: an unknown release id or a missing base manifest file."""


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
        paths = [f"{ev.EVIDENCE_DIR}/{self.release}-gate.json"]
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


def _served_digests(target: Target, parity: Doc, bench: Doc) -> list[tuple[str, str | None]]:
    """(label, reranker digest the service reported) for D1 and each D2 run without errors."""
    check = rules.parity_check(parity.data or {}, rules.d1_reference(target))
    links: list[tuple[str, str | None]] = [
        ("D1", rules.get(check, "served", "digests", "reranker"))
    ]
    runs = rules.get(bench.data, "back_to_back")
    if not isinstance(runs, list):
        return [*links, ("D2", None)]
    for i, run in enumerate(runs, start=1):
        level = rules.get(run, "runs", "search", "levels", rules.D2_CONCURRENCY)
        if rules.get(level, "errors") == 0:
            served = rules.get(run, "runs", "search", "served") or rules.get(run, "served")
            links.append((f"D2 run {i}", rules.get(served, "digests", "reranker")))
    return links


def _component_checks(target: Target, docs: dict[str, Doc]) -> list[Check]:
    """M1, M2 and E2 for the non-baseline component (the reranker in Part 8)."""
    comp = target.reranker
    if target.retriever.name != rules.BASE_RETRIEVER or comp is None:
        detail = "only a base retriever with a Part 6 reranker is supported by this gate"
        return [rules.make_check(r, "missing", detail) for r in ("M1", "M2", "E2")]
    selection, final = docs[ev.RERANKER_SELECTION], docs[ev.RERANKER_FINAL_TEST]
    links = [
        ("release", comp.digest),
        ("selection", rules.get(selection.data, "rerankers", comp.name, "model_digest")),
        ("final test", rules.get(final.data, "rerankers", comp.name, "model_digest")),
        *_served_digests(target, docs[ev.PARITY], docs[ev.BENCH]),
    ]
    return [
        rules.check_m1(comp, selection),
        rules.check_m2(comp, final),
        rules.check_e2(comp, links),
    ]


def _verdict(checks: list[Check]) -> Verdict:
    blocking = [c for c in checks if c.blocking]
    if any(c.status == "fail" for c in blocking):
        return "fail"
    if any(c.status == "missing" for c in blocking):
        return "incomplete"
    return "pass"


def _base(repo_root: Path, git: ev.GitRunner, base_release: Path | None) -> tuple[str | None, bool]:
    """(base manifest text or None if absent there, whether a base was found)."""
    if base_release is not None:
        if not base_release.is_file():
            raise GateError(f"base release file not found: {base_release}")
        return base_release.read_text(encoding="utf-8"), True
    for ref in ev.BASE_REFS:
        if git.rev_exists(ref):
            return git.show(ref, ev.RELEASE_FILE), True
    return None, False


def evaluate(
    release_file: Path,
    release_id: str | None,
    repo_root: Path,
    git: ev.GitRunner,
    base_release: Path | None = None,
) -> GateResult:
    """Gate `release_id` (None: the production release) of `release_file`. `release_id` is a
    release of the manifest or a pre-registered proposal (`rules.PROPOSALS`)."""
    try:
        rf = load_release_file(release_file)
    except ReleaseError as e:
        e1 = ev.check_e1(False, str(e))
        return GateResult(release_id or "?", None, {}, (e1,), "fail")
    rid = release_id or rf.production
    if rid not in rf.releases and rid not in rules.PROPOSALS:
        raise GateError(f"{rid!r} is neither a release of {release_file} nor a proposal")
    protocol = ev.protocol_commit(git)
    e1 = ev.check_e1(True, "the manifest matches release-v1 and production names a release")
    e5 = ev.check_e5(rf, *_base(repo_root, git, base_release))
    release = rf.releases.get(rid)
    if release is not None and release.gate.verdict == "baseline":
        target = _target(rid, release)
        checks = [e1, e5]
        verdict: Verdict = "baseline" if _verdict(checks) == "pass" else _verdict(checks)
        return GateResult(
            rid, protocol, _components(target), tuple(checks), verdict, production=rf.production
        )

    paths = (ev.RERANKER_SELECTION, ev.RERANKER_FINAL_TEST, *ev.PART8_EVIDENCE)
    docs = {p: ev.read_doc(repo_root, p) for p in paths}
    if release is not None:
        target = _target(rid, release)
        recorded: dict[str, str] | None = dict(release.gate.evidence)
        recorded_protocol = release.gate.protocol_commit
    else:
        target = _proposal_target(rid, rf, docs[ev.RERANKER_SELECTION])
        recorded, recorded_protocol = None, None
    cmp = docs[ev.CONFIRM_ANSWERS]
    lock = repo_root / ev.DVC_LOCK
    checks = [
        e1,
        e5,
        *_component_checks(target, docs),
        rules.check_r0(target, _reference(rid, rf), cmp),
        rules.check_r1(cmp),
        rules.check_r2(cmp),
        rules.check_t0(docs[ev.THREADS]),
        rules.check_d1(target, docs[ev.PARITY]),
        rules.check_d2(target, docs[ev.BENCH]),
        ev.check_e3(git, protocol, [docs[p] for p in ev.PART8_EVIDENCE], recorded_protocol),
        ev.check_e4(recorded, list(docs.values())),
        ev.check_e6(git, protocol, lock.read_text(encoding="utf-8") if lock.is_file() else None),
    ]
    read = {d.path: d.sha256 for d in docs.values() if d.sha256 is not None}
    return GateResult(
        rid,
        protocol,
        _components(target),
        tuple(checks),
        _verdict(checks),
        evidence=read,
        production=rf.production,
    )
