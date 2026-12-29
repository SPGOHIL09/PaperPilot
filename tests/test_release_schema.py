import copy
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from paperpilot.release.runtime import EffectiveModels, effective_models, production_release
from paperpilot.release.schema import (
    ReleaseError,
    ReleaseFile,
    dump_release_file,
    dumps_release_file,
    file_sha256,
    load_release_file,
)

REPO = Path(__file__).resolve().parents[1]
SHA = "a" * 64

BASELINE: dict[str, Any] = {
    "retriever": {"name": "base", "model_digest": "BAAI/bge-small-en-v1.5", "registry": None},
    "reranker": None,
    "evaluated_with": None,
    "gate": {"verdict": "baseline", "protocol_commit": None, "evidence": {}},
    "created_at": None,
    "reason": "baseline",
}
PASSED: dict[str, Any] = {
    "retriever": {"name": "base", "model_digest": "BAAI/bge-small-en-v1.5", "registry": None},
    "reranker": {
        "name": "ft-minilm",
        "model_digest": "b" * 64,
        "registry": {"model": "paperpilot-reranker", "version": 1},
    },
    "evaluated_with": {"prompt": "rag-v1", "k": 5},
    "gate": {"verdict": "pass", "protocol_commit": "bf66913", "evidence": {"metrics/x.json": SHA}},
    "created_at": "2026-12-28T00:00:00Z",
    "reason": "ft-minilm reranker",
}


def manifest(**over: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema": "release-v1",
        "production": "r2",
        "releases": {"r1": copy.deepcopy(BASELINE), "r2": copy.deepcopy(PASSED)},
        "events": [
            {
                "at": "2026-12-28T00:00:00Z",
                "action": "promote",
                "from": "r1",
                "to": "r2",
                "reason": "gate passed",
            }
        ],
    }
    data.update(over)
    return data


def test_valid_file_loads_and_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "release.json"
    path.write_text(json.dumps(manifest(), indent=2) + "\n")
    rf = load_release_file(path)
    assert production_release(rf).reranker is not None
    assert rf.events[0].from_id == "r1"
    out = tmp_path / "out.json"
    dump_release_file(rf, out)
    first = out.read_bytes()
    dump_release_file(load_release_file(out), out)
    assert out.read_bytes() == first
    assert first.endswith(b"}\n")
    assert '"from": "r1"' in first.decode()
    assert list(json.loads(first)["releases"]) == ["r1", "r2"]  # insertion order kept


def test_committed_manifest_loads_and_is_canonical() -> None:
    path = REPO / "configs" / "release.json"
    rf = load_release_file(path)
    assert rf.production == "r1"
    rel = production_release(rf)
    assert rel.retriever.name == "base" and rel.reranker is None
    assert dumps_release_file(rf) == path.read_text()


def test_production_must_exist() -> None:
    with pytest.raises(ValidationError, match="production"):
        ReleaseFile.model_validate(manifest(production="r9"))


@pytest.mark.parametrize("rid", ["R1", "r", "release1", "r1a"])
def test_bad_release_ids(rid: str) -> None:
    data = manifest(production="r1", events=[])
    data["releases"][rid] = data["releases"].pop("r2")
    with pytest.raises(ValidationError, match="release ids"):
        ReleaseFile.model_validate(data)


def test_unknown_field_and_schema_rejected() -> None:
    with pytest.raises(ValidationError):
        ReleaseFile.model_validate(manifest(extra=1))
    with pytest.raises(ValidationError):
        ReleaseFile.model_validate(manifest(schema="release-v2"))


def test_baseline_rules() -> None:
    data = manifest()
    data["releases"]["r1"]["gate"]["evidence"] = {"a.json": SHA}
    with pytest.raises(ValidationError, match="no evidence"):
        ReleaseFile.model_validate(data)
    data = manifest()
    data["releases"]["r1"]["reranker"] = PASSED["reranker"]
    with pytest.raises(ValidationError, match="baseline"):
        ReleaseFile.model_validate(data)
    data = manifest()
    data["releases"]["r1"]["retriever"]["name"] = "ft-minilm"
    with pytest.raises(ValidationError, match="baseline"):
        ReleaseFile.model_validate(data)


def test_pass_rules() -> None:
    data = manifest()
    data["releases"]["r2"]["gate"]["protocol_commit"] = None
    with pytest.raises(ValidationError, match="protocol commit"):
        ReleaseFile.model_validate(data)
    data = manifest()
    data["releases"]["r2"]["gate"]["evidence"] = {}
    with pytest.raises(ValidationError, match="evidence"):
        ReleaseFile.model_validate(data)
    data = manifest()
    data["releases"]["r2"]["gate"]["evidence"] = {"a.json": "not-a-sha"}
    with pytest.raises(ValidationError, match="sha256"):
        ReleaseFile.model_validate(data)


def test_event_target_must_exist() -> None:
    data = manifest()
    data["events"][0]["to"] = "r7"
    with pytest.raises(ValidationError, match="target"):
        ReleaseFile.model_validate(data)


def event(frm: str, to: str, action: str = "promote") -> dict[str, Any]:
    return {"at": "t", "action": action, "from": frm, "to": to, "reason": "x"}


def test_production_follows_the_events() -> None:
    back = [event("r1", "r2"), event("r2", "r1", "rollback")]
    assert ReleaseFile.model_validate(manifest(production="r1", events=back)).production == "r1"
    # the first release is the lowest-numbered one, wherever it sits in the file
    reordered = manifest()
    reordered["releases"] = dict(reversed(list(reordered["releases"].items())))
    rf = ReleaseFile.model_validate(reordered)
    assert rf.first_release() == "r1" and list(rf.releases) == ["r2", "r1"]


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"events": []}, "production 'r2' is not where the events lead \\('r1'\\)"),
        ({"production": "r1"}, "production 'r1' is not where the events lead \\('r2'\\)"),
        ({"events": [event("r2", "r2")]}, "event 0: from 'r2', but production was 'r1'"),
        (
            {"events": [event("r1", "r2"), event("r1", "r2")]},
            "event 1: from 'r1', but production was 'r2'",
        ),
    ],
)
def test_production_and_events_must_agree(over: dict[str, Any], needle: str) -> None:
    with pytest.raises(ValidationError, match=needle):
        ReleaseFile.model_validate(manifest(**over))


def test_missing_and_invalid_json(tmp_path: Path) -> None:
    with pytest.raises(ReleaseError, match="not found"):
        load_release_file(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ReleaseError, match="not valid JSON"):
        load_release_file(bad)
    bad.write_text(json.dumps(manifest(production="r9")))
    with pytest.raises(ReleaseError, match="invalid"):
        load_release_file(bad)


def test_file_sha256(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_bytes(b"abc")
    assert file_sha256(path) == ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


# ---------- effective_models precedence ----------


def test_no_release_uses_defaults() -> None:
    assert effective_models(set(), "base", "none", None) == EffectiveModels(
        "base", "none", "default"
    )


def test_release_beats_defaults() -> None:
    rf = ReleaseFile.model_validate(manifest())
    assert effective_models(set(), "base", "none", rf) == EffectiveModels(
        "base", "ft-minilm", "release"
    )


def test_release_without_reranker_maps_to_none() -> None:
    rf = ReleaseFile.model_validate(manifest(production="r1", events=[]))
    assert effective_models(set(), "base", "ms-minilm", rf).reranker == "none"


def test_env_beats_release() -> None:
    rf = ReleaseFile.model_validate(manifest())
    got = effective_models({"reranker", "retriever"}, "ft-bge", "none", rf)
    assert got == EffectiveModels("ft-bge", "none", "env")


def test_partial_env_override_is_mixed() -> None:
    rf = ReleaseFile.model_validate(manifest())
    got = effective_models({"retriever"}, "ft-bge", "none", rf)
    assert got == EffectiveModels("ft-bge", "ft-minilm", "mixed")
