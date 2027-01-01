"""`configs/deploy.json` (schema deploy-v1): the example file and every validator. Offline."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from paperpilot.config import Settings
from paperpilot.deploy.config import (
    DeployConfig,
    DeployConfigError,
    Limits,
    Secrets,
    load_deploy_config,
)

EXAMPLE = Path(__file__).parents[1] / "configs" / "deploy.example.json"
EXAMPLE_DATA: dict[str, Any] = json.loads(EXAMPLE.read_text())
OPAQUE = "a1B2c3D4" * 4  # 32 random-looking characters


@pytest.fixture
def data() -> dict[str, Any]:
    return copy.deepcopy(EXAMPLE_DATA)


def load(tmp_path: Path, data: Any) -> DeployConfig:
    path = tmp_path / "deploy.json"
    path.write_text(json.dumps(data))
    return load_deploy_config(path)


def test_example_file_is_valid() -> None:
    config = load_deploy_config(EXAMPLE)
    assert (config.cpu, config.memory) == (2, "2Gi")
    assert (config.min_instances, config.max_instances) == (0, 1)
    assert config.bundle_delivery == "volume_mount"
    assert "example" in config.bundle_uri  # a template, not a real deployment


def test_names_are_settings_fields() -> None:
    names = {*Limits.model_fields, *Secrets.model_fields, "qdrant_collection", "llm_model"}
    assert names <= set(Settings.model_fields)


def test_decided_values_have_defaults(tmp_path: Path, data: dict[str, Any]) -> None:
    for name in ("memory", "min_instances", "max_instances", "env"):
        del data[name]
    config = load(tmp_path, data)
    assert (config.memory, config.min_instances, config.max_instances) == ("2Gi", 0, 1)


@pytest.mark.parametrize(
    "name",
    [
        "schema",
        "region",
        "service",
        "bundle_uri",
        "bundle_sha256",
        "qdrant_collection",
        "points",
        "chunks_digest",
        "llm_model",
        "cpu",
        "bundle_delivery",
        "limits",
        "secrets",
    ],
)
def test_required_field_missing(tmp_path: Path, data: dict[str, Any], name: str) -> None:
    del data[name]
    with pytest.raises(DeployConfigError, match=rf"(?s)\n{name}\n.*Field required"):
        load(tmp_path, data)


@pytest.mark.parametrize("name", list(Limits.model_fields))
def test_required_limit_missing_or_null(tmp_path: Path, data: dict[str, Any], name: str) -> None:
    data["limits"][name] = None
    with pytest.raises(DeployConfigError, match=rf"limits\.{name}"):
        load(tmp_path, data)
    del data["limits"][name]
    with pytest.raises(DeployConfigError, match=rf"(?s)limits\.{name}\n.*Field required"):
        load(tmp_path, data)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("schema", "deploy-v2"),
        ("region", "--project=x"),
        ("service", "Bad_Name"),
        ("bundle_sha256", "0" * 63),
        ("chunks_digest", "0" * 64 + "\n"),
        ("points", 0),
        ("points", "232670"),
        ("cpu", 3),
        ("memory", "2GB"),
        ("min_instances", 1),
        ("max_instances", 2),
        ("bundle_delivery", "baked_in"),
        ("unknown_field", 1),
    ],
)
def test_bad_value(tmp_path: Path, data: dict[str, Any], name: str, value: Any) -> None:
    data[name] = value
    with pytest.raises(DeployConfigError, match=name):
        load(tmp_path, data)


@pytest.mark.parametrize("value", [-1, True, "60"])
def test_bad_limit(tmp_path: Path, data: dict[str, Any], value: Any) -> None:
    data["limits"]["serve_search_global_per_day"] = value
    with pytest.raises(DeployConfigError, match="serve_search_global_per_day"):
        load(tmp_path, data)


@pytest.mark.parametrize("name", ["PAPERPILOT_RETRIEVER", "PAPERPILOT_RERANKER"])
def test_model_override_is_refused(tmp_path: Path, data: dict[str, Any], name: str) -> None:
    data["env"][name] = "none"
    with pytest.raises(DeployConfigError, match=f"{name} would override the production release"):
        load(tmp_path, data)
    del data["env"][name]
    data["env"][name.lower()] = "none"  # Settings reads env names in any case
    with pytest.raises(DeployConfigError, match="upper-case"):
        load(tmp_path, data)


@pytest.mark.parametrize("name", ["PAPERPILOT_LLM_MODEL", "PAPERPILOT_SERVE_ANSWER_BUDGET_PER_DAY"])
def test_env_must_not_repeat_a_field(tmp_path: Path, data: dict[str, Any], name: str) -> None:
    data["env"][name] = "0"
    with pytest.raises(DeployConfigError, match=f"{name} has its own field"):
        load(tmp_path, data)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PAPERPILOT_SERVE_API_KEY", "hunter2"),
        ("DB_PASSWORD", "hunter2"),
        ("PAPERPILOT_NOTE", "sk-hunter2"),
        ("PAPERPILOT_NOTE", "eyJhbGciOi.hunter2.x"),
        ("PAPERPILOT_NOTE", OPAQUE),
        ("PAPERPILOT_NOTE", "0a" * 32),  # a hex token, not in a ..._DIGEST variable
        ("PAPERPILOT_QDRANT_LOCATION", "https://user:hunter2@host.invalid"),
        ("PAPERPILOT_SERVE_BUNDLE_URL", "https://host.invalid/b.tar?X-Goog-Signature=hunter2"),
    ],
)
def test_plaintext_secret_is_refused_and_not_shown(
    tmp_path: Path, data: dict[str, Any], name: str, value: str
) -> None:
    data["env"][name] = value
    with pytest.raises(DeployConfigError, match=f"{name} looks like a secret") as e:
        load(tmp_path, data)
    assert value not in str(e.value)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PAPERPILOT_RAG_MAX_TOKENS", "300"),
        ("PAPERPILOT_SERVE_EXPECTED_EMBEDDER_DIGEST", "0a" * 32),
        ("PAPERPILOT_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        ("HF_HOME", "/bundle/hf"),
    ],
)
def test_ordinary_env_is_accepted(
    tmp_path: Path, data: dict[str, Any], name: str, value: str
) -> None:
    data["env"][name] = value
    assert load(tmp_path, data).env[name] == value


@pytest.mark.parametrize("version", ["latest", "", "0", "01", "1\n", "v1", 1, None])
def test_unpinned_secret_version_is_refused(
    tmp_path: Path, data: dict[str, Any], version: Any
) -> None:
    data["secrets"]["llm_api_key"]["version"] = version
    with pytest.raises(DeployConfigError, match=r"secrets\.llm_api_key\.version"):
        load(tmp_path, data)


def test_secret_value_field_is_refused_and_not_shown(tmp_path: Path, data: dict[str, Any]) -> None:
    data["secrets"]["llm_api_key"]["value"] = "hunter2"
    with pytest.raises(DeployConfigError, match="value") as e:
        load(tmp_path, data)
    assert "hunter2" not in str(e.value)


@pytest.mark.parametrize(
    ("delivery", "uri", "ok"),
    [
        ("volume_mount", "gs://bucket", True),
        ("volume_mount", "https://host.invalid/b.tar", False),
        ("volume_mount", "gs://", False),
        ("serve_fetch", "https://host.invalid/b.tar", True),
        ("serve_fetch", "gs://bucket/b.tar", False),  # `serve fetch` cannot read gs://
        ("serve_fetch", "https://user:hunter2@host.invalid/b.tar", False),
        ("serve_fetch", "https://host.invalid/b.tar?sig=hunter2", False),
    ],
)
def test_bundle_uri_fits_the_delivery(
    tmp_path: Path, data: dict[str, Any], delivery: str, uri: str, ok: bool
) -> None:
    data |= {"bundle_delivery": delivery, "bundle_uri": uri}
    if ok:
        assert load(tmp_path, data).bundle_uri == uri
        return
    with pytest.raises(DeployConfigError, match="bundle_uri must") as e:
        load(tmp_path, data)
    assert "hunter2" not in str(e.value)


def test_missing_or_unreadable_file(tmp_path: Path) -> None:
    with pytest.raises(DeployConfigError, match="not found"):
        load_deploy_config(tmp_path / "none.json")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(DeployConfigError, match="not valid JSON"):
        load_deploy_config(tmp_path / "bad.json")
    with pytest.raises(DeployConfigError, match="is invalid"):
        load(tmp_path, [])
