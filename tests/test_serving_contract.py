"""The HTTP contract: the OpenAPI schema is snapshotted, so any change to it is deliberate.

After an intended change, regenerate the snapshot and commit it:
    uv run python -c "from paperpilot.serving.app import print_openapi; print_openapi()" \
        > tests/fixtures/openapi_v1.json
"""

import json
from pathlib import Path
from typing import Any

import pytest

from paperpilot.serving.app import openapi_json

SNAPSHOT = Path(__file__).parent / "fixtures" / "openapi_v1.json"
KEYED = {"/v1/papers", "/v1/search", "/v1/ask", "/v1/ask/stream", "/v1/feedback"}


def _schema() -> dict[str, Any]:
    return json.loads(openapi_json())  # type: ignore[no-any-return]


def test_openapi_matches_snapshot() -> None:
    assert openapi_json() == SNAPSHOT.read_text(), (
        "the OpenAPI schema changed; if intended, regenerate tests/fixtures/openapi_v1.json "
        "(see this module's docstring)"
    )


def test_openapi_is_stable() -> None:
    assert openapi_json() == openapi_json()


def test_every_endpoint_is_documented() -> None:
    paths = _schema()["paths"]
    assert {
        ("get", "/health"),
        ("get", "/ready"),
        ("get", "/v1/models"),
        ("get", "/v1/papers"),
        ("post", "/v1/search"),
        ("post", "/v1/ask"),
        ("post", "/v1/ask/stream"),
        ("post", "/v1/feedback"),
    } <= {(method, path) for path, ops in paths.items() for method in ops}


def test_errors_use_error_response() -> None:
    paths = _schema()["paths"]
    for path in KEYED:
        (op,) = paths[path].values()
        responses = op["responses"]
        assert "401" in responses, path
        for status, spec in responses.items():
            if status.startswith(("4", "5")):
                ref = spec["content"]["application/json"]["schema"]["$ref"]
                assert ref.endswith("/ErrorResponse"), (path, status)


def test_api_key_scheme_only_on_keyed_endpoints() -> None:
    schema = _schema()
    assert schema["components"]["securitySchemes"]["APIKeyHeader"]["name"] == "X-API-Key"
    for path, ops in schema["paths"].items():
        for op in ops.values():
            assert ("security" in op) == (path in KEYED), path


def test_stream_is_event_stream() -> None:
    responses = _schema()["paths"]["/v1/ask/stream"]["post"]["responses"]
    assert "text/event-stream" in responses["200"]["content"]


def test_models_report_whether_torch_threads_were_set() -> None:
    props = _schema()["components"]["schemas"]["ModelsResponse"]["properties"]
    assert props["torch_threads_set"] == {
        "default": False,
        "title": "Torch Threads Set",
        "type": "boolean",
    }


def test_models_report_public_search() -> None:
    props = _schema()["components"]["schemas"]["ModelsResponse"]["properties"]
    assert props["public_search"] == {"default": False, "title": "Public Search", "type": "boolean"}


def schema_required() -> list[str]:
    required: list[str] = _schema()["components"]["schemas"]["ModelsResponse"].get("required", [])
    return required


def test_models_report_cpus_and_bundle_sha256() -> None:
    props = _schema()["components"]["schemas"]["ModelsResponse"]["properties"]
    assert props["cpus"]["anyOf"] == [{"type": "integer"}, {"type": "null"}]
    assert props["bundle_sha256"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
    assert "cpus" not in schema_required() and "bundle_sha256" not in schema_required()


def test_openapi_ignores_a_local_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's .env is not read: here it would fail validation (public search without
    a key) if it were."""
    (tmp_path / ".env").write_text("PAPERPILOT_SERVE_PUBLIC_SEARCH=true\n")
    monkeypatch.chdir(tmp_path)
    assert openapi_json() == SNAPSHOT.read_text()


def test_limited_endpoints_document_429() -> None:
    paths = _schema()["paths"]
    for path in ("/v1/search", "/v1/ask", "/v1/ask/stream"):
        (op,) = paths[path].values()
        assert "429" in op["responses"], path
