"""Static checks of the container files (Part 7): no Docker needed."""

import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "docker" / "api.Dockerfile"
COMPOSE = ROOT / "compose.yaml"
DOCKERIGNORE = ROOT / ".dockerignore"


def _instructions(text: str) -> list[str]:
    """Dockerfile instructions, with line continuations joined and comments dropped."""
    joined = re.sub(r"\\\n", " ", text)
    lines = (line.strip() for line in joined.splitlines())
    return [line for line in lines if line and not line.startswith("#")]


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    yaml = pytest.importorskip("yaml")
    data: dict[str, Any] = yaml.safe_load(COMPOSE.read_text())
    return data


def test_dockerfile_runs_as_non_root_with_healthcheck() -> None:
    lines = _instructions(DOCKERFILE.read_text())
    users = [line.split()[1] for line in lines if line.startswith("USER ")]
    assert users and users[-1] == "app"
    assert any(line.startswith("HEALTHCHECK ") and "/health" in line for line in lines)
    assert "curl" not in " ".join(line for line in lines if line.startswith("HEALTHCHECK"))
    assert lines[-1].startswith("CMD ") and "serve" in lines[-1] and "api" in lines[-1]
    assert "--uid 10001" in DOCKERFILE.read_text()


def test_dockerfile_copies_no_data_models_or_secrets() -> None:
    copies = [line for line in _instructions(DOCKERFILE.read_text()) if line.startswith("COPY ")]
    assert copies
    for line in copies:
        sources = [s for s in line.split()[1:-1] if not s.startswith("--")]
        for src in sources:
            name = src.rstrip("/").removeprefix("./")
            assert name not in {".", "", "data", "models", "mlruns", "mlflow.db", "build"}, line
            assert not name.startswith((".env", "data/", "models/")), line


def test_dockerfile_uses_cpu_torch_and_bundle_paths() -> None:
    text = DOCKERFILE.read_text()
    assert "download.pytorch.org/whl/cpu" in text
    assert "--locked" in text
    for env in ("PAPERPILOT_MODELS_DIR=/bundle/models", "PAPERPILOT_DATA_DIR=/bundle/data"):
        assert env in text
    assert "HF_HUB_OFFLINE=1" in text
    assert not re.search(r"(API_KEY|SECRET|TOKEN)\w*=\S", text)


def test_dockerignore_excludes_private_and_heavy_paths() -> None:
    entries = {line.strip().strip("/") for line in DOCKERIGNORE.read_text().splitlines()}
    for path in ("data", "models", "mlruns", ".env", "build", "playground"):
        assert path in entries, path


def test_compose_services_are_local_and_locked_down(compose: dict[str, Any]) -> None:
    services = compose["services"]
    assert {"qdrant", "api", "ollama"} <= services.keys()
    assert services["ollama"]["profiles"] == ["ollama"]
    assert re.fullmatch(r"qdrant/qdrant:v\d+\.\d+\.\d+", services["qdrant"]["image"])
    for name in ("qdrant", "api"):
        for port in services[name].get("ports", []):
            assert str(port).startswith("127.0.0.1:"), (name, port)
        assert "healthcheck" in services[name]

    api = services["api"]
    assert api["depends_on"]["qdrant"]["condition"] == "service_healthy"
    assert api["read_only"] is True
    assert api["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in api["security_opt"]
    assert any(v.endswith(":/bundle:ro") for v in api["volumes"])
    assert "/ready" in " ".join(api["healthcheck"]["test"])
    env = api["environment"]
    assert env["PAPERPILOT_QDRANT_LOCATION"] == "http://qdrant:6333"
    for secret in ("PAPERPILOT_SERVE_API_KEY", "PAPERPILOT_LLM_API_KEY"):
        assert env[secret] is None  # passed through from the host, never a default


def test_runtime_image_sets_git_commit() -> None:
    text = DOCKERFILE.read_text()
    runtime = text[text.index("AS runtime") :]
    assert "ARG GIT_COMMIT" in runtime
    assert "GIT_COMMIT=${GIT_COMMIT}" in " ".join(_instructions(runtime))


def test_compose_llm_api_base_default_only_when_unset(compose: dict[str, Any]) -> None:
    base = compose["services"]["api"]["environment"]["PAPERPILOT_LLM_API_BASE"]
    assert base.startswith("${PAPERPILOT_LLM_API_BASE-") and ":-" not in base


def test_compose_documents_seeding_from_a_bundle() -> None:
    header = COMPOSE.read_text().split("\nname:", 1)[0]
    assert "push-index --from /seed/qdrant" in header
    assert "--with-index" in header


def test_dockerignore_excludes_env_variants_and_dvc_local_config() -> None:
    entries = {line.strip() for line in DOCKERIGNORE.read_text().splitlines()}
    assert {".env.*", ".dvc/config.local", "gha-creds-*.json"} <= entries


def test_dockerfile_ships_the_release_where_settings_finds_it() -> None:
    from paperpilot.config import Settings

    lines = _instructions(DOCKERFILE.read_text())
    runtime = lines[next(i for i, line in enumerate(lines) if "AS runtime" in line) :]
    workdir = [line.split()[1] for line in runtime if line.startswith("WORKDIR ")][-1]
    default = Settings.model_fields["release_file"].default
    target = f"{workdir}/{default.as_posix()}"
    assert f"COPY configs/release.json {target}" in runtime
    assert "load_release_file" in DOCKERFILE.read_text()  # build-time release-v1 check
    assert (ROOT / "configs" / "release.json").is_file()


def test_dockerignore_keeps_the_release_file() -> None:
    entries = {line.strip().strip("/") for line in DOCKERIGNORE.read_text().splitlines()}
    assert not entries & {"configs", "configs/release.json", "*.json", "configs/*"}


def test_runtime_image_has_oci_labels() -> None:
    text = DOCKERFILE.read_text()
    runtime = " ".join(_instructions(text[text.index("AS runtime") :]))
    assert "ARG IMAGE_SOURCE=https://github.com/SPGOHIL09/PaperPilot" in runtime
    assert 'org.opencontainers.image.source="${IMAGE_SOURCE}"' in runtime
    assert 'org.opencontainers.image.revision="${GIT_COMMIT}"' in runtime
    assert "org.opencontainers.image.description=" in runtime


def test_compose_image_is_overridable_with_a_local_default(compose: dict[str, Any]) -> None:
    api = compose["services"]["api"]
    assert api["image"] == "${PAPERPILOT_IMAGE:-paperpilot-api:dev}"
    assert api["build"]["dockerfile"] == "docker/api.Dockerfile"
    assert "PAPERPILOT_IMAGE" in COMPOSE.read_text().split("\nname:", 1)[0]


def test_compose_threads_default_is_the_t0_choice_and_release_file_has_none(
    compose: dict[str, Any],
) -> None:
    env = compose["services"]["api"]["environment"]
    # T0 (metrics/release/r2/diag-threads.json) chose 8; a shell variable still overrides it,
    # and an empty one (`-`, not `:-`) keeps torch's default, as .env.example says.
    assert env["PAPERPILOT_SERVE_TORCH_THREADS"] == "${PAPERPILOT_SERVE_TORCH_THREADS-8}"
    assert "PAPERPILOT_RELEASE_FILE" in env and env["PAPERPILOT_RELEASE_FILE"] is None


def test_compose_passes_digests_and_part9_settings_without_defaults(
    compose: dict[str, Any],
) -> None:
    from paperpilot.config import Settings

    env = compose["services"]["api"]["environment"]
    for field in (
        "serve_expected_embedder_digest",
        "serve_expected_reranker_digest",
        "serve_log_sink",
        "serve_public_search",
        "serve_search_per_client_minute",
        "serve_search_per_client_day",
        "serve_search_global_per_minute",
        "serve_search_global_per_day",
        "serve_answers_per_client_hour",
        "serve_answer_budget_per_day",
        "serve_client_ip_header",
    ):
        assert field in Settings.model_fields
        name = f"PAPERPILOT_{field.upper()}"
        assert name in env and env[name] is None, name


def test_ci_docker_job_enforces_c1() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert 'MAX_BYTES: "2000000000"' in ci
    assert 'HEALTH_MAX_S: "15"' in ci
    assert "State.StartedAt" in ci  # measured from the container's start
