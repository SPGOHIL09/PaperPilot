import os
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from paperpilot.config import Settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No exported PAPERPILOT_* variable leaks into the settings (they are built without .env)."""
    for name in [n for n in os.environ if n.startswith("PAPERPILOT_")]:
        monkeypatch.delenv(name)


def test_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.raw_dir == Path("data/raw")
    assert s.processed_dir == Path("data/processed")
    assert s.llm_api_key is None


def test_reranker_settings() -> None:
    s = Settings(_env_file=None)
    assert s.reranker == "none"
    assert s.rerank_candidates == 50
    assert s.rerank_batch_size == 64
    assert s.rerank_max_length == 512
    assert s.reranker_negatives == 7
    assert s.reranker_dev_share == pytest.approx(0.1)
    assert s.reranker_models_dir == Path("models/reranker")
    assert s.reranker_train_dir == Path("data/train/reranker")
    assert s.rerank_dir == Path("data/rerank")


def test_serving_settings() -> None:
    s = Settings(_env_file=None)
    assert s.qdrant_api_key is None
    assert s.llm_api_base is None
    assert s.llm_timeout_s == pytest.approx(60.0)
    assert s.llm_mock_response is None
    assert s.serve_host == "127.0.0.1"
    assert s.serve_port == 8000
    assert s.serve_llm_retries == 1
    assert s.serve_llm_rpm == 0
    assert s.serve_max_concurrent_answers == 2
    assert s.serve_max_k == 10
    assert s.serve_answer_cache_size == 256
    assert s.serve_api_key is None
    assert s.serve_cors_origins == []
    assert s.serve_log_dir == Path("data/serving")
    assert s.serve_log_queries is True
    assert s.serve_strict is True
    assert s.serve_expected_embedder_digest is None
    assert s.serve_expected_reranker_digest is None
    assert s.serve_bundle_dir == Path("build/serving")
    assert s.serve_bundle_url is None


def test_release_and_torch_threads_settings() -> None:
    s = Settings(_env_file=None)
    assert s.release_file == Path("configs/release.json")
    assert s.serve_torch_threads is None


def test_release_and_torch_threads_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_RELEASE_FILE", "/rel/release.json")
    monkeypatch.setenv("PAPERPILOT_SERVE_TORCH_THREADS", "4")
    s = Settings(_env_file=None)
    assert s.release_file == Path("/rel/release.json")
    assert s.serve_torch_threads == 4


def test_serve_torch_threads_must_be_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_SERVE_TORCH_THREADS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, serve_torch_threads=0)


def test_serving_secrets_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_SERVE_API_KEY", "serve-secret")
    monkeypatch.setenv("PAPERPILOT_QDRANT_API_KEY", "qdrant-secret")
    s = Settings(_env_file=None)
    assert "serve-secret" not in repr(s)
    assert "qdrant-secret" not in repr(s)


def test_eval_settings() -> None:
    s = Settings(_env_file=None)
    assert s.eval_dir == Path("data/eval")
    assert sum(s.eval_split_ratios) == pytest.approx(1.0)
    assert s.qa_model == "hosted_vllm/Qwen/Qwen2.5-14B-Instruct-AWQ"
    assert s.judge_model == "ollama_chat/llama3.1:8b"
    assert s.qasper_ids_path == Path("data/external/qasper/paper_ids.txt")
    moved = Settings(_env_file=None, data_dir=Path("/tmp/elsewhere"))
    assert moved.qasper_ids_path == Path("/tmp/elsewhere/external/qasper/paper_ids.txt")


def test_pilot_models_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_QA_MODEL", "ollama/qwen2.5:7b")
    assert Settings(_env_file=None).qa_model == "ollama/qwen2.5:7b"


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_TOP_K", "10")
    monkeypatch.setenv("PAPERPILOT_ARXIV_CATEGORIES", '["cs.CV"]')
    monkeypatch.setenv("PAPERPILOT_LLM_API_KEY", "secret")
    s = Settings(_env_file=None)
    assert s.top_k == 10
    assert s.arxiv_categories == ["cs.CV"]
    assert s.llm_api_key is not None
    assert s.llm_api_key.get_secret_value() == "secret"
    assert "secret" not in repr(s)


def test_submitted_before() -> None:
    s = Settings(_env_file=None)
    default = s.submitted_before()
    assert default.day == 1
    assert (date.today() - default).days >= 28  # at least a month back, for ar5iv's lag
    pinned = Settings(_env_file=None, arxiv_submitted_before=date(2025, 6, 1))
    assert pinned.submitted_before() == date(2025, 6, 1)


@pytest.mark.parametrize(
    "field",
    [
        "qdrant_api_key",
        "llm_api_base",
        "llm_api_key",
        "judge_api_key",
        "llm_mock_response",
        "serve_api_key",
        "serve_bundle_url",
        "serve_expected_embedder_digest",
        "serve_expected_reranker_digest",
        "release_file",
        "serve_torch_threads",
    ],
)
@pytest.mark.parametrize("empty", ["", "  "])
def test_empty_env_is_unset(monkeypatch: pytest.MonkeyPatch, field: str, empty: str) -> None:
    monkeypatch.setenv(f"PAPERPILOT_{field.upper()}", empty)
    assert getattr(Settings(_env_file=None), field) is None
    assert getattr(Settings(_env_file=None, **{field: empty}), field) is None


def test_empty_log_dir_keeps_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_SERVE_LOG_DIR", "")
    assert Settings(_env_file=None).serve_log_dir == Path("data/serving")
    monkeypatch.setenv("PAPERPILOT_SERVE_LOG_DIR", "/logs")
    assert Settings(_env_file=None).serve_log_dir == Path("/logs")


def test_part9_serving_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.serve_log_sink == "file"
    assert s.serve_answers_per_client_hour == 0
    assert s.serve_answer_budget_per_day == 0
    assert s.serve_client_ip_header == ""
    assert s.serve_public_search is False
    for field in LIMITS:
        assert getattr(s, field) == 0, field


def test_part9_serving_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_SERVE_LOG_SINK", "stdout")
    monkeypatch.setenv("PAPERPILOT_SERVE_ANSWERS_PER_CLIENT_HOUR", "20")
    monkeypatch.setenv("PAPERPILOT_SERVE_ANSWER_BUDGET_PER_DAY", "500")
    monkeypatch.setenv("PAPERPILOT_SERVE_CLIENT_IP_HEADER", "X-Forwarded-For")
    s = Settings(_env_file=None)
    assert s.serve_log_sink == "stdout"
    assert (s.serve_answers_per_client_hour, s.serve_answer_budget_per_day) == (20, 500)
    assert s.serve_client_ip_header == "x-forwarded-for"  # normalised


def test_part9_limits_and_public_search_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_SERVE_PUBLIC_SEARCH", "true")
    monkeypatch.setenv("PAPERPILOT_SERVE_API_KEY", "k")  # public search needs a key
    for n, field in enumerate(LIMITS, start=1):
        monkeypatch.setenv(f"PAPERPILOT_{field.upper()}", str(n * 10))
    s = Settings(_env_file=None)
    assert s.serve_public_search is True
    assert [getattr(s, f) for f in LIMITS] == [10, 20, 30, 40, 50, 60]


LIMITS = (
    "serve_search_per_client_minute",
    "serve_search_per_client_day",
    "serve_search_global_per_minute",
    "serve_search_global_per_day",
    "serve_answers_per_client_hour",
    "serve_answer_budget_per_day",
)


@pytest.mark.parametrize("field", ["serve_log_sink", "serve_public_search", *LIMITS])
def test_part9_empty_env_keeps_the_default(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    monkeypatch.setenv(f"PAPERPILOT_{field.upper()}", "")
    s = Settings(_env_file=None)
    assert getattr(s, field) == Settings.model_fields[field].default


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("serve_log_sink", "syslog"),
        ("serve_log_sink", "STDOUT"),
        ("serve_answers_per_client_hour", -1),
        ("serve_answer_budget_per_day", -5),
        ("serve_answers_per_client_hour", "many"),
        ("serve_search_per_client_minute", -1),
        ("serve_search_per_client_day", -1),
        ("serve_search_global_per_minute", -1),
        ("serve_search_global_per_day", "lots"),
        ("serve_public_search", "maybe"),
    ],
)
def test_part9_invalid_values_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})


def test_public_search_without_an_api_key_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_SERVE_PUBLIC_SEARCH", "true")
    with pytest.raises(ValidationError, match="serve_api_key"):
        Settings(_env_file=None)
    monkeypatch.setenv("PAPERPILOT_SERVE_API_KEY", "")  # empty is unset
    with pytest.raises(ValidationError, match="serve_api_key"):
        Settings(_env_file=None)
    monkeypatch.setenv("PAPERPILOT_SERVE_API_KEY", "k")
    assert Settings(_env_file=None).serve_public_search is True


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", ""),
        ("   ", ""),
        (" X-Forwarded-For ", "x-forwarded-for"),
        ("CF-Connecting-IP", "cf-connecting-ip"),
    ],
)
def test_client_ip_header_is_normalised(value: str, expected: str) -> None:
    assert Settings(_env_file=None, serve_client_ip_header=value).serve_client_ip_header == expected


@pytest.mark.parametrize("value", ["X-Forwarded For", "X-Förwarded-For", "x:y", "a\nb", "кл"])
def test_invalid_client_ip_header_is_rejected(value: str) -> None:
    with pytest.raises(ValidationError, match="header name"):
        Settings(_env_file=None, serve_client_ip_header=value)


def test_set_values_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPILOT_SERVE_API_KEY", "k")
    monkeypatch.setenv("PAPERPILOT_LLM_API_BASE", "http://host:11434")
    s = Settings(_env_file=None)
    assert s.serve_api_key is not None and s.serve_api_key.get_secret_value() == "k"
    assert s.llm_api_base == "http://host:11434"
