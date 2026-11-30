from pathlib import Path

import pytest

from paperpilot.config import Settings


def test_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.raw_dir == Path("data/raw")
    assert s.processed_dir == Path("data/processed")
    assert s.llm_api_key is None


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
