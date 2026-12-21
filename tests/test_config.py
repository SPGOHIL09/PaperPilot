from datetime import date
from pathlib import Path

import pytest

from paperpilot.config import Settings


def test_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.raw_dir == Path("data/raw")
    assert s.processed_dir == Path("data/processed")
    assert s.llm_api_key is None


def test_eval_settings() -> None:
    s = Settings(_env_file=None)
    assert s.eval_dir == Path("data/eval")
    assert sum(s.eval_split_ratios) == pytest.approx(1.0)
    assert s.qa_model == "hosted_vllm/Qwen/Qwen2.5-14B-Instruct-AWQ"
    assert s.judge_model == "hosted_vllm/hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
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
