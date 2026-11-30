"""Central configuration. Every value can be overridden with a PAPERPILOT_* env var or .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PAPERPILOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Data (Part 1)
    data_dir: Path = Path("data")
    arxiv_categories: list[str] = ["cs.CL", "cs.LG", "cs.AI"]
    arxiv_max_papers: int = 2000

    # Retrieval (Parts 2 & 5)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "papers"
    top_k: int = 5

    # Generation (Part 4) - LiteLLM model string, so providers are swappable.
    # Default: free Groq tier. Local fallback: "ollama/qwen2.5:7b".
    llm_model: str = "groq/llama-3.3-70b-versatile"
    llm_api_key: SecretStr | None = None

    # MLOps
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    device: str = "auto"  # auto | cuda | mps | cpu

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


@lru_cache
def get_settings() -> Settings:
    return Settings()
