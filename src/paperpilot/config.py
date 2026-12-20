"""Central configuration. Every value can be overridden with a PAPERPILOT_* env var or .env."""

from datetime import date, timedelta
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
    arxiv_max_papers: int = 2000  # total, including the seed papers
    arxiv_seed_file: Path = Path("configs/seed_papers.txt")  # landmark papers always included
    # Only take papers submitted before this date. None means the 1st of the previous month:
    # ar5iv (our HTML source) lags about a month, and a paper submitted on the last day of a
    # month often gets the next month's arXiv id, which ar5iv hasn't converted yet.
    arxiv_submitted_before: date | None = None
    min_paper_chars: int = 2000  # drop papers whose parsed body is shorter (failed parses)
    metrics_dir: Path = Path("metrics")

    # Chunking (Part 2). Tokens of the embedding model's tokenizer. bge-small reads at most 512;
    # the title and section heading are prefixed at embedding time, so stay well below that.
    chunk_max_tokens: int = 300
    chunk_overlap_tokens: int = 50

    # Retrieval (Parts 2 & 5)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # BGE expects this instruction before short queries (not before the documents).
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embedding_batch_size: int = 64
    # Where Qdrant lives: a folder (embedded, no server needed), ":memory:", or a server URL
    # such as "http://localhost:6333" (Docker, from Part 7).
    qdrant_location: str = "data/index/qdrant"
    qdrant_collection: str = "papers"
    search_candidates: int = 50  # results each retriever (dense, BM25) passes to the fusion
    rrf_k: int = 60  # Reciprocal Rank Fusion constant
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

    @property
    def papers_path(self) -> Path:
        return self.processed_dir / "papers.jsonl"

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"

    @property
    def bm25_dir(self) -> Path:
        return self.data_dir / "index" / "bm25"

    def submitted_before(self) -> date:
        if self.arxiv_submitted_before:
            return self.arxiv_submitted_before
        last_month_end = date.today().replace(day=1) - timedelta(days=1)
        return last_month_end.replace(day=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
