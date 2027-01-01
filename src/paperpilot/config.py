"""Central configuration. Every value can be overridden with a PAPERPILOT_* env var or .env."""

import re
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, SecretStr, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Optional fields where an empty value (`PAPERPILOT_X=` in .env or compose) means "not set".
OPTIONAL_FIELDS = (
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
    "deploy_image_repo",
    "deploy_records_uri",
)

# An HTTP header name (RFC 9110 token characters).
_HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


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

    # Embedder fine-tuning (Part 5)
    models_dir: Path = Path("models")
    # Name of the embedder config. "base" = off-the-shelf bge-small (no fine-tuning).
    retriever: str = "base"
    embedder_hn_margin: float = 0.95
    embedder_hn_max_rank: int = 100
    embedder_hn_skip_neighbours: int = 1
    embedder_hn_answer_max_words: int = 6
    embedder_monitor_queries: int = 300
    # Where `embedder data --dump-negatives N` writes the triples for the blind audit.
    negatives_audit_path: Path = Path("playground/negatives_audit.jsonl")
    # Commit that pre-registered the selection protocol (training/select.py), recorded in
    # metrics/embedder_selection.json. None: `git rev-parse HEAD` at selection time.
    protocol_commit: str | None = None

    # Reranker (Part 6). "none" = no reranking; otherwise the name of a reranker config.
    reranker: str = "none"
    rerank_candidates: int = 50  # candidates the retriever passes to the reranker
    rerank_batch_size: int = 64
    rerank_max_length: int = 512  # max tokens of a (query, chunk) pair
    reranker_negatives: int = 7  # negatives per positive in reranker training groups
    reranker_dev_share: float = 0.1  # share of QASPER-train papers held out for dev
    # Where `reranker data --dump-negatives N` writes the blind (query, passage) audit items.
    reranker_audit_path: Path = Path("playground/reranker_audit.jsonl")

    # Serving (Part 7)
    qdrant_api_key: SecretStr | None = None  # for a hosted Qdrant; None for a local one
    llm_api_base: str | None = None  # OpenAI-compatible base URL for the generator (LiteLLM)
    llm_timeout_s: float = 60.0
    llm_mock_response: str | None = None  # answer every question with this text (no LLM call)
    serve_host: str = "127.0.0.1"
    serve_port: int = 8000
    serve_llm_retries: int = 1
    serve_llm_rpm: int = 0  # requests per minute for the serving LLM client; 0: no limit
    serve_max_concurrent_answers: int = 2
    serve_max_k: int = 10
    serve_answer_cache_size: int = 256
    serve_api_key: SecretStr | None = None  # None: the API does not ask for a key
    serve_cors_origins: list[str] = []
    serve_log_dir: Path | None = Path("data/serving")
    serve_log_queries: bool = True
    serve_strict: bool = True
    serve_expected_embedder_digest: str | None = None
    serve_expected_reranker_digest: str | None = None
    serve_bundle_dir: Path = Path("build/serving")
    # Where `serve fetch` downloads the private bundle from: a path, file:// or https URL.
    serve_bundle_url: str | None = None
    # Release file (Part 8) naming the promoted configs; empty (None) ignores releases.
    release_file: Path | None = Path("configs/release.json")
    # Threads for torch in the serving process; None keeps torch's default.
    serve_torch_threads: int | None = Field(default=None, ge=1)

    # Cloud deploy (Part 9).
    # Where request and feedback log lines go: "file" (JSONL files in serve_log_dir) or "stdout"
    # (one JSON line each; serve_log_dir is then not used, e.g. on Cloud Run).
    serve_log_sink: Literal["file", "stdout"] = "file"
    # True: POST /v1/search works without the API key (unkeyed callers get k capped at
    # serve_max_k and the search limits below); a wrong key is still a 401. The answer, paper
    # and feedback endpoints always need the key when serve_api_key is set. Requires
    # serve_api_key (without a key every endpoint would be open, not just search).
    serve_public_search: bool = False
    # In-memory limits (serving/ratelimit.py, one instance); 0: no limit. Search limits apply to
    # unkeyed callers only; a limited request gets 429 `rate_limited` with Retry-After.
    serve_search_per_client_minute: int = Field(default=0, ge=0)
    serve_search_per_client_day: int = Field(default=0, ge=0)
    serve_search_global_per_minute: int = Field(default=0, ge=0)
    serve_search_global_per_day: int = Field(default=0, ge=0)
    # Answers (/v1/ask, /v1/ask/stream) per client per hour (keyed `bench-` requests are exempt);
    # 0: no limit. 429 `rate_limited`.
    serve_answers_per_client_hour: int = Field(default=0, ge=0)
    # Answers per UTC day for the whole service, bench included; 0: no limit. 429
    # `answer_budget_exhausted`. Resets when the instance restarts.
    serve_answer_budget_per_day: int = Field(default=0, ge=0)
    # Header holding the client IP for the limits (e.g. X-Forwarded-For: its last entry); "":
    # the socket peer. Never logged. Stored stripped and lower-cased; must be a valid header name.
    serve_client_ip_header: str = ""
    # The image repository CI's publish job pushes to and tags `sha-<short>` in
    # (.github/workflows/ci.yml: ghcr.io/<owner, lower-cased>/paperpilot-api). `deploy
    # verify-image` resolves the tag in THIS repository, whatever repository the image to deploy
    # was given in (a digest names the same content in every registry).
    deploy_ci_image_repo: str = "ghcr.io/spgohil09/paperpilot-api"
    # The Artifact Registry repository `deploy rollout` copies the image to and Cloud Run pulls
    # from: <region>-docker.pkg.dev/<project>/<repository>/<image>. None: no rollout.
    deploy_image_repo: str | None = None
    deploy_config_file: Path = Path("configs/deploy.json")  # schema deploy-v1 (deploy/config.py)
    deploy_records_dir: Path = Path("data/deploy/records")  # one JSON DeployRecord per deploy
    # The private bucket (gs://<bucket>, used for nothing else) that keeps every deploy record:
    # read before a rollout or rollback, added to after it. None: the local directory only.
    deploy_records_uri: str | None = Field(
        default=None, pattern=r"^gs://[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]$"
    )

    # Generation (Part 4) - LiteLLM model string, so providers are swappable.
    # Default: local Ollama. Hosted alternative: "groq/llama-3.3-70b-versatile" (free tier).
    llm_model: str = "ollama_chat/qwen2.5:7b"
    llm_api_key: SecretStr | None = None
    llm_num_ctx: int = 8192  # Ollama context window (tokens) for generation
    rag_max_tokens: int = 300  # max tokens in a generated answer
    rag_search_mode: Literal["dense", "bm25", "hybrid"] = "dense"
    rag_prompt_version: str = "rag-v1"  # a key of paperpilot.rag.prompt.PROMPTS
    rag_dir: Path = Path("data/rag")
    # Correctness judge prompt for `eval answers`: a key of evaluation.answers.CORRECT_PROMPTS.
    # Runs with another version than correct-v2 go to their own run dir (`...-correct-v1`).
    judge_correct_version: str = "correct-v2"
    # Faithfulness judge prompt: a key of evaluation.answers.FAITHFUL_PROMPTS. Runs with another
    # version than faithful-v2 go to their own run dir (`...-faithful-v1`).
    judge_faithful_version: str = "faithful-v2"

    # Evaluation (Part 3)
    qasper_splits: list[str] = ["test", "dev"]
    # LiteLLM model strings. The generator default is a hosted_vllm string answered by the Colab
    # notebook (notebooks/colab_generate.ipynb); the judge default runs locally with Ollama
    # (`ollama pull llama3.1:8b`, then `paperpilot eval synth --live`). For local pilots of the
    # generator override it, e.g. PAPERPILOT_QA_MODEL=ollama/qwen2.5:7b.
    qa_model: str = "hosted_vllm/Qwen/Qwen2.5-14B-Instruct-AWQ"  # question generator
    # Judge: another model family than qa_model (Llama 3.1 8B, 4-bit), run locally with Ollama
    # (judge-v1 ran on Colab as hosted_vllm/hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4).
    judge_model: str = "ollama_chat/llama3.1:8b"
    # Key of the judge's provider for `--live` runs (the generator uses llm_api_key). None: no key.
    judge_api_key: SecretStr | None = None
    llm_rpm: int = 30  # requests per minute for the LiteLLM client
    eval_seed: int = 13
    eval_split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15)  # train, val, test
    synth_passages_per_paper: dict[str, int] = {"train": 5, "val": 3, "test": 4}
    # Tune against QASPER: metrics/eval_dataset.json splits.<split>.overlap_p50.qasper (overlap of
    # the question with its positive chunks), not eval_synth.json's overlap with the passage.
    synth_max_overlap: float = 0.7
    synth_min_evidence_words: int = 6  # shorter synthetic evidence is too vague to map to chunks
    # `eval synth` (cache only) fails when more than this share of the LLM requests (generator +
    # judge) has no usable answer (not run yet, or errored on Colab); below it, it only warns.
    synth_max_missing_rate: float = 0.005
    label_min_coverage: float = 0.6
    label_fallback_coverage: float = 0.3
    label_max_chunks_per_evidence: int = 3  # evidence matching more chunks is ambiguous: dropped

    # MLOps
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    device: str = "auto"  # auto | cuda | mps | cpu

    @field_validator(*OPTIONAL_FIELDS, mode="before")
    @classmethod
    def _empty_is_unset(cls, value: Any) -> Any:
        """An empty (or blank) string is None, so `PAPERPILOT_X=` behaves as unset."""
        if isinstance(value, str | SecretStr):
            text = value.get_secret_value() if isinstance(value, SecretStr) else value
            if not text.strip():
                return None
        return value

    @field_validator(
        "serve_log_dir",
        "serve_log_sink",
        "serve_public_search",
        "serve_search_per_client_minute",
        "serve_search_per_client_day",
        "serve_search_global_per_minute",
        "serve_search_global_per_day",
        "serve_answers_per_client_hour",
        "serve_answer_budget_per_day",
        mode="before",
    )
    @classmethod
    def _empty_is_default(cls, value: Any, info: ValidationInfo) -> Any:
        """An empty `PAPERPILOT_X=` (e.g. a compose pass-through) keeps the field's default."""
        if isinstance(value, str) and not value.strip():
            assert info.field_name is not None
            return cls.model_fields[info.field_name].default
        return value

    @field_validator("serve_client_ip_header")
    @classmethod
    def _header_name(cls, value: str) -> str:
        """Stripped and lower-cased; "" or a valid HTTP header name (a name that is not, e.g.
        non-latin-1, would fail every request when the header is looked up)."""
        value = value.strip().lower()
        if value and not _HEADER_NAME.fullmatch(value):
            raise ValueError(f"not a valid HTTP header name: {value!r}")
        return value

    @field_validator("deploy_ci_image_repo", "deploy_image_repo")
    @classmethod
    def _image_repo(cls, value: str | None) -> str | None:
        """A docker repository reference without tag or digest (see `deploy.verify`)."""
        from paperpilot.deploy.verify import check_repo

        return None if value is None else check_repo(value.strip())

    @model_validator(mode="after")
    def _public_search_needs_a_key(self) -> Self:
        """serve_public_search without serve_api_key would leave every endpoint open, not just
        search: refuse it."""
        if self.serve_public_search and self.serve_api_key is None:
            raise ValueError("serve_public_search=true needs serve_api_key to be set")
        return self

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

    @property
    def train_dir(self) -> Path:
        return self.data_dir / "train" / "embedder"

    @property
    def reranker_models_dir(self) -> Path:
        return self.models_dir / "reranker"

    @property
    def reranker_train_dir(self) -> Path:
        return self.data_dir / "train" / "reranker"

    @property
    def rerank_dir(self) -> Path:
        return self.data_dir / "rerank"

    @property
    def index_runs_dir(self) -> Path:
        return self.data_dir / "index_runs"

    @property
    def external_dir(self) -> Path:
        return self.data_dir / "external"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    @property
    def qasper_ids_path(self) -> Path:
        """arXiv ids of the QASPER papers, written by `eval qasper-download`; ingest adds them."""
        return self.external_dir / "qasper" / "paper_ids.txt"

    def submitted_before(self) -> date:
        if self.arxiv_submitted_before:
            return self.arxiv_submitted_before
        last_month_end = date.today().replace(day=1) - timedelta(days=1)
        return last_month_end.replace(day=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
