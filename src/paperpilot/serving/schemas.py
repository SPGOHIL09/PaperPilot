"""Request and response bodies of the HTTP API (Part 7).

Secrets never appear in a response: only `*_set` booleans say whether one is configured.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, computed_field

from paperpilot.indexing.search import SearchMode
from paperpilot.rag.schema import Citation

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
ScoreKind = Literal["cosine", "bm25", "rrf", "reranker"]

# The largest k a request may ask for (`ask`, and `search` by a caller without the key under
# serve_public_search, are further capped by serve_max_k).
MAX_K = 50


def arxiv_url(paper_id: str) -> str:
    return f"https://arxiv.org/abs/{paper_id}"


# ---------- requests ----------


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Query
    k: int | None = Field(default=None, ge=1, le=MAX_K)  # None: settings.top_k
    mode: SearchMode | None = None  # None: the service's default mode
    rerank: bool = True  # ignored when no reranker is loaded
    paper_id: str | None = None  # scope the question to one paper (title suffix, no filter)


class AskRequest(SearchRequest):
    """Same fields as `SearchRequest`; `k` is capped at settings.serve_max_k."""


class FeedbackRequest(BaseModel):
    """A thumbs up/down (and an optional comment) on one answer."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)  # the request id of the rated answer
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000)


# ---------- shared parts ----------


class Timings(BaseModel):
    """Milliseconds; None for a step that did not run."""

    retrieve_ms: float
    rerank_ms: float | None = None
    generate_ms: float | None = None
    first_token_ms: float | None = None  # from the start of the request
    total_ms: float


class ModelsUsed(BaseModel):
    """The models behind one response."""

    retriever: str
    reranker: str | None = None  # None: not reranked
    llm: str | None = None  # None: retrieval only
    prompt_version: str | None = None
    # A retriever or reranker other than the released one (an env override) served this response.
    candidate: bool = False
    release_id: str | None = None  # the production release of the release file; None: no release


class Passage(BaseModel):
    n: int  # rank in the response (for `ask`: the [n] in the prompt)
    chunk_id: str
    paper_id: str
    title: str
    section: str
    text: str
    score: float
    score_kind: ScoreKind
    stage1_rank: int  # 1-based rank before reranking (= n without reranking)
    url: str  # arXiv abstract page
    cited: bool = False


class CitationOut(Citation):
    url: str


# ---------- responses ----------


class SearchResponse(BaseModel):
    request_id: str
    query: str
    retrieval_query: str  # the query sent to the retriever (with the paper suffix, if any)
    mode: SearchMode
    reranked: bool
    passages: list[Passage]
    timings: Timings
    models: ModelsUsed


class AskResponse(BaseModel):
    request_id: str
    query: str
    answer: str
    abstained: bool
    citations: list[CitationOut]
    invalid_citations: list[int]
    passages: list[Passage]  # the context shown to the LLM; n is the prompt number
    cached: bool
    models: ModelsUsed
    timings: Timings


class PaperInfo(BaseModel):
    paper_id: str
    title: str
    authors: list[str] = []

    @computed_field  # type: ignore[prop-decorator]
    @property
    def url(self) -> str:
        return arxiv_url(self.paper_id)


class PapersResponse(BaseModel):
    total: int  # papers matching the filter (before the limit)
    papers: list[PaperInfo]


class ReadyResponse(BaseModel):
    ready: bool
    problems: list[str] = []


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class FeedbackResponse(BaseModel):
    request_id: str  # this feedback request
    stored: bool  # False: the feedback log is disabled (serve_log_dir unset) or failed


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorBody


# ---------- /v1/models ----------


class AppInfo(BaseModel):
    version: str
    git_commit: str | None = None
    started_at: str  # ISO 8601, UTC
    startup_s: dict[str, float] = {}  # seconds per startup step


class SelfCheck(BaseModel):
    n: int  # stored points re-embedded
    min_cos: float  # lowest cosine to the stored vector


class RetrieverInfo(BaseModel):
    name: str
    # The released model (the release's production entry, else the Settings default); `label`
    # is "candidate" for an explicit env override that differs from it.
    is_default: bool
    embedding_model: str
    model_digest: str | None = None
    weights_sha256: str | None = None
    dim: int | None = None
    collection: str
    points: int | None = None
    chunks_digest: str | None = None
    qdrant: Literal["embedded", "server"]
    manifest_source: Literal["file", "collection-metadata", "none"]
    selfcheck: SelfCheck | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def label(self) -> Literal["default", "candidate"]:
        return "default" if self.is_default else "candidate"


class RerankerInfo(BaseModel):
    name: str
    is_default: bool
    digest: str | None = None
    candidates: int
    max_length: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def label(self) -> Literal["default", "candidate"]:
        return "default" if self.is_default else "candidate"


class LLMInfo(BaseModel):
    model: str
    prompt_version: str
    max_tokens: int
    num_ctx: int | None = None  # None: not an Ollama model
    api_base_set: bool
    ollama_digest: str | None = None
    reachable: bool | None = None  # Ollama answered /api/tags at startup; None: not probed


class SearchInfo(BaseModel):
    default_mode: SearchMode
    available_modes: list[SearchMode]
    top_k: int
    candidates: int
    rrf_k: int


class ReleaseInfo(BaseModel):
    """The release file the service read (Part 8)."""

    id: str  # its production release
    file_sha256: str
    # Components whose explicit env setting differs from the production release.
    overrides: list[Literal["retriever", "reranker"]] = []


class ModelsResponse(BaseModel):
    app: AppInfo
    device: str
    retriever: RetrieverInfo
    reranker: RerankerInfo | None = None
    llm: LLMInfo
    search: SearchInfo
    release: ReleaseInfo | None = None  # None: no release file (Part 7 defaults)
    torch_threads: int | None = None  # torch's intra-op threads; None: torch is not installed
    # True: serve_torch_threads set them (PAPERPILOT_SERVE_TORCH_THREADS); False: torch's default.
    torch_threads_set: bool = False
    # True: POST /v1/search works without X-API-Key (serve_public_search); the other query
    # endpoints still need it when the API has a key.
    public_search: bool = False
    # CPUs the container may use (cgroup quota, else the machine's count); torch_threads is
    # capped at it. None: not reported.
    cpus: int | None = None
    # sha256 of the served bundle's bundle.json (the manifest, which lists every file's sha256;
    # the files are verified by `serve fetch`, not at startup); None: not served from a bundle.
    bundle_sha256: str | None = None
