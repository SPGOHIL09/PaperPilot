"""RAG pipeline: search -> numbered passages -> LLM answer -> citations mapped to chunk ids.

`RagPipeline` takes a searcher and an LLM client, so tests use fakes; `load_rag` wires the real
retriever and LiteLLM client from the settings. Answers are cached by model, prompt version,
query and context chunk ids: a rerun with the same context costs no LLM call. A reranker
(Part 6) is not part of the key: it changes the context chunk ids, which are.

`stream_from` (Part 7) is the streaming twin of `answer_from`: it yields the answer's tokens as
the LLM writes them, then one `Final` event with the same `RagAnswer` `answer_from` would give.
"""

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from paperpilot.config import Settings
from paperpilot.evaluation.llm import JsonlCache, LiteLLMClient, LLMClient, LLMRequest, request_key
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Hit, SearchMode
from paperpilot.rag.prompt import (
    ABSTAIN,
    PROMPT_VERSION,
    build_messages,
    check_prompt_version,
    is_abstention,
    parse_citations,
)
from paperpilot.rag.schema import Citation, RagAnswer

log = logging.getLogger(__name__)

KIND = "rag"
TEMPERATURE = 0.0
CHARS_PER_TOKEN = 4  # rough average for English text with most tokenizers
TOKEN_OVERHEAD_PER_MESSAGE = 8  # role markers and separators in the chat template


class Searcher(Protocol):
    def search(self, query: str, k: int = ..., mode: SearchMode = ...) -> list[Hit]: ...


class AnswerCache(Protocol):
    """Where answers are cached by request key (`JsonlCache`, or an in-memory cache)."""

    def get(self, key: str) -> str | None: ...

    def put(self, key: str, model: str, text: str) -> None: ...


class StreamingLLM(Protocol):
    def stream(self, req: LLMRequest) -> Iterator[str]: ...


@dataclass(frozen=True)
class Token:
    """A piece of the answer text, in order."""

    text: str


@dataclass(frozen=True)
class Final:
    """The last event of a stream: the parsed answer with its citations."""

    answer: RagAnswer


class ContextTooLongError(ValueError):
    """The prompt plus the answer would not fit in the model's context window."""


class EmptyReplyError(ValueError):
    """The LLM returned an empty answer (not cached, so a rerun asks again)."""


def estimate_tokens(messages: list[dict[str, str]]) -> int:
    """Rough token count (~4 characters per token); good enough to catch an overflow."""
    chars = sum(len(m["content"]) for m in messages)
    return chars // CHARS_PER_TOKEN + TOKEN_OVERHEAD_PER_MESSAGE * len(messages)


def answer_key(
    model: str, query: str, chunk_ids: list[str], prompt_version: str = PROMPT_VERSION
) -> str:
    """Cache key: changes with the model, the prompt version, the query or the context."""
    return request_key(KIND, model, prompt_version, json.dumps([query, chunk_ids]))


class RagPipeline:
    def __init__(
        self,
        searcher: Searcher,
        llm: LLMClient,
        model: str,
        cache: AnswerCache | None = None,
        k: int = 5,
        mode: SearchMode = "dense",
        max_tokens: int = 300,
        options: dict[str, Any] | None = None,
        prompt_version: str = PROMPT_VERSION,
    ) -> None:
        self.searcher = searcher
        self.llm = llm
        self.model = model
        self.cache = cache
        self.k = k
        self.mode: SearchMode = mode
        self.max_tokens = max_tokens
        self.options = dict(options or {})  # e.g. {"num_ctx": 8192} for Ollama
        self.prompt_version = check_prompt_version(prompt_version)

    def retrieve(self, query: str) -> list[Chunk]:
        return [hit.chunk for hit in self.searcher.search(query, k=self.k, mode=self.mode)]

    def answer(self, query: str) -> RagAnswer:
        """Retrieve the top-k chunks for `query` and answer from them."""
        return self.answer_from(query, self.retrieve(query))

    def answer_from(self, query: str, chunks: list[Chunk]) -> RagAnswer:
        """Answer from the given chunks (e.g. the gold chunks, as an oracle context)."""
        chunk_ids = [c.chunk_id for c in chunks]
        if not chunks:
            return self.result(query, ABSTAIN, chunks)  # nothing to answer from: no LLM call
        req = self.request(query, chunks)
        text = self.cached(req)
        if text is None:
            text = self.llm.complete(req).strip()
            if not text:  # not cached: a rerun asks again
                raise EmptyReplyError(f"the LLM returned an empty answer to {query!r}")
            if self.cache is not None:
                self.cache.put(req.key, req.model, text)
        else:
            log.info("RAG cache hit for %r (%d chunks)", query, len(chunk_ids))
        return self.result(query, text, chunks)

    def stream_from(
        self, query: str, chunks: list[Chunk], llm: StreamingLLM
    ) -> Iterator[Token | Final]:
        """Like `answer_from`, but yields the answer as `Token`s, then one `Final`.

        Same rules: no chunks abstains without an LLM call, an overflow raises
        `ContextTooLongError` before any event, a cache hit is one `Token`, and an empty reply
        raises `EmptyReplyError` (not cached). The `Final` answer is the stripped full text.
        """
        if not chunks:
            yield Token(ABSTAIN)
            yield Final(self.result(query, ABSTAIN, chunks))
            return
        req = self.request(query, chunks)
        text = self.cached(req)
        if text is not None:
            log.info("RAG cache hit for %r (%d chunks)", query, len(chunks))
            yield Token(text)
        else:
            parts: list[str] = []
            for piece in llm.stream(req):
                if piece:
                    parts.append(piece)
                    yield Token(piece)
            text = "".join(parts).strip()
            if not text:  # not cached: a rerun asks again
                raise EmptyReplyError(f"the LLM returned an empty answer to {query!r}")
            if self.cache is not None:
                self.cache.put(req.key, req.model, text)
        yield Final(self.result(query, text, chunks))

    def cached(self, req: LLMRequest) -> str | None:
        """The cached answer to `req`; None if there is none (an empty cached reply counts as
        none: it was an error, not an answer)."""
        text = self.cache.get(req.key) if self.cache is not None else None
        return text if text and text.strip() else None

    def request(self, query: str, chunks: list[Chunk]) -> LLMRequest:
        """The LLM request for `query` over `chunks`; raises if it would overflow `num_ctx`."""
        messages = build_messages(query, chunks, self.prompt_version)
        num_ctx = self.options.get("num_ctx")
        if num_ctx is not None:
            needed = estimate_tokens(messages) + self.max_tokens
            if needed > num_ctx:
                raise ContextTooLongError(
                    f"~{needed} tokens (prompt + answer) exceed num_ctx={num_ctx}: "
                    "lower k or raise PAPERPILOT_LLM_NUM_CTX"
                )
        return LLMRequest(
            key=answer_key(self.model, query, [c.chunk_id for c in chunks], self.prompt_version),
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=TEMPERATURE,
            options=self.options,
        )

    def result(self, query: str, text: str, chunks: list[Chunk]) -> RagAnswer:
        """The `RagAnswer` for the LLM reply `text` over `chunks` (citations mapped to chunks)."""
        valid, invalid = parse_citations(text, len(chunks))
        citations = [
            Citation(
                n=n,
                chunk_id=chunks[n - 1].chunk_id,
                paper_id=chunks[n - 1].paper_id,
                title=chunks[n - 1].title,
                section=chunks[n - 1].section,
            )
            for n in valid
        ]
        return RagAnswer(
            query=query,
            answer=text,
            citations=citations,
            invalid_citations=invalid,
            context_chunk_ids=[c.chunk_id for c in chunks],
            abstained=is_abstention(text),
            model=self.model,
            prompt_version=self.prompt_version,
        )


def load_rag(
    settings: Settings,
    k: int | None = None,
    mode: SearchMode | None = None,
    use_cache: bool = True,
    prompt_version: str | None = None,
) -> RagPipeline:
    """The real pipeline: the Part 2 retriever (reranked when `settings.reranker` is not
    "none", Part 6) and LiteLLM with `settings.llm_model`."""
    from paperpilot.indexing.pipeline import load_retriever  # loads the embedding model
    from paperpilot.reranking.names import NONE, check_name

    retriever = load_retriever(settings)
    searcher: Searcher = retriever
    if check_name(settings.reranker) != NONE:
        from paperpilot.reranking.model import load_reranker  # loads the cross-encoder
        from paperpilot.reranking.search import RerankingSearcher

        searcher = RerankingSearcher(retriever, load_reranker(settings), settings.rerank_candidates)
    api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    # num_ctx is an Ollama option (its default window is small and silently cuts the prompt);
    # other providers do not take it.
    options: dict[str, Any] = {}
    if settings.llm_model.startswith("ollama"):
        options["num_ctx"] = settings.llm_num_ctx
    return RagPipeline(
        searcher=searcher,
        llm=LiteLLMClient(settings.llm_model, rpm=settings.llm_rpm, api_key=api_key),
        model=settings.llm_model,
        cache=JsonlCache(settings.rag_dir / "llm_cache", KIND) if use_cache else None,
        k=k if k is not None else settings.top_k,
        mode=mode if mode is not None else settings.rag_search_mode,
        max_tokens=settings.rag_max_tokens,
        options=options,
        prompt_version=prompt_version or settings.rag_prompt_version,
    )
