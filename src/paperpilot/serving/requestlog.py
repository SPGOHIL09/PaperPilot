"""JSONL logs of the API (schema "serve-log-v1"): one line per query request, one per feedback.

Files: `serve_log_dir/requests-YYYYMMDD.jsonl` (UTC date) and `serve_log_dir/feedback.jsonl`.
`serve_log_dir=None` disables both. With `serve_log_queries=False` the query (and a feedback
comment) is replaced by its length. Appends are serialised by a lock; a failure to write is
logged as a warning and never fails the request.
"""

import json
import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from paperpilot.config import Settings
from paperpilot.serving.schemas import (
    AskResponse,
    FeedbackRequest,
    ModelsResponse,
    SearchRequest,
    SearchResponse,
)

log = logging.getLogger(__name__)

SCHEMA = "serve-log-v1"
FEEDBACK_FILE = "feedback.jsonl"


def requests_file(day: datetime) -> str:
    return f"requests-{day:%Y%m%d}.jsonl"


class RequestLog:
    def __init__(
        self,
        log_dir: Path | None,
        log_queries: bool = True,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.log_dir = log_dir
        self.log_queries = log_queries
        self._now = now
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> "RequestLog":
        return cls(settings.serve_log_dir, settings.serve_log_queries)

    @property
    def enabled(self) -> bool:
        return self.log_dir is not None

    # ----- records -----

    def request(
        self,
        *,
        endpoint: str,
        status: int,
        request_id: str,
        req: SearchRequest | None = None,
        response: SearchResponse | AskResponse | None = None,
        error_code: str | None = None,
        info: ModelsResponse | None = None,
    ) -> bool:
        """Append one request record; True when it was written."""
        if self.log_dir is None:
            return False
        try:
            now = self._now()
            record: dict[str, Any] = {
                "schema": SCHEMA,
                "ts": now.isoformat(),
                "request_id": request_id,
                "endpoint": endpoint,
                "status": status,
                "error": error_code,
            }
            if req is not None:
                record.update(self._text("query", req.query))
                record.update(k=req.k, mode=req.mode, rerank=req.rerank, paper_id=req.paper_id)
            if info is not None:
                record.update(
                    retriever_digest=info.retriever.model_digest,
                    reranker_digest=info.reranker.digest if info.reranker else None,
                    llm_digest=info.llm.ollama_digest,
                    release_id=info.release.id if info.release else None,
                )
            if response is not None:
                record.update(_response_fields(response))
            return self._append(requests_file(now), record)
        except Exception:
            log.warning("could not build the request log record", exc_info=True)
            return False

    def feedback(self, req: FeedbackRequest, request_id: str) -> bool:
        """Append one feedback record; True when it was written."""
        if self.log_dir is None:
            return False
        record: dict[str, Any] = {
            "schema": SCHEMA,
            "ts": self._now().isoformat(),
            "request_id": request_id,
            "answer_request_id": req.request_id,
            "rating": req.rating,
        }
        if req.comment is not None:
            record.update(self._text("comment", req.comment))
        return self._append(FEEDBACK_FILE, record)

    # ----- internals -----

    def _text(self, name: str, text: str) -> dict[str, Any]:
        """`{name, name_len}`, or only the length when queries are not logged."""
        out: dict[str, Any] = {f"{name}_len": len(text)}
        if self.log_queries:
            out[name] = text
        return out

    def _append(self, filename: str, record: dict[str, Any]) -> bool:
        assert self.log_dir is not None
        line = json.dumps(record, ensure_ascii=False) + "\n"
        try:
            with self._lock:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with (self.log_dir / filename).open("a", encoding="utf-8") as f:
                    f.write(line)
        except Exception:
            log.warning("could not write %s in %s", filename, self.log_dir, exc_info=True)
            return False
        return True


def _response_fields(response: SearchResponse | AskResponse) -> dict[str, Any]:
    """Models, context, scores and timings of a response.

    A passage carries one score: the reranker's when reranked, else the stage-1 score, so a
    reranked response logs `top_reranker_score` and no stage-1 score."""
    passages = response.passages
    top = passages[0] if passages else None
    reranked = top is not None and top.score_kind == "reranker"
    fields: dict[str, Any] = {
        "retriever": response.models.retriever,
        "reranker": response.models.reranker,
        "llm": response.models.llm,
        "prompt_version": response.models.prompt_version,
        "candidate": response.models.candidate,
        "context_chunk_ids": [p.chunk_id for p in passages],
        "top_stage1_score": top.score if top is not None and not reranked else None,
        "top_reranker_score": top.score if top is not None and reranked else None,
        "timings": response.timings.model_dump(),
    }
    if isinstance(response, SearchResponse):
        fields["resolved_mode"] = response.mode
    else:
        fields.update(
            cited_chunk_ids=[c.chunk_id for c in response.citations],
            invalid_citations=response.invalid_citations,
            abstained=response.abstained,
            answer_len=len(response.answer),
            cached=response.cached,
        )
    return fields
