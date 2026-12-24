"""LLM plumbing for Part 3: request keys, an append-only JSONL cache, a LiteLLM client, and the
export/import files used by the offline (Colab) flow.

Every request has a stable key (kind, model, prompt version, item id). Responses are cached by key,
so reruns only pay for misses, and the Colab notebook can answer an exported batch offline.
"""

import hashlib
import json
import logging
import random
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


class LLMRequest(BaseModel):
    key: str
    model: str  # LiteLLM model string, e.g. "ollama/qwen2.5:7b" or "hosted_vllm/Qwen/..."
    messages: list[dict[str, str]]
    max_tokens: int
    temperature: float
    # Extra provider arguments passed to `litellm.completion`, e.g. {"num_ctx": 8192} for Ollama.
    options: dict[str, Any] = Field(default_factory=dict)


def request_key(kind: str, model: str, prompt_version: str, item_id: str) -> str:
    """Stable cache key: changes when the model or the prompt version changes."""
    raw = "\x1f".join([kind, model, prompt_version, item_id])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class JsonlCache:
    """Append-only cache `<dir>/<kind>.jsonl` with rows `{key, model, text}`, loaded on open."""

    def __init__(self, directory: Path, kind: str) -> None:
        self.path = Path(directory) / f"{kind}.jsonl"
        self._data: dict[str, str] = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        # A crash mid-write leaves a truncated last line: skip it.
                        log.warning("Skipping unreadable line in %s", self.path)
                        continue
                    self._data[row["key"]] = row["text"]

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def put(self, key: str, model: str, text: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Start on a fresh line if the file ends with a truncated row.
        prefix = ""
        if self.path.exists() and self.path.stat().st_size > 0:
            with self.path.open("rb") as f:
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    prefix = "\n"
        with self.path.open("a", encoding="utf-8") as f:
            f.write(prefix + json.dumps({"key": key, "model": model, "text": text}) + "\n")
        self._data[key] = text

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)


class LLMClient(Protocol):
    def complete(self, req: LLMRequest) -> str: ...


def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and (status == 429 or status >= 500):
        return True
    name = type(exc).__name__
    return name in {
        "RateLimitError",
        "Timeout",
        "APITimeoutError",
        "APIConnectionError",
        "ServiceUnavailableError",
        "InternalServerError",
    }


class LiteLLMClient:
    """Calls `litellm.completion` with a simple requests-per-minute limiter and retries."""

    def __init__(
        self,
        model: str,
        rpm: int,
        api_key: str | None = None,
        max_retries: int = 5,
        base_delay: float = 2.0,
        max_delay: float = 60.0,
    ) -> None:
        self.model = model
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self.api_key = api_key
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._last_call = 0.0

    def _wait_for_slot(self) -> None:
        wait = self._last_call + self.min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def complete(self, req: LLMRequest) -> str:
        import litellm  # lazy: keeps imports cheap for code paths that only read the cache

        kwargs: dict[str, Any] = {
            **req.options,  # the fields below win over a clashing option
            "model": req.model,
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
        }
        if self.api_key:
            kwargs["api_key"] = self.api_key
        for attempt in range(self.max_retries + 1):
            self._wait_for_slot()
            try:
                resp = litellm.completion(**kwargs)
                return str(resp.choices[0].message.content or "")
            except Exception as exc:
                if attempt >= self.max_retries or not _is_retryable(exc):
                    raise
                delay = min(self.max_delay, self.base_delay * 2**attempt)
                delay *= random.uniform(0.5, 1.0)  # jitter
                log.warning("LLM call failed (%s); retry %d in %.1fs", exc, attempt + 1, delay)
                time.sleep(delay)
        raise RuntimeError("unreachable")  # pragma: no cover


def export_requests(reqs: Iterable[LLMRequest], path: Path) -> int:
    """Write requests as JSONL for the Colab notebook. Returns the number written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for req in reqs:
            f.write(req.model_dump_json() + "\n")
            n += 1
    return n


def import_responses(
    path: Path, cache: JsonlCache, requests: Iterable[LLMRequest] | None = None
) -> dict[str, int]:
    """Load `{key, text}` rows into the cache.

    Returns counts: `imported` (new cache entries), `duplicates` (key already cached or seen
    earlier in the file), `ignored_unknown_keys` (with `requests`: keys not among them),
    `unusable` (rows with an `error`: the request failed on Colab; not cached, so they stay
    cache misses that `eval synth` counts) and `unreadable` rows. With `requests`, the model is
    taken from the matching request; without it, the row's `model` (if any) is stored.
    """
    known = {r.key: r.model for r in requests} if requests is not None else None
    counts = {
        "imported": 0,
        "duplicates": 0,
        "ignored_unknown_keys": 0,
        "unusable": 0,
        "unreadable": 0,
    }
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                log.warning("Skipping unreadable line in %s", path)
                counts["unreadable"] += 1
                continue
            key = row.get("key") if isinstance(row, dict) else None
            text = row.get("text") if isinstance(row, dict) else None
            if not isinstance(key, str) or not isinstance(text, str):
                counts["unreadable"] += 1
                continue
            if known is not None and key not in known:
                counts["ignored_unknown_keys"] += 1
                continue
            if row.get("error"):
                counts["unusable"] += 1
                continue
            if key in cache:
                counts["duplicates"] += 1
                continue
            model = known[key] if known is not None else str(row.get("model", ""))
            cache.put(key, model, text)
            counts["imported"] += 1
    return counts
