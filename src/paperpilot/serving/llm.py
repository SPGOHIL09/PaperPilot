"""Streaming LiteLLM client for the API.

`StreamingLiteLLM.stream` yields the answer text as the LLM writes it. It retries only before
the first token (once text has reached the user, a retry would repeat it), limits requests per
minute across threads (one `RateLimiter` shared with `RateLimitedLLM`, the `/v1/ask` client),
closes the provider stream when the consumer stops early, and maps provider errors to
`serving.errors` (HTTP status + code).
Provider error text reaches API clients, so `map_error` redacts secrets and truncates it.
"""

import logging
import random
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from paperpilot.config import Settings
from paperpilot.evaluation.llm import LLMClient, LLMRequest
from paperpilot.serving.errors import (
    ContextTooLong,
    LLMBadReply,
    LLMBudgetExhausted,
    LLMRateLimited,
    LLMTimeout,
    LLMUnavailable,
    ServingError,
)
from paperpilot.serving.redact import MAX_MESSAGE, redact, secrets_of

log = logging.getLogger(__name__)

_TIMEOUT = {"Timeout", "APITimeoutError", "TimeoutError", "ReadTimeout", "ConnectTimeout"}
_UNAVAILABLE = {
    "APIConnectionError",
    "ServiceUnavailableError",
    "InternalServerError",
    "ConnectionError",
    "ConnectError",
    "AuthenticationError",
    "PermissionDeniedError",
    "NotFoundError",
}
# A 403 / PermissionDeniedError whose text has one of these is a used-up budget, not a bad key.
_BUDGET_WORDS = ("budget", "spending limit", "insufficient", "quota", "balance", "billing")


def llm_options(settings: Settings) -> dict[str, Any]:
    """Provider arguments for `LLMRequest.options` (passed on to `litellm.completion`)."""
    options: dict[str, Any] = {"timeout": settings.llm_timeout_s}
    if settings.llm_model.startswith("ollama"):
        options["num_ctx"] = settings.llm_num_ctx  # Ollama's default window cuts the prompt
    if settings.llm_api_base:
        options["api_base"] = settings.llm_api_base
    if settings.llm_mock_response is not None:
        options["mock_response"] = settings.llm_mock_response  # no real LLM call
    return options


def map_error(exc: Exception, secrets: Iterable[str] = ()) -> ServingError:
    """The `ServingError` for a provider exception (already-mapped errors pass through).

    The message is the provider's text with `secrets`, URL credentials and token-like strings
    masked, cut to `MAX_MESSAGE` characters."""
    if isinstance(exc, ServingError):
        return exc
    name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    msg = redact(f"{name}: {exc}", secrets, limit=MAX_MESSAGE)
    if name == "ContextWindowExceededError":
        return ContextTooLong(msg)
    if status == 402 or (
        (status == 403 or name == "PermissionDeniedError")
        and any(word in str(exc).lower() for word in _BUDGET_WORDS)
    ):
        return LLMBudgetExhausted(msg)
    if name == "RateLimitError" or status == 429:
        return LLMRateLimited(msg)
    if name in _TIMEOUT or isinstance(exc, TimeoutError) or status in (408, 504):
        return LLMTimeout(msg)
    if name in _UNAVAILABLE or isinstance(exc, ConnectionError):
        return LLMUnavailable(msg)
    if isinstance(status, int) and status >= 500:
        return LLMUnavailable(msg)
    return LLMBadReply(msg)


def _is_retryable(err: ServingError) -> bool:
    return isinstance(err, LLMRateLimited | LLMTimeout | LLMUnavailable)


class RateLimiter:
    """Thread-safe requests-per-minute limiter; `rpm <= 0` means no limit."""

    def __init__(
        self,
        rpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next = 0.0

    def acquire(self) -> None:
        if self.interval <= 0:
            return
        with self._lock:  # reserve the next slot; sleep outside the lock
            now = self._clock()
            slot = max(now, self._next)
            self._next = slot + self.interval
        if slot > now:
            self._sleep(slot - now)


class StreamingLiteLLM:
    """Streams `litellm.completion(stream=True)`; retries only before the first token."""

    def __init__(
        self,
        api_key: str | None = None,
        retries: int = 1,
        rpm: int = 0,
        base_delay: float = 1.0,
        max_delay: float = 10.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        secrets: Iterable[str] = (),
        limiter: RateLimiter | None = None,
    ) -> None:
        self.api_key = api_key
        self.secrets = tuple(secrets) + ((api_key,) if api_key else ())
        self.retries = max(0, retries)
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep
        # `limiter` is shared with the non-streaming client, so `rpm` holds for both together.
        self.limiter = limiter or RateLimiter(rpm, clock=clock, sleep=sleep)

    @classmethod
    def from_settings(
        cls, settings: Settings, limiter: RateLimiter | None = None
    ) -> "StreamingLiteLLM":
        api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
        return cls(
            api_key=api_key,
            retries=settings.serve_llm_retries,
            rpm=settings.serve_llm_rpm,
            secrets=secrets_of(settings),
            limiter=limiter,
        )

    def stream(self, req: LLMRequest) -> Iterator[str]:
        import litellm  # lazy: importing litellm is slow

        kwargs: dict[str, Any] = {
            **req.options,  # the fields below win over a clashing option
            "model": req.model,
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "stream": True,
        }
        if self.api_key:
            kwargs["api_key"] = self.api_key
        for attempt in range(self.retries + 1):
            started = False
            self.limiter.acquire()
            try:
                response = litellm.completion(**kwargs)
                try:
                    for chunk in response:
                        piece = _delta(chunk, self.secrets)
                        if piece:
                            started = True
                            yield piece
                finally:  # also on GeneratorExit (the client went away): stop the provider
                    _close(response)
                return
            except Exception as exc:
                err = map_error(exc, self.secrets)
                if started or attempt >= self.retries or not _is_retryable(err):
                    raise err from exc
                delay = min(self.max_delay, self.base_delay * 2**attempt)
                delay *= random.uniform(0.5, 1.0)  # jitter
                log.warning("LLM stream failed (%s); retry %d in %.1fs", err, attempt + 1, delay)
                self._sleep(delay)


def _close(response: Any) -> None:
    """Close a provider stream (litellm's `CustomStreamWrapper.close`); never raises."""
    close = getattr(response, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            log.debug("closing the LLM stream failed", exc_info=True)


def _delta(chunk: Any, secrets: Iterable[str] = ()) -> str:
    """The text of one streamed chunk (empty for role-only or final chunks)."""
    try:
        content = chunk.choices[0].delta.content
    except (AttributeError, IndexError, TypeError) as exc:
        message = redact(f"unexpected stream chunk: {chunk!r}", secrets, limit=MAX_MESSAGE)
        raise LLMBadReply(message) from exc
    return str(content) if content else ""


class RateLimitedLLM:
    """A non-streaming client (`LiteLLMClient` built with `rpm=0`) behind a shared
    `RateLimiter`: one slot per request, from the same budget as `StreamingLiteLLM`."""

    def __init__(self, inner: LLMClient, limiter: RateLimiter) -> None:
        self.inner = inner
        self.limiter = limiter

    def complete(self, req: LLMRequest) -> str:
        self.limiter.acquire()
        return self.inner.complete(req)
