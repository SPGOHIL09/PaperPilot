"""Errors the API turns into HTTP responses: an HTTP status, a stable code and a message."""

from typing import ClassVar


class ServingError(Exception):
    """An error with the HTTP `status`, a machine-readable `code` and a human `message`."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class _FixedError(ServingError):
    """A `ServingError` whose status and code are fixed by the class."""

    STATUS: ClassVar[int] = 500
    CODE: ClassVar[str] = "internal_error"
    DEFAULT: ClassVar[str] = "internal error"

    def __init__(self, message: str | None = None) -> None:
        super().__init__(self.STATUS, self.CODE, message or self.DEFAULT)


class LLMUnavailable(_FixedError):
    STATUS, CODE, DEFAULT = 503, "llm_unavailable", "the LLM is not reachable"


class LLMTimeout(_FixedError):
    STATUS, CODE, DEFAULT = 504, "llm_timeout", "the LLM did not answer in time"


class LLMBadReply(_FixedError):
    STATUS, CODE, DEFAULT = 502, "llm_bad_reply", "the LLM returned an unusable reply"


class LLMRateLimited(_FixedError):
    STATUS, CODE, DEFAULT = 429, "llm_rate_limited", "the LLM provider is rate limiting us"


class LLMBudgetExhausted(_FixedError):
    STATUS, CODE, DEFAULT = (
        503,
        "llm_budget_exhausted",
        "answers are paused: the LLM provider's budget or quota is used up",
    )


class Busy(_FixedError):
    STATUS, CODE, DEFAULT = 429, "busy", "too many answers in progress; retry shortly"


class _RetryLater(_FixedError):
    """A limit was reached; the response carries `Retry-After: retry_after` (whole seconds)."""

    def __init__(self, retry_after: int, message: str | None = None) -> None:
        super().__init__(message)
        self.retry_after = max(1, int(retry_after))


class RateLimited(_RetryLater):
    """A per-client or global request limit (`serving.ratelimit`); not `busy` (no free
    generation slot) and not `llm_rate_limited` (the provider's limit)."""

    STATUS, CODE, DEFAULT = 429, "rate_limited", "too many requests; retry after Retry-After"


class AnswerBudgetExhausted(_RetryLater):
    STATUS, CODE, DEFAULT = (
        429,
        "answer_budget_exhausted",
        "the daily answer budget is used up; retry after Retry-After (UTC midnight)",
    )


class ContextTooLong(_FixedError):
    STATUS, CODE, DEFAULT = 422, "context_too_long", "the context does not fit the LLM window"


class UnknownPaper(_FixedError):
    STATUS, CODE, DEFAULT = 404, "unknown_paper", "unknown paper"


class ModeUnavailable(_FixedError):
    STATUS, CODE, DEFAULT = 422, "mode_unavailable", "this search mode is not available"


class NotReady(_FixedError):
    STATUS, CODE, DEFAULT = 503, "not_ready", "the service is not ready"


class Unauthorized(_FixedError):
    STATUS, CODE, DEFAULT = 401, "unauthorized", "missing or wrong API key"


class ValidationFailed(_FixedError):
    STATUS, CODE, DEFAULT = 422, "validation_error", "invalid request"


class Internal(_FixedError):
    STATUS, CODE, DEFAULT = 500, "internal_error", "internal error"
