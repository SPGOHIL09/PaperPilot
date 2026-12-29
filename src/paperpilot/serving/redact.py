"""Remove secrets from messages that leave the process (API errors, `/ready` problems, logs).

Masks the configured keys (`secrets_of(settings)`), URL credentials (`scheme://user:pass@`),
`Bearer <token>`, `api_key=<value>` / `password=<value>` and provider-style keys (`sk-...`,
`gsk_...`). `install_log_redaction` applies the same masking to log records (message, arguments
and traceback) of the serving, LLM and uvicorn loggers."""

import logging
import numbers
import re
from collections.abc import Iterable

from paperpilot.config import Settings

MASK = "***"
MAX_MESSAGE = 300  # characters of a provider error kept in an API error message

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(\w+://)[^/@\s]+@"), rf"\1{MASK}@"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]+"), rf"\1{MASK}"),
    (
        re.compile(r"(?i)\b((?:api[_-]?key|password|passwd)[\"']?\s*[=:]\s*[\"']?)[^\s&\"',}]+"),
        rf"\1{MASK}",
    ),
    (re.compile(r"\b(?:sk|gsk|pk|rk)[-_][A-Za-z0-9_-]{8,}"), MASK),
]


def secrets_of(settings: Settings) -> tuple[str, ...]:
    """The configured secret values (empty ones left out)."""
    values = []
    for secret in (
        settings.qdrant_api_key,
        settings.llm_api_key,
        settings.judge_api_key,
        settings.serve_api_key,
    ):
        if secret is not None and secret.get_secret_value():
            values.append(secret.get_secret_value())
    return tuple(values)


def redact(message: str, secrets: Iterable[str] = (), limit: int | None = None) -> str:
    """`message` with `secrets` and token-like strings masked, cut to `limit` characters."""
    for secret in sorted(set(secrets), key=len, reverse=True):  # longest first: no partial leak
        if secret:
            message = message.replace(secret, MASK)
    for pattern, repl in _PATTERNS:
        message = pattern.sub(repl, message)
    if limit is not None and len(message) > limit:
        message = message[: max(0, limit - 3)] + "..."
    return message


# Loggers whose records may carry provider errors, URLs or request data. Named explicitly (a
# filter on a parent logger does not see its children's records); `getLogger` creates the ones
# whose module is not imported yet, and the module gets the same logger later.
REDACTED_LOGGERS = (
    "paperpilot.serving.app",
    "paperpilot.serving.service",
    "paperpilot.serving.loader",
    "paperpilot.serving.llm",
    "paperpilot.serving.requestlog",
    "paperpilot.serving.qdrant",
    "paperpilot.rag.pipeline",
    "paperpilot.evaluation.llm",
    "LiteLLM",
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
)


class RedactingFilter(logging.Filter):
    """Masks secrets in a record's message, string arguments and traceback (never drops it)."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self.secrets = tuple(secrets)

    def _clean(self, value: object) -> object:
        if isinstance(value, numbers.Number):  # keeps %d / %f formatting (uvicorn's status)
            return value
        return redact(str(value), self.secrets)

    def filter(self, record: logging.LogRecord) -> bool:
        # Arguments one by one, so formatters that unpack them (uvicorn.access) still work.
        if isinstance(record.args, tuple):
            record.args = tuple(self._clean(a) for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: self._clean(v) for k, v in record.args.items()}
        if isinstance(record.msg, str):
            if redact(record.msg, self.secrets) != record.msg:
                # A secret in the format string itself (or `password=%s`): format, then mask.
                try:
                    message = record.getMessage()
                except Exception:
                    message = record.msg
                record.msg, record.args = redact(message, self.secrets), None
        else:
            record.msg = redact(str(record.msg), self.secrets)
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text, self.secrets)
        return True


def install_log_redaction(
    secrets: Iterable[str] = (), names: Iterable[str] = REDACTED_LOGGERS
) -> RedactingFilter:
    """Put one `RedactingFilter` with `secrets` on each logger in `names` (replacing a filter
    installed earlier, so creating several apps does not stack them)."""
    new = RedactingFilter(secrets)
    for name in names:
        logger = logging.getLogger(name)
        for old in [f for f in logger.filters if isinstance(f, RedactingFilter)]:
            logger.removeFilter(old)
        logger.addFilter(new)
    return new
