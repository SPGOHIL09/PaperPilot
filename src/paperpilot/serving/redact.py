"""Remove secrets from messages that leave the process (API errors, `/ready` problems, logs).

Masks the configured keys (`secrets_of(settings)`), URL credentials (`scheme://user:pass@`),
`Bearer <token>`, `api_key=<value>` and provider-style keys (`sk-...`, `gsk_...`)."""

import re
from collections.abc import Iterable

from paperpilot.config import Settings

MASK = "***"
MAX_MESSAGE = 300  # characters of a provider error kept in an API error message

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(\w+://)[^/@\s]+@"), rf"\1{MASK}@"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]+"), rf"\1{MASK}"),
    (re.compile(r"(?i)\b(api[_-]?key[\"']?\s*[=:]\s*[\"']?)[^\s&\"',}]+"), rf"\1{MASK}"),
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
