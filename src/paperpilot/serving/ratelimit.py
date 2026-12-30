"""In-memory request limits of the API (Part 9): fixed windows with counters, and the client id.

A `Rule` allows `limit` requests per `window_s` seconds, either per client or for the whole
service (global). Windows are fixed and aligned to the clock (`floor(now / window_s)`): a minute,
an hour, or a UTC day (the Unix epoch is UTC midnight, so day windows end at UTC midnight).
`RateLimiter.admit` checks every rule of a request under one lock and either admits it (every
counter goes up by one) or rejects it (no counter changes, so a rejected request uses no quota).

Caveats (said plainly):
- **Boundary burst.** A fixed window resets at once, so a client can send `limit` requests at
  the end of one window and `limit` more at the start of the next: up to 2x the limit in a short
  span. Accepted: the limits are a brake, not a precise rate.
- **One instance only.** Counters live in this process; they reset on restart (the service
  scales to zero) and are wrong with more than one instance.
- **Bounded memory.** Each per-client rule tracks at most `max_clients` clients (default
  10,000); a new client evicts the least recently counted one, so a flood of distinct addresses
  cannot exhaust memory. An evicted client starts again from zero: such a flood can reset an
  abuser's counter, which is what the global limits are for.
- **Shared addresses.** People behind one address share one limit; an IPv6 address is counted
  per /64 network (one subscriber usually gets a whole /64, so single addresses are free).

The client id (`client_id`) is only a dict key here: it is never logged or returned.
"""

import ipaddress
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from paperpilot.config import Settings

MINUTE, HOUR, DAY = 60, 3600, 86400
MAX_CLIENTS = 10_000
MAX_CLIENT_ID_LEN = 100  # longer header values are truncated (an IPv6 address is at most 45)
FORWARDED_FOR = "x-forwarded-for"
UNKNOWN_CLIENT = "unknown"

LimitCode = Literal["rate_limited", "answer_budget_exhausted"]


@dataclass(frozen=True)
class Rule:
    """At most `limit` requests per fixed window of `window_s` seconds, per client or global."""

    name: str
    limit: int
    window_s: int
    per_client: bool
    code: LimitCode = "rate_limited"


@dataclass(frozen=True)
class Rejection:
    rule: Rule
    retry_after: int  # whole seconds until the rule's window resets (at least 1)


def _rules(*rules: Rule) -> tuple[Rule, ...]:
    """The enabled rules (a limit of 0 disables a rule)."""
    return tuple(r for r in rules if r.limit > 0)


def search_rules(settings: Settings) -> tuple[Rule, ...]:
    """Limits of unkeyed (public) `/v1/search` callers."""
    return _rules(
        Rule("search_client_minute", settings.serve_search_per_client_minute, MINUTE, True),
        Rule("search_client_day", settings.serve_search_per_client_day, DAY, True),
        Rule("search_global_minute", settings.serve_search_global_per_minute, MINUTE, False),
        Rule("search_global_day", settings.serve_search_global_per_day, DAY, False),
    )


def answer_budget_rule(settings: Settings) -> tuple[Rule, ...]:
    """The daily answer budget of the whole service (every caller, bench included)."""
    return _rules(
        Rule(
            "answer_budget_day",
            settings.serve_answer_budget_per_day,
            DAY,
            False,
            "answer_budget_exhausted",
        )
    )


def answer_client_rule(settings: Settings) -> tuple[Rule, ...]:
    """Answers per client per hour (keyed bench traffic is exempt; see the app)."""
    return _rules(Rule("answer_client_hour", settings.serve_answers_per_client_hour, HOUR, True))


class RateLimiter:
    """Thread-safe fixed-window counters (see the module docstring). `clock` returns Unix
    seconds (injectable for tests)."""

    def __init__(
        self, clock: Callable[[], float] = time.time, max_clients: int = MAX_CLIENTS
    ) -> None:
        self._clock = clock
        self.max_clients = max(1, max_clients)
        self._lock = threading.Lock()
        self._clients: dict[str, OrderedDict[str, tuple[int, int]]] = {}  # rule -> client -> ...
        self._global: dict[str, tuple[int, int]] = {}  # rule -> (window, count)

    def admit(self, rules: Sequence[Rule], client: str) -> Rejection | None:
        """Admit the request (count it in every rule) or reject it (count nothing). Of several
        exceeded rules, the one with the longest wait is reported (the first on a tie)."""
        if not rules:
            return None
        with self._lock:
            now = self._clock()
            worst: Rejection | None = None
            for rule in rules:
                window, count = self._current(rule, client, now)
                if count >= rule.limit:
                    retry = max(1, math.ceil((window + 1) * rule.window_s - now))
                    if worst is None or retry > worst.retry_after:
                        worst = Rejection(rule, retry)
            if worst is not None:
                return worst
            for rule in rules:
                window, count = self._current(rule, client, now)
                self._store(rule, client, (window, count + 1))
            return None

    def refund(self, rules: Sequence[Rule], client: str) -> None:
        """Give back one admitted request in every rule (e.g. it was refused as `busy` before
        any work). A count whose window has already ended is left alone (it reset anyway)."""
        with self._lock:
            now = self._clock()
            for rule in rules:
                window, count = self._current(rule, client, now)
                if count > 0:
                    self._store(rule, client, (window, count - 1))

    def tracked_clients(self, rule_name: str) -> int:
        """How many clients a per-client rule tracks (for tests and diagnostics)."""
        with self._lock:
            return len(self._clients.get(rule_name, ()))

    def _current(self, rule: Rule, client: str, now: float) -> tuple[int, int]:
        """The rule's (window, count) now: the stored one unless its window is older than the
        clock's (then a new window, count 0). A clock that went back keeps the stored, later
        window, so a clock step never resets a counter."""
        window = int(now // rule.window_s)
        entry: tuple[int, int] | None
        if rule.per_client:
            clients = self._clients.get(rule.name)
            entry = clients.get(client) if clients is not None else None
        else:
            entry = self._global.get(rule.name)
        if entry is not None and entry[0] >= window:
            return entry
        return window, 0

    def _store(self, rule: Rule, client: str, entry: tuple[int, int]) -> None:
        if rule.per_client:
            clients = self._clients.setdefault(rule.name, OrderedDict())
            clients[client] = entry
            clients.move_to_end(client)
            while len(clients) > self.max_clients:
                clients.popitem(last=False)
        else:
            self._global[rule.name] = entry


# ---------- client identity ----------


def _normalise(value: str) -> str:
    """An IP address in canonical form (IPv6 as its /64 network, IPv4-mapped IPv6 as IPv4);
    anything else as given, truncated to `MAX_CLIENT_ID_LEN`."""
    value = value[:MAX_CLIENT_ID_LEN]
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        return value
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return str(ip.ipv4_mapped)
        return str(ipaddress.IPv6Network((ip, 64), strict=False))
    return str(ip)


def client_id(header: str, values: Sequence[str], peer: str | None) -> str:
    """The client a request is counted against.

    `header` is `serve_client_ip_header`; `values` are that header's values on the request (all
    lines, in order); `peer` is the socket peer's host. With no header configured, or when the
    header is missing or empty, the socket peer ("unknown" if there is none). For
    `X-Forwarded-For` (any case) the LAST comma-separated entry, the one the platform appends: a
    caller controls every entry before it. For any other header the whole (last) value."""
    fallback = _normalise(peer.strip()) if peer and peer.strip() else UNKNOWN_CLIENT
    if not header.strip() or not values:
        return fallback
    last = values[-1]
    if header.strip().lower() == FORWARDED_FOR:
        last = last[-(MAX_CLIENT_ID_LEN * 4) :].rsplit(",", 1)[-1]
    last = last.strip()
    return _normalise(last) if last else fallback
