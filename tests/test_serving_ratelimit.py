"""The in-memory limiter (fake clock) and the client id parser: no network, no app."""

import os
import threading
from pathlib import Path

import pytest

from paperpilot.serving.ratelimit import (
    DAY,
    HOUR,
    MAX_CLIENT_ID_LEN,
    MINUTE,
    RateLimiter,
    Rule,
    answer_budget_rule,
    answer_client_rule,
    client_id,
    search_rules,
)
from serving_fakes import make_settings

T0 = 1_767_225_600.0  # 2026-01-01T00:00:00Z: a UTC midnight (and a minute and hour boundary)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No exported PAPERPILOT_* variable leaks into the settings (make_settings skips .env)."""
    for name in [n for n in os.environ if n.startswith("PAPERPILOT_")]:
        monkeypatch.delenv(name)


class Clock:
    def __init__(self, t: float = T0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def per_client(limit: int, window: int = MINUTE, name: str = "c") -> Rule:
    return Rule(name, limit, window, per_client=True)


def global_rule(limit: int, window: int = MINUTE, name: str = "g") -> Rule:
    return Rule(name, limit, window, per_client=False)


# ---------- the limiter ----------


def test_fixed_window_rolls_over_at_the_minute() -> None:
    clock = Clock(T0 + 10)
    lim = RateLimiter(clock)
    rules = [per_client(2)]
    assert lim.admit(rules, "a") is None
    assert lim.admit(rules, "a") is None
    rejected = lim.admit(rules, "a")
    assert rejected is not None and rejected.rule.name == "c"
    assert rejected.retry_after == 50  # until T0 + 60
    clock.t = T0 + 59.5
    rejected = lim.admit(rules, "a")
    assert rejected is not None and rejected.retry_after == 1  # whole seconds, at least 1
    clock.t = T0 + 60  # a new window: the counter starts again
    assert lim.admit(rules, "a") is None
    assert lim.admit(rules, "a") is None
    assert lim.admit(rules, "a") is not None


def test_windows_are_aligned_to_the_clock_not_to_the_first_request() -> None:
    clock = Clock(T0 + 59)
    lim = RateLimiter(clock)
    rules = [per_client(1)]
    assert lim.admit(rules, "a") is None
    clock.t = T0 + 61  # two seconds later, but in the next minute (the boundary burst)
    assert lim.admit(rules, "a") is None


def test_clients_are_counted_separately() -> None:
    lim = RateLimiter(Clock())
    rules = [per_client(1)]
    assert lim.admit(rules, "a") is None
    assert lim.admit(rules, "a") is not None
    assert lim.admit(rules, "b") is None
    assert lim.admit(rules, "b") is not None


def test_global_limit_is_shared_by_all_clients() -> None:
    lim = RateLimiter(Clock())
    rules = [global_rule(3)]
    assert [lim.admit(rules, c) is None for c in "abcd"] == [True, True, True, False]


def test_a_rejected_request_counts_in_no_rule() -> None:
    lim = RateLimiter(Clock())
    budget, hourly = global_rule(3, DAY, "budget"), per_client(1, HOUR, "hourly")
    rules = [budget, hourly]
    assert lim.admit(rules, "a") is None
    for _ in range(5):  # rejected by the hourly limit: the budget is not used
        rejected = lim.admit(rules, "a")
        assert rejected is not None and rejected.rule is hourly
    assert lim.admit(rules, "b") is None
    assert lim.admit(rules, "c") is None
    rejected = lim.admit(rules, "d")
    assert rejected is not None and rejected.rule is budget


def test_the_longest_wait_is_reported() -> None:
    clock = Clock(T0 + 30)
    lim = RateLimiter(clock)
    minute, day = per_client(1, MINUTE, "minute"), global_rule(1, DAY, "day")
    assert lim.admit([minute, day], "a") is None
    rejected = lim.admit([minute, day], "a")
    assert rejected is not None and rejected.rule is day
    assert rejected.retry_after == DAY - 30


def test_day_windows_end_at_utc_midnight() -> None:
    clock = Clock(T0 + 13 * HOUR + 5)
    lim = RateLimiter(clock)
    rule = answer_budget_rule(make_settings(Path("."), serve_answer_budget_per_day=1))
    assert lim.admit(rule, "a") is None
    rejected = lim.admit(rule, "b")
    assert rejected is not None
    assert rejected.rule.code == "answer_budget_exhausted"
    assert rejected.retry_after == 11 * HOUR - 5
    clock.t = T0 + DAY
    assert lim.admit(rule, "b") is None


def test_tracked_clients_are_capped_evicting_the_oldest() -> None:
    lim = RateLimiter(Clock(), max_clients=3)
    rules = [per_client(1)]
    for c in "abc":
        assert lim.admit(rules, c) is None
    assert lim.admit(rules, "d") is None  # evicts "a", the least recently counted
    assert lim.tracked_clients("c") == 3
    assert lim.admit(rules, "c") is not None  # still tracked
    assert lim.admit(rules, "a") is None  # evicted, so it starts again (the documented caveat)
    for i in range(1000):
        lim.admit(rules, f"flood-{i}")
    assert lim.tracked_clients("c") == 3


def test_a_clock_going_backwards_never_resets_a_counter() -> None:
    clock = Clock(T0 + 61)
    lim = RateLimiter(clock)
    rules = [per_client(2), global_rule(2)]
    assert lim.admit(rules, "a") is None
    clock.t = T0 + 59  # stepped back into the previous minute
    assert lim.admit(rules, "a") is None
    rejected = lim.admit(rules, "a")
    assert rejected is not None and rejected.retry_after == 61  # until the stored window ends
    clock.t = T0 + 61  # forward again: still the same counted window
    assert lim.admit(rules, "a") is not None
    clock.t = T0 + 120
    assert lim.admit(rules, "a") is None


def test_refund_gives_back_one_request_in_every_rule() -> None:
    clock = Clock(T0 + 10)
    lim = RateLimiter(clock)
    rules = [global_rule(1, DAY, "budget"), per_client(1, HOUR, "hourly")]
    assert lim.admit(rules, "a") is None
    assert lim.admit(rules, "a") is not None
    lim.refund(rules, "a")
    assert lim.admit(rules, "a") is None
    lim.refund(rules, "a")
    lim.refund(rules, "a")  # never below zero
    assert lim.admit(rules, "a") is None
    assert lim.admit(rules, "a") is not None
    clock.t = T0 + DAY  # the windows ended: a refund changes nothing
    lim.refund(rules, "a")
    assert lim.admit(rules, "a") is None
    assert lim.admit(rules, "a") is not None


def test_no_rules_admit_everything() -> None:
    lim = RateLimiter(Clock())
    assert all(lim.admit([], "a") is None for _ in range(100))


def test_concurrent_admits_never_exceed_the_limit() -> None:
    lim = RateLimiter(Clock())
    rules = [global_rule(500), per_client(50)]
    admitted: list[int] = []
    lock = threading.Lock()
    start = threading.Barrier(16)

    def worker(n: int) -> None:
        start.wait()
        ok = sum(lim.admit(rules, f"client-{n % 4}") is None for _ in range(100))
        with lock:
            admitted.append(ok)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(admitted) == 4 * 50  # each of the 4 clients gets exactly its 50


def test_rules_from_settings_skip_disabled_limits() -> None:
    off = make_settings(Path("."))
    assert search_rules(off) == () and answer_budget_rule(off) == ()
    assert answer_client_rule(off) == ()
    on = make_settings(
        Path("."),
        serve_search_per_client_minute=60,
        serve_search_global_per_day=5000,
        serve_answers_per_client_hour=20,
    )
    assert [(r.name, r.limit, r.window_s, r.per_client) for r in search_rules(on)] == [
        ("search_client_minute", 60, MINUTE, True),
        ("search_global_day", 5000, DAY, False),
    ]
    (hourly,) = answer_client_rule(on)
    assert (hourly.limit, hourly.window_s, hourly.code) == (20, HOUR, "rate_limited")


# ---------- the client id ----------

XFF = "X-Forwarded-For"


@pytest.mark.parametrize(
    ("header", "values", "peer", "expected"),
    [
        ("", [], "10.0.0.1", "10.0.0.1"),  # no header configured: the socket peer
        ("", ["6.6.6.6"], "10.0.0.1", "10.0.0.1"),  # a header is ignored unless configured
        ("", [], None, "unknown"),
        ("  ", [], "10.0.0.1", "10.0.0.1"),
        (XFF, [], "10.0.0.1", "10.0.0.1"),  # missing header: the peer
        (XFF, [""], "10.0.0.1", "10.0.0.1"),
        (XFF, ["   "], None, "unknown"),
        (XFF, ["1.2.3.4"], "10.0.0.1", "1.2.3.4"),
        (XFF, ["6.6.6.6, 1.2.3.4"], "10.0.0.1", "1.2.3.4"),  # the leftmost is spoofable
        (XFF, ["6.6.6.6,7.7.7.7, 8.8.8.8 ,1.2.3.4"], None, "1.2.3.4"),
        (XFF, ["6.6.6.6", "1.2.3.4"], None, "1.2.3.4"),  # two header lines: the last
        (XFF, ["  1.2.3.4  "], None, "1.2.3.4"),
        (XFF, ["1.2.3.4, "], "10.0.0.1", "10.0.0.1"),  # an empty last entry: the peer
        (XFF, [",,"], "10.0.0.1", "10.0.0.1"),
        ("x-forwarded-for", ["6.6.6.6, 1.2.3.4"], None, "1.2.3.4"),  # any case
        ("X-FORWARDED-FOR", ["6.6.6.6, 1.2.3.4"], None, "1.2.3.4"),
        ("CF-Connecting-IP", [" 1.2.3.4 "], None, "1.2.3.4"),  # other headers: the whole value
        ("X-Real-IP", ["6.6.6.6, 1.2.3.4"], None, "6.6.6.6, 1.2.3.4"),
        (XFF, ["6.6.6.6, 2001:DB8::1"], None, "2001:db8::/64"),  # IPv6: its /64
        (XFF, ["2001:db8::ffff:1"], None, "2001:db8::/64"),
        (XFF, ["2001:db8:0:1::1"], None, "2001:db8:0:1::/64"),
        (XFF, ["::ffff:1.2.3.4"], None, "1.2.3.4"),  # IPv4-mapped IPv6
        ("", [], "2001:db8::7", "2001:db8::/64"),
        (XFF, ["not-an-ip"], None, "not-an-ip"),
    ],
)
def test_client_id(header: str, values: list[str], peer: str | None, expected: str) -> None:
    assert client_id(header, values, peer) == expected


def test_client_id_truncates_huge_headers() -> None:
    huge = "x" * 100_000
    assert len(client_id("X-Real-IP", [huge], None)) == MAX_CLIENT_ID_LEN
    assert len(client_id(XFF, [huge], None)) == MAX_CLIENT_ID_LEN
    spoof = ", ".join(f"9.9.{i % 256}.{i % 200}" for i in range(20_000))
    assert client_id(XFF, [spoof + ", 1.2.3.4"], None) == "1.2.3.4"
