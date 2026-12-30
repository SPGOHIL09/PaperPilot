import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

from paperpilot.config import Settings
from paperpilot.evaluation.llm import LLMRequest
from paperpilot.serving import errors
from paperpilot.serving.llm import (
    RateLimitedLLM,
    RateLimiter,
    StreamingLiteLLM,
    llm_options,
    map_error,
)

REQ = LLMRequest(
    key="k",
    model="ollama_chat/fake",
    messages=[{"role": "user", "content": "hi"}],
    max_tokens=10,
    temperature=0.0,
)


def _chunk(text: str | None) -> Any:
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


class StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"status {status_code}")
        self.status_code = status_code


class Timeout(Exception):  # named like litellm's timeout error
    pass


def _client(**kwargs: Any) -> tuple[StreamingLiteLLM, list[float]]:
    sleeps: list[float] = []
    return StreamingLiteLLM(sleep=sleeps.append, **kwargs), sleeps


def _patch(monkeypatch: pytest.MonkeyPatch, script: list[Any]) -> list[dict[str, Any]]:
    """Each call to litellm.completion runs the next script item: an exception is raised,
    a list of items is streamed (an exception inside the list is raised mid-stream)."""
    calls: list[dict[str, Any]] = []

    def fake_completion(**kwargs: Any) -> Iterator[Any]:
        calls.append(kwargs)
        step = script[len(calls) - 1]
        if isinstance(step, Exception):
            raise step

        def gen() -> Iterator[Any]:
            for item in step:
                if isinstance(item, Exception):
                    raise item
                yield _chunk(item)

        return gen()

    monkeypatch.setattr(litellm, "completion", fake_completion)
    return calls


def test_streams_pieces_and_skips_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch(monkeypatch, [[None, "Lo", "RA", ""]])
    client, _ = _client(api_key="sk")
    assert list(client.stream(REQ)) == ["Lo", "RA"]
    assert calls[0]["stream"] is True
    assert calls[0]["api_key"] == "sk"
    assert calls[0]["model"] == REQ.model


def test_retries_before_first_token(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch(monkeypatch, [StatusError(503), [None, StatusError(500)], ["ok"]])
    client, sleeps = _client(retries=2)
    assert list(client.stream(REQ)) == ["ok"]
    assert len(calls) == 3
    assert len(sleeps) == 2


def test_no_retry_after_first_token(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch(monkeypatch, [["a", StatusError(503)], ["never"]])
    client, _ = _client(retries=3)
    got: list[str] = []
    with pytest.raises(errors.LLMUnavailable):
        for piece in client.stream(REQ):
            got.append(piece)
    assert got == ["a"]
    assert len(calls) == 1


def test_retries_exhausted_raise_mapped(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch(monkeypatch, [Timeout("slow"), Timeout("slow")])
    client, _ = _client(retries=1)
    with pytest.raises(errors.LLMTimeout) as info:
        list(client.stream(REQ))
    assert info.value.status == 504
    assert len(calls) == 2


def test_non_retryable_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch(monkeypatch, [StatusError(400), ["never"]])
    client, _ = _client(retries=3)
    with pytest.raises(errors.LLMBadReply):
        list(client.stream(REQ))
    assert len(calls) == 1


def test_options_reach_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        llm_model="ollama_chat/fake",
        llm_api_base="http://llm:11434",
        llm_timeout_s=12.5,
        llm_mock_response="mocked",
        llm_num_ctx=4096,
    )
    options = llm_options(settings)
    assert options == {
        "timeout": 12.5,
        "num_ctx": 4096,
        "api_base": "http://llm:11434",
        "mock_response": "mocked",
    }
    calls = _patch(monkeypatch, [["x"]])
    client, _ = _client()
    list(client.stream(REQ.model_copy(update={"options": options})))
    for key, value in options.items():
        assert calls[0][key] == value


def test_options_for_hosted_model() -> None:
    settings = Settings(llm_model="groq/llama", llm_api_base=None, llm_mock_response=None)
    assert llm_options(settings) == {"timeout": settings.llm_timeout_s}


def test_from_settings() -> None:
    client = StreamingLiteLLM.from_settings(Settings(serve_llm_retries=3, serve_llm_rpm=30))
    assert client.retries == 3
    assert client.limiter.interval == 2.0


def test_rate_limiter_spaces_calls() -> None:
    now = [100.0]
    sleeps: list[float] = []
    limiter = RateLimiter(rpm=60, clock=lambda: now[0], sleep=sleeps.append)
    for _ in range(3):
        limiter.acquire()
    assert sleeps == [1.0, 2.0]  # slots at t=100, 101, 102


def test_rate_limiter_off() -> None:
    sleeps: list[float] = []
    limiter = RateLimiter(rpm=0, sleep=sleeps.append)
    for _ in range(5):
        limiter.acquire()
    assert sleeps == []


def test_rate_limiter_is_thread_safe() -> None:
    sleeps: list[float] = []
    lock = threading.Lock()

    def sleep(s: float) -> None:
        with lock:
            sleeps.append(s)

    limiter = RateLimiter(rpm=60, clock=lambda: 0.0, sleep=sleep)
    threads = [threading.Thread(target=limiter.acquire) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(sleeps) == [float(i) for i in range(1, 20)]  # every slot used exactly once


class RateLimitError(Exception):
    pass


class APIConnectionError(Exception):
    pass


class ContextWindowExceededError(Exception):
    pass


class AuthenticationError(Exception):
    pass


class PermissionDeniedError(Exception):
    pass


class TextStatusError(Exception):
    """A provider error with a status code and its own message."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize(
    ("exc", "cls", "status", "code"),
    [
        (RateLimitError("slow down"), errors.LLMRateLimited, 429, "llm_rate_limited"),
        (StatusError(429), errors.LLMRateLimited, 429, "llm_rate_limited"),
        (Timeout("t"), errors.LLMTimeout, 504, "llm_timeout"),
        (TimeoutError("t"), errors.LLMTimeout, 504, "llm_timeout"),
        (APIConnectionError("down"), errors.LLMUnavailable, 503, "llm_unavailable"),
        (ConnectionRefusedError("down"), errors.LLMUnavailable, 503, "llm_unavailable"),
        (StatusError(502), errors.LLMUnavailable, 503, "llm_unavailable"),
        (ContextWindowExceededError("big"), errors.ContextTooLong, 422, "context_too_long"),
        (ValueError("garbage"), errors.LLMBadReply, 502, "llm_bad_reply"),
    ],
)
def test_map_error(exc: Exception, cls: type, status: int, code: str) -> None:
    err = map_error(exc)
    assert isinstance(err, cls)
    assert (err.status, err.code) == (status, code)
    assert err.message


BUDGET = (errors.LLMBudgetExhausted, 503, "llm_budget_exhausted")
UNAVAILABLE = (errors.LLMUnavailable, 503, "llm_unavailable")
BAD_REPLY = (errors.LLMBadReply, 502, "llm_bad_reply")
RATE_LIMITED = (errors.LLMRateLimited, 429, "llm_rate_limited")


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (StatusError(402), BUDGET),
        (TextStatusError(402, "payment required"), BUDGET),
        (TextStatusError(403, "Spending Limit reached for this key"), BUDGET),
        (TextStatusError(403, "Insufficient balance"), BUDGET),
        (TextStatusError(403, "monthly QUOTA exceeded"), BUDGET),
        (TextStatusError(403, "check your billing details"), BUDGET),
        (PermissionDeniedError("budget exhausted"), BUDGET),
        (TextStatusError(403, "forbidden"), BAD_REPLY),  # a bare status, as before
        (PermissionDeniedError("not allowed for this model"), UNAVAILABLE),
        (StatusError(403), BAD_REPLY),
        (AuthenticationError("invalid key, check your balance"), UNAVAILABLE),  # 401 by name
        (TextStatusError(401, "invalid api key"), BAD_REPLY),
        (TextStatusError(429, "quota exceeded"), RATE_LIMITED),
        (RateLimitError("insufficient quota"), RATE_LIMITED),
    ],
)
def test_map_error_budget(exc: Exception, expected: tuple[type, int, str]) -> None:
    cls, status, code = expected
    err = map_error(exc)
    assert isinstance(err, cls)
    assert (err.status, err.code) == (status, code)


def test_budget_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch(monkeypatch, [StatusError(402), ["never"]])
    client, _ = _client(retries=2)
    with pytest.raises(errors.LLMBudgetExhausted):
        list(client.stream(REQ))
    assert len(calls) == 1


def test_map_error_passes_serving_errors_through() -> None:
    err = errors.Busy()
    assert map_error(err) is err


def test_bad_stream_chunk_is_bad_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_completion(**kwargs: Any) -> Iterator[Any]:
        yield SimpleNamespace(choices=[])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    client, _ = _client(retries=2)
    with pytest.raises(errors.LLMBadReply):
        list(client.stream(REQ))


def test_error_classes() -> None:
    expected = {
        errors.LLMUnavailable: (503, "llm_unavailable"),
        errors.LLMTimeout: (504, "llm_timeout"),
        errors.LLMBadReply: (502, "llm_bad_reply"),
        errors.LLMRateLimited: (429, "llm_rate_limited"),
        errors.LLMBudgetExhausted: (503, "llm_budget_exhausted"),
        errors.Busy: (429, "busy"),
        errors.ContextTooLong: (422, "context_too_long"),
        errors.UnknownPaper: (404, "unknown_paper"),
        errors.ModeUnavailable: (422, "mode_unavailable"),
        errors.NotReady: (503, "not_ready"),
        errors.Unauthorized: (401, "unauthorized"),
        errors.ValidationFailed: (422, "validation_error"),
        errors.Internal: (500, "internal_error"),
    }
    for cls, (status, code) in expected.items():
        err = cls("msg")
        assert isinstance(err, errors.ServingError)
        assert (err.status, err.code, err.message) == (status, code, "msg")
    base = errors.ServingError(418, "teapot", "short and stout")
    assert (base.status, base.code, str(base)) == (418, "teapot", "short and stout")


# ---------- secrets never reach the API error message ----------

LEAKY = (
    "AuthenticationError: Incorrect API key provided: sk-secret-llm. "
    "POST http://user:hunter2@host:11434/api/chat failed; "
    "headers {'Authorization': 'Bearer gsk_abcdefghijklmnop1234'} api_key=sk-proj-0123456789abcdef"
)


def _assert_clean(message: str) -> None:
    for leak in ("sk-secret-llm", "hunter2", "user:", "gsk_abcdefghijklmnop1234", "sk-proj-0123"):
        assert leak not in message, message
    assert len(message) <= 300


class AuthenticationError(Exception):
    pass


def test_map_error_redacts_keys_and_url_credentials() -> None:
    err = map_error(AuthenticationError(LEAKY), secrets=("sk-secret-llm",))
    assert isinstance(err, errors.LLMUnavailable)
    _assert_clean(err.message)
    assert "http://***@host:11434" in err.message
    assert "Bearer ***" in err.message


def test_map_error_redacts_without_configured_secrets_and_truncates() -> None:
    err = map_error(ValueError("x" * 1000 + " sk-abcdefghijklmnopqrstuvwxyz"))
    _assert_clean(err.message)
    assert err.message.endswith("...")


def test_stream_errors_are_redacted_with_the_settings_keys(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        data_dir=tmp_path,
        llm_api_key="custom-key-without-prefix",  # only masked because it is configured
        serve_llm_retries=0,
    )
    _patch(monkeypatch, [AuthenticationError("bad key custom-key-without-prefix " + LEAKY)])
    llm = StreamingLiteLLM.from_settings(settings)
    with pytest.raises(errors.LLMUnavailable) as info:
        list(llm.stream(REQ))
    _assert_clean(info.value.message)
    assert "custom-key-without-prefix" not in info.value.message


class _ClosableStream:
    """A provider stream with `close()`, like litellm's `CustomStreamWrapper`."""

    def __init__(self, items: list[Any]) -> None:
        self.items = iter(items)
        self.closed = False

    def __iter__(self) -> "_ClosableStream":
        return self

    def __next__(self) -> Any:
        return next(self.items)

    def close(self) -> None:
        self.closed = True


def test_provider_stream_closed_when_the_consumer_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _ClosableStream([_chunk("a"), _chunk("b"), _chunk("c")])
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: provider)
    client, _ = _client()
    stream = client.stream(REQ)
    assert next(stream) == "a"
    assert not provider.closed
    stream.close()  # GeneratorExit: the client went away
    assert provider.closed


def test_provider_stream_closed_after_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _ClosableStream([_chunk("a"), SimpleNamespace(choices=[])])
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: provider)
    client, _ = _client(retries=0)
    with pytest.raises(errors.LLMBadReply):
        list(client.stream(REQ))
    assert provider.closed


def test_bad_stream_chunk_message_is_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_completion(**kwargs: Any) -> Iterator[Any]:
        yield SimpleNamespace(choices=[], key="my-configured-key", url="http://u:pw@h", x="y" * 500)

    monkeypatch.setattr(litellm, "completion", fake_completion)
    client, _ = _client(retries=0, secrets=["my-configured-key"])
    with pytest.raises(errors.LLMBadReply) as err:
        list(client.stream(REQ))
    message = err.value.message
    assert "my-configured-key" not in message and "pw@" not in message
    assert len(message) <= 300


def test_shared_rate_limiter_spaces_ask_and_stream_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(60, clock=lambda: now[0], sleep=sleep)  # one call per second

    class Inner:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, req: LLMRequest) -> str:
            self.calls += 1
            return "ok"

    inner = Inner()
    ask = RateLimitedLLM(inner, limiter)
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: iter([_chunk("x")]))
    stream = StreamingLiteLLM(limiter=limiter, sleep=sleep, rpm=0)
    assert stream.limiter is limiter

    assert ask.complete(REQ) == "ok"
    assert list(stream.stream(REQ)) == ["x"]  # waits for the slot after /v1/ask's call
    assert ask.complete(REQ) == "ok"
    assert inner.calls == 2
    assert waits == [pytest.approx(1.0), pytest.approx(1.0)]
