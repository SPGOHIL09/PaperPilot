import json
import sys
import types
from pathlib import Path

import pytest

from paperpilot.evaluation import llm
from paperpilot.evaluation.llm import (
    JsonlCache,
    LiteLLMClient,
    LLMRequest,
    export_requests,
    import_responses,
    request_key,
)


def _req(item: str, model: str = "ollama/qwen2.5:7b") -> LLMRequest:
    return LLMRequest(
        key=request_key("synth", model, "synth-v1", item),
        model=model,
        messages=[{"role": "user", "content": f"question about {item}"}],
        max_tokens=64,
        temperature=0.3,
    )


class FakeClient:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, req: LLMRequest) -> str:
        self.calls += 1
        return f"answer for {req.key}"


def _cached_complete(client: FakeClient, cache: JsonlCache, req: LLMRequest) -> str:
    text = cache.get(req.key)
    if text is None:
        text = client.complete(req)
        cache.put(req.key, req.model, text)
    return text


def test_request_key_changes_with_model_and_prompt_version() -> None:
    base = request_key("synth", "m1", "synth-v1", "p#0")
    assert base == request_key("synth", "m1", "synth-v1", "p#0")
    assert len(base) == 64
    assert base != request_key("synth", "m2", "synth-v1", "p#0")
    assert base != request_key("synth", "m1", "synth-v2", "p#0")
    assert base != request_key("judge", "m1", "synth-v1", "p#0")
    assert base != request_key("synth", "m1", "synth-v1", "p#1")


def test_cache_roundtrip(tmp_path: Path) -> None:
    cache = JsonlCache(tmp_path, "synth")
    cache.put("k1", "m", "text 1")
    cache.put("k2", "m", "text 2")
    reopened = JsonlCache(tmp_path, "synth")
    assert reopened.get("k1") == "text 1"
    assert "k2" in reopened
    assert reopened.get("missing") is None
    assert len(reopened) == 2


def test_cache_tolerates_truncated_last_line(tmp_path: Path) -> None:
    path = tmp_path / "synth.jsonl"
    path.write_text(json.dumps({"key": "k1", "model": "m", "text": "ok"}) + '\n{"key": "k2", "mo')
    cache = JsonlCache(tmp_path, "synth")
    assert cache.get("k1") == "ok"
    assert "k2" not in cache
    cache.put("k3", "m", "new")  # must start on a new line
    reopened = JsonlCache(tmp_path, "synth")
    assert reopened.get("k3") == "new"
    assert reopened.get("k1") == "ok"


def test_cache_hit_makes_no_call(tmp_path: Path) -> None:
    cache = JsonlCache(tmp_path, "synth")
    client = FakeClient()
    req = _req("p#0")
    first = _cached_complete(client, cache, req)
    second = _cached_complete(client, JsonlCache(tmp_path, "synth"), req)
    assert first == second
    assert client.calls == 1


def test_export_import_roundtrip_skips_unknown_and_duplicates(tmp_path: Path) -> None:
    reqs = [_req("p#0"), _req("p#1")]
    req_path = tmp_path / "batches" / "synth_requests.jsonl"
    assert export_requests(reqs, req_path) == 2
    exported = [LLMRequest.model_validate_json(line) for line in req_path.read_text().splitlines()]
    assert exported == reqs

    resp_path = tmp_path / "synth_responses.jsonl"
    rows = [
        {"key": reqs[0].key, "text": "a0"},
        {"key": "unknown", "text": "zz"},
        {"key": reqs[1].key, "text": "a1"},
        {"key": reqs[1].key, "text": "dup"},
    ]
    resp_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    cache = JsonlCache(tmp_path / "cache", "synth")
    assert import_responses(resp_path, cache, requests=exported) == {
        "imported": 2,
        "duplicates": 1,
        "ignored_unknown_keys": 1,
        "unusable": 0,
        "unreadable": 0,
    }
    assert cache.get(reqs[0].key) == "a0"
    assert cache.get(reqs[1].key) == "a1"
    assert "unknown" not in cache
    # Importing again adds nothing; the model comes from the request.
    assert import_responses(resp_path, cache, requests=exported)["imported"] == 0
    row = json.loads((tmp_path / "cache" / "synth.jsonl").read_text().splitlines()[0])
    assert row["model"] == reqs[0].model


def test_import_counts_errored_and_cut_off_rows(tmp_path: Path) -> None:
    reqs = [_req("p#0"), _req("p#1")]
    resp_path = tmp_path / "synth_responses.jsonl"
    rows = [
        {"key": reqs[0].key, "text": "", "error": "RuntimeError('CUDA error')"},
        {"key": reqs[1].key, "text": '{"skip": true} and th', "finish_reason": "length"},
    ]
    resp_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cache = JsonlCache(tmp_path / "cache", "synth")
    counts = import_responses(resp_path, cache, requests=reqs)
    assert (counts["imported"], counts["unusable"]) == (1, 1)
    assert reqs[0].key not in cache  # stays a miss: counted by `eval synth`, retried by --live
    assert cache.get(reqs[1].key) == '{"skip": true} and th'  # cut off: the parser decides


class RateLimitError(Exception):
    status_code = 429


def _fake_litellm(monkeypatch: pytest.MonkeyPatch, outcomes: list[object]) -> list[dict]:
    calls: list[dict] = []

    def completion(**kwargs: object) -> object:
        calls.append(kwargs)
        out = outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        msg = types.SimpleNamespace(content=out)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion))
    return calls


def test_retry_on_429_with_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_litellm(monkeypatch, [RateLimitError("slow down"), "hello"])
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    client = LiteLLMClient("groq/x", rpm=0, api_key="secret", max_retries=3, base_delay=2.0)
    assert client.complete(_req("p#0", model="groq/x")) == "hello"
    assert len(calls) == 2
    assert calls[0]["api_key"] == "secret"
    assert calls[0]["temperature"] == 0.3
    assert len(sleeps) == 1 and 1.0 <= sleeps[0] <= 2.0


def test_options_are_passed_to_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_litellm(monkeypatch, ["a", "b"])
    client = LiteLLMClient("ollama/x", rpm=0)
    req = _req("p#0").model_copy(update={"options": {"num_ctx": 8192, "max_tokens": 1}})
    assert client.complete(req) == "a"
    assert calls[0]["num_ctx"] == 8192
    assert calls[0]["max_tokens"] == 64  # the request's own fields win over options
    client.complete(_req("p#1"))
    assert "num_ctx" not in calls[1]
    assert _req("p#2").options == {} and _req("p#2").options is not _req("p#3").options


def test_no_retry_on_client_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class BadRequest(Exception):
        status_code = 400

    calls = _fake_litellm(monkeypatch, [BadRequest("bad"), "never"])
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(BadRequest):
        LiteLLMClient("groq/x", rpm=0).complete(_req("p#0"))
    assert len(calls) == 1


def test_gives_up_after_max_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_litellm(monkeypatch, [RateLimitError("1"), RateLimitError("2"), RateLimitError("3")])
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    with pytest.raises(RateLimitError):
        LiteLLMClient("groq/x", rpm=0, max_retries=2, base_delay=1.0).complete(_req("p#0"))
    assert len(sleeps) == 2 and sleeps[1] > 0.9  # second delay doubled (with jitter >= 0.5)


def test_rpm_limiter_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_litellm(monkeypatch, ["a", "b"])
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    client = LiteLLMClient("groq/x", rpm=60)
    client.complete(_req("p#0"))
    client.complete(_req("p#1"))
    assert len(sleeps) == 1 and 0 < sleeps[0] <= 1.0
