import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.evaluation.llm import JsonlCache, LLMRequest, request_key
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Hit
from paperpilot.rag import pipeline as rag_pipeline
from paperpilot.rag.pipeline import (
    ContextTooLongError,
    EmptyReplyError,
    RagPipeline,
    answer_key,
    estimate_tokens,
)
from paperpilot.rag.prompt import (
    PROMPT_VERSION,
    PROMPTS,
    SYSTEM_PROMPT,
    build_messages,
    is_abstention,
    parse_citations,
)

ROOT = Path(__file__).resolve().parents[1]


def _chunk(i: int, text: str = "LoRA freezes the weights and trains low-rank updates.") -> Chunk:
    return Chunk(
        chunk_id=f"2106.0968{i}#000{i}",
        paper_id=f"2106.0968{i}",
        title=f"Paper {i}",
        section=f"Method > Part {i}",
        text=text,
    )


CHUNKS = [_chunk(1), _chunk(2), _chunk(3)]


class FakeSearcher:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.calls: list[tuple[str, int, str]] = []

    def search(self, query: str, k: int = 5, mode: Any = "hybrid") -> list[Hit]:
        self.calls.append((query, k, mode))
        return [Hit(c, 1.0) for c in self.chunks[:k]]


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.requests: list[LLMRequest] = []

    def complete(self, req: LLMRequest) -> str:
        self.requests.append(req)
        return self.reply


def _rag(reply: str, cache: JsonlCache | None = None, **kwargs: Any) -> RagPipeline:
    return RagPipeline(FakeSearcher(CHUNKS), FakeLLM(reply), "ollama/fake", cache=cache, **kwargs)


# ---------- prompt ----------


def test_build_messages_numbers_passages() -> None:
    messages = build_messages("What does LoRA freeze?", CHUNKS[:2])
    assert messages[0]["role"] == "system"
    assert "I don't know." in messages[0]["content"]
    user = messages[1]["content"]
    assert "[1] Paper 1 § Method > Part 1\nLoRA freezes" in user
    assert "[2] Paper 2 § Method > Part 2" in user
    assert "[3]" not in user
    assert user.endswith("Question: What does LoRA freeze?")


@pytest.mark.parametrize(
    ("text", "valid", "invalid"),
    [
        ("No citations here.", [], []),
        ("A [1][3].", [1, 3], []),
        ("A [1, 2]. B [2;3]. C [ 1 ].", [1, 2, 3], []),
        ("A [3] then [1] then [3].", [3, 1], []),
        ("A [0] and [4], [2, 7].", [2], [0, 4, 7]),
        ("Not citations: [a], [], [1-2], arr[i].", [], []),
        # Far above the passage count: years and the papers' own reference numbers, ignored.
        ("Since [2019], see [39] and [1, 2020]; [8] is a typo.", [1], [8]),
        ("A [9].", [], []),
    ],
)
def test_parse_citations(text: str, valid: list[int], invalid: list[int]) -> None:
    assert parse_citations(text, 3) == (valid, invalid)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I don't know.", True),
        ("  i don\u2019t know  ", True),
        ('"I do not know."', True),
        ("I don't know. The passages do not specify the rank.", True),
        ("I don't know. [1][2]", True),
        ("I DON'T KNOW", True),
        ("\u201cI don\u2019t know.\u201d", True),
        ("I do not know!", True),
        ("I dont know.", True),
        ("I don't know the exact rank, but it is 8 [1].", False),
        ("They don't know which rank works best [1].", False),
        ("LoRA uses rank 8 [1]. I don't know more.", False),
        ("", False),
        ("LoRA freezes the weights [1].", False),
    ],
)
def test_is_abstention(text: str, expected: bool) -> None:
    assert is_abstention(text) is expected


# ---------- pipeline ----------


def test_answer_maps_citations_to_chunk_ids() -> None:
    rag = _rag("It freezes the weights [2] and trains updates [3][7].", k=3, mode="bm25")
    result = rag.answer("What does LoRA freeze?")
    assert rag.searcher.calls == [("What does LoRA freeze?", 3, "bm25")]  # type: ignore[attr-defined]
    assert [c.n for c in result.citations] == [2, 3]
    assert [c.chunk_id for c in result.citations] == [CHUNKS[1].chunk_id, CHUNKS[2].chunk_id]
    assert result.citations[0].title == "Paper 2"
    assert result.invalid_citations == [7]
    assert result.context_chunk_ids == [c.chunk_id for c in CHUNKS]
    assert not result.abstained
    assert (result.model, result.prompt_version) == ("ollama/fake", PROMPT_VERSION)


def test_answer_from_uses_given_chunks_and_abstains() -> None:
    rag = _rag("I don't know.", options={"num_ctx": 4096})
    result = rag.answer_from("q", [CHUNKS[2]])
    assert result.abstained and result.citations == []
    assert result.context_chunk_ids == [CHUNKS[2].chunk_id]
    req = rag.llm.requests[0]  # type: ignore[attr-defined]
    assert req.options == {"num_ctx": 4096}
    assert req.temperature == 0.0
    assert rag.searcher.calls == []  # type: ignore[attr-defined]


def test_no_chunks_abstains_without_llm_call() -> None:
    rag = _rag("unused")
    result = rag.answer_from("q", [])
    assert result.abstained
    assert rag.llm.requests == []  # type: ignore[attr-defined]


def test_cache_hit_makes_no_llm_call(tmp_path: Path) -> None:
    rag = _rag("Answer [1].", cache=JsonlCache(tmp_path, "rag"))
    first = rag.answer_from("q", CHUNKS)
    again = _rag("other", cache=JsonlCache(tmp_path, "rag")).answer_from("q", CHUNKS)
    assert len(rag.llm.requests) == 1  # type: ignore[attr-defined]
    assert again.answer == first.answer == "Answer [1]."


def test_empty_reply_is_an_error_and_not_cached(tmp_path: Path) -> None:
    rag = _rag("  \n", cache=JsonlCache(tmp_path, "rag"))
    with pytest.raises(EmptyReplyError):
        rag.answer_from("q", CHUNKS)
    assert len(JsonlCache(tmp_path, "rag")) == 0
    # An empty reply cached by an older version counts as a miss: the LLM is asked again.
    req = rag.request("q", CHUNKS)
    JsonlCache(tmp_path, "rag").put(req.key, "ollama/fake", "")
    fresh = _rag("Answer [1].", cache=JsonlCache(tmp_path, "rag"))
    assert fresh.cached(req) is None
    assert fresh.answer_from("q", CHUNKS).answer == "Answer [1]."
    assert len(fresh.llm.requests) == 1  # type: ignore[attr-defined]


def test_cache_key_changes_with_context_query_and_model() -> None:
    ids = [c.chunk_id for c in CHUNKS]
    base = answer_key("m", "q", ids)
    assert base == answer_key("m", "q", list(ids))
    assert base != answer_key("m", "q", ids[:2])
    assert base != answer_key("m", "q", list(reversed(ids)))
    assert base != answer_key("m", "q2", ids)
    assert base != answer_key("m2", "q", ids)


def test_cache_miss_when_context_changes(tmp_path: Path) -> None:
    rag = _rag("Answer [1].", cache=JsonlCache(tmp_path, "rag"))
    rag.answer_from("q", CHUNKS)
    rag.answer_from("q", CHUNKS[:2])
    assert len(rag.llm.requests) == 2  # type: ignore[attr-defined]


def test_context_overflow_raises() -> None:
    long = [_chunk(i, "word " * 2000) for i in range(1, 4)]
    assert estimate_tokens(build_messages("q", long)) > 6000
    rag = _rag("x", options={"num_ctx": 4096}, max_tokens=300)
    with pytest.raises(ContextTooLongError):
        rag.answer_from("q", long)
    assert rag.llm.requests == []  # type: ignore[attr-defined]
    assert _rag("x").answer_from("q", long).answer == "x"  # no num_ctx: no check


# ---------- prompt versions ----------

# sha256 of the rag-v1 system prompt and one rag-v1 cache key, recorded before the prompt
# registry existed: the answers cached with rag-v1 must stay reachable.
RAG_V1_SHA256 = "890869c29ed00165ba6ecca61d05fa6f655a6c68f6328bfac164ff6c72b31889"
RAG_V1_KEY = "bf3102942e6fd2763d1ba2dca03cf32872ea76f9b600bfbd41b1a27befd10cbb"


def test_rag_v1_prompt_and_key_unchanged() -> None:
    assert PROMPTS["rag-v1"] is SYSTEM_PROMPT and PROMPT_VERSION == "rag-v1"
    assert hashlib.sha256(PROMPTS["rag-v1"].encode()).hexdigest() == RAG_V1_SHA256
    ids = ["2106.09685#0001", "2106.09685#0002"]
    key = answer_key("ollama_chat/qwen2.5:7b", "What does LoRA freeze?", ids)
    assert key == RAG_V1_KEY
    assert answer_key("ollama_chat/qwen2.5:7b", "What does LoRA freeze?", ids, "rag-v1") == key
    assert answer_key("ollama_chat/qwen2.5:7b", "What does LoRA freeze?", ids, "rag-v2") != key


def test_rag_v2_prompt() -> None:
    assert set(PROMPTS) == {"rag-v1", "rag-v2"}
    v2 = build_messages("Is it frozen?", CHUNKS[:1], "rag-v2")[0]["content"]
    assert '"Yes" or "No"' in v2 and "I don't know." in v2 and "[n]" in v2
    assert build_messages("q", CHUNKS[:1])[0]["content"] == SYSTEM_PROMPT
    with pytest.raises(ValueError, match="prompt version"):
        build_messages("q", CHUNKS[:1], "rag-v9")
    with pytest.raises(ValueError, match="prompt version"):
        _rag("x", prompt_version="rag-v9")


def test_prompt_version_changes_request_and_cache(tmp_path: Path) -> None:
    v1 = _rag("v1 answer [1].", cache=JsonlCache(tmp_path, "rag"))
    v2 = _rag("v2 answer [1].", cache=JsonlCache(tmp_path, "rag"), prompt_version="rag-v2")
    a1, a2 = v1.answer_from("q", CHUNKS), v2.answer_from("q", CHUNKS)
    assert (a1.answer, a2.answer) == ("v1 answer [1].", "v2 answer [1].")  # no shared cache entry
    assert (a1.prompt_version, a2.prompt_version) == ("rag-v1", "rag-v2")
    assert v2.llm.requests[0].messages[0]["content"] == PROMPTS["rag-v2"]  # type: ignore[attr-defined]


def test_old_cache_entries_still_hit(tmp_path: Path) -> None:
    """An answer cached with the pre-registry key (rag-v1) is served without an LLM call."""
    ids = [c.chunk_id for c in CHUNKS]
    old_key = request_key("rag", "ollama/fake", "rag-v1", json.dumps(["q", ids]))
    JsonlCache(tmp_path, "rag").put(old_key, "ollama/fake", "Cached [1].")
    rag = _rag("fresh", cache=JsonlCache(tmp_path, "rag"))
    assert rag.answer_from("q", CHUNKS).answer == "Cached [1]."
    assert rag.llm.requests == []  # type: ignore[attr-defined]


def test_real_rag_cache_hits_for_baseline_answers() -> None:
    """Every baseline answer in data/rag/answers_val.jsonl is in the rag-v1 cache under the
    current key (skipped when the DVC outputs are not pulled)."""
    rows_path = ROOT / "data" / "rag" / "answers_val.jsonl"
    cache_dir = ROOT / "data" / "rag" / "llm_cache"
    metrics = ROOT / "metrics" / "eval_answers.json"
    if not (rows_path.exists() and (cache_dir / "rag.jsonl").exists() and metrics.exists()):
        pytest.skip("Part 4 baseline outputs not present")
    model = json.loads(metrics.read_text())["llm_model"]
    cache = JsonlCache(cache_dir, "rag")
    checked = 0
    for line in rows_path.open():
        row = json.loads(line)
        for ctx in row["contexts"].values():
            if ctx["status"] != "ok" or not ctx["context_chunk_ids"]:
                continue
            assert answer_key(model, row["query"], ctx["context_chunk_ids"]) in cache
            checked += 1
    assert checked > 0


# ---------- CLI ----------


def test_ask_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_load_rag(
        settings: Any,
        k: Any = None,
        mode: Any = None,
        use_cache: bool = True,
        prompt_version: Any = None,
    ) -> RagPipeline:
        seen.update(k=k, mode=mode, prompt_version=prompt_version, use_cache=use_cache)
        return _rag("It freezes the weights [1] [5].", k=k or 5, mode=mode or "dense")

    monkeypatch.setattr(rag_pipeline, "load_rag", fake_load_rag)
    result = CliRunner().invoke(
        app,
        [
            "ask", "What does LoRA freeze?", "-k", "2", "--mode", "hybrid", "--show-context",
            "--prompt-version", "rag-v2",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    # No cache: `ask` must not write into data/rag/llm_cache (the eval's DVC output).
    assert seen == {"k": 2, "mode": "hybrid", "prompt_version": "rag-v2", "use_cache": False}
    assert "[2] 2106.09682#0002" in result.stdout  # context shown
    assert "It freezes the weights [1] [5]." in result.stdout
    assert "Sources:" in result.stdout and f"({CHUNKS[0].chunk_id})" in result.stdout
    assert "[5]" in result.stderr


def test_ask_cli_rejects_bad_mode() -> None:
    result = CliRunner().invoke(app, ["ask", "q", "--mode", "fuzzy"])
    assert result.exit_code != 0
    result = CliRunner().invoke(app, ["ask", "q", "--prompt-version", "rag-v9"])
    assert result.exit_code != 0
    assert CliRunner().invoke(app, ["ask", "q", "-k", "0"]).exit_code != 0


@pytest.mark.parametrize(
    ("reply", "options", "message"),
    [("x", {"num_ctx": 100}, "exceed num_ctx"), ("  ", {}, "empty answer")],
)
def test_ask_cli_reports_llm_errors_cleanly(
    monkeypatch: pytest.MonkeyPatch, reply: str, options: dict[str, int], message: str
) -> None:
    monkeypatch.setattr(rag_pipeline, "load_rag", lambda *a, **kw: _rag(reply, options=options))
    result = CliRunner().invoke(app, ["ask", "What does LoRA freeze?"])
    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert message in result.stderr and "Traceback" not in result.output
