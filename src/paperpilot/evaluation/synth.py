"""Synthetic question generation: one question per passage, asked of an LLM as JSON."""

import hashlib
import json
import re
from typing import Any, Protocol

from paperpilot.evaluation.llm import LLMRequest, request_key
from paperpilot.evaluation.schema import Question, Split

PROMPT_VERSION = "synth-v1"
KIND = "synth"
TEMPERATURE = 0.3
MAX_TOKENS = 512


class PassageLike(Protocol):
    """The fields of a passage this module needs (see `evaluation.passages.Passage`)."""

    @property
    def passage_id(self) -> str: ...
    @property
    def paper_id(self) -> str: ...
    @property
    def title(self) -> str: ...
    @property
    def section(self) -> str: ...
    @property
    def text(self) -> str: ...


SYSTEM_PROMPT = """\
You write search questions for evaluating a retrieval system over AI research papers.
Given one passage from a paper, write ONE question that a researcher might type into a search
engine, which this passage answers.

Rules:
1. The question must be answerable from the passage alone.
2. Name the specific method, model, dataset or technique. Never write "this paper", \
"the authors", "the passage", "this work" or "the proposed method": the question must make \
sense to someone who has not seen the passage.
3. 8 to 30 words.
4. Use your own words: do not copy any phrase of 3 or more consecutive words from the passage \
(names of methods, models and datasets are fine).
5. "evidence" is ONE sentence copied verbatim from the passage that answers the question.
6. If the passage has no clear, specific fact to ask about (e.g. it is a reference list, a \
table fragment or only generic statements), return {"skip": true}.

Reply with JSON only, no other text:
{"question": "...", "answer": "...", "evidence": "..."}
or
{"skip": true}"""


def text_hash(text: str) -> str:
    """Short content hash of a passage: part of the cache keys, so a changed passage (new
    parser, new passage selection) is asked again instead of reusing an answer about old text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def item_id(passage: PassageLike) -> str:
    return f"{passage.passage_id}:{text_hash(passage.text)}"


def build_request(passage: PassageLike, model: str) -> LLMRequest:
    user = f"Paper title: {passage.title}\nSection: {passage.section}\n\nPassage:\n{passage.text}"
    return LLMRequest(
        key=request_key(KIND, model, PROMPT_VERSION, item_id(passage)),
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )


_THINK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Find the first JSON object in an LLM reply (handles <think> blocks, fences, chatter).

    A reply cut off by max_tokens (finish_reason "length") still parses when its first JSON
    object is complete: only the text after it was lost.
    """
    text = _THINK.sub("", text)
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    decoder = json.JSONDecoder()
    for cand in candidates:
        for i, ch in enumerate(cand):
            if ch != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(cand[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def parse_response(text: str) -> dict[str, Any] | None:
    """`{"skip": True}`, `{"question", "answer", "evidence"}` (stripped strings), or None."""
    obj = extract_json_object(text)
    if obj is None:
        return None
    if obj.get("skip") is True:
        return {"skip": True}
    fields = {}
    for name in ("question", "answer", "evidence"):
        value = obj.get(name)
        if not isinstance(value, str) or not value.strip():
            return None
        fields[name] = value.strip()
    return fields


def make_question(passage: PassageLike, parsed: dict[str, Any], split: Split) -> Question:
    question = parsed["question"]
    digest = hashlib.sha256((passage.passage_id + question).encode("utf-8")).hexdigest()
    return Question(
        query_id=f"synth:{digest[:12]}",
        query=question,
        raw_question=question,
        answer=parsed.get("answer"),
        source="synthetic",
        paper_id=passage.paper_id,
        evidence=[parsed["evidence"]],
        split=split,
    )
