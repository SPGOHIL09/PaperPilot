"""Answer-quality metrics for Part 4: deterministic overlap checks and two LLM judges.

Deterministic (no LLM, reproducible):
- `clean_reference` removes S2ORC placeholders (`BIBREF19`, `TABREF3`, ...) from a QASPER answer;
  an answer that was only placeholders ("BIBREF19; BIBREF20") has nothing left to compare.
- `token_recall`: share of the reference's normalized words that the answer contains. Recall, not
  F1: a generated answer is a sentence or two, longer than a short reference span, and F1 would
  punish that extra (correct) wording.
- `token_f1`: SQuAD-style F1 of the answer's words against the reference's. Reported next to
  recall: a long answer that buries the reference raises recall but lowers F1.
- `yes_no_match`: for yes/no references only, does the answer start with the same yes/no?
  (leading citations "[1]" and quotes are skipped); `opens_yes_no` says whether it starts with
  yes / no at all.
- `answer_words`, `is_hedge`: length and hedging ("may", "not explicitly stated", ...) of an
  answer, guardrails for a prompt change that makes answers longer or vaguer.

LLM judges (`settings.judge_model`), two SEPARATE prompts with one field each. Part 3 showed that
Llama 3.1 8B asked for several fields in one reply contradicts itself, so each decision gets its
own request:
- correct-v1: question + cleaned reference + answer, no passages. Score 1 / 0.5 / 0. Kept
  selectable and unchanged; it failed the hand audit (too lenient at 1.0).
- correct-v2 (default, `settings.judge_correct_version`): same inputs and field, stricter
  rubric: 1 only if ALL key facts of the reference are there; "the information is not given"
  answers are 0. The version is part of the cache key.
- faithful-v1: answer + the passages it cites, no reference. Is every claim supported? Bug kept
  for reproducibility: the passages are relabelled [1]..[m] in citation order while the answer
  keeps its original [n], so "[3]" in the answer points at no passage of that number.
- faithful-v2 (default, `settings.judge_faithful_version`): same inputs, each passage labelled
  with the number the answer cites it by. The version is part of the cache key.
Parsers return None for unparseable or malformed replies; callers count those, never guess.
"""

import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from paperpilot.evaluation.align import normalize
from paperpilot.evaluation.llm import JsonlCache, LLMClient, LLMRequest, request_key
from paperpilot.evaluation.synth import extract_json_object, text_hash

CORRECT_PROMPT_VERSION = "correct-v2"  # the default (settings.judge_correct_version)
FAITHFUL_PROMPT_VERSION = "faithful-v2"  # the default (settings.judge_faithful_version)
CORRECT_KIND = "correct"
FAITHFUL_KIND = "faithful"
TEMPERATURE = 0.0
MAX_TOKENS = 256
CORRECT_SCORES = (0.0, 0.5, 1.0)

_REF = re.compile(r"\b(?:BIB|TAB|FIG|SEC|EQ)REF\d+\b")  # S2ORC placeholders, as in align.py
_SPACES = re.compile(r"\s+")
_ARTICLES = {"a", "an", "the"}
_SEP = "\x1f"  # joins texts before hashing them into a cache key
# Citation markers "[1]", "[1, 2]" in a generated answer: not words of the answer.
_CITATION_MARK = re.compile(r"\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]")


def clean_reference(text: str | None) -> str | None:
    """`text` without reference placeholders; None if no word is left (or `text` is None)."""
    if text is None:
        return None
    cleaned = _SPACES.sub(" ", _REF.sub(" ", text)).strip()
    # Placeholders joined by separators ("BIBREF19; BIBREF20") leave only punctuation.
    if not any(ch.isalnum() for ch in cleaned):
        return None
    # Tidy what the removal leaves around punctuation: "in Table ." -> "in Table."
    return re.sub(r"\s+([.,;:)])", r"\1", cleaned)


def _tokens(text: str) -> list[str]:
    """Lowercase words without placeholders, LaTeX, punctuation or articles (SQuAD-style)."""
    return [w for w in normalize(text) if w not in _ARTICLES]


def _answer_tokens(answer: str) -> list[str]:
    """`_tokens` of the answer without its citation markers ("[1]" is not the word "1")."""
    return _tokens(_CITATION_MARK.sub(" ", answer))


def token_recall(reference: str, answer: str) -> float | None:
    """Share of the reference's tokens found in the answer (with multiplicity), 0..1.

    None if the reference has no tokens (e.g. only placeholders): the metric does not apply.
    """
    ref = Counter(_tokens(reference))
    total = sum(ref.values())
    if total == 0:
        return None
    found = ref & Counter(_answer_tokens(answer))
    return sum(found.values()) / total


def token_f1(reference: str, answer: str) -> float | None:
    """SQuAD-style token F1 of the answer against the reference, 0..1.

    None if the reference has no tokens (the metric does not apply).
    """
    ref = Counter(_tokens(reference))
    if not ref:
        return None
    ans = Counter(_answer_tokens(answer))
    common = sum((ref & ans).values())
    if common == 0:
        return 0.0
    precision = common / sum(ans.values())
    recall = common / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


# Leading whitespace, quotes, markdown emphasis and citations ("[1]", "[1, 2]") before the first
# word: "[1] Yes, ..." and '"No."' open with yes / no.
_LEADING = re.compile(
    r"""^(?:[\s"'\u201c\u201d\u2018\u2019`*_]|\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\])+"""
)


def _yes_no(text: str) -> str | None:
    words = _tokens(_LEADING.sub("", text))
    return words[0] if words and words[0] in ("yes", "no") else None


def is_yes_no_reference(reference: str) -> bool:
    """True for QASPER's yes/no answers: the reference is exactly "Yes" or "No"."""
    return _tokens(reference) in (["yes"], ["no"])


def opens_yes_no(answer: str) -> bool:
    """Does the answer start with yes or no (after leading citations and quotes)?"""
    return _yes_no(answer) is not None


def yes_no_match(reference: str, answer: str) -> bool | None:
    """For a yes/no reference: does the answer open with the same yes/no? None otherwise.

    The reference must be exactly "Yes" or "No" (QASPER's yes/no answers). An answer that does
    not open with yes or no ("The paper does not say") counts as a mismatch.
    """
    if not is_yes_no_reference(reference):
        return None
    return _yes_no(answer) == _tokens(reference)[0]


def answer_words(answer: str) -> int:
    """Whitespace-separated words of the answer, citations included (what a user reads)."""
    return len(answer.split())


# Phrases that hedge a claim or say the passages are silent; matched case-insensitively.
_HEDGE = re.compile(
    r"\b(?:may|might|possibly|perhaps|probably|likely|unclear|appears?|seems?|suggests?"
    r"|not (?:explicitly |directly |clearly )?(?:stated|mentioned|specified|clear)"
    r"|do(?:es)? not (?:explicitly |directly |clearly )?(?:state|mention|specify|say|provide))\b",
    re.IGNORECASE,
)


def is_hedge(answer: str) -> bool:
    """True if the answer contains a hedging phrase (e.g. "may", "not explicitly stated")."""
    return _HEDGE.search(answer) is not None


CORRECT_SYSTEM_PROMPT = """\
You grade answers to questions about AI research papers. You get a question, a reference answer \
written by an expert, and a candidate answer. Decide whether the candidate answer gives the same \
information as the reference. Different wording is fine; extra correct detail is fine.

"score":
- 1 if the candidate answer contains the key information of the reference and does not \
contradict it.
- 0.5 if it contains only part of the key information, or the right information mixed with \
something that contradicts the reference.
- 0 if it is wrong, contradicts the reference, misses the key information, or says it cannot \
answer.

Reply with JSON only, no other text:
{"score": 1 or 0.5 or 0}"""

CORRECT_SYSTEM_PROMPT_V2 = """\
You grade answers to questions about AI research papers. You get a question, a reference answer \
written by an expert, and a candidate answer. First find the key facts of the reference (names, \
numbers, list items, yes/no), then check which of them the candidate answer states. Different \
wording is fine; extra correct detail is fine.

"score":
- 1 only if the candidate answer states ALL the key facts of the reference and contradicts none.
- 0.5 if it states some but not all of them (e.g. only some items of a list, or one of two \
required numbers), or is right but too vague to pin down the fact.
- 0 if it is wrong, contradicts the reference, repeats the question without the fact, says the \
information is missing, unclear or cannot be determined (even if it mentions related words), or \
answers a different question.

Examples (not about the papers you grade):
- Reference "Paris and Rome"; answer "Paris": 0.5.
- Reference "12 layers"; answer "The text does not state the number of layers.": 0.
- Reference "Yes"; answer "Yes, the model is trained on both tasks.": 1.

Reply with JSON only, no other text:
{"score": 1 or 0.5 or 0}"""

# Correctness prompts by version; the version is part of the judge's cache key.
CORRECT_PROMPTS = {
    "correct-v1": CORRECT_SYSTEM_PROMPT,
    "correct-v2": CORRECT_SYSTEM_PROMPT_V2,
}

FAITHFUL_SYSTEM_PROMPT = """\
You check whether an answer is supported by the passages it was written from. You get numbered \
passages from AI research papers and an answer. Do not use your own knowledge: only the passages \
count.

"supported":
- true if every factual claim in the answer is stated in or directly follows from the passages. \
An answer that only says the passages do not contain the information is supported.
- false if any claim (a number, name, result or method detail) is missing from the passages or \
contradicts them.

Reply with JSON only, no other text:
{"supported": true or false}"""

FAITHFUL_SYSTEM_PROMPT_V2 = """\
You check whether an answer is supported by the passages it was written from. You get passages \
from AI research papers, each labelled [n] with the number the answer uses to cite it, and the \
answer. Do not use your own knowledge: only the passages count.

"supported":
- true if every factual claim in the answer is stated in or directly follows from the passages. \
An answer that only says the passages do not contain the information is supported.
- false if any claim (a number, name, result or method detail) is missing from the passages or \
contradicts them.

Reply with JSON only, no other text:
{"supported": true or false}"""

# Faithfulness prompts by version; the version is part of the judge's cache key.
FAITHFUL_PROMPTS = {
    "faithful-v1": FAITHFUL_SYSTEM_PROMPT,
    FAITHFUL_PROMPT_VERSION: FAITHFUL_SYSTEM_PROMPT_V2,
}


def build_correct_request(
    query_id: str,
    question: str,
    reference: str,
    answer: str,
    model: str,
    version: str = CORRECT_PROMPT_VERSION,
    options: dict[str, Any] | None = None,
) -> LLMRequest:
    """The correctness request with prompt `version` (a key of CORRECT_PROMPTS); `reference` is
    cleaned here. Raises ValueError if it is empty or the version is unknown. `options` (e.g.
    Ollama's num_ctx) go to the provider and are not part of the cache key."""
    if version not in CORRECT_PROMPTS:
        raise ValueError(f"correct prompt version must be one of {list(CORRECT_PROMPTS)}")
    ref = clean_reference(reference)
    if ref is None:
        raise ValueError(f"reference of {query_id} has no text after removing placeholders")
    item_id = f"{query_id}:{text_hash(_SEP.join([question, ref, answer]))}"
    user = f"Question: {question}\n\nReference answer: {ref}\n\nCandidate answer: {answer}"
    return LLMRequest(
        key=request_key(CORRECT_KIND, model, version, item_id),
        model=model,
        messages=[
            {"role": "system", "content": CORRECT_PROMPTS[version]},
            {"role": "user", "content": user},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        options=dict(options or {}),
    )


def _format_passages(passages: Sequence[tuple[int, str]]) -> str:
    if not passages:
        return "(no passages cited)"
    return "\n\n".join(f"[{n}] {text}" for n, text in passages)


def build_faithful_request(
    query_id: str,
    answer: str,
    passages: Sequence[tuple[int, str]],
    model: str,
    version: str = FAITHFUL_PROMPT_VERSION,
    options: dict[str, Any] | None = None,
) -> LLMRequest:
    """The faithfulness request: the answer and the passages it cites as (n, text) pairs, n being
    the number the answer cites the passage by, in citation order.

    faithful-v2 labels each passage [n]; faithful-v1 (kept byte-identical for its cached
    verdicts) relabels them [1]..[m]. Raises ValueError for an unknown version.
    """
    if version not in FAITHFUL_PROMPTS:
        raise ValueError(f"faithful prompt version must be one of {list(FAITHFUL_PROMPTS)}")
    texts = [text for _, text in passages]
    if version == "faithful-v1":
        labelled = list(enumerate(texts, start=1))
        item_id = f"{query_id}:{text_hash(_SEP.join([answer, *texts]))}"
    else:
        labelled = list(passages)
        numbered = [f"{n}{_SEP}{text}" for n, text in labelled]
        item_id = f"{query_id}:{text_hash(_SEP.join([answer, *numbered]))}"
    user = f"Passages:\n{_format_passages(labelled)}\n\nAnswer: {answer}"
    return LLMRequest(
        key=request_key(FAITHFUL_KIND, model, version, item_id),
        model=model,
        messages=[
            {"role": "system", "content": FAITHFUL_PROMPTS[version]},
            {"role": "user", "content": user},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        options=dict(options or {}),
    )


def parse_correct(text: str) -> float | None:
    """The score (0.0, 0.5 or 1.0) from a correctness reply; None if missing or malformed."""
    obj = extract_json_object(text)
    if obj is None:
        return None
    score = obj.get("score")
    if isinstance(score, bool):  # bool is an int in Python: true must not read as 1
        return None
    if isinstance(score, str):
        try:
            score = float(score.strip())
        except ValueError:
            return None
    if not isinstance(score, (int, float)):
        return None
    value = float(score)
    return value if value in CORRECT_SCORES else None


def parse_faithful(text: str) -> bool | None:
    """The verdict from a faithfulness reply; None if missing or malformed."""
    obj = extract_json_object(text)
    if obj is None:
        return None
    supported = obj.get("supported")
    if isinstance(supported, bool):
        return supported
    if isinstance(supported, str) and supported.strip().lower() in ("true", "false"):
        return supported.strip().lower() == "true"
    return None


def _complete(client: LLMClient | None, req: LLMRequest, cache: JsonlCache | None) -> str | None:
    """Cached reply, else a live call (cached if there is a cache); None if neither is possible."""
    if cache is not None and (text := cache.get(req.key)) is not None:
        return text
    if client is None:
        return None
    text = client.complete(req)
    if cache is not None:
        cache.put(req.key, req.model, text)
    return text


def judge_correct(
    client: LLMClient | None,
    query_id: str,
    question: str,
    reference: str,
    answer: str,
    model: str,
    cache: JsonlCache | None = None,
    version: str = CORRECT_PROMPT_VERSION,
    options: dict[str, Any] | None = None,
) -> float | None:
    """Correctness score from the judge (`model` is `settings.judge_model`, `version` a key of
    CORRECT_PROMPTS).

    None if the reference is only placeholders, the reply is missing (no client, cache miss)
    or it is unparseable.
    """
    if clean_reference(reference) is None:
        return None
    req = build_correct_request(query_id, question, reference, answer, model, version, options)
    text = _complete(client, req, cache)
    return None if text is None else parse_correct(text)


def judge_faithful(
    client: LLMClient | None,
    query_id: str,
    answer: str,
    passages: Sequence[tuple[int, str]],
    model: str,
    cache: JsonlCache | None = None,
    version: str = FAITHFUL_PROMPT_VERSION,
    options: dict[str, Any] | None = None,
) -> bool | None:
    """Faithfulness verdict from the judge (`passages` as in `build_faithful_request`); None if
    the reply is missing or unparseable."""
    req = build_faithful_request(query_id, answer, passages, model, version, options)
    text = _complete(client, req, cache)
    return None if text is None else parse_faithful(text)
