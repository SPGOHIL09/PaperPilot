import hashlib
import json
from pathlib import Path

import pytest

from paperpilot.evaluation.answers import (
    CORRECT_PROMPT_VERSION,
    CORRECT_PROMPTS,
    CORRECT_SYSTEM_PROMPT,
    CORRECT_SYSTEM_PROMPT_V2,
    FAITHFUL_PROMPT_VERSION,
    FAITHFUL_PROMPTS,
    FAITHFUL_SYSTEM_PROMPT,
    FAITHFUL_SYSTEM_PROMPT_V2,
    answer_words,
    build_correct_request,
    build_faithful_request,
    clean_reference,
    is_hedge,
    is_yes_no_reference,
    judge_correct,
    judge_faithful,
    opens_yes_no,
    parse_correct,
    parse_faithful,
    token_f1,
    token_recall,
    yes_no_match,
)
from paperpilot.evaluation.llm import JsonlCache, LLMRequest

MODEL = "ollama_chat/llama3.1:8b"


class FakeLLM:
    """Replies with a fixed text and records the requests it got."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.requests: list[LLMRequest] = []

    def complete(self, req: LLMRequest) -> str:
        self.requests.append(req)
        return self.reply


def test_clean_reference_strips_placeholders() -> None:
    assert clean_reference("pivoting and MNMT BIBREF19, as in Table TABREF3 .") == (
        "pivoting and MNMT, as in Table."
    )
    assert clean_reference("see FIGREF2 for the curve") == "see for the curve"
    assert clean_reference("Yes") == "Yes"


def test_clean_reference_none_when_only_placeholders() -> None:
    assert clean_reference("BIBREF19; BIBREF20") is None
    assert clean_reference("  TABREF1 ") is None
    assert clean_reference("") is None
    assert clean_reference(None) is None


def test_token_recall_is_recall_of_reference_tokens() -> None:
    assert token_recall("BLEU score", "They report the BLEU score on WMT.") == 1.0
    assert token_recall("BLEU and ROUGE", "BLEU and METEOR.") == pytest.approx(2 / 3)
    assert token_recall("LoRA", "No idea.") == 0.0
    # Normalized: case, punctuation, articles and placeholders do not count.
    assert token_recall("The Transformer-XL BIBREF4.", "transformer xl") == 1.0
    # Multiplicity: a repeated reference word must appear as often in the answer.
    assert token_recall("data data", "data") == 0.5


def test_token_recall_none_for_empty_reference() -> None:
    assert token_recall("BIBREF1; BIBREF2", "anything") is None
    assert token_recall("", "anything") is None


def test_yes_no_match() -> None:
    assert yes_no_match("Yes", "Yes, they evaluate on SQuAD [1].") is True
    assert yes_no_match("No", "no.") is True
    assert yes_no_match("Yes", "No, they do not.") is False
    assert yes_no_match("No", "The paper does not say.") is False
    assert yes_no_match("BLEU", "Yes") is None  # not a yes/no reference
    assert yes_no_match("Yes, on SQuAD", "Yes") is None


@pytest.mark.parametrize(
    "answer",
    ["[1] Yes, they do.", '"Yes."', "[1, 2] **Yes**", "\u201cYes\u201d [2]", "  [3][4] yes"],
)
def test_yes_no_skips_leading_citations_and_quotes(answer: str) -> None:
    assert yes_no_match("Yes", answer) is True
    assert opens_yes_no(answer) is True


def test_opens_yes_no() -> None:
    assert opens_yes_no("No [1].") is True
    assert opens_yes_no("They do not [1].") is False
    assert opens_yes_no("Yesterday's model [1].") is False
    assert is_yes_no_reference("No") and not is_yes_no_reference("No answer")


def test_token_metrics_ignore_citation_markers() -> None:
    assert token_f1("low rank adapters", "low rank adapters [1][2, 3].") == 1.0
    assert token_recall("rank 1", "rank 8 [1]") == 0.5  # "[1]" is not the word "1"
    assert token_recall("rank 1", "rank 1 [2]") == 1.0


def test_token_f1() -> None:
    assert token_f1("low rank adapters", "low rank adapters") == 1.0
    assert token_f1("low rank adapters", "unrelated") == 0.0
    # precision 2/4 (the "they use" words), recall 2/3
    assert token_f1("low rank adapters", "they use low rank") == pytest.approx(4 / 7)
    assert token_f1("BIBREF3", "anything") is None


def test_answer_words_and_hedge() -> None:
    assert answer_words("It uses rank 8 [1].") == 5
    assert is_hedge("It may use rank 8 [1].")
    assert is_hedge("The rank is not explicitly stated [1].")
    assert is_hedge("The passages do not specify the rank.")
    assert not is_hedge("It uses rank 8 [1].")
    assert not is_hedge("Mayer et al. propose it [1].")


def test_correct_request_sees_cleaned_reference_and_no_passages() -> None:
    req = build_correct_request("q1", "Which metric?", "BLEU BIBREF3", "BLEU [1].", MODEL)
    assert req.model == MODEL and req.temperature == 0.0
    assert req.messages[0]["content"] == CORRECT_SYSTEM_PROMPT_V2  # the default
    user = req.messages[1]["content"]
    assert "Reference answer: BLEU\n" in user and "BIBREF" not in user
    assert "Passages" not in user
    with pytest.raises(ValueError):
        build_correct_request("q1", "Which metric?", "BIBREF3", "BLEU", MODEL)


def test_faithful_request_sees_passages_not_reference() -> None:
    req = build_faithful_request("q1", "LoRA freezes weights [1].", [(1, "We freeze W0.")], MODEL)
    assert req.messages[0]["content"] == FAITHFUL_SYSTEM_PROMPT_V2
    user = req.messages[1]["content"]
    assert "[1] We freeze W0." in user and "Answer: LoRA freezes weights [1]." in user
    empty = build_faithful_request("q1", "x", [], MODEL)
    assert "(no passages cited)" in empty.messages[1]["content"]


def test_request_keys_change_with_inputs_and_differ_between_judges() -> None:
    a = build_correct_request("q1", "Q?", "ref", "ans", MODEL)
    assert a.key == build_correct_request("q1", "Q?", "ref", "ans", MODEL).key
    assert a.key != build_correct_request("q1", "Q?", "ref", "other", MODEL).key
    assert a.key != build_correct_request("q1", "Q?", "ref", "ans", "other/model").key
    f = build_faithful_request("q1", "ans", [(1, "p1")], MODEL)
    assert f.key != build_faithful_request("q1", "ans", [(1, "p2")], MODEL).key
    assert f.key != build_faithful_request("q1", "ans", [(2, "p1")], MODEL).key  # other label
    assert f.key != a.key
    assert CORRECT_PROMPT_VERSION == "correct-v2"
    assert FAITHFUL_PROMPT_VERSION == "faithful-v2"


def test_correct_v1_prompt_and_keys_are_frozen() -> None:
    # correct-v1 verdicts are cached under these keys: editing the prompt or the key scheme
    # would silently re-judge (or worse, mix) old runs.
    digest = hashlib.sha256(CORRECT_SYSTEM_PROMPT.encode()).hexdigest()
    assert digest == "7bab6836fb2ae1ed949a27f736f8a494a11648bf990c3214fd14ac291f6291b5"
    key = "1953f48ed92f75d97e8f5b1272ba0e7f77604e32f5050849267e3ac5ce11ff5c"
    assert build_correct_request("q1", "Q?", "ref", "ans", MODEL, "correct-v1").key == key


FAITHFUL_ANSWER = "LoRA freezes W0 [3] and trains BA [5]."
FAITHFUL_PASSAGES = [(3, "We freeze W0."), (5, "We train B and A.")]


def test_faithful_v2_labels_passages_with_the_cited_numbers() -> None:
    req = build_faithful_request("q1", FAITHFUL_ANSWER, FAITHFUL_PASSAGES, MODEL)
    user = req.messages[1]["content"]
    assert user == (
        "Passages:\n[3] We freeze W0.\n\n[5] We train B and A.\n\nAnswer: " + FAITHFUL_ANSWER
    )
    assert "[1]" not in user and "[2]" not in user
    assert req.messages[0]["content"] == FAITHFUL_SYSTEM_PROMPT_V2


def test_faithful_v1_prompt_and_keys_are_frozen() -> None:
    # faithful-v1 verdicts are cached under these keys; v1 relabels the passages [1]..[m] (the
    # bug v2 fixes) and must stay byte-identical so the old verdicts stay reachable.
    assert set(FAITHFUL_PROMPTS) == {"faithful-v1", "faithful-v2"}
    assert FAITHFUL_PROMPTS["faithful-v1"] is FAITHFUL_SYSTEM_PROMPT
    digest = hashlib.sha256(FAITHFUL_SYSTEM_PROMPT.encode()).hexdigest()
    assert digest == "f52e12b12ba5941d1b67ab658a011988c228a975b692885271773ceaf83dd625"
    v1 = build_faithful_request("q1", FAITHFUL_ANSWER, FAITHFUL_PASSAGES, MODEL, "faithful-v1")
    assert v1.key == "b4884e7f741b5c33c055778e72cf8dcb4a148c2259725dde4d2fe1d0018820f9"
    messages = hashlib.sha256(json.dumps(v1.messages).encode()).hexdigest()
    assert messages == "efe1d3b508fd344cad1d5b9ae73e149280d1a27299afce2ac92f133d5e4b7617"
    v2 = build_faithful_request("q1", FAITHFUL_ANSWER, FAITHFUL_PASSAGES, MODEL)
    assert v2.key != v1.key  # old verdicts are not reused for v2
    with pytest.raises(ValueError, match="version"):
        build_faithful_request("q1", "a", [(1, "p")], MODEL, "faithful-v9")


def test_judge_options_reach_the_request_but_not_the_key() -> None:
    options = {"num_ctx": 8192}
    plain = build_correct_request("q1", "Q?", "ref", "ans", MODEL)
    with_ctx = build_correct_request("q1", "Q?", "ref", "ans", MODEL, options=options)
    assert with_ctx.options == options and plain.options == {}
    assert with_ctx.key == plain.key
    f = build_faithful_request("q1", "a [1]", [(1, "p")], MODEL, options=options)
    assert f.options == options
    assert f.key == build_faithful_request("q1", "a [1]", [(1, "p")], MODEL).key
    llm = FakeLLM('{"supported": true}')
    assert judge_faithful(llm, "q1", "a [1]", [(1, "p")], MODEL, options=options) is True
    assert llm.requests[0].options == options


def test_correct_v1_is_selectable_with_its_own_key() -> None:
    assert set(CORRECT_PROMPTS) == {"correct-v1", "correct-v2"}
    v1 = build_correct_request("q1", "Q?", "ref", "ans", MODEL, "correct-v1")
    v2 = build_correct_request("q1", "Q?", "ref", "ans", MODEL)
    assert v2.key == build_correct_request("q1", "Q?", "ref", "ans", MODEL, "correct-v2").key
    assert v1.messages[0]["content"] == CORRECT_SYSTEM_PROMPT
    assert v2.messages[1] == v1.messages[1]  # same inputs, no passages
    assert v2.key != v1.key
    with pytest.raises(ValueError, match="version"):
        build_correct_request("q1", "Q?", "ref", "ans", MODEL, "correct-v9")


def test_judge_correct_versions_share_a_cache_without_clashing(tmp_path: Path) -> None:
    cache = JsonlCache(tmp_path, "correct")
    args = ("q1", "Which metric?", "BLEU and ROUGE", "BLEU.", MODEL)
    assert judge_correct(FakeLLM('{"score": 1}'), *args, cache=cache, version="correct-v1") == 1.0
    v2 = FakeLLM('{"score": 0.5}')
    assert judge_correct(v2, *args, cache=cache) == 0.5  # the default, correct-v2
    assert len(v2.requests) == 1  # v1's cached verdict is not reused for v2
    assert judge_correct(None, *args, cache=cache, version="correct-v1") == 1.0


def test_each_prompt_asks_for_one_field() -> None:
    assert '{"score": 1 or 0.5 or 0}' in CORRECT_SYSTEM_PROMPT
    assert '{"score": 1 or 0.5 or 0}' in CORRECT_SYSTEM_PROMPT_V2
    assert '"supported"' not in CORRECT_SYSTEM_PROMPT_V2
    assert '{"supported": true or false}' in FAITHFUL_SYSTEM_PROMPT
    assert '{"supported": true or false}' in FAITHFUL_SYSTEM_PROMPT_V2


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"score": 1}', 1.0),
        ('{"score": 0.5}', 0.5),
        ('{"score": 0}', 0.0),
        ('```json\n{"score": "0.5"}\n```', 0.5),
        ('<think>hmm</think> Sure: {"score": 1.0} done', 1.0),
        ('{"score": 0.7}', None),
        ('{"score": 2}', None),
        ('{"score": true}', None),
        ('{"score": "high"}', None),
        ('{"score": null}', None),
        ('{"grade": 1}', None),
        ("The answer is correct.", None),
        ('{"score": 1', None),
        ("", None),
    ],
)
def test_parse_correct(reply: str, expected: float | None) -> None:
    assert parse_correct(reply) == expected


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"supported": true}', True),
        ('{"supported": false}', False),
        ('{"supported": "True"}', True),
        ('Here: ```json\n{"supported": false}\n```', False),
        ('{"supported": 1}', None),
        ('{"supported": "partly"}', None),
        ('{"supported": null}', None),
        ('{"faithful": true}', None),
        ("Yes, it is supported.", None),
        ("", None),
    ],
)
def test_parse_faithful(reply: str, expected: bool | None) -> None:
    assert parse_faithful(reply) == expected


def test_judge_correct_with_fake_llm_and_cache(tmp_path: Path) -> None:
    cache = JsonlCache(tmp_path, "correct")
    llm = FakeLLM('{"score": 0.5}')
    args = ("q1", "Which metric?", "BLEU and ROUGE", "BLEU.", MODEL)
    assert judge_correct(llm, *args, cache=cache) == 0.5
    assert judge_correct(llm, *args, cache=cache) == 0.5
    assert len(llm.requests) == 1  # second call is a cache hit
    assert judge_correct(None, *args, cache=JsonlCache(tmp_path, "correct")) == 0.5
    assert judge_correct(None, "q2", "Q?", "ref", "ans", MODEL, cache=cache) is None  # miss


def test_judge_correct_skips_placeholder_only_reference() -> None:
    llm = FakeLLM('{"score": 1}')
    assert judge_correct(llm, "q1", "Which works?", "BIBREF19; BIBREF20", "X", MODEL) is None
    assert llm.requests == []


def test_judges_return_none_on_malformed_replies() -> None:
    bad = FakeLLM("I think the answer is mostly right.")
    assert judge_correct(bad, "q1", "Q?", "ref", "ans", MODEL) is None
    assert judge_faithful(bad, "q1", "ans", [(1, "p")], MODEL) is None


def test_judge_faithful_with_fake_llm() -> None:
    llm = FakeLLM('{"supported": false}')
    answer = "LoRA uses rank 4 [1]."
    assert judge_faithful(llm, "q1", answer, [(1, "We use rank 8.")], MODEL) is False
    assert llm.requests[0].messages[0]["content"] == FAITHFUL_SYSTEM_PROMPT_V2
