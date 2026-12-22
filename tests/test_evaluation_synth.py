import json
from dataclasses import dataclass
from pathlib import Path

from paperpilot.evaluation.judge import (
    JUDGE_PROMPT_VERSION,
    build_judge_request,
    parse_judgement,
)
from paperpilot.evaluation.llm import request_key
from paperpilot.evaluation.synth import (
    PROMPT_VERSION,
    build_request,
    make_question,
    parse_response,
    text_hash,
)

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "colab_generate.ipynb"


@dataclass
class FakePassage:
    passage_id: str = "2106.09685#p3"
    paper_id: str = "2106.09685"
    title: str = "LoRA: Low-Rank Adaptation of Large Language Models"
    section: str = "Method > Low-Rank Updates"
    text: str = "We freeze the pretrained weights and inject trainable rank decomposition matrices."


GOOD = {
    "question": "Which weights does LoRA keep frozen?",
    "answer": "Pretrained",
    "evidence": "x.",
}


def test_parse_plain_and_fenced_json() -> None:
    assert parse_response(json.dumps(GOOD)) == GOOD
    fenced = f"Sure! Here it is:\n```json\n{json.dumps(GOOD)}\n```\nHope this helps."
    assert parse_response(fenced) == GOOD


def test_parse_think_block_and_surrounding_text() -> None:
    text = '<think>Maybe {"question": "draft"} ... </think>\nAnswer: ' + json.dumps(GOOD) + " done"
    assert parse_response(text) == GOOD


def test_parse_skip_and_garbage() -> None:
    assert parse_response('{"skip": true}') == {"skip": True}
    assert parse_response("I cannot help with that.") is None
    assert parse_response('{"question": "only a question"}') is None
    assert parse_response('{"question": "", "answer": "a", "evidence": "e"}') is None
    assert parse_response("{not json") is None


def test_cut_off_replies_with_complete_json_still_parse() -> None:
    # finish_reason == "length": the reply stops mid-way, after (or inside) the JSON object.
    assert parse_response(json.dumps(GOOD) + "\n\nExplanation: the passage says tha") == GOOD
    assert parse_response("```json\n" + json.dumps(GOOD) + "\n``") == GOOD  # unclosed fence
    assert parse_response('{"question": "Which weights", "answer": "Pre') is None
    judged = '{"answerable": true, "standalone": true}\nReason: the question names LoRA and th'
    assert parse_judgement(judged) is True
    assert parse_judgement('```json\n{"answerable": true, "standalone": false}\n') is False
    assert parse_judgement('{"answerable": true, "stand') is None


def test_latex_with_invalid_escapes_is_repaired() -> None:
    # LLMs copy LaTeX with single backslashes: `\o` and `\u` (no hex) are invalid JSON escapes.
    reply = (
        '{"question": "How is q0 computed?", "answer": "softplus",'
        ' "evidence": "q_{0}=\\operatorname{softplus}(x)"}'
    )
    assert parse_response(reply) == {
        "question": "How is q0 computed?",
        "answer": "softplus",
        "evidence": "q_{0}=\\operatorname{softplus}(x)",
    }
    underline = '{"question": "q", "answer": "a", "evidence": "the \\underline{best} score"}'
    parsed = parse_response(underline)
    assert parsed is not None
    assert parsed["evidence"] == "the \\underline{best} score"


def test_valid_escapes_are_unchanged() -> None:
    reply = '{"question": "q", "answer": "a \\\\ b", "evidence": "say \\"hi\\" \\u00e9"}'
    assert parse_response(reply) == {"question": "q", "answer": "a \\ b", "evidence": 'say "hi" é'}
    # Mixed: an invalid escape triggers the repair, valid pairs in the same reply survive it.
    mixed = '{"question": "q", "answer": "a \\\\ b", "evidence": "\\"x\\" \\mathbb{R}"}'
    assert parse_response(mixed) == {
        "question": "q",
        "answer": "a \\ b",
        "evidence": '"x" \\mathbb{R}',
    }


def test_unterminated_string_with_backslash_still_fails() -> None:
    assert parse_response('{"question": "q", "answer": "a", "evidence": "\\alpha and') is None


def test_build_request_contains_passage_and_rules() -> None:
    p = FakePassage()
    req = build_request(p, "ollama/qwen2.5:7b")
    item = f"{p.passage_id}:{text_hash(p.text)}"
    assert req.key == request_key("synth", "ollama/qwen2.5:7b", PROMPT_VERSION, item)
    assert req.model == "ollama/qwen2.5:7b"
    assert 0.2 <= req.temperature <= 0.4
    system, user = req.messages[0]["content"], req.messages[1]["content"]
    assert p.text in user and p.title in user and p.section in user
    for rule in ("this paper", "the authors", "8 to 30 words", "verbatim", '"skip": true'):
        assert rule in system
    assert build_request(p, "other/model").key != req.key


def test_keys_change_with_the_passage_text() -> None:
    p, edited = FakePassage(), FakePassage(text="We freeze the weights and train adapters.")
    assert build_request(p, "m").key != build_request(edited, "m").key  # same passage_id
    q = make_question(p, GOOD, "val")
    assert build_judge_request(q, p.text, "m").key != build_judge_request(q, edited.text, "m").key


def test_make_question_fields() -> None:
    p = FakePassage()
    q = make_question(p, GOOD, "train")
    assert q.query_id.startswith("synth:") and len(q.query_id) == len("synth:") + 12
    assert q.query == q.raw_question == GOOD["question"]
    assert q.answer == GOOD["answer"]
    assert q.source == "synthetic"
    assert q.paper_id == p.paper_id
    assert q.evidence == [GOOD["evidence"]]
    assert q.split == "train"
    assert make_question(p, GOOD, "train").query_id == q.query_id  # deterministic


def test_judge_request_and_parsing() -> None:
    q = make_question(FakePassage(), GOOD, "val")
    req = build_judge_request(q, "passage body", "ollama/llama3.1:8b")
    item = f"{q.query_id}:{text_hash('passage body')}"
    assert req.key == request_key("judge", "ollama/llama3.1:8b", JUDGE_PROMPT_VERSION, item)
    assert q.query in req.messages[1]["content"] and "passage body" in req.messages[1]["content"]
    assert parse_judgement('{"answerable": true, "standalone": true}') is True
    assert parse_judgement('```json\n{"answerable": true, "standalone": false}\n```') is False
    assert parse_judgement('<think>hmm</think>{"answerable": false, "standalone": true}') is False
    assert parse_judgement('{"answerable": "yes", "standalone": true}') is None
    assert parse_judgement("no idea") is None


def test_colab_notebook_is_valid_nbformat4() -> None:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["cells"] and all(c["cell_type"] in {"markdown", "code"} for c in nb["cells"])
    for c in nb["cells"]:
        assert isinstance(c["source"], list)
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and "execution_count" in c


def test_colab_notebook_safeguards() -> None:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert 'MODEL = "' not in code  # the model comes from the requests file
    assert "(MODEL,) = models" in code
    assert 'RESPONSES_PATH = REQUESTS_PATH[: -len(SUFFIX)] + "_responses.jsonl"' in code
    for needle in (
        "ENFORCE_EAGER = False",
        "enforce_eager=ENFORCE_EAGER",
        "MAX_MODEL_LEN = 2048",
        "max_num_seqs=MAX_NUM_SEQS",
        "GPU_MEMORY_UTILIZATION = 0.92",
        "!nvidia-smi",
        "< 580",
        "one at a time",
        '"error": repr(err)',  # a request failing twice is written, not retried forever
        "ensure_newline(LOCAL_PATH)",  # resume after a truncated last row
        "Nothing to do",
        "todo[:2]",
        "drive.flush_and_unmount()",
    ):
        assert needle in code, needle
    assert "continue" not in code  # no row is dropped (e.g. cut-off answers are kept)
    markdown = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert "Restart session before switching the model" in markdown
