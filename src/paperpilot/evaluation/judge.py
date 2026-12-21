"""LLM judge for synthetic val/test questions: answerable from the passage AND standalone."""

from paperpilot.evaluation.llm import LLMRequest, request_key
from paperpilot.evaluation.schema import Question
from paperpilot.evaluation.synth import extract_json_object, text_hash

JUDGE_PROMPT_VERSION = "judge-v1"
KIND = "judge"
TEMPERATURE = 0.0
MAX_TOKENS = 256

JUDGE_SYSTEM_PROMPT = """\
You check questions written for evaluating a search system over AI research papers.
Given a question and a passage, decide two things:
- "answerable": the passage alone contains the answer to the question.
- "standalone": the question makes sense to someone who has not seen the passage (it names the \
method, model or dataset; it does not say "this paper", "the authors", "the passage", \
"this work" or "the proposed method").

Reply with JSON only, no other text:
{"answerable": true or false, "standalone": true or false}"""


def build_judge_request(question: Question, passage_text: str, model: str) -> LLMRequest:
    user = f"Question: {question.query}\n\nPassage:\n{passage_text}"
    return LLMRequest(
        key=request_key(
            KIND, model, JUDGE_PROMPT_VERSION, f"{question.query_id}:{text_hash(passage_text)}"
        ),
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )


def parse_judgement(text: str) -> bool | None:
    """True if both answerable and standalone, False if either is false, None if unparseable."""
    obj = extract_json_object(text)
    if obj is None:
        return None
    answerable, standalone = obj.get("answerable"), obj.get("standalone")
    if not isinstance(answerable, bool) or not isinstance(standalone, bool):
        return None
    return answerable and standalone
