"""LLM judge for synthetic val/test questions: is the question standalone?

One request per candidate, without the passage (like a searcher): the model extracts the named
subject and the question's kind, and the code decides "standalone" from those. Answerability is
left to the generator filter (the evidence sentence must appear verbatim in the passage).
"""

from paperpilot.evaluation.filters import has_deictic
from paperpilot.evaluation.llm import LLMRequest, request_key
from paperpilot.evaluation.schema import Question
from paperpilot.evaluation.synth import extract_json_object, text_hash

# judge-v3 splits the judge in two prompts. v1 (one prompt) was lenient: it accepted questions
# pointing at things the passage never names ("the concrete artifact"). v2 (one stricter
# prompt) over-rejected, often marking both fields false together. With the passage in view,
# Llama 3.1 8B cannot judge "standalone", and asked for several fields in one reply it
# contradicts itself. v3: one prompt per decision, the standalone one never sees the passage
# and only extracts facts (name, kind) that the code turns into a verdict.
# judge-v4 keeps only the standalone prompt. On a fresh 50-question check the answerable call
# rejected 5 clearly answerable questions and caught no bad ones; it is also redundant with
# the generator filter `evidence_not_in_passage`. A larger judge (Gemma 3 12B) did worse than
# Llama 3.1 8B (fresh-set precision 0.78 vs 0.84).
JUDGE_PROMPT_VERSION = "judge-v4"
KIND = "judge"
TEMPERATURE = 0.0
MAX_TOKENS = 256

STANDALONE_SYSTEM_PROMPT = """\
You analyze questions typed into a search engine over thousands of AI research papers. Fill in \
two fields.

"name": the name in the question of the method, model, dataset, benchmark, tool or system it \
asks about: a capitalized name or acronym, copied exactly as written in the question (for \
example "Llama 3", "SQuAD", "LoRA", "HyperGraphRec", "BrainFlowNet"). Unfamiliar names count. \
Ordinary words are not names ("the encoder", "the pilot study", "the reward table", "the \
sampler"). If there is no such name, null.

"kind":
- "general" if the question asks about a broad topic that many papers discuss, e.g. "Why do \
retrieval-augmented models hallucinate less on long-tail facts?", "What are common challenges \
of training sparse mixture-of-experts models?"
- "detail" if it asks for a specific detail (a number, setting, score, formula, component, \
step or result) of one particular piece of work, e.g. "What batch size is used for the warm-up \
stage of the curriculum?", "What accuracy does HyperGraphRec reach on MovieLens?", "How many \
rollouts does the sampler keep after filtering?"

Reply with JSON only, no other text:
{"name": "..." or null, "kind": "general" or "detail"}"""


def build_judge_request(question: Question, model: str) -> LLMRequest:
    """The standalone request for one candidate; no passage, the searcher never sees it."""
    item_id = f"{question.query_id}:{text_hash(question.query)}:standalone"
    return LLMRequest(
        key=request_key(KIND, model, JUDGE_PROMPT_VERSION, item_id),
        model=model,
        messages=[
            {"role": "system", "content": STANDALONE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question.query}"},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )


def parse_standalone(text: str, query: str) -> bool | None:
    """Decide "standalone" from the reply's name and kind; None if unparseable.

    Deictic questions are never standalone. Otherwise a question is standalone if it names its
    subject (the name occurs in the question and has an uppercase letter or digit, so ordinary
    words like "the bandit experiments" don't count), or if it asks about a general topic.
    """
    obj = extract_json_object(text)
    if obj is None:
        return None
    name, kind = obj.get("name"), obj.get("kind")
    if kind not in ("general", "detail") or not (name is None or isinstance(name, str)):
        return None
    if has_deictic(query):
        return False
    if isinstance(name, str) and (stripped := name.strip()):
        start = query.lower().find(stripped.lower())
        # Check the capitals in the question's own text, not in the reply: a model can
        # capitalize "differential privacy learning" into a pseudo-name.
        span = query[start : start + len(stripped)] if start >= 0 else ""
        if any(ch.isupper() or ch.isdigit() for ch in span):
            return True
    return kind == "general"
