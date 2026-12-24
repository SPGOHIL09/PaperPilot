"""The RAG prompts: numbered passages in, an answer citing them as [n] out.

`PROMPTS` maps a version to its system prompt. The version is part of the answer cache key, so a
prompt's text must never change once answers were cached with it: add a new version instead.
"""

import re

from paperpilot.indexing.schema import Chunk

PROMPT_VERSION = "rag-v1"  # the default version (settings.rag_prompt_version)
ABSTAIN = "I don't know."

SYSTEM_PROMPT = f"""\
You answer questions about AI research papers using only the numbered passages you are given.
- Use only facts stated in the passages, not your own knowledge.
- After each claim, cite the passage(s) that support it as [n], e.g. [1] or [2][3].
- Be concise: a few sentences at most.
- If the passages do not contain the answer, reply exactly: {ABSTAIN}"""

# rag-v2: answers yes/no questions with "Yes" / "No" first and abstains only when no passage is
# relevant (rag-v1 abstained on 25% of questions, often with relevant passages in the context).
SYSTEM_PROMPT_V2 = f"""\
You answer questions about AI research papers using only the numbered passages you are given.
- Use only facts stated in the passages, not your own knowledge.
- After each claim, cite the passage(s) that support it as [n], e.g. [1] or [2][3].
- Be concise: a few sentences at most.
- If the question can be answered with yes or no, begin your answer with "Yes" or "No", then \
explain briefly. Infer the answer from what the passages describe, even if they do not say it \
in those words.
- If the passages answer only part of the question, give the part they support.
- Reply exactly {ABSTAIN} only if no passage is relevant to the question."""

PROMPTS: dict[str, str] = {"rag-v1": SYSTEM_PROMPT, "rag-v2": SYSTEM_PROMPT_V2}

# "[1]", "[1, 2]", "[1;2]": one or more numbers inside square brackets.
_CITATION = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")
# A reply that opens with "I don't know" / "I do not know" as its own sentence, e.g. "I don't
# know." or "I don't know. The passages do not say ... [1]". Leading whitespace and quotes are
# skipped; the phrase must end the reply or be followed by . ! ; : or a citation "[", so a partial
# answer like "I don't know the exact rank, but it is 8 [1]." is not an abstention.
_ABSTENTION = re.compile(
    r"""^[\s"'\u201c\u201d\u2018\u2019`]*i\s+(?:don['\u2019]?t|do\s+not)\s+know\s*(?:$|[.!;:\[])""",
    re.IGNORECASE,
)


def format_passages(chunks: list[Chunk]) -> str:
    return "\n\n".join(
        f"[{n}] {c.title} § {c.section}\n{c.text}" for n, c in enumerate(chunks, start=1)
    )


def check_prompt_version(version: str) -> str:
    """`version` if it is in `PROMPTS`; raises ValueError otherwise."""
    if version not in PROMPTS:
        raise ValueError(f"unknown RAG prompt version {version!r}: use one of {sorted(PROMPTS)}")
    return version


def build_messages(
    query: str, chunks: list[Chunk], version: str = PROMPT_VERSION
) -> list[dict[str, str]]:
    user = f"Passages:\n\n{format_passages(chunks)}\n\nQuestion: {query}"
    system = PROMPTS[check_prompt_version(version)]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# A bracketed number more than this above the number of passages is not a citation attempt
# but e.g. a year "[2019]" or a reference number copied from a paper "[39]": ignored.
CITATION_SLACK = 5


def parse_citations(text: str, n: int) -> tuple[list[int], list[int]]:
    """The passage numbers cited in `text`: (valid in 1..n, invalid), each in order of first
    appearance without duplicates. Handles "[1][3]" and "[1, 2]". Numbers above
    n + CITATION_SLACK are ignored (years, the papers' own reference numbers)."""
    valid: list[int] = []
    invalid: list[int] = []
    for match in _CITATION.finditer(text):
        for number in re.split(r"\s*[,;]\s*", match.group(1)):
            i = int(number)
            if i > n + CITATION_SLACK:
                continue
            target = valid if 1 <= i <= n else invalid
            if i not in target:
                target.append(i)
    return valid, invalid


def is_abstention(text: str) -> bool:
    """True when the reply starts with "I don't know" / "I do not know" as its own sentence
    (case, curly apostrophes and leading quotes aside), even if an explanation or citations
    follow. Computed after generation, so it does not affect cache keys."""
    return _ABSTENTION.match(text) is not None
