"""Pick the passages of a paper that the LLM writes synthetic questions about.

Passages come from `papers.jsonl` (not from the chunks), so the questions do not depend on how
Part 2 chunks: a passage is one or more paragraphs of a section merged to 120-350 words.

Selection avoids passages that make bad questions: boilerplate sections (references,
checklists, ethics...), debris (tables, LaTeX, too short), more than one abstract passage (every
paper's abstract sounds alike) and two neighbouring passages (near-duplicate questions).
It is deterministic per paper, so adding papers to the corpus never changes another paper's picks.
"""

import hashlib
import math
import random
import re

from pydantic import BaseModel

from paperpilot.ingest.schema import Paper

MIN_WORDS = 120
MAX_WORDS = 350
ABSTRACT = "Abstract"

# Matched against each level of a heading ("Appendix > NeurIPS Paper Checklist").
_SKIP_HEADING = re.compile(
    r"\b(references|bibliography|acknowledg\w*|checklist|author\s+contributions?"
    r"|broader\s+impacts?|impact\s+statements?|ethic\w*)\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")
_NUMBER = re.compile(r"^[(\[]?[-+±~]?\d[\d.,:%x\u00d7/±+-]*[)\]]?[.,;:]?$")

# is_debris thresholds, calibrated on ~14k paragraphs of the corpus.
_MIN_TOKENS = 80
_MIN_LETTER_SHARE = 0.6
_MAX_LATEX_PER_TOKEN = 0.2  # `\` and `{` per whitespace token
_MAX_TABLE_SEPS_PER_TOKEN = 0.1  # `&` and `|` per token (ar5iv tables become "a | b | c" rows)
_MAX_NUMBER_SHARE = 0.4


class Passage(BaseModel):
    passage_id: str  # "<paper_id>:p<idx>", idx = position among all of the paper's passages
    paper_id: str
    title: str
    section: str  # heading, e.g. "Method > Low-Rank Updates", or "Abstract"
    text: str


def _n_words(text: str) -> int:
    return len(text.split())


def _split_long(paragraph: str) -> list[str]:
    """Split a paragraph of > MAX_WORDS words at sentence ends into roughly equal pieces."""
    total = _n_words(paragraph)
    target = total / math.ceil(total / MAX_WORDS)
    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for sentence in _SENTENCE_END.split(paragraph):
        words = sentence.split()
        if len(words) > MAX_WORDS:  # one giant "sentence" (lists, tables): cut by words
            if current:
                pieces.append(" ".join(current))
                current, size = [], 0
            for start in range(0, len(words), MAX_WORDS):
                pieces.append(" ".join(words[start : start + MAX_WORDS]))
            continue
        if current and (size >= target or size + len(words) > MAX_WORDS):
            pieces.append(" ".join(current))
            current, size = [], 0
        current.append(sentence)
        size += len(words)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _section_passages(text: str) -> list[str]:
    pieces: list[str] = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        pieces.extend(_split_long(paragraph) if _n_words(paragraph) > MAX_WORDS else [paragraph])

    out: list[str] = []
    buffer = ""
    for piece in pieces:
        if not buffer:
            buffer = piece
        elif _n_words(buffer) < MIN_WORDS and _n_words(buffer) + _n_words(piece) <= MAX_WORDS:
            buffer = f"{buffer}\n\n{piece}"
        else:
            out.append(buffer)
            buffer = piece
    if buffer:
        # A short tail joins the previous passage of the same section if it still fits.
        if (
            out
            and _n_words(buffer) < MIN_WORDS
            and _n_words(out[-1]) + _n_words(buffer) <= MAX_WORDS
        ):
            out[-1] = f"{out[-1]}\n\n{buffer}"
        else:
            out.append(buffer)
    return out


def split_passages(paper: Paper) -> list[Passage]:
    """All passages of the paper in reading order, the abstract first (section "Abstract").

    Includes every section and debris; `select_passages` does the filtering, so passage ids
    (positions) do not depend on the filters.
    """
    sections = [(ABSTRACT, paper.abstract)] + [(s.heading, s.text) for s in paper.sections]
    passages: list[Passage] = []
    for heading, text in sections:
        for chunk in _section_passages(text):
            passages.append(
                Passage(
                    passage_id=f"{paper.paper_id}:p{len(passages)}",
                    paper_id=paper.paper_id,
                    title=paper.title,
                    section=heading,
                    text=chunk,
                )
            )
    return passages


def is_debris(text: str) -> bool:
    """True for text that would make a poor question: too short, symbols, LaTeX, tables."""
    tokens = text.split()
    if len(tokens) < _MIN_TOKENS:
        return True
    chars = "".join(tokens)
    if sum(c.isalpha() for c in chars) / len(chars) < _MIN_LETTER_SHARE:
        return True
    if (text.count("\\") + text.count("{")) / len(tokens) > _MAX_LATEX_PER_TOKEN:
        return True
    if (text.count("&") + text.count("|")) / len(tokens) > _MAX_TABLE_SEPS_PER_TOKEN:
        return True
    return sum(bool(_NUMBER.match(t)) for t in tokens) / len(tokens) > _MAX_NUMBER_SHARE


def is_skipped_section(heading: str) -> bool:
    """True if any level of the heading is boilerplate (references, checklist, ethics...)."""
    return any(_SKIP_HEADING.search(part) for part in heading.split(" > "))


def _is_abstract(heading: str) -> bool:
    return any(part.strip().lower() == "abstract" for part in heading.split(" > "))


def _position(passage: Passage) -> int:
    return int(passage.passage_id.rsplit(":p", 1)[1])


def select_passages(paper: Paper, n: int, seed: int) -> list[Passage]:
    """Up to n good passages of the paper, in pick order (fewer if the paper has fewer).

    Candidates are shuffled with a random generator seeded by sha256(f"{seed}:{paper_id}") and
    taken greedily, skipping a second abstract passage and neighbours of picked passages. So
    the result depends only on this paper and the seed, and `select_passages(p, 3, s)` is the
    first 3 of `select_passages(p, 5, s)`.
    """
    candidates = [
        p
        for p in split_passages(paper)
        if not is_skipped_section(p.section) and not is_debris(p.text)
    ]
    digest = hashlib.sha256(f"{seed}:{paper.paper_id}".encode()).hexdigest()
    random.Random(int(digest, 16)).shuffle(candidates)

    picked: list[Passage] = []
    taken: set[int] = set()
    has_abstract = False
    for passage in candidates:
        if len(picked) >= n:
            break
        pos = _position(passage)
        if pos - 1 in taken or pos + 1 in taken:
            continue
        if _is_abstract(passage.section):
            if has_abstract:
                continue
            has_abstract = True
        picked.append(passage)
        taken.add(pos)
    return picked
