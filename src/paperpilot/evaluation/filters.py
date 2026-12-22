"""Quality filters for generated questions.

- `lexical_overlap`: how many of the question's words are copied from the passage. A question
  that copies its passage is trivially easy for BM25 and flatters keyword search, so synthetic
  questions with high overlap are dropped. Words are counted exactly like the BM25 index counts
  them (`indexing.bm25.tokenize_many`: lower-case, English stopwords removed, stemming).
- `has_deictic`: the question points at a context the retriever never sees ("this paper").
- `evidence_in`: the quoted evidence really is in the passage (the LLM did not invent it).
- `dedup`: drop exact and near-duplicate questions about the same paper.
"""

import re
from collections.abc import Callable, Hashable, Sequence
from operator import attrgetter
from typing import TypeVar

from paperpilot.indexing.bm25 import tokenize_many

T = TypeVar("T")


def tokenize(text: str) -> list[str]:
    return tokenize_many([text])[0]


def lexical_overlap(query: str, text: str) -> float:
    """Share of the query's distinct content tokens that also occur in `text` (0.0 to 1.0).

    0.0 if the query has no content token.
    """
    query_tokens, text_tokens = tokenize_many([query, text])
    distinct = set(query_tokens)
    if not distinct:
        return 0.0
    return len(distinct.intersection(text_tokens)) / len(distinct)


_NOUN = r"(?:method|model|approach|framework|technique|system|algorithm|architecture)s?"
_DEICTIC_PATTERNS = [
    r"(?:this|that|the\s+present|the\s+current)\s+"
    r"(?:paper|work|study|article|passage|text|section|excerpt|document|research|manuscript)",
    r"the\s+(?:paper|study|article|passage|text|excerpt|document|manuscript)\b(?!\s+(?:by|on|of)\b)",
    r"the\s+authors?|these\s+authors|the\s+researchers",
    r"(?:mentioned|described|discussed|given|shown)\s+above|the\s+above",
    r"in\s+this\s+(?:section|paper|work|study)",
    rf"our\s+(?:{_NOUN}|work|results?|experiments?|study|paper)",
    rf"(?:the|this)\s+proposed\s+{_NOUN}",
]
_DEICTIC = re.compile(r"\b(?:" + "|".join(_DEICTIC_PATTERNS) + r")\b", re.IGNORECASE)


def has_deictic(question: str) -> bool:
    """True if the question only makes sense next to its passage ("What do the authors...").

    "the proposed method" is fine when a name follows ("the proposed method LoRA").
    """
    for match in _DEICTIC.finditer(question):
        text = match.group(0)
        if re.match(r"(?i)(?:the|this)\s+proposed", text) and _named_after(question, match.end()):
            continue
        return True
    return False


def _named_after(question: str, end: int) -> bool:
    # The regex is case-insensitive, so check the "name follows" exception case-sensitively.
    return re.match(r"\s*\(?\s*[A-Z][\w-]*", question[end:]) is not None


_WORD = re.compile(r"\w+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


SHORT_EVIDENCE_WORDS = 5  # below this, a word-set match means little: require the exact sequence


def evidence_in(evidence: str, passage: str, min_overlap: float = 0.9) -> bool:
    """True if at least `min_overlap` of the evidence's words occur in the passage.

    Words are lower-cased but not stemmed or stopword-filtered: evidence should be a verbatim
    quote, and the 10% slack absorbs small changes in punctuation, LaTeX or references.
    Evidence under 5 words must appear as a contiguous word sequence.
    """
    words = _words(evidence)
    if not words:
        return False
    if f" {' '.join(words)} " in f" {' '.join(_words(passage))} ":
        return True
    if len(words) < SHORT_EVIDENCE_WORDS:
        return False
    vocabulary = set(_words(passage))
    return sum(w in vocabulary for w in words) / len(words) >= min_overlap


def _jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def dedup(
    items: Sequence[T],
    key: Callable[[T], str] = attrgetter("query"),
    group: Callable[[T], Hashable] = attrgetter("paper_id"),
    threshold: float = 0.7,
) -> list[T]:
    """Items without exact or near duplicates, keeping the first of each, in input order.

    Two items are duplicates if they are in the same group (by default the same paper) and
    their `key` texts (by default the question) are equal after normalising case and spaces,
    or the Jaccard similarity of their content-token sets is >= threshold.
    """
    token_sets = [set(t) for t in tokenize_many([key(item) for item in items])]
    kept: list[T] = []
    seen: dict[Hashable, list[tuple[str, set[str]]]] = {}
    for item, tokens in zip(items, token_sets, strict=True):
        normalized = " ".join(key(item).lower().split())
        previous = seen.setdefault(group(item), [])
        if any(
            normalized == other_text or (tokens and _jaccard(tokens, other) >= threshold)
            for other_text, other in previous
        ):
            continue
        previous.append((normalized, tokens))
        kept.append(item)
    return kept
