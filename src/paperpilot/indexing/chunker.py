"""Split papers into chunks: passages small enough to embed and specific enough to retrieve.

Rules:
- Never cross a section boundary (Part 1 kept the structure; a chunk stays on one topic).
- A section that fits in `max_tokens` is one chunk. A longer one is cut at sentence boundaries
  into chunks of *even* size (700 tokens -> 3 x ~233, not 300 + 300 + 100).
- Neighbouring chunks share about `overlap` tokens, so a sentence cut at a boundary is whole
  in at least one of them.
- Tokens are counted with the embedding model's own tokenizer (it reads at most 512).
"""

import math
import re
from collections.abc import Callable, Sequence
from typing import NamedTuple, Protocol

from paperpilot.indexing.schema import Chunk

# Takes a batch of texts, returns their token counts (batched because tokenizers are faster so).
CountTokens = Callable[[list[str]], list[int]]


class SectionLike(Protocol):
    @property
    def heading(self) -> str: ...

    @property
    def text(self) -> str: ...


class PaperLike(Protocol):
    """The fields chunk_paper reads from a paper (`paperpilot.ingest.schema.Paper` satisfies it)."""

    @property
    def paper_id(self) -> str: ...

    @property
    def title(self) -> str: ...

    @property
    def abstract(self) -> str: ...

    @property
    def sections(self) -> Sequence[SectionLike]: ...


# A sentence ends at . ! or ? followed by a space and a capital letter. Good enough for papers:
# "Fig. 3" and "e.g. the" don't split; the rare false split only moves a chunk boundary.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def split_pieces(text: str) -> list[tuple[str, str]]:
    """Cut text into sentences, each with the separator that came before it.

    The separator is "\\n\\n" before a new paragraph, "\\n" before a new line (table rows), " "
    otherwise, so joining the pieces back gives the original layout.
    """
    pieces: list[tuple[str, str]] = []
    for paragraph in text.split("\n\n"):
        for line_no, line in enumerate(paragraph.split("\n")):
            for sent_no, sentence in enumerate(_SENTENCE_END.split(line.strip())):
                if not sentence:
                    continue
                if sent_no > 0:
                    sep = " "
                elif line_no > 0:
                    sep = "\n"
                else:
                    sep = "\n\n"
                pieces.append((sentence, sep))
    return pieces


def _windows(
    units: list[str], glue: str, n_tokens: int, max_tokens: int, count: CountTokens
) -> list[str]:
    """Group `units` into the fewest equal windows that fit; a window may be a single unit."""
    n_parts = math.ceil(n_tokens / max_tokens)
    while True:
        size = math.ceil(len(units) / n_parts)
        parts = [glue.join(units[i : i + size]) for i in range(0, len(units), size)]
        if size == 1 or max(count(parts)) <= max_tokens:
            return parts
        n_parts += 1


def _split_long(piece: str, n_tokens: int, max_tokens: int, count: CountTokens) -> list[str]:
    """Cut one over-long sentence (a huge table row, a run-on formula) into windows of words.

    A single "word" can itself be too long: LaTeX like `\\frac{...}{...}` has no spaces and can
    be 700 tokens. Those are cut by characters as a last resort.
    """
    out: list[str] = []
    for part in _windows(piece.split(), " ", n_tokens, max_tokens, count):
        n = count([part])[0]
        out += [part] if n <= max_tokens else _windows(list(part), "", n, max_tokens, count)
    return out


class Piece(NamedTuple):
    text: str  # one sentence (or a window of an over-long one)
    sep: str  # what came before it: "\n\n", "\n" or " "
    tokens: int


def chunk_text(text: str, count: CountTokens, max_tokens: int, overlap: int) -> list[str]:
    """Split one section's text into chunks of at most `max_tokens` tokens."""
    pieces: list[Piece] = []
    raw = split_pieces(text)
    for (sentence, sep), n in zip(raw, count([s for s, _ in raw]), strict=True):
        if n <= max_tokens:
            pieces.append(Piece(sentence, sep, n))
        else:
            parts = _split_long(sentence, n, max_tokens, count)
            pieces.extend(
                Piece(part, sep if i == 0 else " ", m)
                for i, (part, m) in enumerate(zip(parts, count(parts), strict=True))
            )

    total = sum(p.tokens for p in pieces)
    if total <= max_tokens:
        return [text.strip()] if pieces else []
    # Even sizes: the fewest chunks that fit, counting the overlap each new chunk repeats.
    n_chunks = math.ceil((total - overlap) / (max_tokens - overlap))
    target = (total + (n_chunks - 1) * overlap) / n_chunks

    chunks: list[str] = []
    current: list[Piece] = []
    size = 0
    for piece in pieces:
        if current and (size + piece.tokens > max_tokens or size >= target):
            chunks.append(_join(current))
            current = _tail(current, overlap)  # the overlap: last sentences, up to `overlap`
            size = sum(p.tokens for p in current)
            while current and size + piece.tokens > max_tokens:  # make room for the next one
                size -= current.pop(0).tokens
        current.append(piece)
        size += piece.tokens
    if current:
        chunks.append(_join(current))
    return chunks


def _tail(pieces: list[Piece], budget: int) -> list[Piece]:
    """The last pieces whose tokens add up to at most `budget`."""
    kept: list[Piece] = []
    size = 0
    for piece in reversed(pieces):
        if size + piece.tokens > budget:
            break
        kept.insert(0, piece)
        size += piece.tokens
    return kept


def _join(pieces: list[Piece]) -> str:
    return "".join(p.sep + p.text for p in pieces).strip()


def chunk_paper(paper: PaperLike, count: CountTokens, max_tokens: int, overlap: int) -> list[Chunk]:
    """All chunks of one paper, abstract first, in reading order."""
    sections = [("Abstract", paper.abstract), *((s.heading, s.text) for s in paper.sections)]
    chunks: list[Chunk] = []
    for heading, text in sections:
        for piece in chunk_text(text, count, max_tokens, overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{paper.paper_id}#{len(chunks):04d}",
                    paper_id=paper.paper_id,
                    title=paper.title,
                    section=heading,
                    text=piece,
                )
            )
    return chunks
