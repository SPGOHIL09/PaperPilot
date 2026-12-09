"""Data contract for Part 1's output, `data/processed/papers.jsonl` (see CLAUDE.md).

Pydantic models validate every record as we build it, so a bad paper fails loudly here
instead of silently corrupting the chunking and training steps downstream.
"""

from datetime import date
from typing import Literal

from pydantic import BaseModel

TextSource = Literal["ar5iv", "pdf"]


class Section(BaseModel):
    heading: str  # e.g. "Our Method > Low-Rank-Parametrized Update Matrices"
    text: str


class PaperMeta(BaseModel):
    """What the arXiv API tells us about a paper, before we fetch its full text."""

    paper_id: str  # arXiv id without version, e.g. "2106.09685"
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published: date  # first-version submission date


class Paper(PaperMeta):
    """One line of papers.jsonl: metadata plus the parsed body."""

    sections: list[Section]
    text_source: TextSource  # where the body came from, for quality analysis
