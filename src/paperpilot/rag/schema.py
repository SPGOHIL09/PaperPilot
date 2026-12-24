"""Data contract for Part 4: a generated answer with its citations."""

from pydantic import BaseModel


class Citation(BaseModel):
    """A passage the answer cites as `[n]`."""

    n: int  # the number in the answer text, 1-based position in the context
    chunk_id: str
    paper_id: str
    title: str
    section: str


class RagAnswer(BaseModel):
    query: str
    answer: str
    citations: list[Citation]  # valid citations, in order of first appearance
    invalid_citations: list[int]  # numbers cited that match no passage, e.g. [7] with 5 passages
    context_chunk_ids: list[str]  # the passages shown to the LLM, in order ([1] first)
    abstained: bool  # the LLM answered "I don't know."
    model: str
    prompt_version: str
