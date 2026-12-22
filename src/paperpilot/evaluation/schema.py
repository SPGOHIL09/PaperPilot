"""Data contracts for Part 3: questions before chunk mapping, and `data/eval/{split}.jsonl` rows."""

from typing import Literal

from pydantic import BaseModel

Split = Literal["train", "val", "test"]
Source = Literal["qasper", "synthetic"]


class Question(BaseModel):
    """A question labelled with evidence text, before the evidence is mapped to chunk ids."""

    query_id: str  # "qasper:<question_id>" or "synth:<sha256[:12]>"
    query: str  # what the retriever sees
    raw_question: str  # QASPER: the original question; synthetic: same as query
    answer: str | None
    source: Source
    paper_id: str
    evidence: list[str]  # sentences or paragraphs that answer it
    split: Split


class EvalQuery(BaseModel):
    """One evaluation example, written to `data/eval/{split}.jsonl`. See CLAUDE.md."""

    query_id: str
    query: str
    positive_chunk_ids: list[str]  # "<paper_id>#<position>" chunks that contain the evidence
    answer: str | None
    source: Source
    paper_id: str
    evidence: list[str]
