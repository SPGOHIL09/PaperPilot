"""Data contract for Part 5's embedder training examples."""

from typing import Literal

from pydantic import BaseModel

TrainSource = Literal["synthetic", "qasper_train"]


class TrainExample(BaseModel):
    """One (anchor, positive, hard negatives) example for fine-tuning the embedder.

    `positive` and `negatives` are `Chunk.embedding_text()`, so training matches what is indexed.
    """

    example_id: str
    query_id: str  # the EvalQuery it comes from
    source: TrainSource
    paper_id: str
    anchor: str  # the query text
    positive_id: str  # "<paper_id>#<position>"
    positive: str
    negative_ids: list[str]
    negatives: list[str]  # same order as negative_ids
