"""Data contracts for Part 6's reranker training examples and stage-1 candidate files."""

from pydantic import BaseModel


class RerankExample(BaseModel):
    """One query with its positives and sampled negatives for fine-tuning a cross-encoder.

    `positives` and `negatives` are `Chunk.embedding_text()`, the reranker's input at search time.
    """

    query_id: str  # the EvalQuery it comes from
    source: str  # "qasper" (Part 6 trains on QASPER-train only)
    paper_id: str
    query: str  # as received, with the ` (paper: "<title>")` suffix
    positive_ids: list[str]
    positives: list[str]  # same order as positive_ids
    negative_ids: list[str]
    negatives: list[str]  # same order as negative_ids
    negative_ranks: list[int]  # stage-1 rank (1-based) of each negative, same order


class CandidateRow(BaseModel):
    """The stage-1 candidates of one query, best first (what the reranker reorders)."""

    query_id: str
    candidate_ids: list[str]
    scores: list[float]  # stage-1 scores, same order as candidate_ids
