"""Data contract for Part 2's output, `data/processed/chunks.jsonl` (see CLAUDE.md)."""

from pydantic import BaseModel


class Chunk(BaseModel):
    chunk_id: str  # "<paper_id>#<position>", e.g. "2106.09685#0007"
    paper_id: str
    title: str  # the paper's title, so a chunk can be understood on its own
    section: str  # e.g. "Our Method > Low-Rank-Parametrized Update Matrices", or "Abstract"
    text: str

    def embedding_text(self) -> str:
        """The text that gets embedded and keyword-indexed: title and heading give context.

        "We set r = 8" means little alone; "LoRA ... | Experiments > GPT-3: We set r = 8" can be
        found. Parts 3 and 5 must use this same text, so training matches what is indexed.
        """
        return f"{self.title}\n{self.section}\n\n{self.text}"
