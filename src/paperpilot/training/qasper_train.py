"""Training queries from QASPER *train*: labelled questions on papers that are NOT in our corpus.

Part 3 used QASPER dev/test for evaluation and left QASPER train out. Here its papers become a
separate, training-only mini corpus: each paper is turned into a paper-like object, chunked with
Part 2's chunker (same tokenizer and limits as the served index) and its questions are labelled
with Part 3's evidence aligner. Nothing is written to the served corpus or index.

Leakage guard: a QASPER-train paper that is also in `papers.jsonl` (same arXiv id, or the same
title after normalization) is dropped, so training never sees a paper the eval or demo uses.
Paper ids live in their own namespace (`qasper-train:<arxiv_id>`), so chunk ids can never collide
with corpus chunk ids.
"""

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paperpilot.evaluation.align import PaperChunks, match_evidence, normalize
from paperpilot.evaluation.qasper import qasper_questions
from paperpilot.evaluation.schema import EvalQuery
from paperpilot.indexing.chunker import CountTokens, chunk_paper
from paperpilot.indexing.schema import Chunk
from paperpilot.ingest.schema import Section

NAMESPACE = "qasper-train"
QASPER_HEADING_SEP = " ::: "
HEADING_SEP = " > "  # Part 1's subsection separator

# S2ORC placeholders for references, figures, tables, sections, equations and inline math.
_PLACEHOLDER = re.compile(r"\b(?:(?:BIB|TAB|FIG|SEC|EQ)REF|INLINEFORM|DISPLAYFORM)\d+\b")
_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+(?=[,.;:!?)\]])")
_EMPTY_BRACKETS = re.compile(r"[(\[][\s,;]*[)\]]")
_SPACES = re.compile(r"[ \t]{2,}")
_VERSION = re.compile(r"v\d+$")


@dataclass(frozen=True)
class QasperPaper:
    """A QASPER-train paper in the shape `chunk_paper` reads (satisfies `PaperLike`)."""

    paper_id: str
    title: str
    abstract: str
    sections: list[Section]


def namespaced_id(arxiv_id: str) -> str:
    return f"{NAMESPACE}:{arxiv_id}"


def clean_text(text: str) -> str:
    """`text` without S2ORC placeholders (`BIBREF12`, `INLINEFORM0`, ...) and gaps they leave."""
    text = _PLACEHOLDER.sub(" ", text)
    text = _EMPTY_BRACKETS.sub(" ", text)  # "(BIBREF3, BIBREF4)" -> "( , )" -> " "
    text = _SPACE_BEFORE_PUNCT.sub("", text)
    text = re.sub(r"(?:\s*,)+(?=\s*[,.;])", "", text)  # "x , , ." -> "x."
    return _SPACES.sub(" ", text).strip()


def convert_heading(section_name: str | None) -> str:
    """QASPER's `Method ::: Low-Rank Updates` -> Part 1's `Method > Low-Rank Updates`."""
    parts = [p.strip() for p in (section_name or "").split(QASPER_HEADING_SEP.strip())]
    return HEADING_SEP.join(p for p in parts if p)


def normalize_title(title: str) -> str:
    """Lowercase words only, so "BERT: Pre-training ..." and "BERT Pre-Training ..." are equal."""
    return " ".join(normalize(title))


def _base_id(paper_id: str) -> str:
    return _VERSION.sub("", paper_id.strip())


def to_paper(arxiv_id: str, record: dict[str, Any]) -> QasperPaper:
    """One QASPER record as a paper; the abstract is kept out of `sections` (as in Part 1)."""
    sections: list[Section] = []
    for section in record.get("full_text") or []:
        paragraphs = [clean_text(p) for p in section.get("paragraphs") or []]
        text = "\n\n".join(p for p in paragraphs if p)
        if text:
            heading = convert_heading(section.get("section_name"))
            sections.append(Section(heading=heading, text=text))
    return QasperPaper(
        paper_id=namespaced_id(arxiv_id),
        title=clean_text(record.get("title") or ""),
        abstract=clean_text(record.get("abstract") or ""),
        sections=sections,
    )


def build_qasper_train(
    qasper_path: Path,
    corpus_ids: Iterable[str],
    corpus_titles: Iterable[str],
    tokenizer: CountTokens,
    *,
    max_tokens: int,
    overlap: int,
    min_cov: float,
    fallback_cov: float,
    max_hits: int = 3,
) -> tuple[list[Chunk], list[EvalQuery], dict[str, Any]]:
    """Chunks and labelled queries of the QASPER-train papers that are not in our corpus.

    `corpus_ids` / `corpus_titles` are the arXiv ids and titles of `papers.jsonl`; `tokenizer`
    counts tokens like the real chunker (`load_token_counter(settings.embedding_model)`) and the
    limits come from `settings.chunk_*` / `settings.label_*`. Queries keep `source="qasper"`
    (the Part 3 schema); their origin is visible in the `qasper-train:` paper_id namespace.
    A question is kept when at least one evidence item maps to a chunk; others count as
    "unmapped". Returns `(chunks, queries, stats)`.
    """
    ids = {_base_id(i) for i in corpus_ids}
    titles = {normalize_title(t) for t in corpus_titles} - {""}
    with qasper_path.open() as f:
        data: dict[str, dict[str, Any]] = json.load(f)

    reasons: Counter[str] = Counter()
    excluded_by_id = excluded_by_title = 0
    unmapped = partial = ambiguous = 0
    chunks: list[Chunk] = []
    queries: list[EvalQuery] = []
    for arxiv_id, record in data.items():
        if _base_id(arxiv_id) in ids:
            excluded_by_id += 1
            continue
        if normalize_title(record.get("title") or "") in titles:
            excluded_by_title += 1
            continue
        paper = to_paper(arxiv_id, record)
        paper_chunks = chunk_paper(paper, tokenizer, max_tokens, overlap)
        chunks += paper_chunks
        index = PaperChunks.build(paper_chunks)
        order = {c.chunk_id: i for i, c in enumerate(paper_chunks)}
        for q in qasper_questions(record, paper.paper_id, paper.title, "train", reasons):
            # Evidence is S2ORC text too: clean it the same way so it matches the chunks.
            evidence = [e for e in (clean_text(e) for e in q.evidence) if e]
            q = q.model_copy(update={"evidence": evidence})
            items = match_evidence(q, index, min_cov, fallback_cov, max_hits)
            ambiguous += sum(ids_ is None for ids_ in items)
            positives = sorted({c for ids_ in items for c in ids_ or []}, key=order.__getitem__)
            if not positives:
                unmapped += 1
                continue
            partial += not all(items)
            queries.append(
                EvalQuery(
                    query_id=q.query_id,
                    query=q.query,
                    positive_chunk_ids=positives,
                    answer=q.answer,
                    source=q.source,
                    paper_id=q.paper_id,
                    evidence=q.evidence,
                )
            )

    questions_kept = reasons.pop("kept", 0)
    stats: dict[str, Any] = {
        "papers": len(data),
        "excluded_in_corpus": excluded_by_id + excluded_by_title,
        "excluded_by_id": excluded_by_id,
        "excluded_by_title": excluded_by_title,
        "papers_kept": len(data) - excluded_by_id - excluded_by_title,
        "chunks": len(chunks),
        "questions_kept": questions_kept,  # passed qasper_questions' filters
        "questions_dropped": dict(sorted(reasons.items())),
        "unmapped": unmapped,
        "partially_mapped": partial,
        "evidence_items_ambiguous": ambiguous,
        "queries": len(queries),
        "papers_with_queries": len({q.paper_id for q in queries}),
    }
    return chunks, queries, stats
