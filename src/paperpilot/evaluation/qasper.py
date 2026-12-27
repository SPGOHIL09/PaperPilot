"""QASPER: human-written questions about NLP papers, with the evidence paragraphs that answer them.

QASPER (Dasigi et al., 2021, CC BY 4.0) has ~5k questions on ~1.6k arXiv papers. Each question
was answered by one or more annotators, who marked the evidence they used. We keep the evidence
*text*; `align.py` later finds which of our chunks contain it.

Raw layout after `download_qasper(dest, ...)`: `dest/qasper-{train,dev,test}-v0.3.json`, each a
dict `{arxiv_id: {title, abstract, full_text, qas, figures_and_tables}}`, plus `dest/paper_ids.txt`.
"""

import io
import json
import logging
import tarfile
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx

from paperpilot.evaluation.schema import Question, Split

log = logging.getLogger(__name__)

BASE_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/"
ARCHIVES = ("qasper-train-dev-v0.3.tgz", "qasper-test-and-evaluator-v0.3.tgz")
SPLIT_MAP: dict[str, Split] = {"dev": "val", "test": "test"}  # QASPER train is left out
FLOAT_MARKER = "FLOAT SELECTED"  # evidence that is a figure or table caption, not body text
_SUFFIX_START, _SUFFIX_END = ' (paper: "', '")'


def paper_suffix(title: str) -> str:
    """What a QASPER query appends to the question: ` (paper: "<title>")`."""
    return f"{_SUFFIX_START}{title}{_SUFFIX_END}"


def strip_paper_suffix(query: str) -> str:
    """The question without its `paper_suffix`; a query without one is returned unchanged.

    The title may hold quotes and parentheses, so the suffix is taken to start at the first
    ` (paper: "` of a query that ends with `")` (the question itself never holds that marker).
    """
    start = query.find(_SUFFIX_START)
    if start == -1 or not query.endswith(_SUFFIX_END):
        return query
    if len(query) < start + len(_SUFFIX_START) + len(_SUFFIX_END):  # the `")` overlaps it
        return query
    return query[:start]


def split_path(raw_dir: Path, split: str) -> Path:
    return raw_dir / f"qasper-{split}-v0.3.json"


def download_qasper(
    dest: Path, splits: Sequence[str], *, client: httpx.Client | None = None
) -> Path:
    """Download and extract the QASPER JSON files into `dest`; write `dest/paper_ids.txt`.

    `splits` (normally `settings.qasper_splits`) chooses whose arXiv ids go in `paper_ids.txt`,
    the file Part 1's ingest reads to fetch those papers too. Archives already extracted are
    not downloaded again. Returns the path of `paper_ids.txt`.
    """
    dest.mkdir(parents=True, exist_ok=True)
    own_client = client is None
    http = client or httpx.Client(timeout=120.0, follow_redirects=True)
    try:
        for archive in ARCHIVES:
            names = _archive_splits(archive)
            if all(split_path(dest, s).exists() for s in names):
                log.info("QASPER %s already extracted, skipping", archive)
                continue
            log.info("Downloading %s", archive)
            response = http.get(BASE_URL + archive)
            response.raise_for_status()
            _extract_json(response.content, dest)
    finally:
        if own_client:
            http.close()

    ids = sorted({pid for split in splits for pid, _ in iter_qasper(dest, split)})
    ids_path = dest / "paper_ids.txt"
    ids_path.write_text("".join(f"{pid}\n" for pid in ids))
    log.info("Wrote %d QASPER paper ids (%s) to %s", len(ids), ", ".join(splits), ids_path)
    return ids_path


def _archive_splits(archive: str) -> list[str]:
    return ["test"] if "test" in archive else ["train", "dev"]


def _extract_json(data: bytes, dest: Path) -> None:
    """Write only the `qasper-*.json` members, by base name (no paths from the archive are used)."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            name = Path(member.name).name
            if not (member.isfile() and name.startswith("qasper-") and name.endswith(".json")):
                continue
            fileobj = tar.extractfile(member)
            if fileobj is not None:
                (dest / name).write_bytes(fileobj.read())


def iter_qasper(raw_dir: Path, split: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield `(arxiv_id, record)` for every paper of a QASPER split ("train", "dev", "test")."""
    with split_path(raw_dir, split).open() as f:
        data: dict[str, dict[str, Any]] = json.load(f)
    yield from data.items()


def qasper_questions(
    record: dict[str, Any],
    paper_id: str,
    title: str,
    split: Split,
    stats: Counter[str] | None = None,
) -> list[Question]:
    """The usable questions of one QASPER paper.

    Evidence is the union over annotators of `highlighted_evidence` (the exact sentences),
    falling back to `evidence` (whole paragraphs) when an annotator highlighted nothing.
    Figure/table captions ("FLOAT SELECTED: ...") are dropped: our chunks hold body text only.
    Dropped questions are counted in `stats` by reason; kept ones under "kept".
    """
    stats = stats if stats is not None else Counter()
    questions: list[Question] = []
    for qa in record.get("qas", []):
        answers = [a["answer"] for a in qa.get("answers", [])]
        answered = [a for a in answers if not a.get("unanswerable")]
        if not answered:
            stats["unanswerable"] += 1
            continue
        evidence: dict[str, None] = {}  # ordered set
        had_float = False
        for answer in answered:
            items = answer.get("highlighted_evidence") or answer.get("evidence") or []
            for item in items:
                item = item.strip()
                if item.startswith(FLOAT_MARKER):
                    had_float = True
                elif item:
                    evidence[item] = None
        if not evidence:
            stats["figure_table_only" if had_float else "no_evidence"] += 1
            continue
        question = qa["question"].strip()
        questions.append(
            Question(
                query_id=f"qasper:{qa['question_id']}",
                query=question + paper_suffix(title),
                raw_question=question,
                answer=_answer(answered),
                source="qasper",
                paper_id=paper_id,
                evidence=list(evidence),
                split=split,
            )
        )
        stats["kept"] += 1
    return questions


def _answer(answers: list[dict[str, Any]]) -> str | None:
    """First non-empty answer: extractive spans (joined), then free form, then yes/no."""
    for answer in answers:
        spans = [s.strip() for s in answer.get("extractive_spans") or [] if s.strip()]
        if spans:
            return "; ".join(spans)
        free = (answer.get("free_form_answer") or "").strip()
        if free:
            return free
        if answer.get("yes_no") is not None:
            return "Yes" if answer["yes_no"] else "No"
    return None
