"""Step 1: choose the papers and fetch their metadata from the arXiv API.

The corpus is a hand-picked list of landmark papers (so demo questions about LoRA, RAG,
etc. have answers) plus the most recent papers in our categories.
"""

import re
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import arxiv

from paperpilot.ingest.schema import PaperMeta

_VERSION_SUFFIX = re.compile(r"v\d+$")


def strip_version(arxiv_id: str) -> str:
    """'2106.09685v2' -> '2106.09685'. We always want the latest version of a paper."""
    return _VERSION_SUFFIX.sub("", arxiv_id.strip())


def load_seed_ids(path: Path) -> list[str]:
    """Read one arXiv id per line; '#' starts a comment. A missing file means no seeds."""
    if not path.exists():
        return []
    ids: list[str] = []
    for line in path.read_text().splitlines():
        arxiv_id = line.split("#", 1)[0].strip()
        if arxiv_id:
            ids.append(strip_version(arxiv_id))
    return list(dict.fromkeys(ids))  # de-duplicate, keep order


def category_query(categories: list[str], submitted_before: date) -> str:
    """arXiv search syntax, e.g. '(cat:cs.CL OR cat:cs.LG) AND submittedDate:[... TO ...]'."""
    cats = " OR ".join(f"cat:{c}" for c in categories)
    return f"({cats}) AND submittedDate:[199101010000 TO {submitted_before:%Y%m%d}0000]"


def to_meta(result: arxiv.Result) -> PaperMeta:
    return PaperMeta(
        paper_id=strip_version(result.get_short_id()),
        title=" ".join(result.title.split()),  # titles contain hard line breaks
        authors=[a.name for a in result.authors],
        abstract=" ".join(result.summary.split()),
        categories=list(result.categories),
        published=result.published.date(),
    )


def fetch_metadata(
    categories: list[str],
    max_papers: int,
    submitted_before: date,
    seed_ids: list[str],
    client: arxiv.Client | None = None,
) -> list[PaperMeta]:
    """Seed papers first, then the newest papers in `categories`, up to `max_papers` total."""
    # The arxiv library pages through results and waits 3 s between API calls for us.
    client = client or arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=5)
    papers: dict[str, PaperMeta] = {}

    def add(results: Iterable[arxiv.Result]) -> None:
        for result in results:
            if len(papers) >= max_papers:
                return
            meta = to_meta(result)
            papers.setdefault(meta.paper_id, meta)

    if seed_ids:
        add(client.results(arxiv.Search(id_list=seed_ids, max_results=len(seed_ids))))
    recent = arxiv.Search(
        query=category_query(categories, submitted_before),
        max_results=max_papers,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )
    add(client.results(recent))
    return list(papers.values())
