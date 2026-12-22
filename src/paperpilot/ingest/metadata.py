"""Step 1: choose the papers and fetch their metadata from the arXiv API.

The corpus is a hand-picked list of landmark papers (so demo questions about LoRA, RAG,
etc. have answers) plus the most recent papers in our categories.
"""

import logging
import re
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path

import arxiv
import requests  # the arxiv library's HTTP client: network errors surface as its exceptions

from paperpilot.ingest.schema import PaperMeta

log = logging.getLogger(__name__)

_VERSION_SUFFIX = re.compile(r"v\d+$")


def strip_version(arxiv_id: str) -> str:
    """'2106.09685v2' -> '2106.09685'. We always want the latest version of a paper."""
    return _VERSION_SUFFIX.sub("", arxiv_id.strip())


def load_seed_ids(path: Path) -> list[str]:
    """Read one arXiv id per line; '#' starts a comment. A missing file means no ids.

    Used for the seed list and for the extra id files (e.g. QASPER papers)."""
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
    client = client or default_client()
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


def default_client() -> arxiv.Client:
    # The arxiv library pages through results and waits 3 s between API calls for us.
    return arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=5)


def fetch_by_ids(
    ids: list[str],
    client: arxiv.Client | None = None,
    batch_size: int = 100,
    on_batch: Callable[[list[PaperMeta]], None] | None = None,
) -> tuple[list[PaperMeta], list[str]]:
    """Metadata for specific arXiv ids, asked in batches, plus the ids whose request failed.

    Ids arXiv simply doesn't return are left out of both lists. A batch that fails with an API
    error (e.g. one malformed id makes the API answer 400, or a 5xx) is retried one id at a
    time, so a single bad id doesn't lose the other 99. A network error (connection lost,
    timeout) fails the whole batch: no single id is to blame. Failed ids are returned as
    failed, so the caller can retry them later instead of remembering them as unresolvable.
    `on_batch` gets each batch's results as soon as it is done (e.g. to save them to disk).
    """
    client = client or default_client()
    papers: dict[str, PaperMeta] = {}
    failed: list[str] = []

    def ask(batch: list[str]) -> list[PaperMeta]:
        search = arxiv.Search(id_list=batch, max_results=len(batch))
        return [to_meta(result) for result in client.results(search)]

    for start in range(0, len(ids), batch_size):
        batch = ids[start : start + batch_size]
        try:
            metas = ask(batch)
        except requests.RequestException as err:
            log.warning("arXiv batch of %d ids failed (%s); skipping it", len(batch), err)
            failed += batch
            metas = []
        except arxiv.ArxivError as err:
            log.warning("arXiv batch failed (%s); retrying its %d ids one by one", err, len(batch))
            metas = []
            for arxiv_id in batch:
                try:
                    metas += ask([arxiv_id])
                except (arxiv.ArxivError, requests.RequestException) as id_err:
                    log.warning("arXiv request for %s failed (%s); skipping it", arxiv_id, id_err)
                    failed.append(arxiv_id)
        for meta in metas:
            papers.setdefault(meta.paper_id, meta)
        if on_batch is not None:
            on_batch(metas)
    return list(papers.values()), failed
