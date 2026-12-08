"""Part 1 pipeline: metadata -> full text -> data/processed/papers.jsonl (+ stats).

`build_corpus` holds the logic and takes plain inputs, so tests can run it without network.
`run_ingest` wires it to the real arXiv clients and to the paths in Settings.
"""

import json
import logging
from collections import Counter
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from rich.progress import track

from paperpilot.config import Settings
from paperpilot.ingest.fulltext import HOST_DELAYS, FullTextFetcher, total_chars
from paperpilot.ingest.http import PoliteClient
from paperpilot.ingest.metadata import fetch_metadata, load_seed_ids
from paperpilot.ingest.schema import Paper, PaperMeta, Section, TextSource

log = logging.getLogger(__name__)

FetchText = Callable[[str], tuple[TextSource, list[Section]] | None]


def build_corpus(
    metas: list[PaperMeta], fetch_text: FetchText, out_path: Path, min_chars: int
) -> dict[str, Any]:
    """Write one Paper per line to `out_path` and return summary statistics."""
    sources: Counter[str] = Counter()
    no_text: list[str] = []
    too_short: list[str] = []
    n_sections = n_chars = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.tmp")  # written fully, then renamed: no half files
    with tmp_path.open("w") as f:
        for meta in track(metas, description="Fetching papers"):
            result = fetch_text(meta.paper_id)
            if result is None:
                no_text.append(meta.paper_id)
                continue
            source, sections = result
            if total_chars(sections) < min_chars:
                too_short.append(meta.paper_id)
                continue
            paper = Paper(**meta.model_dump(), sections=sections, text_source=source)
            f.write(paper.model_dump_json() + "\n")
            sources[source] += 1
            n_sections += len(sections)
            n_chars += total_chars(sections)
    tmp_path.replace(out_path)

    written = sum(sources.values())
    return {
        "papers_requested": len(metas),
        "papers_written": written,
        "by_source": dict(sources),
        "no_text": len(no_text),
        "too_short": len(too_short),
        "avg_sections_per_paper": round(n_sections / written, 1) if written else 0.0,
        "avg_chars_per_paper": round(n_chars / written) if written else 0,
        "skipped_ids": sorted(no_text + too_short),
    }


def load_or_fetch_metadata(settings: Settings, refresh: bool) -> tuple[list[PaperMeta], date]:
    """Reuse data/raw/metadata.jsonl when it has enough papers; otherwise query arXiv.

    Returns the papers and the date cutoff they were fetched with. The cutoff is saved next
    to the cache: a cache made last month used last month's cutoff, not today's.
    """
    cache = settings.raw_dir / "metadata.jsonl"
    cutoff_file = settings.raw_dir / "metadata_cutoff.txt"
    if cache.exists() and not refresh:
        cached = [PaperMeta.model_validate_json(line) for line in cache.read_text().splitlines()]
        if len(cached) >= settings.arxiv_max_papers:
            log.info("Using cached metadata from %s", cache)
            cutoff = (
                date.fromisoformat(cutoff_file.read_text().strip())
                if cutoff_file.exists()
                else settings.submitted_before()
            )
            return cached[: settings.arxiv_max_papers], cutoff

    cutoff = settings.submitted_before()
    metas = fetch_metadata(
        categories=settings.arxiv_categories,
        max_papers=settings.arxiv_max_papers,
        submitted_before=cutoff,
        seed_ids=load_seed_ids(settings.arxiv_seed_file),
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("".join(m.model_dump_json() + "\n" for m in metas))
    cutoff_file.write_text(cutoff.isoformat() + "\n")
    return metas, cutoff


def run_ingest(settings: Settings, refresh_metadata: bool = False) -> dict[str, Any]:
    metas, cutoff = load_or_fetch_metadata(settings, refresh_metadata)
    with PoliteClient(HOST_DELAYS) as http:
        fetcher = FullTextFetcher(settings.raw_dir, http, settings.min_paper_chars)
        stats = build_corpus(metas, fetcher.get, settings.papers_path, settings.min_paper_chars)

    stats["submitted_before"] = cutoff.isoformat()
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    (settings.metrics_dir / "ingest.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats
