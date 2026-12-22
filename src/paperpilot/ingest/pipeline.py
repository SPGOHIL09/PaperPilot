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
from paperpilot.ingest.metadata import fetch_by_ids, fetch_metadata, load_seed_ids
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


def load_extra_ids(settings: Settings) -> list[str]:
    """The QASPER paper ids (`settings.qasper_ids_path`), de-duplicated. A missing file: none."""
    path = settings.qasper_ids_path
    if not path.exists():
        log.info("Extra id file %s not found; skipping it", path)
        return []
    return load_seed_ids(path)


def load_or_fetch_extra_metadata(
    settings: Settings, requested: list[str], known_ids: set[str]
) -> tuple[list[PaperMeta], dict[str, Any]]:
    """Metadata for the `requested` extra ids (e.g. QASPER papers), on top of the corpus.

    They don't count against `arxiv_max_papers` and ignore the date cutoff. Their metadata has
    its own cache (data/raw/metadata_extra.jsonl), so the recent-papers cache is never touched;
    only ids not seen before are sent to arXiv, and the cache is rewritten after each batch, so
    fetched batches survive a later failure. Ids arXiv answered for but did not return are
    remembered in metadata_extra_unresolved.txt so later runs don't ask again; ids whose request
    failed (network error, 5xx) are not, so the next run retries them.

    Returns the extra papers not already in `known_ids`, plus counts for metrics/ingest.json.
    """
    cache = settings.raw_dir / "metadata_extra.jsonl"
    unresolved_file = settings.raw_dir / "metadata_extra_unresolved.txt"
    cached: dict[str, PaperMeta] = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            meta = PaperMeta.model_validate_json(line)
            cached[meta.paper_id] = meta
    unresolved = set(load_seed_ids(unresolved_file))

    missing = [
        i for i in requested if i not in known_ids and i not in cached and i not in unresolved
    ]
    failed: list[str] = []
    if missing:
        log.info("Fetching metadata for %d extra papers", len(missing))

        def save(batch: list[PaperMeta]) -> None:
            for meta in batch:
                cached.setdefault(meta.paper_id, meta)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text("".join(m.model_dump_json() + "\n" for m in cached.values()))

        fetched, failed = fetch_by_ids(missing, on_batch=save)
        save(fetched)
        unresolved |= {i for i in missing if i not in cached} - set(failed)
        unresolved_file.parent.mkdir(parents=True, exist_ok=True)
        unresolved_file.write_text("".join(i + "\n" for i in sorted(unresolved)))

    already = [i for i in requested if i in known_ids]
    extras = [cached[i] for i in requested if i not in known_ids and i in cached]
    stats = {
        "extra_ids_requested": len(requested),
        "extra_ids_unresolved": sum(i in unresolved for i in requested if i not in known_ids),
        "extra_ids_failed": len(failed),  # request errors: retried on the next run
        "extra_papers_fetched": len(already) + len(extras),  # requested ids with metadata
        "extra_papers_already_in_corpus": len(already),  # also a seed or recent paper
    }
    return extras, stats


def run_ingest(settings: Settings, refresh_metadata: bool = False) -> dict[str, Any]:
    metas, cutoff = load_or_fetch_metadata(settings, refresh_metadata)
    known_ids = {m.paper_id for m in metas}
    requested = load_extra_ids(settings)
    extras, extra_stats = load_or_fetch_extra_metadata(settings, requested, known_ids)
    extra_ids = {m.paper_id for m in extras} | (known_ids & set(requested))
    metas = metas + extras
    with PoliteClient(HOST_DELAYS) as http:
        fetcher = FullTextFetcher(settings.raw_dir, http, settings.min_paper_chars)
        stats = build_corpus(metas, fetcher.get, settings.papers_path, settings.min_paper_chars)

    stats["submitted_before"] = cutoff.isoformat()
    stats |= extra_stats
    stats["extra_papers_written"] = len(extra_ids - set(stats["skipped_ids"]))
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    (settings.metrics_dir / "ingest.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats
