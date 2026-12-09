import gzip
import json
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.config import Settings
from paperpilot.ingest.fulltext import FullTextFetcher
from paperpilot.ingest.http import PoliteClient
from paperpilot.ingest.metadata import (
    category_query,
    fetch_metadata,
    load_seed_ids,
    strip_version,
    to_meta,
)
from paperpilot.ingest.pipeline import build_corpus, load_or_fetch_metadata
from paperpilot.ingest.schema import Paper, PaperMeta, Section

LONG_TEXT = "Low-rank adaptation. " * 20


def make_meta(paper_id: str) -> PaperMeta:
    return PaperMeta(
        paper_id=paper_id,
        title=f"Paper {paper_id}",
        authors=["A. Author"],
        abstract="An abstract.",
        categories=["cs.CL"],
        published=date(2024, 1, 2),
    )


# ---------- metadata ----------


def test_strip_version() -> None:
    assert strip_version("2106.09685v2") == "2106.09685"
    assert strip_version("cs/9901001v1") == "cs/9901001"
    assert strip_version("2106.09685") == "2106.09685"


def test_load_seed_ids(tmp_path: Path) -> None:
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("# comment\n2106.09685v2  # LoRA\n\n1706.03762\n2106.09685\n")
    assert load_seed_ids(seeds) == ["2106.09685", "1706.03762"]
    assert load_seed_ids(tmp_path / "missing.txt") == []


def test_category_query() -> None:
    query = category_query(["cs.CL", "cs.LG"], date(2026, 11, 1))
    assert query == "(cat:cs.CL OR cat:cs.LG) AND submittedDate:[199101010000 TO 202611010000]"


def fake_result(short_id: str) -> Any:
    return SimpleNamespace(
        get_short_id=lambda: short_id,
        title="LoRA:\n  Low-Rank Adaptation",
        authors=[SimpleNamespace(name="Edward Hu")],
        summary="An important\nparadigm.",
        categories=["cs.CL", "cs.LG"],
        published=datetime(2021, 6, 17, 17, 37),
    )


def test_to_meta_normalizes_fields() -> None:
    meta = to_meta(fake_result("2106.09685v2"))
    assert meta.paper_id == "2106.09685"
    assert meta.title == "LoRA: Low-Rank Adaptation"
    assert meta.abstract == "An important paradigm."
    assert meta.published == date(2021, 6, 17)


class FakeArxivClient:
    def __init__(self, seeds: list[str], recent: list[str]) -> None:
        self.batches = [seeds, recent]

    def results(self, search: Any) -> Any:
        return (fake_result(i) for i in self.batches.pop(0))


def test_fetch_metadata_seeds_first_deduplicated_and_capped() -> None:
    client = FakeArxivClient(seeds=["1", "2"], recent=["3v1", "2v1", "4", "5"])
    metas = fetch_metadata(["cs.CL"], 4, date(2026, 11, 1), ["1", "2"], client=client)  # type: ignore[arg-type]
    assert [m.paper_id for m in metas] == ["1", "2", "3", "4"]


# ---------- HTTP client ----------


def test_polite_client_waits_between_requests_and_retries() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    statuses = iter([503, 200, 200])
    transport = httpx.MockTransport(lambda request: httpx.Response(next(statuses)))
    with PoliteClient(
        {"example.org": 10.0}, transport=transport, sleep=sleep, clock=lambda: now[0]
    ) as client:
        assert client.get("https://example.org/a").status_code == 200  # 503, backoff, 200
        assert client.get("https://example.org/b").status_code == 200
    assert sleeps[0] == 5.0  # backoff after the 503
    assert sleeps[1:] == [5.0, 10.0]  # rate limit: wait out the rest of each 10 s window


# ---------- full text ----------

PAGE = (
    '<article class="ltx_document"><section class="ltx_section">'
    f'<h2 class="ltx_title">Intro</h2><div class="ltx_para"><p>{LONG_TEXT}</p></div>'
    "</section></article>"
)


def fetcher_with(
    tmp_path: Path, routes: dict[str, httpx.Response]
) -> tuple[FullTextFetcher, list[str]]:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return routes.get(request.url.host, httpx.Response(404))

    client = PoliteClient({}, default_delay=0, transport=httpx.MockTransport(handler))
    return FullTextFetcher(tmp_path, client, min_chars=100), requested


def test_fetcher_uses_ar5iv_and_caches(tmp_path: Path) -> None:
    fetcher, requested = fetcher_with(
        tmp_path, {"ar5iv.labs.arxiv.org": httpx.Response(200, text=PAGE)}
    )
    first = fetcher.get("2106.09685")
    assert first is not None
    assert first[0] == "ar5iv"
    assert first[1][0].heading == "Intro"
    assert fetcher.get("2106.09685") == first
    assert len(requested) == 1  # the second call was served from data/raw
    cached = tmp_path / "ar5iv" / "2106.09685.html.gz"
    assert gzip.decompress(cached.read_bytes()).decode() == PAGE


def test_fetcher_falls_back_to_pdf_and_remembers_missing(tmp_path: Path) -> None:
    fetcher, requested = fetcher_with(
        tmp_path,
        {
            "ar5iv.labs.arxiv.org": httpx.Response(
                301, headers={"Location": "https://arxiv.org/abs/1"}
            ),
            "arxiv.org": httpx.Response(404),
        },
    )
    assert fetcher.get("1706.03762") is None
    assert fetcher.get("1706.03762") is None
    assert len(requested) == 2  # each source asked once; afterwards the .missing marker wins
    assert (tmp_path / "ar5iv" / "1706.03762.missing").exists()


# ---------- pipeline ----------


def test_build_corpus_writes_valid_papers_and_stats(tmp_path: Path) -> None:
    texts = {
        "good": ("ar5iv", [Section(heading="Intro", text=LONG_TEXT)]),
        "short": ("pdf", [Section(heading="Body", text="tiny")]),
    }
    out = tmp_path / "processed" / "papers.jsonl"
    stats = build_corpus(
        [make_meta("good"), make_meta("short"), make_meta("none")],
        lambda paper_id: texts.get(paper_id),  # type: ignore[arg-type,return-value]
        out,
        min_chars=100,
    )
    lines = out.read_text().splitlines()
    assert len(lines) == 1
    paper = Paper.model_validate_json(lines[0])
    assert paper.paper_id == "good"
    assert paper.text_source == "ar5iv"
    assert json.loads(lines[0])["published"] == "2024-01-02"
    assert stats["papers_written"] == 1
    assert stats["by_source"] == {"ar5iv": 1}
    assert stats["no_text"] == 1
    assert stats["too_short"] == 1
    assert stats["skipped_ids"] == ["none", "short"]


def test_metadata_cache_keeps_its_original_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[date] = []

    def fake_fetch(**kwargs: Any) -> list[PaperMeta]:
        calls.append(kwargs["submitted_before"])
        return [make_meta("1"), make_meta("2")]

    monkeypatch.setattr("paperpilot.ingest.pipeline.fetch_metadata", fake_fetch)
    october = Settings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path,
        arxiv_max_papers=2,
        arxiv_submitted_before=date(2026, 10, 1),
    )
    metas, cutoff = load_or_fetch_metadata(october, refresh=False)
    assert [m.paper_id for m in metas] == ["1", "2"]
    assert cutoff == date(2026, 10, 1)

    # A month later the default cutoff has moved, but the cached corpus was built with October's.
    november = october.model_copy(update={"arxiv_submitted_before": date(2026, 11, 1)})
    metas, cutoff = load_or_fetch_metadata(november, refresh=False)
    assert cutoff == date(2026, 10, 1)
    assert calls == [date(2026, 10, 1)]  # served from the cache, arXiv not asked again

    _, cutoff = load_or_fetch_metadata(november, refresh=True)
    assert cutoff == date(2026, 11, 1)


def test_ingest_command(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_run(settings: Any, refresh_metadata: bool) -> dict[str, Any]:
        seen["max"] = settings.arxiv_max_papers
        seen["refresh"] = refresh_metadata
        return {
            "papers_written": 9,
            "papers_requested": 10,
            "by_source": {"ar5iv": 9},
            "no_text": 1,
            "too_short": 0,
        }

    monkeypatch.setattr("paperpilot.ingest.pipeline.run_ingest", fake_run)
    result = CliRunner().invoke(app, ["ingest", "--max-papers", "10", "--refresh-metadata"])
    assert result.exit_code == 0, result.output
    assert seen == {"max": 10, "refresh": True}
    assert "Wrote 9/10 papers" in result.stdout
