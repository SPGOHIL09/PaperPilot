"""Step 2: get a paper's body as sections - ar5iv HTML first, PDF as the fallback.

Every download is cached under data/raw/, so re-running only fetches what is missing and
parsing can be improved later without downloading anything again.
"""

import gzip
import logging
from pathlib import Path

from paperpilot.ingest.http import PoliteClient
from paperpilot.ingest.parse_html import parse_html
from paperpilot.ingest.parse_pdf import parse_pdf
from paperpilot.ingest.schema import Section, TextSource

log = logging.getLogger(__name__)

AR5IV_URL = "https://ar5iv.labs.arxiv.org/html/{}"
PDF_URL = "https://arxiv.org/pdf/{}"
# ar5iv sets no crawl delay; we still pause 1 s. arxiv.org's robots.txt asks for 15 s.
HOST_DELAYS = {"ar5iv.labs.arxiv.org": 1.0, "arxiv.org": 15.0}


def total_chars(sections: list[Section]) -> int:
    return sum(len(s.text) for s in sections)


class FullTextFetcher:
    def __init__(self, raw_dir: Path, http: PoliteClient, min_chars: int) -> None:
        self._raw_dir = raw_dir
        self._http = http
        self._min_chars = min_chars

    def get(self, paper_id: str) -> tuple[TextSource, list[Section]] | None:
        """Best available body for the paper, or None if neither source works."""
        html_sections: list[Section] = []
        html = self._download(paper_id, "ar5iv")
        if html is not None:
            html_sections = self._parse(paper_id, "ar5iv", gzip.decompress(html))
            if total_chars(html_sections) >= self._min_chars:
                return "ar5iv", html_sections
            log.info("%s: ar5iv text too short, trying PDF", paper_id)
        pdf = self._download(paper_id, "pdf")
        if pdf is not None:
            pdf_sections = self._parse(paper_id, "pdf", pdf)
            if total_chars(pdf_sections) > total_chars(html_sections):
                return "pdf", pdf_sections
        return ("ar5iv", html_sections) if html_sections else None

    def _parse(self, paper_id: str, source: TextSource, data: bytes) -> list[Section]:
        try:
            return parse_html(data) if source == "ar5iv" else parse_pdf(data)
        except Exception:  # one malformed paper must not stop a 2,000-paper run
            log.warning("%s: failed to parse %s", paper_id, source, exc_info=True)
            return []

    def _download(self, paper_id: str, source: TextSource) -> bytes | None:
        """Cached bytes (gzipped HTML or raw PDF), or None if the source has no copy."""
        name = paper_id.replace("/", "_")  # old-style ids like "cs/9901001"
        suffix = ".html.gz" if source == "ar5iv" else ".pdf"
        path = self._raw_dir / source / f"{name}{suffix}"
        missing = path.with_name(f"{name}.missing")
        if path.exists():
            return path.read_bytes()
        if missing.exists():
            return None

        url = (AR5IV_URL if source == "ar5iv" else PDF_URL).format(paper_id)
        response = self._http.get(url, follow_redirects=source == "pdf")
        path.parent.mkdir(parents=True, exist_ok=True)
        content = response.content
        if source == "ar5iv":
            # ar5iv redirects to the arXiv abstract page when it has no conversion.
            found = response.status_code == 200 and b"ltx_document" in content
        else:
            found = response.status_code == 200 and content.startswith(b"%PDF")
        if found:
            data = gzip.compress(content) if source == "ar5iv" else content
            path.write_bytes(data)
            return data
        if response.status_code < 500:  # a definite "not available": remember it
            missing.touch()
        else:
            log.warning("%s: %s returned %s", paper_id, source, response.status_code)
        return None
