"""Fallback parser for papers without an HTML version: PDF -> Markdown -> sections.

PDFs store positioned glyphs, not structure. pymupdf4llm infers headings from font sizes
and reading order from layout, and emits Markdown; we then split on the '#' headings.
It is noisier than HTML (lost math, broken tables), which is why it is only the fallback.
"""

import re

import pymupdf
import pymupdf4llm

from paperpilot.ingest.schema import Section

_HEADING = re.compile(r"^#{1,6}\s+(.*)$")
_NUMBERING = re.compile(r"^(\d+(\.\d+)*\.?)\s+")  # "3.2.1 Scaled Dot-Product" -> drop number
_STOP_HEADINGS = re.compile(r"^(references|bibliography)$", re.IGNORECASE)
_SKIP_HEADINGS = re.compile(r"^(abstract|acknowledge?ments?)$", re.IGNORECASE)
_INLINE_REFERENCES = re.compile(r"\*\*(References|Bibliography)\*\*", re.IGNORECASE)
_HTML_NOISE = re.compile(r"<br>|<!--.*?-->")  # artifacts pymupdf4llm leaves around figures


def _clean_heading(raw: str) -> str:
    text = raw.replace("**", "").replace("_", "").strip()
    return _NUMBERING.sub("", text)


def split_markdown(markdown: str) -> list[Section]:
    """Cut Markdown into sections at each heading line.

    Everything before 'Abstract' (title, authors, affiliations) is dropped, and we stop at
    the reference list, which is sometimes a bold line rather than a real heading.
    """
    sections: list[Section] = []
    heading = "Body"
    lines: list[str] = []

    def flush() -> None:
        text = "\n".join(lines).strip()
        if text and not _SKIP_HEADINGS.match(heading):
            sections.append(Section(heading=heading, text=text))

    for raw_line in markdown.splitlines():
        line = _HTML_NOISE.sub(" ", raw_line).rstrip()
        match = _HEADING.match(line)
        if _STOP_HEADINGS.match(_clean_heading(match.group(1) if match else line)):
            break
        inline = _INLINE_REFERENCES.search(line)  # "...thanks. **References** [1] Ba et al."
        if inline and not match:
            lines.append(line[: inline.start()])
            break
        if match:
            flush()
            heading, lines = _clean_heading(match.group(1)), []
            if heading.lower() == "abstract":
                sections.clear()
        elif not line.startswith("!["):  # image placeholders
            lines.append(line)
    flush()
    return sections


def parse_pdf(data: bytes) -> list[Section]:
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        markdown = pymupdf4llm.to_markdown(
            doc, use_ocr=False, header=False, footer=False, show_progress=False
        )
    return split_markdown(markdown)
