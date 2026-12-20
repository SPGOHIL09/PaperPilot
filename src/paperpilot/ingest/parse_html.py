"""Parse an ar5iv page (arXiv LaTeX converted to HTML by LaTeXML) into sections.

The HTML mirrors the LaTeX: each `<section class="ltx_section">` has an `<h2>` title,
paragraphs, figures, tables and nested `<section class="ltx_subsection">`. We emit one
Section per section/subsection; deeper levels stay inline so pieces don't get too small.
"""

import re

from bs4 import BeautifulSoup, NavigableString, Tag

from paperpilot.ingest.schema import Section

# Sections we split on. Anything nested deeper stays inside its parent's text.
_SPLIT_CLASSES = {"ltx_section", "ltx_appendix", "ltx_subsection"}
_TOP_LEVEL_CLASSES = {"ltx_section", "ltx_appendix"}

# Noise that hurts retrieval: reference list, footnotes, equation numbers, LaTeX errors.
_DROP_SELECTORS = [
    ".ltx_bibliography",
    ".ltx_note",
    ".ltx_tag_equation",
    ".ltx_ERROR",
    ".ltx_authors",
    ".ltx_abstract",  # the abstract comes from the arXiv API instead
    "script",
    "style",
]
_SKIP_HEADINGS = re.compile(r"^(acknowledge?ments?|references|bibliography)$", re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")
_SPACES = re.compile(r"[ \t]+")
_NEWLINES = re.compile(r" ?\n[\n ]*")


def _clean(text: str) -> str:
    """Collapse runs of spaces; keep the deliberate line breaks we inserted for table rows."""
    return _NEWLINES.sub("\n", _SPACES.sub(" ", text)).strip()


def _classes(tag: Tag) -> set[str]:
    return set(tag.get("class") or [])


def _prepare(article: Tag) -> None:
    """Rewrite the tree in place so plain get_text() gives readable text."""
    for selector in _DROP_SELECTORS:
        for tag in article.select(selector):
            tag.decompose()
    # Line breaks in the HTML source are just LaTeX source lines, not meaningful: flatten them.
    for string in list(article.find_all(string=True)):
        string.replace_with(_WHITESPACE.sub(" ", string))
    # Math is MathML for display; `alttext` holds the original LaTeX, which reads far better.
    for math in article.find_all("math"):
        latex = math.get("alttext")
        math.replace_with(f" {latex} " if isinstance(latex, str) else math.get_text())
    # Tables: one line per row, cells separated by " | ", so numbers stay attached to labels.
    for table in article.select("table.ltx_tabular"):
        rows = [
            " | ".join(_clean(cell.get_text()) for cell in row.find_all(["td", "th"]))
            for row in table.find_all("tr")
        ]
        table.replace_with(NavigableString("\n" + "\n".join(r for r in rows if r) + "\n"))


def _heading(section: Tag) -> str:
    title = section.find(re.compile(r"^h[1-6]$"), class_="ltx_title")
    if not isinstance(title, Tag):
        return ""
    for number in title.select(".ltx_tag"):  # "4.1 " numbering, "Appendix A " labels
        number.decompose()
    text = _clean(title.get_text())
    return f"Appendix: {text}" if "ltx_appendix" in _classes(section) else text


def _walk(section: Tag, parents: list[str], out: list[Section]) -> None:
    heading = _heading(section)
    path = [*parents, heading] if heading else parents
    position = len(out)  # this section's own text goes before its subsections
    blocks: list[str] = []
    for child in section.children:
        if not isinstance(child, Tag):
            continue
        if child.name == "section" and _classes(child) & _SPLIT_CLASSES:
            _walk(child, path, out)
        elif "ltx_title" not in _classes(child):
            text = _clean(child.get_text())
            if text:
                blocks.append(text)
    if blocks and heading and not _SKIP_HEADINGS.match(heading):
        out.insert(position, Section(heading=" > ".join(path), text="\n\n".join(blocks)))


def parse_html(html: str | bytes) -> list[Section]:
    """Return the paper's sections, or [] if this isn't a converted paper."""
    soup = BeautifulSoup(html, "lxml")
    article = soup.find("article", class_="ltx_document")
    if not isinstance(article, Tag):
        return []
    _prepare(article)

    sections: list[Section] = []
    for section in article.find_all("section"):
        if _classes(section) & _TOP_LEVEL_CLASSES and section.find_parent("section") is None:
            _walk(section, [], sections)

    if not sections:  # papers written without \section: keep all paragraphs as one body
        paragraphs = [_clean(p.get_text()) for p in article.select(".ltx_para")]
        body = "\n\n".join(p for p in paragraphs if p)
        if body:
            sections.append(Section(heading="Body", text=body))
    return sections
