import pymupdf

from paperpilot.ingest.parse_html import parse_html
from paperpilot.ingest.parse_pdf import parse_pdf, split_markdown

# A trimmed-down ar5iv page with the structures the parser has to handle.
AR5IV_PAGE = """
<html><body><article class="ltx_document">
<h1 class="ltx_title ltx_title_document">LoRA</h1>
<div class="ltx_authors">Edward Hu</div>
<div class="ltx_abstract"><p>Abstract text.</p></div>
<section id="S1" class="ltx_section">
  <h2 class="ltx_title ltx_title_section"><span class="ltx_tag">1 </span>Introduction</h2>
  <div class="ltx_para"><p class="ltx_p">We freeze
  the weights<span class="ltx_note">a footnote</span> and learn
  <math alttext="W_{0}+BA"><mi>W</mi></math> instead,
  as in <cite>Hu et al. (2021)</cite>.</p></div>
</section>
<section id="S2" class="ltx_section">
  <h2 class="ltx_title ltx_title_section"><span class="ltx_tag">2 </span>Method</h2>
  <div class="ltx_para"><p class="ltx_p">Overview.</p></div>
  <section id="S2.SS1" class="ltx_subsection">
    <h3 class="ltx_title"><span class="ltx_tag">2.1 </span>Rank</h3>
    <div class="ltx_para"><p class="ltx_p">Small r works.</p></div>
    <figure class="ltx_table"><table class="ltx_tabular">
      <tr><td>Method</td><td>Acc</td></tr><tr><td>LoRA</td><td>87.5</td></tr>
    </table><figcaption>Table 1: Results.</figcaption></figure>
  </section>
</section>
<section id="S3" class="ltx_section">
  <h2 class="ltx_title ltx_title_section">Acknowledgments</h2>
  <div class="ltx_para"><p>Thanks.</p></div>
</section>
<section id="A1" class="ltx_appendix">
  <h2 class="ltx_title"><span class="ltx_tag">Appendix A </span>Extra</h2>
  <div class="ltx_para"><p>More results.</p></div>
</section>
<section class="ltx_bibliography"><h2 class="ltx_title">References</h2><p>[1] Ref.</p></section>
</article></body></html>
"""


def test_parse_html_sections_and_headings() -> None:
    sections = parse_html(AR5IV_PAGE)
    assert [s.heading for s in sections] == [
        "Introduction",
        "Method",
        "Method > Rank",
        "Appendix: Extra",
    ]


def test_parse_html_cleans_text() -> None:
    intro = parse_html(AR5IV_PAGE)[0].text
    assert intro == "We freeze the weights and learn W_{0}+BA instead, as in Hu et al. (2021)."


def test_parse_html_keeps_table_rows() -> None:
    rank = parse_html(AR5IV_PAGE)[2].text
    assert "Method | Acc\nLoRA | 87.5" in rank
    assert "Table 1: Results." in rank


def test_parse_html_drops_references_and_abstract() -> None:
    text = " ".join(s.text for s in parse_html(AR5IV_PAGE))
    assert "[1] Ref." not in text
    assert "Abstract text" not in text
    assert "Thanks" not in text


def test_parse_html_without_sections_falls_back_to_body() -> None:
    page = '<article class="ltx_document"><div class="ltx_para"><p>Only text.</p></div></article>'
    sections = parse_html(page)
    assert len(sections) == 1
    assert sections[0].heading == "Body"


def test_parse_html_rejects_non_paper_pages() -> None:
    assert parse_html("<html><body>arXiv abstract page</body></html>") == []


def test_split_markdown() -> None:
    markdown = "\n".join(
        [
            "# **Title**",
            "Author, University",
            "## **Abstract**",
            "We study things.",
            "## **1 Introduction**",
            "Intro text.",
            "![](figure.png)",
            "### **3.2.1 Scaled Attention**",
            "Attention text.<br><!-- End of picture text -->",
            "Thanks a lot. **References** [1] Someone. 2020.",
            "[2] Another reference.",
        ]
    )
    sections = split_markdown(markdown)
    assert [s.heading for s in sections] == ["Introduction", "Scaled Attention"]
    assert sections[1].text == "Attention text.\nThanks a lot."


def test_split_markdown_stops_at_references_heading() -> None:
    sections = split_markdown("## Method\nText.\n## References\n[1] Ref.")
    assert [s.text for s in sections] == ["Text."]


def test_parse_pdf_end_to_end() -> None:
    # A paper-like page; a lone short line would be dropped as a page header/footer.
    doc = pymupdf.open()
    doc.new_page().insert_htmlbox(
        pymupdf.Rect(72, 72, 520, 770),
        "<h1>1 Introduction</h1><p>" + "Adapters add inference latency. " * 30 + "</p>"
        "<h2>2 Method</h2><p>" + "We train matrices A and B. " * 30 + "</p>",
    )
    sections = parse_pdf(doc.tobytes())
    assert [s.heading for s in sections] == ["Introduction", "Method"]
    assert "train matrices A and B" in sections[1].text
