import itertools
from datetime import date

from paperpilot.evaluation.passages import (
    MAX_WORDS,
    is_debris,
    is_skipped_section,
    select_passages,
    split_passages,
)
from paperpilot.ingest.schema import Paper, Section


def _prose(tag: str, words: int = 150) -> str:
    # Distinct, letter-only words; sentences of 10 words.
    sentences = []
    for i in range(0, words, 10):
        sentences.append(" ".join(f"{tag}word{chr(97 + (j % 26))}" for j in range(i, i + 10)))
    return ". ".join(s.capitalize() for s in sentences) + "."


def _paper(paper_id: str = "2401.00001", n_sections: int = 12, **extra: str) -> Paper:
    sections = [Section(heading=f"Section {i}", text=_prose(f"s{i}")) for i in range(n_sections)]
    sections += [Section(heading=h, text=_prose(h[:3].lower())) for h in extra.values()]
    return Paper(
        paper_id=paper_id,
        title="A Paper",
        authors=["A. Author"],
        abstract=_prose("abs"),
        categories=["cs.CL"],
        published=date(2024, 1, 1),
        sections=sections,
        text_source="ar5iv",
    )


def test_is_debris() -> None:
    assert not is_debris(_prose("ok"))
    assert is_debris(_prose("short", 50))  # < 80 tokens
    assert is_debris(" ".join(["0.91 0.85 0.77 72.4 (3.1)"] * 30))  # numbers
    assert is_debris(" ".join(["=", "+", "x", "-", "1.0"] * 40))  # < 60% letters
    latex = _prose("tex") + " " + " ".join([r"\mathbf{W}_{0}"] * 20)
    assert is_debris(latex)
    table = "\n".join(f"Model{i} | accuracy | score | value" for i in range(40))
    assert is_debris(table)


def test_skipped_sections() -> None:
    for heading in [
        "References",
        "Acknowledgments and Disclosure of Funding",
        "Appendix: NeurIPS Paper Checklist",
        "Appendix > Broader Impact",
        "Ethics Statement",
        "Ethical Considerations",
        "Author Contributions",
        "Impact Statement",
        "Bibliography",
    ]:
        assert is_skipped_section(heading), heading
    for heading in ["Method > Low-Rank Updates", "Limitations", "Experiments", "Contributions"]:
        assert not is_skipped_section(heading), heading


def test_split_merges_short_paragraphs_and_splits_long_ones() -> None:
    paper = _paper(n_sections=0)
    paper.sections = [
        Section(
            heading="Short",
            text="\n\n".join(_prose(f"p{i}", n) for i, n in enumerate([60, 60, 300, 40])),
        ),
        Section(heading="Long", text=_prose("long", 800)),
    ]
    passages = split_passages(paper)
    assert passages[0].section == "Abstract"
    short = [p for p in passages if p.section == "Short"]
    # 60+60 reaches 120 words; 300 stands alone; the 40-word tail joins it (340 <= 350).
    assert [len(p.text.split()) for p in short] == [120, 340]
    long = [p for p in passages if p.section == "Long"]
    assert len(long) == 3
    assert all(120 <= len(p.text.split()) <= MAX_WORDS for p in long)
    assert all(p.text.endswith(".") for p in long)  # cut at sentence ends
    assert [p.passage_id for p in passages] == [f"2401.00001:p{i}" for i in range(len(passages))]


def test_select_skips_boilerplate_and_debris() -> None:
    paper = _paper(n_sections=3, a="References", b="Appendix > Ethics Statement")
    paper.sections.append(Section(heading="Results", text=_prose("tiny", 30)))
    picked = select_passages(paper, n=10, seed=13)
    sections = {p.section for p in picked}
    assert not sections & {"References", "Appendix > Ethics Statement", "Results"}


def test_select_no_adjacent_and_at_most_one_abstract() -> None:
    paper = _paper(n_sections=0)
    paper.abstract = "\n\n".join(_prose(f"a{i}") for i in range(4))
    paper.sections = [Section(heading=f"S{i}", text=_prose(f"s{i}")) for i in range(6)]
    for seed in range(20):
        picked = select_passages(paper, n=10, seed=seed)
        positions = sorted(int(p.passage_id.split(":p")[1]) for p in picked)
        assert all(b - a > 1 for a, b in itertools.pairwise(positions))
        assert sum(p.section == "Abstract" for p in picked) <= 1


def test_select_deterministic_and_independent_of_other_papers() -> None:
    paper = _paper()
    first = select_passages(paper, n=3, seed=13)
    assert len(first) == 3
    # Selection takes one paper at a time and seeds from (seed, paper_id) only, so other
    # papers cannot change it; rebuilding the same paper gives the same picks.
    _ = [select_passages(_paper(f"2401.{i:05d}"), n=3, seed=13) for i in range(2, 6)]
    assert select_passages(_paper(), n=3, seed=13) == first
    assert select_passages(paper, n=3, seed=14) != first


def test_select_prefix_stable_when_n_grows() -> None:
    paper = _paper()
    assert select_passages(paper, n=5, seed=13)[:3] == select_passages(paper, n=3, seed=13)


def test_select_returns_fewer_when_not_enough() -> None:
    paper = _paper(n_sections=1)  # abstract + one section, adjacent: only one can be picked
    assert len(select_passages(paper, n=4, seed=13)) == 1
