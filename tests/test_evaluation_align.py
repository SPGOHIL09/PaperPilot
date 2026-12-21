from paperpilot.evaluation.align import (
    PaperChunks,
    coverage,
    map_evidence,
    match_evidence,
    normalize,
)
from paperpilot.evaluation.schema import Question
from paperpilot.indexing.chunker import chunk_paper
from paperpilot.indexing.schema import Chunk
from paperpilot.ingest.schema import Paper, Section

PAPER_ID = "2106.09685"


def count_words(texts: list[str]) -> list[int]:
    """Stand-in for the real tokenizer: one token per word."""
    return [len(t.split()) for t in texts]


def sentences(n: int) -> list[str]:
    # Distinct, ordinary sentences of 10 words each (no two share a 5-gram).
    return [f"Sentence number {i} explains how variant {i} of the model behaves." for i in range(n)]


def paper(n: int = 60) -> Paper:
    return Paper(
        paper_id=PAPER_ID,
        title="LoRA",
        authors=["A"],
        abstract="We adapt large models cheaply.",
        categories=["cs.CL"],
        published="2021-06-17",
        sections=[Section(heading="Method", text=" ".join(sentences(n)))],
        text_source="ar5iv",
    )


def question(*evidence: str) -> Question:
    return Question(
        query_id="qasper:x",
        query="q",
        raw_question="q",
        answer=None,
        source="qasper",
        paper_id=PAPER_ID,
        evidence=list(evidence),
        split="val",
    )


def chunk(i: int, text: str, paper_id: str = PAPER_ID) -> Chunk:
    return Chunk(
        chunk_id=f"{paper_id}#{i:04d}", paper_id=paper_id, title="T", section="S", text=text
    )


def test_normalize_strips_refs_latex_and_punctuation():
    text = "Translation (e.g., Arabic$\\rightarrow $Spanish) BIBREF4, BIBREF5 in Table TABREF19."
    assert normalize(text) == ["translation", "e", "g", "arabic", "spanish", "in", "table"]


def test_coverage():
    assert coverage("a b c d e f", "x a b c d e f y") == 1.0
    assert coverage("a b c d e f", "a b c d e") == 0.5  # 1 of 2 five-grams
    assert coverage("low rank", "a low-rank update") == 1.0  # short: exact word sequence
    assert coverage("low rank", "rank is low") == 0.0  # short: the words alone are not enough
    assert coverage("low rank", "a lowrank update") == 0.0
    assert coverage("", "anything") == 0.0


def test_sentence_in_overlap_gives_two_positives():
    chunks = chunk_paper(paper(), count_words, max_tokens=200, overlap=50)
    method = [c for c in chunks if c.section == "Method"]
    assert len(method) >= 3
    # A sentence present in two consecutive chunks: inside the overlap.
    target = next(s for s in sentences(60) if sum(s in c.text for c in method) == 2)
    expected = [c.chunk_id for c in chunks if target in c.text]
    assert map_evidence(question(target), chunks, 0.6, 0.3) == expected
    assert len(expected) == 2


def test_rechunking_still_maps():
    evidence = " ".join(sentences(60)[30:32])
    for max_tokens, overlap in [(100, 0), (200, 50), (400, 20)]:
        chunks = chunk_paper(paper(), count_words, max_tokens=max_tokens, overlap=overlap)
        ids = map_evidence(question(evidence), chunks, 0.6, 0.3)
        assert ids, (max_tokens, overlap)
        texts = " ".join(c.text for c in chunks if c.chunk_id in ids)
        assert sentences(60)[30] in texts or sentences(60)[31] in texts


def test_paragraph_split_across_chunks_uses_fallback():
    # Evidence = 2 chunks' worth of text: each chunk covers ~half, below min_cov.
    chunks = [chunk(0, " ".join(sentences(10)[:5])), chunk(1, " ".join(sentences(10)[5:]))]
    ids = map_evidence(question(" ".join(sentences(10)[:9])), chunks, 0.6, 0.3)
    assert ids == ["2106.09685#0000", "2106.09685#0001"]  # both reach fallback_cov
    # Only chunks reaching fallback_cov are kept.
    ids = map_evidence(question(" ".join(sentences(10)[:7])), chunks, 0.6, 0.3)
    assert ids == ["2106.09685#0000"]


def test_sentence_split_50_50_across_chunks_gives_both():
    words = [*sentences(1)[0].rstrip(".").split(), "and", "it", "is", "fine", "now"]
    assert len(words) == 16
    chunks = [chunk(0, "Intro. " + " ".join(words[:8])), chunk(1, " ".join(words[8:]) + " End.")]
    q = question(" ".join(words) + ".")
    assert all(0.3 <= coverage(q.evidence[0], c.text) < 0.6 for c in chunks)
    assert map_evidence(q, chunks, 0.6, 0.3) == ["2106.09685#0000", "2106.09685#0001"]
    assert map_evidence(q, chunks, 0.6, 0.3, max_hits=1) == []  # more chunks than max_hits


def test_bibref_and_latex_noise_still_match():
    evidence = (
        "We compare our approaches with pivoting, multilingual NMT (MNMT) BIBREF19, and "
        "cross-lingual transfer without pretraining BIBREF16 on Arabic$\\rightarrow $Spanish."
    )
    chunks = [
        chunk(0, "Unrelated text about tokenizers and their vocabularies in detail here."),
        chunk(
            1,
            "Results. We compare our approaches with pivoting, multilingual NMT (MNMT) [19], and "
            "cross-lingual transfer without pretraining [16] on Arabic\u2192Spanish. More text.",
        ),
    ]
    assert map_evidence(question(evidence), chunks, 0.6, 0.3) == ["2106.09685#0001"]


def test_unmapped_and_other_papers_ignored():
    target = sentences(3)[1]
    other = [chunk(0, target, paper_id="9999.00001")]
    assert map_evidence(question(target), other, 0.6, 0.3) == []
    unrelated = [chunk(0, "Completely different words appear in this chunk of text only.")]
    assert map_evidence(question(target), unrelated, 0.6, 0.3) == []


def test_short_generic_evidence_is_ambiguous():
    # Before: "the model" matched every chunk holding both words (80+ positives).
    chunks = [chunk(i, s) for i, s in enumerate(sentences(90))]
    assert all("the model" in c.text for c in chunks)
    assert map_evidence(question("the model"), chunks, 0.6, 0.3) == []
    assert match_evidence(question("the model", sentences(90)[7]), chunks, 0.6, 0.3) == [
        None,
        ["2106.09685#0007"],
    ]


def test_short_evidence_needs_contiguous_words():
    chunks = [chunk(0, "The rank is low here."), chunk(1, "We use a low rank update.")]
    assert map_evidence(question("low rank"), chunks, 0.6, 0.3) == ["2106.09685#0001"]


def test_max_hits_and_prepared_chunks():
    chunks = [chunk(i, f"Shared phrase alpha beta. Filler {i}.") for i in range(4)]
    prepared = PaperChunks.build(chunks)
    q = question("alpha beta")
    assert map_evidence(q, prepared, 0.6, 0.3, max_hits=3) == []
    assert len(map_evidence(q, prepared, 0.6, 0.3, max_hits=4)) == 4
    assert map_evidence(q, prepared, 0.6, 0.3, max_hits=4) == map_evidence(q, chunks, 0.6, 0.3, 4)
