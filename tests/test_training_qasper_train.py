from pathlib import Path

from paperpilot.training.qasper_train import (
    build_qasper_train,
    clean_text,
    convert_heading,
    namespaced_id,
    normalize_title,
)

FIXTURE = Path(__file__).parent / "fixtures" / "qasper_train_sample.json"
KEPT = "qasper-train:2001.00001"


def count_words(texts: list[str]) -> list[int]:
    return [len(t.split()) for t in texts]


CORPUS_TITLE = "LoRA - low-rank adaptation of large language models"


def build(corpus_ids=("2001.00002v2",), corpus_titles=(CORPUS_TITLE,)):
    return build_qasper_train(
        FIXTURE,
        corpus_ids,
        corpus_titles,
        count_words,
        max_tokens=300,
        overlap=50,
        min_cov=0.6,
        fallback_cov=0.3,
    )


def test_convert_heading():
    assert convert_heading("Method ::: Low-Rank Updates") == "Method > Low-Rank Updates"
    assert convert_heading("A ::: B ::: C") == "A > B > C"
    assert convert_heading("Introduction") == "Introduction"
    assert convert_heading(None) == ""


def test_clean_text_strips_placeholders():
    text = "Vectors BIBREF1, BIBREF2. Where INLINEFORM0 is a margin (DISPLAYFORM12); see FIGREF3."
    assert clean_text(text) == "Vectors. Where is a margin; see."
    assert clean_text("tasks BIBREF0, BIBREF1, NMT") == "tasks, NMT"
    assert "REF" not in clean_text("Table TABREF5 and SECREF2 and EQREF7")


def test_normalize_title():
    assert normalize_title("LoRA: Low-Rank Adaptation") == "lora low rank adaptation"


def test_namespace_and_chunks():
    chunks, queries, _ = build()
    assert namespaced_id("1234.5678") == "qasper-train:1234.5678"
    assert {c.paper_id for c in chunks} == {KEPT}
    assert all(c.chunk_id.startswith(f"{KEPT}#") for c in chunks)
    assert [c.section for c in chunks] == [
        "Abstract",
        "Introduction",
        "Method > Hard Negatives",
        "Results",
    ]
    assert all("REF" not in c.text and "FORM" not in c.text for c in chunks)
    assert all(q.paper_id == KEPT and q.source == "qasper" for q in queries)


def test_alignment_and_query_format():
    chunks, queries, _ = build()
    assert [q.query_id for q in queries] == ["qasper:q-mapped"]
    (q,) = queries
    method = next(c.chunk_id for c in chunks if c.section == "Method > Hard Negatives")
    assert q.positive_chunk_ids == [method]
    assert q.query == 'how are negatives mined? (paper: "Placeholder Removal for Neural Retrieval")'
    assert q.answer == "BM25"
    assert all("INLINEFORM" not in e for e in q.evidence)


def test_stats():
    _, _, stats = build()
    assert stats["papers"] == 3
    assert stats["excluded_in_corpus"] == 2
    assert stats["excluded_by_id"] == 1
    assert stats["excluded_by_title"] == 1
    assert stats["papers_kept"] == 1
    assert stats["questions_kept"] == 2
    assert stats["questions_dropped"] == {"unanswerable": 1}
    assert stats["unmapped"] == 1
    assert stats["queries"] == 1
    assert stats["chunks"] == 4


def test_no_exclusions_without_corpus():
    _, _, stats = build(corpus_ids=(), corpus_titles=())
    assert stats["excluded_in_corpus"] == 0
    assert stats["papers_kept"] == 3
    # exclusion by id alone
    _, _, stats = build(corpus_ids=("2001.00003",), corpus_titles=())
    assert (stats["excluded_by_id"], stats["excluded_by_title"]) == (1, 0)
