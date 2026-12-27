import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import httpx

from paperpilot.evaluation.qasper import (
    BASE_URL,
    download_qasper,
    iter_qasper,
    paper_suffix,
    qasper_questions,
    strip_paper_suffix,
)

FIXTURE = Path(__file__).parent / "fixtures" / "qasper_sample.json"
PAPER_ID = "1912.01214"


def load_record() -> tuple[str, dict]:
    data = json.loads(FIXTURE.read_text())
    return data[PAPER_ID]["title"], data[PAPER_ID]


def test_qasper_questions_kept_and_dropped():
    title, record = load_record()
    stats: Counter[str] = Counter()
    questions = qasper_questions(record, PAPER_ID, title, "val", stats)

    assert stats == Counter(kept=3, unanswerable=1, figure_table_only=1)
    by_id = {q.query_id: q for q in questions}
    assert list(by_id) == [
        "qasper:b6f15fb6279b82e34a5bf4828b7b5ddabfdf1d54",
        "qasper:q-free-form",
        "qasper:q-yes-no",
    ]
    assert all(
        q.source == "qasper" and q.split == "val" and q.paper_id == PAPER_ID for q in questions
    )


def test_extractive_answer_and_evidence_union():
    title, record = load_record()
    q = qasper_questions(record, PAPER_ID, title, "test")[0]
    assert q.raw_question == "which multilingual approaches do they compare with?"
    assert q.query == f'which multilingual approaches do they compare with? (paper: "{title}")'
    assert q.answer == "BIBREF19; BIBREF20"  # first annotator's spans, joined
    # Both annotators highlighted the same sentence (one with a trailing space): one item.
    assert q.evidence == [
        "We compare our approaches with related approaches of pivoting, multilingual NMT (MNMT) "
        "BIBREF19, and cross-lingual transfer without pretraining BIBREF16."
    ]


def test_free_form_falls_back_to_paragraph_evidence():
    title, record = load_record()
    q = {q.query_id: q for q in qasper_questions(record, PAPER_ID, title, "test")}[
        "qasper:q-free-form"
    ]
    assert q.answer == "NMT relies on large-scale parallel data"
    assert len(q.evidence) == 1 and q.evidence[0].startswith("Although Neural Machine")


def test_yes_no_drops_float_items():
    title, record = load_record()
    q = {q.query_id: q for q in qasper_questions(record, PAPER_ID, title, "test")}[
        "qasper:q-yes-no"
    ]
    assert q.answer == "Yes"
    assert q.evidence == [
        "Table TABREF19 and TABREF26 report zero-shot results on Europarl and Multi-UN "
        "evaluation sets, respectively."
    ]


def tgz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_download_extracts_writes_ids_and_skips_when_present(tmp_path: Path):
    def papers(*ids: str) -> bytes:
        return json.dumps({i: {"title": i, "qas": []} for i in ids}).encode()

    archives = {
        "qasper-train-dev-v0.3.tgz": tgz(
            {
                "qasper-train-v0.3.json": papers("1000.00001"),
                "qasper-dev-v0.3.json": papers("2000.00002", "2000.00001"),
                "README.md": b"readme",
            }
        ),
        "qasper-test-and-evaluator-v0.3.tgz": tgz(
            {"qasper-test-v0.3.json": papers("3000.00003"), "../evil.json": b"{}"}
        ),
    }
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        return httpx.Response(200, content=archives[url.removeprefix(BASE_URL)])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ids_path = download_qasper(tmp_path / "qasper", ["test", "dev"], client=client)

    assert ids_path.read_text().split() == ["2000.00001", "2000.00002", "3000.00003"]
    assert len(calls) == 2
    assert not (tmp_path / "evil.json").exists()
    assert not (tmp_path / "qasper" / "README.md").exists()
    assert [pid for pid, _ in iter_qasper(tmp_path / "qasper", "train")] == ["1000.00001"]

    download_qasper(tmp_path / "qasper", ["test", "dev"], client=client)
    assert len(calls) == 2  # already extracted: no new downloads


def test_strip_paper_suffix_returns_the_raw_question():
    title, record = load_record()
    for q in qasper_questions(record, PAPER_ID, title, "val"):
        assert strip_paper_suffix(q.query) == q.raw_question
    for title in ('Say "Hi" (Again)', 'A (paper: "B") title', '")', ""):
        assert strip_paper_suffix("what is it?" + paper_suffix(title)) == "what is it?"


def test_strip_paper_suffix_leaves_other_queries_unchanged():
    for query in (
        "which datasets did they use?",
        'what does "(paper)" mean?',
        "how (paper: x) works?",
        'x (paper: ")',  # the closing quote is the opening one: not a suffix
        'is it "good")',
    ):
        assert strip_paper_suffix(query) == query
