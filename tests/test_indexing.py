import itertools
import json
import zlib
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from paperpilot.cli import app
from paperpilot.indexing.bm25 import BM25Index
from paperpilot.indexing.chunker import chunk_paper, chunk_text, split_pieces
from paperpilot.indexing.pipeline import build_chunks, build_index, read_chunks
from paperpilot.indexing.schema import Chunk
from paperpilot.indexing.search import Retriever, rrf
from paperpilot.indexing.store import (
    get_chunks,
    open_qdrant,
    recreate_collection,
    search_vectors,
    upsert_chunks,
)
from paperpilot.ingest.schema import Paper, Section


def count_words(texts: list[str]) -> list[int]:
    """Stand-in for the real tokenizer: one token per word."""
    return [len(t.split()) for t in texts]


def numbered_sentences(n: int, words_each: int = 10) -> str:
    filler = " ".join(["word"] * (words_each - 2))
    return " ".join(f"Sentence {i} {filler}." for i in range(n))


# ---------- chunker ----------


def test_split_pieces_keeps_layout() -> None:
    text = "First sentence. Second one.\nRow a | 1\n\nNew paragraph."
    pieces = split_pieces(text)
    assert pieces == [
        ("First sentence.", "\n\n"),
        ("Second one.", " "),
        ("Row a | 1", "\n"),
        ("New paragraph.", "\n\n"),
    ]
    assert "".join(sep + p for p, sep in pieces).strip() == text


def test_short_section_is_one_chunk() -> None:
    assert chunk_text("Just one short section.", count_words, 50, 10) == ["Just one short section."]
    assert chunk_text("   ", count_words, 50, 10) == []


def test_long_section_gives_even_chunks_with_overlap() -> None:
    text = numbered_sentences(25)  # 250 tokens
    chunks = chunk_text(text, count_words, max_tokens=100, overlap=20)
    sizes = count_words(chunks)
    assert all(size <= 100 for size in sizes)
    assert max(sizes) - min(sizes) <= 20  # even, no tiny leftover at the end
    for first, second in itertools.pairwise(chunks):
        last_sentence = first.split(". ")[-1]
        assert last_sentence in second  # neighbours share the boundary sentence
    for i in range(25):  # nothing lost
        assert any(f"Sentence {i} " in c for c in chunks)


def test_overlong_sentence_is_cut_into_windows() -> None:
    row = " | ".join(f"cell{i}" for i in range(150))  # a 299-token table row, no full stop
    chunks = chunk_text(row, count_words, max_tokens=100, overlap=0)
    assert all(n <= 100 for n in count_words(chunks))
    assert " ".join(chunks).split() == row.split()


def test_overlong_word_is_cut_by_characters() -> None:
    def count_chars(texts: list[str]) -> list[int]:  # a tokenizer that sees every char
        return [len(t) for t in texts]

    formula = r"\frac{\partial\mathcal{L}}{\partial{W}}" * 10  # 390 chars, no spaces
    chunks = chunk_text(f"See {formula} here.", count_chars, max_tokens=100, overlap=0)
    assert all(n <= 100 for n in count_chars(chunks))
    assert formula in "".join(chunks).replace(" ", "")


def make_paper(paper_id: str = "2106.09685") -> Paper:
    return Paper(
        paper_id=paper_id,
        title="LoRA: Low-Rank Adaptation",
        authors=["E. Hu"],
        abstract="We propose LoRA. It freezes the weights.",
        categories=["cs.CL"],
        published=date(2021, 6, 17),
        sections=[
            Section(heading="Introduction", text="Fine-tuning is expensive."),
            Section(heading="Method > Low-Rank Updates", text=numbered_sentences(25)),
        ],
        text_source="ar5iv",
    )


def test_chunk_paper_abstract_first_and_stable_ids() -> None:
    chunks = chunk_paper(make_paper(), count_words, max_tokens=100, overlap=20)
    assert [c.section for c in chunks[:2]] == ["Abstract", "Introduction"]
    assert {c.section for c in chunks[2:]} == {"Method > Low-Rank Updates"}
    assert [c.chunk_id for c in chunks] == [f"2106.09685#{i:04d}" for i in range(len(chunks))]
    assert chunks[0].embedding_text().startswith("LoRA: Low-Rank Adaptation\nAbstract\n\n")


# ---------- search building blocks ----------


def test_rrf_rewards_agreement() -> None:
    fused = rrf([["a", "b", "c"], ["d", "b", "e"]], k=60)
    order = [item for item, _ in fused]
    assert order[0] == "b"  # found by both retrievers beats first place in just one
    assert set(order) == {"a", "b", "c", "d", "e"}
    assert fused[0][1] == pytest.approx(2 / 62)
    # With k = 60, 1st + 3rd (1/61 + 1/63) edges out 2nd + 2nd (2/62): ranks barely matter,
    # appearing in both lists is what counts.
    close = dict(rrf([["x", "y", "z"], ["z", "y", "w"]]))
    assert close["x"] < close["y"] < close["z"]


TEXTS = {
    "q#0": "QLoRA quantizes the model to 4-bit NF4 and trains LoRA adapters.",
    "a#0": "Adapters insert small bottleneck layers into a frozen transformer.",
    "t#0": "We collected tweets about the election and annotated their sentiment.",
}


def test_bm25_finds_rare_terms_and_survives_save_load(tmp_path: Path) -> None:
    index = BM25Index.build(list(TEXTS), list(TEXTS.values()))
    index.save(tmp_path)
    loaded = BM25Index.load(tmp_path)
    hits = loaded.search("NF4 quantization", limit=10)
    assert [cid for cid, _ in hits] == ["q#0"]  # stemming: quantization ~ quantizes
    assert loaded.search("adapter", limit=10)[0][0] in {"a#0", "q#0"}
    assert loaded.search("zebra", limit=10) == []  # no shared word: no zero-score padding


class HashEncoder:
    """Fake embedding model: hashed bag of words, so texts sharing words are close."""

    dim = 64

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._embed(t) for t in texts])

    def encode_query(self, text: str) -> np.ndarray:
        return self._embed(text)

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for word in text.lower().replace(".", " ").split():
            vector[zlib.crc32(word.encode()) % self.dim] += 1
        return vector / (np.linalg.norm(vector) or 1.0)


def make_chunks() -> list[Chunk]:
    return [
        Chunk(chunk_id=cid, paper_id=cid.split("#")[0], title="T", section="S", text=text)
        for cid, text in TEXTS.items()
    ]


def test_qdrant_store_roundtrip() -> None:
    client = open_qdrant(":memory:")
    encoder = HashEncoder()
    chunks = make_chunks()
    recreate_collection(client, "test", encoder.dim)
    upsert_chunks(client, "test", chunks, encoder.encode_documents([c.text for c in chunks]))
    hits = search_vectors(client, "test", encoder.encode_query("tweets about the election"), 2)
    assert hits[0][0].chunk_id == "t#0"
    assert hits[0][1] > hits[1][1]
    assert set(get_chunks(client, "test", ["a#0", "q#0"])) == {"a#0", "q#0"}


def test_search_paper_ranks_only_that_papers_chunks() -> None:
    client = open_qdrant(":memory:")
    encoder = HashEncoder()
    texts = {
        "p#0": "Results on the benchmark table.",
        "p#1": "We fine-tune LoRA adapters on tweets.",
        "p#2": "Related work on parsing.",
        "o#0": "fine-tune LoRA adapters on tweets",  # closer, but another paper
    }
    chunks = [
        Chunk(chunk_id=cid, paper_id=cid.split("#")[0], title="T", section="S", text=text)
        for cid, text in texts.items()
    ]
    recreate_collection(client, "test", encoder.dim)
    upsert_chunks(client, "test", chunks, encoder.encode_documents(list(texts.values())))
    bm25 = BM25Index.build(list(texts), list(texts.values()))
    retriever = Retriever(encoder, client, "test", bm25)

    [top] = retriever.search("fine-tune LoRA adapters on tweets", k=1, mode="dense")
    assert top.chunk.chunk_id == "o#0"
    hits = retriever.search_paper("fine-tune LoRA adapters on tweets", "p", k=2)
    assert [h.chunk.chunk_id for h in hits] == ["p#1", hits[1].chunk.chunk_id]
    assert {h.chunk.paper_id for h in hits} == {"p"} and hits[0].score > hits[1].score
    assert len(retriever.search_paper("anything", "p", k=10)) == 3
    assert retriever.search_paper("anything", "missing", k=5) == []


# ---------- pipeline ----------


def test_build_chunks_writes_chunks_and_stats(tmp_path: Path) -> None:
    out = tmp_path / "chunks.jsonl"
    stats = build_chunks(
        iter([make_paper("1"), make_paper("2")]), count_words, out, max_tokens=100, overlap=20
    )
    chunks = read_chunks(out)
    assert stats["papers"] == 2
    assert stats["chunks"] == len(chunks)
    assert {c.paper_id for c in chunks} == {"1", "2"}
    assert stats["tokens_max"] <= 100
    assert stats["embedding_over_limit"] == 0
    assert not out.with_suffix(".jsonl.tmp").exists()


def test_build_index_then_search_all_modes(tmp_path: Path) -> None:
    location = str(tmp_path / "qdrant")
    stats = build_index(make_chunks(), HashEncoder(), location, "test", tmp_path / "bm25")
    assert stats["chunks_indexed"] == 3

    client = open_qdrant(location)
    retriever = Retriever(HashEncoder(), client, "test", BM25Index.load(tmp_path / "bm25"))
    for mode in ("dense", "bm25", "hybrid"):
        hits = retriever.search("QLoRA NF4 adapters", k=2, mode=mode)  # type: ignore[arg-type]
        assert hits[0].chunk.chunk_id == "q#0", mode
        assert len(hits) <= 2
    client.close()


def test_run_index_records_the_chunks_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paperpilot.config import Settings
    from paperpilot.indexing import pipeline
    from paperpilot.utils.hashing import sha256_files

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        metrics_dir=tmp_path / "metrics",
        qdrant_location=str(tmp_path / "qdrant"),
        device="cpu",
    )
    settings.processed_dir.mkdir(parents=True)
    settings.chunks_path.write_text("".join(c.model_dump_json() + "\n" for c in make_chunks()))
    monkeypatch.setattr(pipeline, "_encoder", lambda settings: HashEncoder())
    stats = pipeline.run_index(settings)
    saved = json.loads((settings.metrics_dir / "index.json").read_text())
    assert saved["chunks_digest"] == stats["chunks_digest"] == sha256_files([settings.chunks_path])


# ---------- CLI ----------


def test_chunk_and_index_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "paperpilot.indexing.pipeline.run_chunk",
        lambda settings: {"papers": 2, "chunks": 9, "tokens_p50": 250, "embedding_over_limit": 0},
    )
    monkeypatch.setattr(
        "paperpilot.indexing.pipeline.run_index",
        lambda settings: {"chunks_indexed": 9, "device": "cpu", "embed_seconds": 1.0},
    )
    runner = CliRunner()
    result = runner.invoke(app, ["chunk"])
    assert result.exit_code == 0, result.output
    assert "9 chunks from 2 papers" in result.stdout
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 0, result.output
    assert "Indexed 9 chunks" in result.stdout


def test_search_command(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeRetriever:
        def search(self, query: str, k: int, mode: str) -> list[Any]:
            from paperpilot.indexing.search import Hit

            return [Hit(make_chunks()[0], 0.5)]

    monkeypatch.setattr(
        "paperpilot.indexing.pipeline.load_retriever", lambda settings: FakeRetriever()
    )
    result = CliRunner().invoke(app, ["search", "nf4", "--mode", "bm25", "-k", "1"])
    assert result.exit_code == 0, result.output
    assert "q#0" in result.stdout
    assert json.dumps("QLoRA")[1:-1] in result.stdout
