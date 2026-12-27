"""Part 5 training data on tiny fixtures: no network, GPU or ml extra (a fake Miner scores by
word overlap; QASPER train is chunked with a word counter)."""

import json
import random
import re
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import qasper_dir
from paperpilot.evaluation.schema import EvalQuery
from paperpilot.evaluation.splits import assign_split
from paperpilot.indexing.chunker import chunk_paper
from paperpilot.indexing.schema import Chunk
from paperpilot.ingest.schema import Paper, Section
from paperpilot.training import pipeline
from paperpilot.training.configs import EMBEDDER_CONFIGS
from paperpilot.training.data import (
    NEGATIVE_KINDS,
    SentenceTransformerMiner,
    build_examples,
    check_leakage,
    paper_of,
    rows_for_config,
    train_corpus_ids,
)
from paperpilot.training.negatives import REASONS, NegativeRules
from paperpilot.training.schema import TrainExample

QASPER_TRAIN_FIXTURE = Path(__file__).parent / "fixtures" / "qasper_train_sample.json"
PREFIX = Settings(_env_file=None).embedding_query_prefix  # type: ignore[call-arg]
RULES = NegativeRules()

_rng = random.Random(0)
_LETTERS = "bcdfghjklmnpqrstvwxz"
_VOWELS = "aeiou"


def word() -> str:
    return "".join(_rng.choice(_LETTERS) + _rng.choice(_VOWELS) for _ in range(4))


def text(n: int = 40) -> str:
    return " ".join(word() for _ in range(n)) + "."


def count_words(texts: list[str]) -> list[int]:
    return [len(t.split()) for t in texts]


def words(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.lower()))


class FakeMiner:
    """Jaccard word overlap of anchor and chunk embedding text; exact and deterministic."""

    def __init__(self) -> None:
        self.calls = 0

    def _score(self, anchor: str, chunk: Chunk) -> float:
        a, b = words(anchor), words(chunk.embedding_text())
        return len(a & b) / len(a | b) if a | b else 0.0

    def mine(
        self, anchors: list[str], pool_chunks: list[Chunk], top_k: int
    ) -> list[list[tuple[int, float]]]:
        self.calls += 1
        out = []
        for a in anchors:
            scored = [(i, self._score(a, c)) for i, c in enumerate(pool_chunks)]
            out.append(sorted(scored, key=lambda x: (-x[1], x[0]))[:top_k])
        return out

    def score(
        self, anchors: list[str], pool_chunks: list[Chunk], indices: list[int]
    ) -> list[float]:
        return [self._score(a, pool_chunks[i]) for a, i in zip(anchors, indices, strict=True)]


def make_paper(paper_id: str, title: str, n_sections: int = 6) -> Paper:
    return Paper(
        paper_id=paper_id,
        title=title,
        authors=["A. Author"],
        abstract=text(30),
        categories=["cs.CL"],
        published=date(2024, 1, 1),
        sections=[Section(heading=f"Part {i}", text=text()) for i in range(n_sections)],
        text_source="ar5iv",
    )


def ids_in(split: str, settings: Settings, n: int, start: int = 0) -> list[str]:
    out = []
    for i in range(start, start + 10_000):
        pid = f"2402.{i:05d}"
        if assign_split(pid, settings.eval_seed, settings.eval_split_ratios) == split:
            out.append(pid)
            if len(out) == n:
                return out
    raise AssertionError("not enough ids")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        metrics_dir=tmp_path / "metrics",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
    )


@pytest.fixture
def corpus(settings: Settings) -> dict[str, Any]:
    """Train papers (2 with queries), a val and a test paper, a QASPER-eval paper whose hash is
    train, and two corpus papers that overlap QASPER train (by id and by title)."""
    train = ids_in("train", settings, 3)
    qasper_eval = ids_in("train", settings, 1, start=5000)[0]  # train by hash, but QASPER test
    val, test = ids_in("val", settings, 1)[0], ids_in("test", settings, 1)[0]
    papers = [make_paper(pid, f"Paper {word()} {word()}") for pid in [*train, val, test]]
    papers.append(make_paper(qasper_eval, "A QASPER evaluation paper"))
    papers.append(make_paper("2001.00002v2", "Same id as a QASPER train paper"))
    lora = "LoRA - low-rank adaptation of large language models"  # same title, other id
    papers.append(make_paper(ids_in("val", settings, 1, start=3000)[0], lora))
    settings.processed_dir.mkdir(parents=True)
    settings.papers_path.write_text("".join(p.model_dump_json() + "\n" for p in papers))
    chunks = [c for p in papers for c in chunk_paper(p, count_words, 300, 50)]
    settings.chunks_path.write_text("".join(c.model_dump_json() + "\n" for c in chunks))
    by_id = {c.chunk_id: c for c in chunks}

    def query(pid: str, pos: int, qid: str) -> EvalQuery:
        c = by_id[f"{pid}#{pos:04d}"]
        evidence = " ".join(c.text.split()[:12])
        return EvalQuery(
            query_id=qid,
            query=" ".join(c.text.split()[:6]) + " ?",
            positive_chunk_ids=[c.chunk_id],
            answer="An answer.",
            source="synthetic",
            paper_id=pid,
            evidence=[evidence],
        )

    train_rows = [query(train[0], 2, "synth:a"), query(train[1], 4, "synth:b")]
    train_rows.append(query(train[0], 5, "synth:c"))
    settings.eval_dir.mkdir(parents=True)
    write_rows(settings.eval_dir / "train.jsonl", train_rows)
    # val/test exist (as in the repo) but must never be read.
    write_rows(settings.eval_dir / "val.jsonl", [query(val, 1, "synth:v")])
    write_rows(settings.eval_dir / "test.jsonl", [query(test, 1, "synth:t")])

    qdir = qasper_dir(settings)
    qdir.mkdir(parents=True)
    (qdir / "qasper-train-v0.3.json").write_text(QASPER_TRAIN_FIXTURE.read_text())
    (qdir / "paper_ids.txt").write_text(f"{qasper_eval}\n")
    return {
        "train": set(train),
        "held_out": {val, test, qasper_eval, papers[-1].paper_id},
        "qasper_eval": qasper_eval,
        "by_id": by_id,
    }


def write_rows(path: Path, rows: Sequence[EvalQuery]) -> None:
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))


def run(settings: Settings, **kwargs: Any) -> dict[str, Any]:
    return pipeline.run_embedder_data(settings, miner=FakeMiner(), tokenizer=count_words, **kwargs)


def touched(e: TrainExample) -> set[str]:
    return {e.paper_id, paper_of(e.positive_id), *map(paper_of, e.negative_ids)}


def test_train_corpus_ids(settings: Settings, corpus: dict[str, Any]) -> None:
    ids = train_corpus_ids(settings)
    assert corpus["train"] <= ids
    assert not ids & corpus["held_out"]
    assert corpus["qasper_eval"] not in ids  # QASPER eval paper, although its hash says train


def test_no_leakage(
    settings: Settings, corpus: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    real_open = Path.open

    def spy(self: Path, *args: Any, **kwargs: Any) -> Any:
        opened.append(self.name)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)
    stats = run(settings)
    monkeypatch.undo()

    assert "train.jsonl" in opened
    assert "val.jsonl" not in opened and "test.jsonl" not in opened
    examples = pipeline.read_examples(settings)
    papers = set().union(*(touched(e) for e in examples))
    train = train_corpus_ids(settings)
    assert not papers & corpus["held_out"]
    assert all(p in train or p.startswith("qasper-train:") for p in papers)
    # QASPER train: one kept; the paper in the corpus by id and the one by title are excluded.
    assert {e.paper_id for e in examples if e.source == "qasper_train"} == {
        "qasper-train:2001.00001"
    }
    assert stats["qasper_train"]["excluded_by_id"] == 1
    assert stats["qasper_train"]["excluded_by_title"] == 1
    assert stats["leakage"] == {
        "val_test_paper_ids_in_examples": 0,
        "non_train_papers": 0,
        "checked": True,
    }
    chunks = [json.loads(line) for line in pipeline.qasper_chunks_path(settings).open()]
    assert {c["paper_id"] for c in chunks} == {"qasper-train:2001.00001"}


def test_train_split_with_held_out_paper_fails(settings: Settings, corpus: dict[str, Any]) -> None:
    held = next(iter(corpus["held_out"] - {corpus["qasper_eval"]}))
    c = next(c for c in corpus["by_id"].values() if c.paper_id == held)
    row = EvalQuery(
        query_id="synth:leak",
        query="x",
        positive_chunk_ids=[c.chunk_id],
        answer=None,
        source="synthetic",
        paper_id=held,
        evidence=["x"],
    )
    with (settings.eval_dir / "train.jsonl").open("a") as f:
        f.write(row.model_dump_json() + "\n")
    with pytest.raises(ValueError, match="outside the train split"):
        run(settings)


def test_check_leakage_catches_a_negative_from_another_paper() -> None:
    e = TrainExample(
        example_id="q|p#0001",
        query_id="q",
        source="synthetic",
        paper_id="p",
        anchor="a",
        positive_id="p#0001",
        positive="x",
        negative_ids=["val-paper#0003"],
        negatives=["y"],
    )
    with pytest.raises(ValueError, match="val-paper"):
        check_leakage([e], {"p"})
    assert check_leakage([e.model_copy(update={"negative_ids": ["qasper-train:1#0"]})], {"p"}) == 1


def test_anchors_positives_and_negatives(settings: Settings, corpus: dict[str, Any]) -> None:
    run(settings)
    examples = pipeline.read_examples(settings)
    assert len(examples) == 4  # 3 synthetic + 1 QASPER train
    qasper_chunks = {
        c["chunk_id"]: Chunk.model_validate(c)
        for c in map(json.loads, pipeline.qasper_chunks_path(settings).open())
    }
    by_id = {**corpus["by_id"], **qasper_chunks}
    for e in examples:
        assert e.anchor.startswith(PREFIX) and not e.anchor[len(PREFIX) :].startswith(PREFIX)
        assert e.positive == by_id[e.positive_id].embedding_text()
        assert len(e.negative_ids) == 1
        (neg,) = e.negative_ids
        assert e.negatives == [by_id[neg].embedding_text()]
        assert neg != e.positive_id
        if paper_of(neg) == paper_of(e.positive_id):
            pos_n = int(e.positive_id.rpartition("#")[2])
            assert abs(int(neg.rpartition("#")[2]) - pos_n) > RULES.skip_neighbours


def test_stats_keys(settings: Settings, corpus: dict[str, Any]) -> None:
    stats = run(settings)
    saved = json.loads((settings.metrics_dir / "embedder_data.json").read_text())
    assert saved == stats
    assert set(stats) >= {
        "examples",
        "rows",
        "papers",
        "qasper_train",
        "train_pool",
        "negatives",
        "digests",
        "leakage",
    }
    assert stats["rows"] == {"synthetic": 3, "qasper_train": 1}
    assert stats["papers"] == {"synthetic": 2, "qasper_train": 1}
    assert set(stats["qasper_train"]) >= {"papers_kept", "excluded_in_corpus", "unmapped"}
    assert set(stats["negatives"]["rejected"]) == set(REASONS)
    assert set(stats["negatives"]["kinds"]) == set(NEGATIVE_KINDS)
    assert "same_paper_share" in stats["negatives"]
    assert stats["train_pool"]["chunks"] == (
        stats["train_pool"]["corpus_chunks"] + stats["train_pool"]["qasper_train_chunks"]
    )
    assert set(stats["digests"]) == {
        "chunks",
        "train_split",
        "qasper_train",
        "pool",
        "mining_model",
        "examples",
    }


def test_deterministic(settings: Settings, corpus: dict[str, Any]) -> None:
    run(settings)
    first = pipeline.examples_path(settings).read_bytes()
    run(settings)
    assert pipeline.examples_path(settings).read_bytes() == first


def test_dump_negatives(settings: Settings, corpus: dict[str, Any], tmp_path: Path) -> None:
    path = tmp_path / "playground" / "negatives_audit.jsonl"
    stats = run(settings, dump_negatives=3, dump_path=path)
    rows = [json.loads(line) for line in path.open()]
    assert stats["dumped"] == len(rows) == 3
    for row in rows:
        assert set(row) == {"id", "query", "positive", "negative", "label", "meta"}
        assert row["id"].startswith("neg-") and row["label"] is None
        assert not row["query"].startswith(PREFIX)
        assert {"kind", "score", "pos_score", "rank", "rejected", "example_id"} <= set(row["meta"])
    assert len({r["id"] for r in rows}) == 3
    run(settings, dump_negatives=3, dump_path=path)
    assert [json.loads(line)["id"] for line in path.open()] == [r["id"] for r in rows]
    default = tmp_path / "audit" / "default.jsonl"
    stats = run(settings.model_copy(update={"negatives_audit_path": default}), dump_negatives=3)
    assert stats["dump_path"] == str(default) and default.exists()


# ---------- build_examples: fallbacks ----------


def chunk(paper: str, pos: int, body: str) -> Chunk:
    return Chunk(chunk_id=f"{paper}#{pos:04d}", paper_id=paper, title="T", section="S", text=body)


class FixedMiner:
    """Every anchor gets the same ranking and scores."""

    def __init__(self, ranking: list[tuple[int, float]], pos_score: float) -> None:
        self.ranking, self.pos_score = ranking, pos_score

    def mine(self, anchors: list[str], pool: list[Chunk], top_k: int) -> Any:
        return [self.ranking[:top_k] for _ in anchors]

    def score(self, anchors: list[str], pool: list[Chunk], indices: list[int]) -> list[float]:
        return [self.pos_score for _ in anchors]


def one_query(positive: Chunk) -> list[Any]:
    q = EvalQuery(
        query_id="q1",
        query="what is it",
        positive_chunk_ids=[positive.chunk_id],
        answer=None,
        source="synthetic",
        paper_id=positive.paper_id,
        evidence=["evidence words that only the positive chunk holds here"],
    )
    return [(q, "synthetic")]


def test_hard_negative() -> None:
    pos, other = (
        chunk("p", 5, "evidence words that only the positive chunk holds here"),
        chunk("o", 1, "something else"),
    )
    examples, meta, stats = build_examples(
        one_query(pos), [pos, other], FixedMiner([(0, 0.9), (1, 0.5)], 0.9), RULES, PREFIX, 13
    )
    assert examples[0].negative_ids == [other.chunk_id]
    assert meta[0]["kind"] == "hard" and meta[0]["rank"] == 2
    assert stats["kinds"]["hard"] == 1 and stats["fallbacks"] == 0
    assert stats["rejected"]["is_positive"] == 1


def test_fallback_deeper_rank() -> None:
    pos = chunk("p", 5, "evidence words that only the positive chunk holds here")
    close = [chunk("o", i, f"other text {i}") for i in range(3)]
    ranking = [(1, 0.99), (2, 0.98), (3, 0.97), (0, 0.9)]  # all above 0.95 * 0.9
    examples, meta, stats = build_examples(
        one_query(pos), [pos, *close], FixedMiner(ranking, 0.9), RULES, PREFIX, 13
    )
    assert stats["kinds"]["deeper_rank"] == 1 and stats["fallbacks"] == 1
    assert stats["rejected"]["too_similar"] == 3
    assert examples[0].negative_ids == [close[2].chunk_id]  # the deepest one
    assert meta[0]["rank"] == 3


def test_fallback_random_and_none() -> None:
    pos = chunk("p", 5, "evidence words that only the positive chunk holds here")
    adjacent = chunk("p", 6, "next to it")
    far = [chunk("o", i, f"other text {i}") for i in range(5)]
    pool = [pos, adjacent, *far]
    miner = FixedMiner([(0, 0.9), (1, 0.8)], 0.9)  # only the positive and its neighbour
    examples, meta, stats = build_examples(one_query(pos), pool, miner, RULES, PREFIX, 13)
    assert stats["kinds"]["random"] == 1 and stats["fallbacks"] == 1
    assert examples[0].negative_ids[0] in {c.chunk_id for c in far}
    assert meta[0]["rank"] is None
    again, _, _ = build_examples(one_query(pos), pool, miner, RULES, PREFIX, 13)
    assert again == examples  # seeded

    examples, _, stats = build_examples(one_query(pos), [pos, adjacent], miner, RULES, PREFIX, 13)
    assert stats["kinds"]["none"] == 1 and examples[0].negative_ids == []


def test_missing_positive_fails() -> None:
    pos = chunk("p", 5, "x")
    with pytest.raises(ValueError, match="not in the train pool"):
        build_examples(one_query(pos), [chunk("o", 1, "y")], FixedMiner([], 0.0), RULES, "", 13)


def test_rows_for_config() -> None:
    def row(source: str) -> TrainExample:
        return TrainExample(
            example_id=f"{source}|x",
            query_id=source,
            source=source,  # type: ignore[arg-type]
            paper_id="p",
            anchor="a",
            positive_id="p#0001",
            positive="x",
            negative_ids=["p#0009"],
            negatives=["n"],
        )

    rows = [row("synthetic"), row("qasper_train")]
    inb = rows_for_config(EMBEDDER_CONFIGS["syn-inb"], rows)
    assert [r.source for r in inb] == ["synthetic"] and inb[0].negatives == []
    hn = rows_for_config(EMBEDDER_CONFIGS["qtr-hn"], rows)
    assert [r.source for r in hn] == ["qasper_train"] and hn[0].negatives == ["n"]
    assert len(rows_for_config(EMBEDDER_CONFIGS["mix-hn"], rows)) == 2


# ---------- SentenceTransformerMiner without the model ----------


def test_sentence_transformer_miner_topk_and_cache(tmp_path: Path) -> None:
    pool = [chunk("p", i, f"text {i}") for i in range(7)]
    vectors = {c.embedding_text(): np.eye(8, dtype=np.float32)[i] for i, c in enumerate(pool)}
    calls: list[int] = []

    def encode(texts: list[str]) -> np.ndarray:
        calls.append(len(texts))
        out = []
        for t in texts:
            if t in vectors:
                out.append(vectors[t])
            else:  # anchor "q<i>": close to chunk i, a bit to chunk i+1
                i = int(t[1:])
                v = np.zeros(8, dtype=np.float32)
                v[i], v[(i + 1) % 7] = 0.8, 0.6
                out.append(v)
        return np.stack(out)

    miner = SentenceTransformerMiner("BAAI/bge-small-en-v1.5", "cpu", tmp_path, block=2)
    miner._encode = encode  # type: ignore[method-assign]
    ranked = miner.mine(["q0", "q3", "q6"], pool, 2)  # k=2: no ties at the cut
    assert [[i for i, _ in r] for r in ranked] == [[0, 1], [3, 4], [6, 0]]
    assert ranked[0][0][1] == pytest.approx(0.8)
    assert miner.score(["q0", "q3"], pool, [1, 3]) == pytest.approx([0.6, 0.8])
    assert len(list(tmp_path.glob("pool-*.npy"))) == 1

    fresh = SentenceTransformerMiner("BAAI/bge-small-en-v1.5", "cpu", tmp_path)
    fresh._encode = encode  # type: ignore[method-assign]
    calls.clear()
    fresh.mine(["q1"], pool, 2)
    assert calls == [1]  # pool vectors came from the .npy cache, only the anchor was encoded


def test_cli_embedder_data(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from paperpilot.cli import app

    seen: dict[str, Any] = {}

    def fake_run(settings: Settings, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {
            "examples": 1,
            "rows": {},
            "papers": {},
            "negatives": {"kinds": {}, "same_paper_share": None},
            "train_pool": {"chunks": 1},
            "dumped": 1,
            "dump_path": "x",
        }

    monkeypatch.setattr(pipeline, "run_embedder_data", fake_run)
    runner = CliRunner()
    result = runner.invoke(app, ["embedder", "data", "--dump-negatives", "40"])
    assert result.exit_code == 0, result.output
    assert seen["dump_negatives"] == 40
    assert seen["dump_path"] is None  # run_embedder_data uses settings.negatives_audit_path
    assert runner.invoke(app, ["embedder", "data", "--dump-negatives", "-1"]).exit_code != 0
