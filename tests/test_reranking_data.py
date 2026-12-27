"""Part 6 reranker training data on tiny fixtures: no network, GPU or ml extra (a fake Miner
scores by word overlap; QASPER train is chunked with a word counter)."""

import json
import random
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import qasper_dir
from paperpilot.evaluation.schema import EvalQuery
from paperpilot.evaluation.splits import assign_split
from paperpilot.indexing.chunker import chunk_paper
from paperpilot.indexing.schema import Chunk
from paperpilot.ingest.schema import Paper, Section
from paperpilot.reranking import data
from paperpilot.reranking.schema import RerankExample
from paperpilot.training.data import paper_of
from paperpilot.training.negatives import REASONS, NegativeRules
from paperpilot.training.pipeline import qasper_chunks_path
from paperpilot.training.qasper_train import build_qasper_train, namespaced_id

PREFIX = Settings(_env_file=None).embedding_query_prefix  # type: ignore[call-arg]
RULES = NegativeRules(max_rank=50)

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
    """Jaccard word overlap of anchor and chunk embedding text; records the anchors."""

    def __init__(self) -> None:
        self.anchors: list[str] = []

    def _score(self, anchor: str, chunk: Chunk) -> float:
        a, b = words(anchor), words(chunk.embedding_text())
        return len(a & b) / len(a | b) if a | b else 0.0

    def mine(
        self, anchors: list[str], pool_chunks: list[Chunk], top_k: int
    ) -> list[list[tuple[int, float]]]:
        self.anchors += anchors
        out = []
        for a in anchors:
            scored = [(i, self._score(a, c)) for i, c in enumerate(pool_chunks)]
            out.append(sorted(scored, key=lambda x: (-x[1], x[0]))[:top_k])
        return out

    def score(
        self, anchors: list[str], pool_chunks: list[Chunk], indices: list[int]
    ) -> list[float]:
        return [self._score(a, pool_chunks[i]) for a, i in zip(anchors, indices, strict=True)]


class FixedMiner:
    """Every anchor gets the same ranking."""

    def __init__(self, ranking: list[tuple[int, float]]) -> None:
        self.ranking = ranking

    def mine(self, anchors: list[str], pool: list[Chunk], top_k: int) -> Any:
        return [self.ranking[:top_k] for _ in anchors]

    def score(self, anchors: list[str], pool: list[Chunk], indices: list[int]) -> list[float]:
        raise AssertionError("the margin is off: positives are never scored")


def chunk(paper: str, pos: int, body: str) -> Chunk:
    return Chunk(chunk_id=f"{paper}#{pos:04d}", paper_id=paper, title="T", section="S", text=body)


EVIDENCE = "evidence words that only the positive chunk holds here"


def query(qid: str, positive: Chunk, answer: str | None = None) -> EvalQuery:
    return EvalQuery(
        query_id=qid,
        query='what is it (paper: "T")',
        positive_chunk_ids=[positive.chunk_id],
        answer=answer,
        source="qasper",
        paper_id=positive.paper_id,
        evidence=[EVIDENCE],
    )


def build(
    queries: list[EvalQuery], pool: list[Chunk], miner: Any, **kwargs: Any
) -> tuple[list[RerankExample], dict[str, Any]]:
    return data.build_rerank_examples(
        queries, pool, miner, RULES, query_prefix=PREFIX, n_negatives=7, seed=13, **kwargs
    )


# ---------- build_rerank_examples ----------


def test_rules_1_to_4_with_margin_off() -> None:
    pos = chunk("p", 5, EVIDENCE)
    pool = [
        pos,
        chunk("p", 6, "next to the positive"),  # rule 2
        chunk("o", 1, EVIDENCE + " copied"),  # rule 3
        chunk("o", 2, "an answer: low rank"),  # rule 4
        chunk("o", 3, "scored far above everything"),  # rule 5 would reject it
        chunk("o", 4, "a plain negative"),
    ]
    ranking = [(4, 0.99), (0, 0.5), (1, 0.4), (2, 0.3), (3, 0.2), (5, 0.1)]
    examples, stats = build([query("q", pos, "low rank")], pool, FixedMiner(ranking))
    (e,) = examples
    assert e.negative_ids == ["o#0003", "o#0004"]
    assert e.negative_ranks == [1, 6]
    assert e.negatives == [pool[4].embedding_text(), pool[5].embedding_text()]
    assert e.positives == [pos.embedding_text()]
    assert stats["rejected"] == {
        "is_positive": 1,
        "adjacent_to_positive": 1,
        "evidence_coverage": 1,
        "contains_short_answer": 1,
        "too_similar": 0,
    }
    assert set(stats["rejected"]) == set(REASONS)


def test_seeded_uniform_sampling() -> None:
    pos = chunk("p", 50, EVIDENCE)
    others = [chunk("o", i, f"other text {i}") for i in range(20)]
    pool = [pos, *others]
    ranking = [(i, 1.0 - i / 100) for i in range(len(pool))]
    queries = [query(f"q{i}", pos) for i in range(300)]
    first, stats = build(queries, pool, FixedMiner(ranking))
    again, _ = build(queries, pool, FixedMiner(ranking))
    assert first == again  # seeded
    assert all(len(e.negative_ids) == 7 for e in first)
    assert all(e.negative_ranks == sorted(e.negative_ranks) for e in first)
    assert stats["shortfall_queries"] == 0 and stats["negatives_per_query"] == {"7": 300}
    # Uniform over the 20 survivors, not the top 7 by rank: each is picked ~7/20 of the time.
    picked = Counter(n for e in first for n in e.negative_ids)
    assert set(picked) == {c.chunk_id for c in others}
    assert all(60 <= v <= 150 for v in picked.values())  # expected 105
    assert len({tuple(e.negative_ids) for e in first}) > 100  # depends on the query id


def test_shortfall_recorded() -> None:
    pos = chunk("p", 5, EVIDENCE)
    pool = [pos, chunk("p", 6, "adjacent"), *[chunk("o", i, f"other {i}") for i in range(3)]]
    ranking = [(i, 1.0 - i / 10) for i in range(len(pool))]
    examples, stats = build([query("q", pos)], pool, FixedMiner(ranking))
    assert len(examples[0].negative_ids) == 3
    assert stats["shortfall_queries"] == 1 and stats["shortfall_negatives"] == 4
    assert stats["negatives_per_query"] == {"3": 1}
    assert stats["mean_negatives_per_query"] == 3


def test_excluded_papers_never_negatives() -> None:
    pos = chunk("p", 5, EVIDENCE)
    dev = [chunk("dev", i, f"dev text {i}") for i in range(3)]
    other = [chunk("o", i, f"other text {i}") for i in range(3)]
    pool = [pos, *dev, *other]
    ranking = [(i, 1.0 - i / 10) for i in range(len(pool))]
    examples, stats = build([query("q", pos)], pool, FixedMiner(ranking), excluded_papers={"dev"})
    assert {paper_of(n) for n in examples[0].negative_ids} == {"o"}
    assert examples[0].negative_ranks == [5, 6, 7]  # stage-1 ranks, dev chunks counted
    assert stats["excluded_dev_candidates"] == 3
    with pytest.raises(ValueError, match="excluded papers"):
        build([query("q", pos)], pool, FixedMiner(ranking), excluded_papers={"p"})


def test_missing_positive_fails() -> None:
    with pytest.raises(ValueError, match="not in the train pool"):
        build([query("q", chunk("p", 5, "x"))], [chunk("o", 1, "y")], FixedMiner([]))


def example(negative_ids: list[str], paper: str = "qasper-train:1") -> RerankExample:
    return RerankExample(
        query_id="q",
        source="qasper",
        paper_id=paper,
        query="q",
        positive_ids=[f"{paper}#0001"],
        positives=["x"],
        negative_ids=negative_ids,
        negatives=["y"] * len(negative_ids),
        negative_ranks=list(range(1, len(negative_ids) + 1)),
    )


def test_check_leakage_raises() -> None:
    with pytest.raises(ValueError, match="val-paper"):
        data.check_leakage([example(["val-paper#0003"])], {"train-paper"})
    ok = [example(["train-paper#0003", "qasper-train:2#0001"])]
    assert data.check_leakage(ok, {"train-paper"}) == 1
    with pytest.raises(ValueError, match="val-paper"):
        data.check_leakage([example([], paper="val-paper")], {"train-paper"})


def test_check_dev_separation() -> None:
    data.check_dev_separation([example(["qasper-train:2#0001"])], {"qasper-train:3"})
    with pytest.raises(ValueError, match="dev papers"):
        data.check_dev_separation([example(["qasper-train:3#0001"])], {"qasper-train:3"})


def test_dev_split_stable_by_paper() -> None:
    ids = [namespaced_id(f"19{i:02d}.{i:05d}") for i in range(3000)]
    dev = [p for p in ids if data.is_dev_paper(p, 0.1)]
    assert 0.07 < len(dev) / len(ids) < 0.13
    assert dev == [p for p in ids if data.is_dev_paper(p, 0.1)]  # no seed, no state
    assert set(dev) <= {p for p in ids if data.is_dev_paper(p, 0.2)}  # nested shares
    assert not any(data.is_dev_paper(p, 0.0) for p in ids)
    assert all(data.is_dev_paper(p, 1.0) for p in ids)


# ---------- run_data on a tiny corpus ----------


def make_paper(paper_id: str, title: str) -> Paper:
    return Paper(
        paper_id=paper_id,
        title=title,
        authors=["A. Author"],
        abstract=text(30),
        categories=["cs.CL"],
        published=date(2024, 1, 1),
        sections=[Section(heading=f"Part {i}", text=text()) for i in range(6)],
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


def qasper_ids(share: float, n_train: int, n_dev: int) -> list[str]:
    train, dev = [], []
    for i in range(10_000):
        arxiv = f"2101.{i:05d}"
        dest = dev if data.is_dev_paper(namespaced_id(arxiv), share) else train
        dest.append(arxiv)
        if len(train) >= n_train and len(dev) >= n_dev:
            return train[:n_train] + dev[:n_dev]
    raise AssertionError("not enough ids")


def qasper_record(title: str) -> dict[str, Any]:
    paragraphs = [text() for _ in range(5)]
    qas = []
    for j in (1, 3):
        evidence = " ".join(paragraphs[j].split()[:12])
        qas.append(
            {
                "question": " ".join(paragraphs[j].split()[:6]) + "?",
                "question_id": f"{title}-{j}",
                "answers": [
                    {
                        "answer": {
                            "unanswerable": False,
                            "extractive_spans": [paragraphs[j].split()[7]],
                            "yes_no": None,
                            "free_form_answer": "",
                            "evidence": [],
                            "highlighted_evidence": [evidence],
                        }
                    }
                ],
            }
        )
    return {
        "title": title,
        "abstract": text(20),
        "full_text": [
            {"section_name": f"S{i}", "paragraphs": [p]} for i, p in enumerate(paragraphs)
        ],
        "qas": qas,
    }


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        metrics_dir=tmp_path / "metrics",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        reranker_audit_path=tmp_path / "playground" / "reranker_audit.jsonl",
    )


@pytest.fixture
def corpus(settings: Settings) -> dict[str, Any]:
    """3 train corpus papers, a val and a test paper, 3 QASPER-train papers outside the dev
    slice and 1 inside it, and Part 5's QASPER-train chunks file."""
    train = ids_in("train", settings, 3)
    val, test = ids_in("val", settings, 1)[0], ids_in("test", settings, 1)[0]
    papers = [make_paper(pid, f"Paper {word()} {word()}") for pid in [*train, val, test]]
    settings.processed_dir.mkdir(parents=True)
    settings.papers_path.write_text("".join(p.model_dump_json() + "\n" for p in papers))
    chunks = [c for p in papers for c in chunk_paper(p, count_words, 300, 50)]
    settings.chunks_path.write_text("".join(c.model_dump_json() + "\n" for c in chunks))

    settings.eval_dir.mkdir(parents=True)  # exist (as in the repo) but must never be read
    (settings.eval_dir / "val.jsonl").write_text("")
    (settings.eval_dir / "test.jsonl").write_text("")

    qids = qasper_ids(settings.reranker_dev_share, 3, 1)
    records = {arxiv: qasper_record(f"QASPER paper {i} {word()}") for i, arxiv in enumerate(qids)}
    qdir = qasper_dir(settings)
    qdir.mkdir(parents=True)
    qpath = qdir / "qasper-train-v0.3.json"
    qpath.write_text(json.dumps(records))
    (qdir / "paper_ids.txt").write_text("")

    q_chunks, _, _ = build_qasper_train(
        qpath,
        [p.paper_id for p in papers],
        [p.title for p in papers],
        count_words,
        max_tokens=settings.chunk_max_tokens,
        overlap=settings.chunk_overlap_tokens,
        min_cov=settings.label_min_coverage,
        fallback_cov=settings.label_fallback_coverage,
        max_hits=settings.label_max_chunks_per_evidence,
    )
    path = qasper_chunks_path(settings)
    path.parent.mkdir(parents=True)
    path.write_text("".join(c.model_dump_json() + "\n" for c in q_chunks))
    return {
        "train": set(train),
        "held_out": {val, test},
        "dev": {namespaced_id(qids[-1])},
        "qasper": {namespaced_id(i) for i in qids},
    }


def run(settings: Settings, miner: FakeMiner | None = None, **kwargs: Any) -> dict[str, Any]:
    return data.run_data(settings, miner=miner or FakeMiner(), tokenizer=count_words, **kwargs)


def test_run_data(
    settings: Settings, corpus: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    real_open = Path.open

    def spy(self: Path, *args: Any, **kwargs: Any) -> Any:
        opened.append(self.name)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)
    miner = FakeMiner()
    stats = run(settings, miner)
    monkeypatch.undo()
    assert "val.jsonl" not in opened and "test.jsonl" not in opened

    train = data.read_examples(data.examples_path(settings))
    dev = data.read_examples(data.dev_path(settings))
    assert len(train) == 6 and len(dev) == 2
    assert {e.paper_id for e in dev} == corpus["dev"]
    assert {e.paper_id for e in train} == corpus["qasper"] - corpus["dev"]
    for e in train:  # dev-paper chunks are never training positives or negatives
        assert not data.touched_papers(e) & corpus["dev"]
    for e in [*train, *dev]:
        papers = data.touched_papers(e)
        assert not papers & corpus["held_out"]
        assert all(p in corpus["train"] or p.startswith("qasper-train:") for p in papers)
        # The raw query: as received (title suffix), never with the BGE instruction prefix.
        assert not e.query.startswith(PREFIX) and e.query.endswith('")')
        assert len(e.negative_ids) == len(e.negative_ranks) <= 7
    # The miner (stage 1) did get the prefix, as at search time.
    assert miner.anchors and all(a.startswith(PREFIX) for a in miner.anchors)
    assert {a[len(PREFIX) :] for a in miner.anchors} == {e.query for e in [*train, *dev]}

    saved = json.loads((settings.metrics_dir / "reranker_data.json").read_text())
    assert saved == stats
    assert stats["examples"] == 6 and stats["dev"]["examples"] == 2
    assert stats["dev"]["papers_in_slice"] == 1
    assert stats["mining"]["margin"] == "off" and stats["mining"]["top_k"] == 50
    assert stats["train"]["rejected"]["too_similar"] == 0
    assert {"shortfall_queries", "shortfall_negatives", "same_paper_share"} <= set(stats["train"])
    assert stats["leakage"]["val_test_paper_ids_in_examples"] == 0
    assert stats["leakage"]["non_train_papers"] == 0
    assert stats["part5_match"] == {"qasper_train_chunks": True, "pool": False}


def test_deterministic(settings: Settings, corpus: dict[str, Any]) -> None:
    run(settings)
    first = data.examples_path(settings).read_bytes(), data.dev_path(settings).read_bytes()
    run(settings)
    assert (
        data.examples_path(settings).read_bytes(),
        data.dev_path(settings).read_bytes(),
    ) == first


def test_part5_mismatch_raises(settings: Settings, corpus: dict[str, Any]) -> None:
    path = qasper_chunks_path(settings)
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[1:]) + "\n")
    with pytest.raises(ValueError, match="differ from Part 5"):
        run(settings)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="embedder data"):
        run(settings)
    metrics = settings.metrics_dir / "embedder_data.json"
    metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(json.dumps({"digests": {"pool": "not-the-pool"}}))
    with pytest.raises(ValueError, match="pool differs"):
        run(settings)


def test_dump_negatives(settings: Settings, corpus: dict[str, Any]) -> None:
    stats = run(settings, dump_negatives=3)
    path = settings.reranker_audit_path
    assert stats["dump_path"] == str(path)
    rows = [json.loads(line) for line in path.open()]
    assert stats["dumped"] == len(rows) == 3
    for row in rows:
        assert set(row) == {"id", "query", "passage", "label", "meta"}
        assert row["label"] is None and row["id"].startswith("rr-")
        assert not row["query"].startswith(PREFIX)
        assert {"query_id", "negative_id", "rank"} <= set(row["meta"])
        assert paper_of(row["meta"]["negative_id"]) not in corpus["dev"]
    other = settings.reranker_audit_path.parent / "other.jsonl"
    run(settings, dump_negatives=3, dump_path=other)
    assert [json.loads(line)["id"] for line in other.open()] == [r["id"] for r in rows]


# ---------- CLI ----------


def test_cli_reranker_data(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from paperpilot.cli import app

    seen: dict[str, Any] = {}
    part = {
        "examples": 1,
        "papers": 1,
        "mean_negatives_per_query": 7,
        "shortfall_queries": 0,
        "same_paper_share": 0.5,
    }

    def fake_run(settings: Settings, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {
            "train": part,
            "dev": part,
            "mining": {"pool_cache": "hit"},
            "dumped": 40,
            "dump_path": "x",
        }

    monkeypatch.setattr(data, "run_data", fake_run)
    runner = CliRunner()
    result = runner.invoke(app, ["reranker", "data", "--dump-negatives", "40"])
    assert result.exit_code == 0, result.output
    assert seen["dump_negatives"] == 40
    assert seen["dump_path"] is None  # run_data uses settings.reranker_audit_path
    assert runner.invoke(app, ["reranker", "data", "--dump-negatives", "-1"]).exit_code == 2

    def failing(settings: Settings, **kwargs: Any) -> dict[str, Any]:
        raise ValueError("leak")

    monkeypatch.setattr(data, "run_data", failing)
    result = runner.invoke(app, ["reranker", "data"])
    assert result.exit_code == 1


def test_miner_reuses_part5_cache_read_only(settings: Settings) -> None:
    from paperpilot.training.pipeline import mining_dir

    pool = [chunk("p", i, f"text {i}") for i in range(3)]
    miner, info = data._miner(settings, pool, "cpu")
    assert info["pool_cache"] == "miss"
    assert miner.cache_dir == settings.reranker_train_dir / "mining"  # type: ignore[attr-defined]
    mining_dir(settings).mkdir(parents=True)
    (mining_dir(settings) / f"pool-{info['pool_cache_key']}.npy").write_bytes(b"")
    miner, info = data._miner(settings, pool, "cpu")
    assert info["pool_cache"] == "hit"
    assert miner.cache_dir == mining_dir(settings)  # type: ignore[attr-defined]
