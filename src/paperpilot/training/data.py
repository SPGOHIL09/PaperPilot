"""Training examples for the embedder (Part 5): (anchor, positive, hard negative) triples.

Sources, both training-only:
- "synthetic": `data/eval/train.jsonl` (Part 3), whose papers are all in the train split.
- "qasper_train": QASPER-train questions on papers outside our corpus (`qasper_train.py`).

One example per (query, positive chunk). The anchor is the query with the BGE query prefix
(`settings.embedding_query_prefix`, what `encode_query` adds at search time); the positive is
`Chunk.embedding_text()`, what the index embeds.

Leakage guard: the val/test files are never read. The candidate pool for negatives holds only
train-split corpus papers (QASPER dev/test papers excluded, whatever their hash split) and the
QASPER-train chunks, and `check_leakage` fails if any example touches another paper.

Hard negatives come from a `Miner` (the base model's nearest pool chunks) filtered by
`select_negatives`. When no candidate survives, the deepest-ranked candidate that only failed the
similarity margin is used, then a seeded random pool chunk; both fallbacks are counted.
"""

import hashlib
import logging
import math
import random
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import _qasper_paper_ids
from paperpilot.evaluation.schema import EvalQuery
from paperpilot.evaluation.splits import assign_split
from paperpilot.indexing.schema import Chunk
from paperpilot.ingest.schema import Paper
from paperpilot.training.configs import EmbedderConfig
from paperpilot.training.negatives import REASONS, NegativeRules, select_negatives
from paperpilot.training.qasper_train import NAMESPACE
from paperpilot.training.schema import TrainExample, TrainSource

log = logging.getLogger(__name__)

NEGATIVE_KINDS = ("hard", "deeper_rank", "random", "none")  # how an example got its negative
RANDOM_TRIES = 50  # random pool chunks tried before giving up on a negative
MINING_DIR = "mining"


# ---------- corpus split ----------


def split_corpus(settings: Settings) -> tuple[dict[str, str], set[str]]:
    """(title of every corpus paper by id, ids of the train-split corpus papers).

    A paper is train when Part 3's hash split puts it there and it is not a QASPER paper
    (QASPER dev/test papers are val/test whatever their hash says).
    """
    qasper_ids = _qasper_paper_ids(settings)
    titles: dict[str, str] = {}
    train: set[str] = set()
    with settings.papers_path.open() as f:
        for line in f:
            paper = Paper.model_validate_json(line)
            titles[paper.paper_id] = paper.title
            split = assign_split(paper.paper_id, settings.eval_seed, settings.eval_split_ratios)
            if paper.paper_id not in qasper_ids and split == "train":
                train.add(paper.paper_id)
    return titles, train


def train_corpus_ids(settings: Settings) -> set[str]:
    """paper_ids of the corpus papers in the train split (see `split_corpus`)."""
    return split_corpus(settings)[1]


def paper_of(chunk_id: str) -> str:
    return chunk_id.rpartition("#")[0]


def is_qasper_train(paper_id: str) -> bool:
    return paper_id.startswith(f"{NAMESPACE}:")


# ---------- mining ----------


class Miner(Protocol):
    """Scores anchors against pool chunks; tests pass a fake one."""

    def mine(
        self, anchors: list[str], pool_chunks: list[Chunk], top_k: int
    ) -> list[list[tuple[int, float]]]:
        """Per anchor, the `top_k` best (index into `pool_chunks`, score), best first."""
        ...

    def score(
        self, anchors: list[str], pool_chunks: list[Chunk], indices: list[int]
    ) -> list[float]:
        """Score of `anchors[i]` against `pool_chunks[indices[i]]`, same scale as `mine`."""
        ...


def pool_digest(pool: Sequence[Chunk]) -> str:
    """sha256 of the pool's chunk ids and embedding texts, in order."""
    digest = hashlib.sha256()
    for chunk in pool:
        digest.update(chunk.chunk_id.encode())
        digest.update(b"\0")
        digest.update(chunk.embedding_text().encode())
        digest.update(b"\0")
    return digest.hexdigest()


class SentenceTransformerMiner:
    """Exact nearest neighbours with a sentence-transformers model (needs the `ml` extra).

    Pool vectors are cached as `.npy` in `cache_dir`, keyed by model digest + pool digest, so a
    rerun with the same model and chunks skips the embedding. Search is a matmul of normalized
    vectors (cosine), `block` anchors at a time to bound memory.
    """

    def __init__(
        self,
        model_name: str,
        device: str,
        cache_dir: Path,
        batch_size: int = 64,
        block: int = 128,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.block = block
        self._model: Any = None
        self._pool_key: str | None = None
        self._pool_vecs: np.ndarray | None = None
        self._anchor_vecs: dict[str, np.ndarray] = {}

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:  # pragma: no cover - depends on the environment
                raise ImportError("Mining needs the ml extra: run `uv sync --extra ml`.") from e
            self._model = SentenceTransformer(self.model_name, device=self.device)
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 1000,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def cache_key(self, pool: Sequence[Chunk]) -> str:
        from paperpilot.indexing.retrievers import model_digest

        key = f"{model_digest(self.model_name)}|{pool_digest(pool)}"
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def _pool(self, pool: list[Chunk]) -> np.ndarray:
        key = self.cache_key(pool)
        if key == self._pool_key and self._pool_vecs is not None:
            return self._pool_vecs
        path = self.cache_dir / f"pool-{key}.npy"
        if path.exists():
            vectors = np.load(path)
        else:
            log.info("Embedding %d pool chunks with %s", len(pool), self.model_name)
            vectors = self._encode([c.embedding_text() for c in pool])
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".tmp.npy")
            np.save(tmp, vectors)
            tmp.replace(path)
        self._pool_key, self._pool_vecs = key, vectors
        return vectors

    def _anchors(self, anchors: list[str]) -> np.ndarray:
        new = sorted({a for a in anchors if a not in self._anchor_vecs})
        if new:
            for text, vector in zip(new, self._encode(new), strict=True):
                self._anchor_vecs[text] = vector
        return np.stack([self._anchor_vecs[a] for a in anchors])

    def mine(
        self, anchors: list[str], pool_chunks: list[Chunk], top_k: int
    ) -> list[list[tuple[int, float]]]:
        if not anchors or not pool_chunks:
            return [[] for _ in anchors]
        pool = self._pool(pool_chunks)
        queries = self._anchors(anchors)
        k = min(top_k, len(pool_chunks))
        out: list[list[tuple[int, float]]] = []
        for start in range(0, len(queries), self.block):
            scores = queries[start : start + self.block] @ pool.T
            idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            top = np.take_along_axis(scores, idx, axis=1)
            order = np.lexsort((idx, -top), axis=1)  # by score, then index: deterministic ties
            idx = np.take_along_axis(idx, order, axis=1)
            top = np.take_along_axis(top, order, axis=1)
            out += [
                [(int(i), float(s)) for i, s in zip(row_i, row_s, strict=True)]
                for row_i, row_s in zip(idx, top, strict=True)
            ]
        return out

    def score(
        self, anchors: list[str], pool_chunks: list[Chunk], indices: list[int]
    ) -> list[float]:
        if not anchors:
            return []
        pool = self._pool(pool_chunks)
        queries = self._anchors(anchors)
        return [float(s) for s in np.einsum("ij,ij->i", queries, pool[indices])]


# ---------- examples ----------


def _example_id(query_id: str, positive_id: str) -> str:
    return f"{query_id}|{positive_id}"


def build_examples(
    queries: Sequence[tuple[EvalQuery, TrainSource]],
    pool: list[Chunk],
    miner: Miner,
    rules: NegativeRules,
    query_prefix: str,
    seed: int,
) -> tuple[list[TrainExample], list[dict[str, Any]], dict[str, Any]]:
    """One example per (query, positive) with one negative from `pool`.

    Every positive must be in `pool` (it holds the train papers' chunks). Returns the examples,
    one metadata dict per example (how the negative was found, for audits) and the counters.
    """
    index = {c.chunk_id: i for i, c in enumerate(pool)}
    missing = sorted({p for q, _ in queries for p in q.positive_chunk_ids if p not in index})
    if missing:
        raise ValueError(
            f"{len(missing)} positive chunk ids are not in the train pool (e.g. "
            f"{', '.join(missing[:5])}): the labels come from another chunks.jsonl; rerun "
            "`paperpilot eval label` (dvc repro)"
        )
    anchors = [query_prefix + q.query for q, _ in queries]
    ranked = miner.mine(anchors, pool, rules.max_rank)
    pairs = [(i, index[p]) for i, (q, _) in enumerate(queries) for p in q.positive_chunk_ids]
    pos_scores = miner.score([anchors[i] for i, _ in pairs], pool, [j for _, j in pairs])

    examples: list[TrainExample] = []
    meta: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    pos_in_top = 0
    no_score = math.inf  # as the positive's score: disables the similarity margin
    for (i, j), pos_score in zip(pairs, pos_scores, strict=True):
        q, source = queries[i]
        positive = pool[j]
        positives = [pool[index[p]] for p in q.positive_chunk_ids]
        candidates = [(pool[c], s) for c, s in ranked[i]]
        pos_in_top += any(c == j for c, _ in ranked[i])

        def pick(
            cands: Sequence[tuple[Chunk, float]], pos: float
        ) -> tuple[list[Chunk], Counter[str]]:
            return select_negatives(q.evidence, positives, cands, pos, rules, 1, q.answer)  # noqa: B023

        chosen, why = pick(candidates, pos_score)
        rejected += why
        kind, rank, score = "hard", None, None
        if not chosen:  # the deepest candidate that only failed the margin
            kind = "deeper_rank"
            chosen, _ = pick(candidates[::-1], no_score)
        example_id = _example_id(q.query_id, positive.chunk_id)
        if not chosen:
            kind = "random"
            rng = random.Random(f"{seed}:{example_id}")
            for _ in range(RANDOM_TRIES):
                chosen, _ = pick([(pool[rng.randrange(len(pool))], 0.0)], no_score)
                if chosen:
                    break
        if not chosen:
            kind = "none"
        if chosen and kind != "random":
            rank, score = next(
                (r, s) for r, (c, s) in enumerate(candidates, 1) if c.chunk_id == chosen[0].chunk_id
            )
        kinds[kind] += 1
        examples.append(
            TrainExample(
                example_id=example_id,
                query_id=q.query_id,
                source=source,
                paper_id=q.paper_id,
                anchor=anchors[i],
                positive_id=positive.chunk_id,
                positive=positive.embedding_text(),
                negative_ids=[c.chunk_id for c in chosen],
                negatives=[c.embedding_text() for c in chosen],
            )
        )
        meta.append(
            {
                "query": q.query,
                "kind": kind,
                "rank": rank,
                "score": score,
                "pos_score": pos_score,
                "rejected": dict(sorted(why.items())),
            }
        )

    with_negative = [e for e in examples if e.negative_ids]
    same_paper = sum(paper_of(e.negative_ids[0]) == e.paper_id for e in with_negative)
    stats: dict[str, Any] = {
        "kinds": {k: kinds[k] for k in NEGATIVE_KINDS},
        "fallbacks": kinds["deeper_rank"] + kinds["random"],
        "rejected": {r: rejected[r] for r in REASONS},
        "same_paper_share": round(same_paper / len(with_negative), 4) if with_negative else None,
        "positive_in_top_k_share": round(pos_in_top / len(pairs), 4) if pairs else None,
    }
    return examples, meta, stats


def check_leakage(examples: Iterable[TrainExample], train_ids: Collection[str]) -> int:
    """Raise unless every paper an example touches (query, positive, negatives) is a train-split
    corpus paper or a QASPER-train paper. Returns the number of examples checked."""
    bad: set[str] = set()
    n = 0
    for e in examples:
        n += 1
        papers = {e.paper_id, paper_of(e.positive_id), *map(paper_of, e.negative_ids)}
        bad |= {p for p in papers if p not in train_ids and not is_qasper_train(p)}
    if bad:
        raise ValueError(
            f"{len(bad)} paper(s) outside the train split in the training examples: "
            f"{', '.join(sorted(bad)[:10])}"
        )
    return n


def rows_for_config(cfg: EmbedderConfig, rows: Iterable[TrainExample]) -> list[TrainExample]:
    """The rows `cfg` trains on: its `data_sources`, with at most `cfg.hard_negatives` negatives."""
    n = cfg.hard_negatives
    return [
        r.model_copy(update={"negative_ids": r.negative_ids[:n], "negatives": r.negatives[:n]})
        for r in rows
        if r.source in cfg.data_sources
    ]


# ---------- audit ----------


def audit_id(example_id: str) -> str:
    return "neg-" + hashlib.sha256(example_id.encode()).hexdigest()[:10]


def negatives_audit(
    examples: Sequence[TrainExample], meta: Sequence[dict[str, Any]], n: int, seed: int
) -> list[dict[str, Any]]:
    """`n` random triples for blind labelling: is the negative really not an answer?

    The labeller sees `id`, `query`, `positive`, `negative` and fills `label`; how the negative
    was found (kind, rank, scores, rejections) is kept under `meta` so it can be hidden.
    """
    eligible = [i for i, e in enumerate(examples) if e.negatives]
    picks = random.Random(seed).sample(eligible, min(n, len(eligible)))
    return [
        {
            "id": audit_id(examples[i].example_id),
            "query": meta[i]["query"],
            "positive": examples[i].positive,
            "negative": examples[i].negatives[0],
            "label": None,  # labeller: "ok" (a true negative) or "false_negative"
            "meta": {
                "example_id": examples[i].example_id,
                "source": examples[i].source,
                "positive_id": examples[i].positive_id,
                "negative_id": examples[i].negative_ids[0],
                **{k: v for k, v in meta[i].items() if k != "query"},
            },
        }
        for i in picks
    ]


def sample_triples(
    examples: Sequence[TrainExample], meta: Sequence[dict[str, Any]], n: int, seed: int
) -> list[dict[str, Any]]:
    """`n` random (query, positive, negative) triples for MLflow."""
    picks = random.Random(seed).sample(range(len(examples)), min(n, len(examples)))
    return [
        {
            "example_id": examples[i].example_id,
            "source": examples[i].source,
            "anchor": examples[i].anchor,
            "positive": examples[i].positive,
            "negative": examples[i].negatives[0] if examples[i].negatives else None,
            "kind": meta[i]["kind"],
        }
        for i in picks
    ]
