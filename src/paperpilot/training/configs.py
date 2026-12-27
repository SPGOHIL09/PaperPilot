"""Named embedder fine-tuning configs (Part 5).

A config is immutable once a model has been trained with it: its name is the retriever name
(`settings.retriever`, `models/embedder/<name>`, collection `papers-<name>`), so results logged
under a name must always mean the same recipe. Changing any field means adding a new name, not
editing an existing entry. `config_digest` is logged with every run to catch silent edits.
"""

import hashlib
import json
from dataclasses import asdict, dataclass

from paperpilot.indexing.retrievers import BASE, HUB_MODELS, check_name

DATA_SOURCES = ("synthetic", "qasper_train")


@dataclass(frozen=True)
class EmbedderConfig:
    name: str
    data_sources: tuple[str, ...]  # subset of DATA_SOURCES
    hard_negatives: int  # mined hard negatives per example: 0 (in-batch only) or 1
    lr: float = 2e-5
    epochs: int = 3
    batch_size: int = 32
    scale: float = 50.0  # MultipleNegativesRankingLoss scale (1 / temperature)
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    seed: int = 13
    mini_batch_size: int = 16  # CachedMNRL mini-batch: memory only, same gradients
    base_model: str = "BAAI/bge-small-en-v1.5"

    def __post_init__(self) -> None:
        check_name(self.name)
        if self.name == BASE or self.name in HUB_MODELS:
            raise ValueError(f"{self.name!r} is a reserved retriever name")
        if not self.data_sources or not set(self.data_sources) <= set(DATA_SOURCES):
            raise ValueError(f"data_sources must be a non-empty subset of {DATA_SOURCES}")
        if self.hard_negatives not in (0, 1):
            raise ValueError("hard_negatives must be 0 or 1")


EMBEDDER_CONFIGS: dict[str, EmbedderConfig] = {
    cfg.name: cfg
    for cfg in (
        EmbedderConfig("syn-inb", ("synthetic",), 0),
        EmbedderConfig("syn-hn", ("synthetic",), 1),
        EmbedderConfig("qtr-hn", ("qasper_train",), 1),
        EmbedderConfig("mix-hn", ("synthetic", "qasper_train"), 1),
    )
}

# Simplest first: on a tie the simpler config wins.
COMPLEXITY_ORDER = ("syn-inb", "syn-hn", "qtr-hn", "mix-hn")


def config_digest(cfg: EmbedderConfig) -> str:
    """Short sha256 of the config's canonical JSON (sorted keys)."""
    canonical = json.dumps(asdict(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]
