"""Named reranker fine-tuning configs (Part 6).

The recipe is fixed by the pre-registered protocol (docs/parts/06-reranker.md, "Training
recipe"): no hyperparameter search. A config's name is the reranker name (`models/reranker/
<name>`), so results logged under a name must always mean the same recipe: changing a field means
adding a new name, not editing an entry. `config_digest` is logged with every run to catch silent
edits. The number of negatives per query is a property of the training data
(`settings.reranker_negatives`, recorded in `metrics/reranker_data.json`), not of the config.
"""

import hashlib
import json
from dataclasses import asdict, dataclass

from paperpilot.reranking.names import HUB_RERANKERS, NONE, check_name


@dataclass(frozen=True)
class RerankerConfig:
    name: str
    base: str = "ms-minilm"  # a hub reranker, fine-tuned from models/reranker/<base>
    lr: float = 2e-5
    epochs: int = 2
    batch_size: int = 16
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    seed: int = 13
    evals_per_epoch: int = 4  # dev evaluation (and a checkpoint) every quarter epoch

    def __post_init__(self) -> None:
        check_name(self.name)
        if self.name == NONE or self.name in HUB_RERANKERS:
            raise ValueError(f"{self.name!r} is a reserved reranker name")
        if self.base not in HUB_RERANKERS:
            raise ValueError(f"base must be a hub reranker ({', '.join(HUB_RERANKERS)})")
        if self.evals_per_epoch < 1:
            raise ValueError("evals_per_epoch must be >= 1")


RERANKER_CONFIGS: dict[str, RerankerConfig] = {
    cfg.name: cfg for cfg in (RerankerConfig("ft-minilm"),)
}

# Every reranker of the grid, cheapest first: the selection's tie order (the dvc.yaml
# `eval_reranker` matrix lists the same names; tests/test_reranking_train.py checks it).
GRID = ("ms-minilm", "ft-minilm", "bge-rr-base")


def config_digest(cfg: RerankerConfig) -> str:
    """Short sha256 of the config's canonical JSON (sorted keys)."""
    canonical = json.dumps(asdict(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]
