import dataclasses
from pathlib import Path

import pytest

from paperpilot.config import Settings
from paperpilot.indexing.retrievers import check_name, resolve_retriever
from paperpilot.training.configs import (
    COMPLEXITY_ORDER,
    EMBEDDER_CONFIGS,
    EmbedderConfig,
    config_digest,
)


def test_registry_contents() -> None:
    assert set(EMBEDDER_CONFIGS) == {"syn-inb", "syn-hn", "qtr-hn", "mix-hn"}
    assert set(COMPLEXITY_ORDER) == set(EMBEDDER_CONFIGS)
    assert EMBEDDER_CONFIGS["syn-inb"].data_sources == ("synthetic",)
    assert EMBEDDER_CONFIGS["syn-inb"].hard_negatives == 0
    assert EMBEDDER_CONFIGS["syn-hn"].hard_negatives == 1
    assert EMBEDDER_CONFIGS["qtr-hn"].data_sources == ("qasper_train",)
    assert EMBEDDER_CONFIGS["mix-hn"].data_sources == ("synthetic", "qasper_train")
    for name, cfg in EMBEDDER_CONFIGS.items():
        assert cfg.name == name
        assert cfg.base_model == "BAAI/bge-small-en-v1.5"


def test_names_are_valid_retrievers(tmp_path: Path) -> None:
    for name in EMBEDDER_CONFIGS:
        assert check_name(name) == name
        resolved = resolve_retriever(Settings(retriever=name, data_dir=tmp_path))
        assert resolved.qdrant_collection == f"papers-{name}"


def test_configs_are_immutable() -> None:
    cfg = EMBEDDER_CONFIGS["syn-hn"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.lr = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "base"},
        {"name": "bge-base"},
        {"name": "Bad_Name"},
        {"data_sources": ()},
        {"data_sources": ("qasper",)},
        {"hard_negatives": 2},
    ],
)
def test_invalid_configs(kwargs: dict[str, object]) -> None:
    args: dict[str, object] = {"name": "ok", "data_sources": ("synthetic",), "hard_negatives": 0}
    with pytest.raises(ValueError):
        EmbedderConfig(**(args | kwargs))  # type: ignore[arg-type]


def test_digest_stable_and_sensitive() -> None:
    cfg = EMBEDDER_CONFIGS["syn-hn"]
    same = EmbedderConfig("syn-hn", ("synthetic",), 1)
    assert config_digest(cfg) == config_digest(same)
    assert len(config_digest(cfg)) == 12
    assert config_digest(cfg) != config_digest(dataclasses.replace(cfg, lr=3e-5))
    digests = {config_digest(c) for c in EMBEDDER_CONFIGS.values()}
    assert len(digests) == len(EMBEDDER_CONFIGS)
