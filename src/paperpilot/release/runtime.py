"""Which retriever and reranker serving runs (Part 8). Light: no torch, no MLflow.

Precedence, highest first (docs/parts/08-promotion-ci.md): an explicit `PAPERPILOT_RETRIEVER` /
`PAPERPILOT_RERANKER` (the field is in the Settings' `model_fields_set`), then the `production`
entry of the release manifest, then the `Settings` defaults (`base` / `none`).
"""

from collections.abc import Set
from dataclasses import dataclass
from typing import Literal

from paperpilot.release.schema import Release, ReleaseFile

NO_RERANKER = "none"
Source = Literal["env", "release", "default", "mixed"]


@dataclass(frozen=True)
class EffectiveModels:
    retriever: str
    reranker: str  # "none" for no reranking
    source: Source  # "mixed" when the two names come from different places


def production_release(rf: ReleaseFile) -> Release:
    return rf.releases[rf.production]


def effective_models(
    fields_set: Set[str],
    retriever_setting: str,
    reranker_setting: str,
    release: ReleaseFile | None,
) -> EffectiveModels:
    """`fields_set` is `settings.model_fields_set` (names set explicitly, e.g. from the env);
    the two `*_setting` values are `settings.retriever` / `settings.reranker`."""
    prod = production_release(release) if release is not None else None

    def pick(field: str, setting: str, from_release: str | None) -> tuple[str, Source]:
        if field in fields_set:
            return setting, "env"
        if from_release is not None:
            return from_release, "release"
        return setting, "default"

    rel_retriever = prod.retriever.name if prod else None
    rel_reranker = (prod.reranker.name if prod.reranker else NO_RERANKER) if prod else None
    retriever, src_a = pick("retriever", retriever_setting, rel_retriever)
    reranker, src_b = pick("reranker", reranker_setting, rel_reranker)
    return EffectiveModels(retriever, reranker, src_a if src_a == src_b else "mixed")
