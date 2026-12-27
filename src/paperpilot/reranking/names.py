"""Named rerankers (Part 6): which cross-encoder a name means, where it lives, and its identity.

`settings.reranker` names the reranker:
- "none": no reranking (the default; Part 4 / Part 5 runs are unchanged).
- a hub name (`HUB_RERANKERS`): an off-the-shelf cross-encoder at a pinned revision, fetched
  into `models/reranker/<name>` by `paperpilot reranker fetch <name>`.
- any other name (`^[a-z0-9][a-z0-9-]*$`, e.g. "ft-minilm"): a fine-tuned model in
  `models/reranker/<name>`.

Every reranker is used from its local directory. The Part 6 pipeline commands (candidates,
eval, selection, final) require it (`local_only=True`), and their digest is always the sha256
of its `model.safetensors` (`local_digest`). Only ad-hoc use (`search`, `ask`, a one-off
answer eval) may fall back to the pinned hub revision when a hub name was not fetched; its
digest is then `<hub id>@<revision>` (`reranker_digest`).
"""

from pathlib import Path

from paperpilot.config import Settings
from paperpilot.indexing.retrievers import NAME_PATTERN, model_digest

NONE = "none"
# name -> (hub id, pinned commit sha). Shas read from the hub API (revision "main") on 2026-12-27.
HUB_RERANKERS: dict[str, tuple[str, str]] = {
    "ms-minilm": (
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    ),
    "bge-rr-base": ("BAAI/bge-reranker-base", "2cfc18c9415c912f9d8155881c133215df768a70"),
}


def check_name(name: str) -> str:
    """`name` if it is a valid reranker name, else ValueError."""
    if name != NONE and not NAME_PATTERN.match(name):
        raise ValueError(
            f"invalid reranker name {name!r}: use 'none' or lowercase letters, digits and "
            "dashes (e.g. 'ms-minilm')"
        )
    return name


def model_dir(settings: Settings, name: str) -> Path:
    """`models/reranker/<name>`: where a reranker is saved (fine-tuned) or fetched (hub)."""
    return settings.reranker_models_dir / check_name(name)


def _missing(local: Path, name: str) -> FileNotFoundError:
    how = f"`paperpilot reranker fetch {name}`" if name in HUB_RERANKERS else "train it"
    return FileNotFoundError(f"reranker model {local} is missing; {how} first")


def model_source(
    settings: Settings, name: str, *, local_only: bool = False
) -> tuple[str, str | None]:
    """(path or hub id, revision) to load reranker `name` from: the local directory if it
    exists, else (ad-hoc use only, `local_only=False`) the pinned hub revision for a hub name.
    FileNotFoundError for a missing local model otherwise; ValueError for "none"."""
    if check_name(name) == NONE:
        raise ValueError("reranker 'none' has no model")
    local = model_dir(settings, name)
    if local.is_dir():
        return str(local), None
    if name in HUB_RERANKERS and not local_only:
        return HUB_RERANKERS[name]
    raise _missing(local, name)


def local_digest(settings: Settings, name: str) -> str:
    """sha256 of `models/reranker/<name>/model.safetensors`: the one digest the pipeline
    commands record and check. FileNotFoundError if the directory or the weights are missing."""
    if check_name(name) == NONE:
        raise ValueError("reranker 'none' has no model")
    local = model_dir(settings, name)
    if not local.is_dir():
        raise _missing(local, name)
    return model_digest(str(local))


def reranker_digest(settings: Settings, name: str) -> str | None:
    """Identity of the weights reranker `name` scores with; None for "none"."""
    if check_name(name) == NONE:
        return None
    model, revision = model_source(settings, name)
    return model_digest(model, revision)
