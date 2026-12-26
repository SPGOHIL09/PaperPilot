"""Named retrievers (Part 5): which embedding model an index was built with, and where it lives.

`settings.retriever` names the embedder:
- "base": the off-the-shelf `settings.embedding_model`, indexed in `settings.qdrant_location`
  (`data/index`, the DVC output of the `index` stage) with the BM25 index next to it.
- any other name (`^[a-z0-9][a-z0-9-]*$`): a fine-tuned model in `models/embedder/<name>`,
  indexed dense-only in `data/index_runs/<name>/qdrant` (collection `papers-<name>`).
  "bge-base" is the reference hub model BAAI/bge-base-en-v1.5 (no local copy).
  Non-base retrievers share the base BM25 index (`settings.bm25_dir`): BM25 does not depend on
  the embedder, so `bm25` mode is the same as base and `hybrid` fuses the new dense ranking with
  the base keyword ranking. Both indexes must hold the same chunks.jsonl (`chunks_digest`).

Each index has a `manifest.json` next to its Qdrant folder recording what it holds, so loading
a retriever whose model, dimension or collection differs from the index fails loudly instead of
returning neighbours from another vector space.
"""

import json
import re
from pathlib import Path
from typing import Any, cast

from paperpilot.config import Settings
from paperpilot.utils.hashing import sha256_files

BASE = "base"
HUB_MODELS = {"bge-base": "BAAI/bge-base-en-v1.5"}  # reference names that are hub models
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")
MANIFEST = "manifest.json"
WEIGHTS = "model.safetensors"


def check_name(name: str) -> str:
    """`name` if it is a valid retriever name, else ValueError."""
    if name != BASE and not NAME_PATTERN.match(name):
        raise ValueError(
            f"invalid retriever name {name!r}: use 'base' or lowercase letters, digits and "
            "dashes (e.g. 'ft-v1')"
        )
    return name


def resolve_retriever(settings: Settings) -> Settings:
    """Settings pointing at the retriever's model, Qdrant folder and collection.

    "base" returns `settings` unchanged; other names return a copy. Idempotent.
    """
    name = check_name(settings.retriever)
    if name == BASE:
        return settings
    model = HUB_MODELS.get(name, str(settings.models_dir / "embedder" / name))
    return settings.model_copy(
        update={
            "embedding_model": model,
            "qdrant_location": str(settings.index_runs_dir / name / "qdrant"),
            "qdrant_collection": f"papers-{name}",
        }
    )


def model_digest(model: str, revision: str | None = None) -> str:
    """Identity of an embedding model: sha256 of `model.safetensors` for a local directory,
    else `<hub name>@<revision or "unpinned">`."""
    path = Path(model)
    if path.is_dir():
        weights = path / WEIGHTS
        if not weights.is_file():
            raise FileNotFoundError(f"{weights} is missing: is {path} a sentence-transformers dir?")
        return sha256_files([weights])
    if model.startswith((".", "/", "~")) or model.count("/") > 1:  # a path, not `org/name`
        raise FileNotFoundError(f"model directory {model} is missing; train the embedder first")
    return f"{model}@{revision or 'unpinned'}"


def manifest_path(settings: Settings) -> Path | None:
    """`<qdrant folder>/../manifest.json`; None for a Qdrant server or an in-memory store."""
    location = settings.qdrant_location
    if location == ":memory:" or location.startswith(("http://", "https://")):
        return None
    return Path(location).parent / MANIFEST


def build_manifest(settings: Settings, digest: str, chunks_digest: str, dim: int) -> dict[str, Any]:
    return {
        "retriever": settings.retriever,
        "embedding_model": settings.embedding_model,
        "model_digest": digest,
        "chunks_digest": chunks_digest,
        "dim": dim,
        "collection": settings.qdrant_collection,
    }


def write_manifest(settings: Settings, manifest: dict[str, Any]) -> Path | None:
    path = manifest_path(settings)
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def read_manifest(settings: Settings) -> dict[str, Any] | None:
    """The index manifest of `settings` (resolved first); None if there is none."""
    path = manifest_path(resolve_retriever(settings))
    if path is None or not path.is_file():
        return None
    return cast(dict[str, Any], json.loads(path.read_text()))


def check_manifest(
    manifest: dict[str, Any], settings: Settings, digest: str, dim: int | None = None
) -> None:
    """Raise ValueError if the index was built with another model, dimension or collection.

    `dim=None` skips the dimension (checked once the encoder is loaded)."""
    expected: dict[str, Any] = {"model_digest": digest, "collection": settings.qdrant_collection}
    if dim is not None:
        expected["dim"] = dim
    wrong = [
        f"{k}: index {manifest.get(k)!r}, now {v!r}"
        for k, v in expected.items()
        if manifest.get(k) != v
    ]
    if wrong:
        raise ValueError(
            f"the {settings.retriever!r} index does not match its model ({'; '.join(wrong)}); "
            f"rerun `paperpilot index --retriever {settings.retriever}`"
        )


def retriever_info(settings: Settings) -> dict[str, Any]:
    """Retriever name, model and the model digest recorded in its manifest (no hashing)."""
    resolved = resolve_retriever(settings)
    manifest = read_manifest(resolved) or {}
    return {
        "retriever": resolved.retriever,
        "embedding_model": resolved.embedding_model,
        "model_digest": manifest.get("model_digest"),
    }
