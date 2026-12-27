"""`paperpilot reranker fetch <name>` (DVC `fetch_reranker@<name>`): download an off-the-shelf
reranker at its pinned revision into `models/reranker/<name>` and record its digest.

The digest is the sha256 of the fetched `model.safetensors` (`names.local_digest`), the same one
every pipeline command records, so a selected model can be checked later by its weights.
"""

from collections.abc import Callable
from typing import Any

from paperpilot.config import Settings
from paperpilot.evaluation.pipeline import _write_metrics
from paperpilot.reranking.names import HUB_RERANKERS, local_digest, model_dir

# Only the PyTorch safetensors weights, config and tokenizer are needed: skip the ONNX /
# OpenVINO exports and duplicate weight formats some hub repos also hold.
IGNORE_PATTERNS = [
    "onnx/*",
    "openvino/*",
    "*.onnx",
    "*.bin",
    "*.h5",
    "*.msgpack",
    "*.ot",
    "tf_model*",
    "flax_model*",
]

# (repo_id, revision, local_dir, ignore_patterns) -> local path
Downloader = Callable[[str, str, str, list[str]], Any]


def snapshot_download(repo_id: str, revision: str, local_dir: str, ignore: list[str]) -> Any:
    try:
        from huggingface_hub import snapshot_download as download
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("Fetching rerankers needs the ml extra: `uv sync --extra ml`.") from e
    return download(repo_id=repo_id, revision=revision, local_dir=local_dir, ignore_patterns=ignore)


def run_fetch(
    settings: Settings, name: str, download: Downloader = snapshot_download
) -> dict[str, Any]:
    """Fetch hub reranker `name`; write `metrics/reranker/fetch-<name>.json`.

    ValueError for a name that is not in `HUB_RERANKERS`; FileNotFoundError if the download
    has no `model.safetensors`. `download` is replaced by a fake in tests.
    """
    if name not in HUB_RERANKERS:
        raise ValueError(
            f"{name!r} is not a hub reranker; known: {', '.join(HUB_RERANKERS)} "
            "(fine-tuned rerankers are trained, not fetched)"
        )
    repo_id, revision = HUB_RERANKERS[name]
    local = model_dir(settings, name)
    local.mkdir(parents=True, exist_ok=True)
    download(repo_id, revision, str(local), IGNORE_PATTERNS)
    weights = local / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(
            f"{repo_id}@{revision} has no model.safetensors (looked in {local}); the pipeline "
            "digests rerankers by that file"
        )
    stats: dict[str, Any] = {
        "name": name,
        "hub_id": repo_id,
        "revision": revision,
        "model_dir": str(local),
        "digest": local_digest(settings, name),
        "files": sorted(
            str(p.relative_to(local))
            for p in local.rglob("*")
            if p.is_file() and ".cache" not in p.relative_to(local).parts
        ),
    }
    _write_metrics(settings, f"reranker/fetch-{name}", stats)
    return stats
