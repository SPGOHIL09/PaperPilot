"""Content digests of data files (e.g. chunks.jsonl), to tell which version an output came from."""

import hashlib
from collections.abc import Iterable
from pathlib import Path


def sha256_files(paths: Iterable[Path]) -> str:
    """sha256 hex digest of the files' bytes, in order; read in 1 MB blocks (files are large)."""
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):  # chunks.jsonl is hundreds of MB
                digest.update(block)
    return digest.hexdigest()
