"""Dense embeddings with sentence-transformers (needs the `ml` extra: `uv sync --extra ml`).

Imported lazily, so the rest of the package (and the unit tests) work without PyTorch.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    pass


class Encoder(Protocol):
    """What search and indexing need from an embedding model; tests pass a fake one."""

    dim: int

    def encode_documents(self, texts: list[str]) -> np.ndarray: ...

    def encode_query(self, text: str) -> np.ndarray: ...


def load_token_counter(model_name: str) -> Callable[[list[str]], list[int]]:
    """Count tokens with the model's own tokenizer (only the tokenizer is loaded, not the model)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def count(texts: list[str]) -> list[int]:
        if not texts:
            return []
        return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]

    return count


class SentenceEncoder:
    def __init__(
        self, model_name: str, device: str, query_prefix: str = "", batch_size: int = 64
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("Embeddings need the ml extra: run `uv sync --extra ml`.") from e
        self._model: SentenceTransformer = SentenceTransformer(model_name, device=device)
        self._query_prefix = query_prefix
        self._batch_size = batch_size
        self.dim = int(self._model.get_embedding_dimension() or 0)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        # normalize_embeddings: unit-length vectors, so cosine similarity = dot product.
        return np.asarray(
            self._model.encode(
                texts,
                batch_size=self._batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
                convert_to_numpy=True,
            )
        )

    def encode_query(self, text: str) -> np.ndarray:
        # BGE was trained with an instruction in front of short queries (not documents).
        vector = self._model.encode(
            [self._query_prefix + text], normalize_embeddings=True, convert_to_numpy=True
        )
        return np.asarray(vector[0])
