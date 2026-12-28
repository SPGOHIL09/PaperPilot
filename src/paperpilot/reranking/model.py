"""Cross-encoder rerankers (needs the `ml` extra: `uv sync --extra ml`).

A cross-encoder reads the query and one passage together and outputs one relevance logit.
sentence-transformers is imported lazily, so the rest of the package (and the unit tests) work
without PyTorch.
"""

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from paperpilot.config import Settings
from paperpilot.indexing.schema import Chunk
from paperpilot.reranking.names import check_name, model_source
from paperpilot.utils.device import resolve_device


class Reranker(Protocol):
    """What search needs from a reranker; tests pass a fake one."""

    def score(self, query: str, chunks: Sequence[Chunk]) -> np.ndarray:
        """One score per chunk (higher = more relevant), in the order of `chunks`."""
        ...


class CrossEncoderReranker:
    """Scores (query, `Chunk.embedding_text()`) pairs; the raw logit is the score.

    `pairs` and `truncated` count the pairs scored and those longer than `max_length` tokens
    (cut by the model), so a run can report how much text the reranker did not see.
    """

    def __init__(
        self,
        model: str,
        device: str,
        max_length: int = 512,
        batch_size: int = 64,
        revision: str | None = None,
    ) -> None:
        try:
            import torch
            from sentence_transformers import CrossEncoder
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("Rerankers need the ml extra: run `uv sync --extra ml`.") from e
        # Identity: no sigmoid, the raw logit orders the candidates (the protocol's score).
        self._model: Any = CrossEncoder(
            model,
            device=device,
            revision=revision,
            max_length=max_length,
            activation_fn=torch.nn.Identity(),
        )
        self._identity = torch.nn.Identity()
        self.max_length = max_length
        self.batch_size = batch_size
        self.pairs = 0
        self.truncated = 0

    def score(self, query: str, chunks: Sequence[Chunk]) -> np.ndarray:
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        texts = [c.embedding_text() for c in chunks]
        lengths = [
            len(ids) for ids in self._model.tokenizer([query] * len(texts), texts)["input_ids"]
        ]
        self.pairs += len(texts)
        self.truncated += sum(n > self.max_length for n in lengths)
        scores = self._model.predict(
            [(query, t) for t in texts],
            batch_size=self.batch_size,
            activation_fn=self._identity,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(scores, dtype=np.float32).reshape(len(texts))


def load_reranker(settings: Settings, *, local_only: bool = False) -> CrossEncoderReranker:
    """The cross-encoder of `settings.reranker` (not "none") on `settings.device`.

    `local_only` (the pipeline commands): only from `models/reranker/<name>`, never the hub."""
    model, revision = model_source(settings, check_name(settings.reranker), local_only=local_only)
    return CrossEncoderReranker(
        model,
        resolve_device(settings.device),
        max_length=settings.rerank_max_length,
        batch_size=settings.rerank_batch_size,
        revision=revision,
    )
