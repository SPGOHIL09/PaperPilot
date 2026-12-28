"""MLflow pyfunc wrapper for a cross-encoder reranker (the sentence_transformers flavor does not
support CrossEncoder). Imported only when registering: it imports mlflow at module level.

Input: a DataFrame with columns `query` and `text` (the passage, i.e. `Chunk.embedding_text()`).
Output: one raw logit per row (Identity activation, the protocol's score).
"""

from typing import Any

from mlflow.pyfunc.model import PythonModel


class CrossEncoderPyfunc(PythonModel):
    def __init__(self, max_length: int = 512) -> None:
        self.max_length = max_length
        self._model: Any = None

    def load_context(self, context: Any) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        from paperpilot.utils.device import resolve_device

        self._model = CrossEncoder(
            context.artifacts["model"],
            max_length=self.max_length,
            device=resolve_device(),
            activation_fn=torch.nn.Identity(),
        )

    def predict(self, context: Any, model_input: Any, params: Any = None) -> list[float]:
        pairs = list(zip(model_input["query"], model_input["text"], strict=True))
        if not pairs:
            return []
        return [float(s) for s in self._model.predict(pairs, convert_to_numpy=True)]
