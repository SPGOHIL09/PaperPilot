"""Pick the best available accelerator so the same code runs on Colab (CUDA) and a Mac (MPS)."""

import importlib.util

VALID_DEVICES = {"cuda", "mps", "cpu"}


def resolve_device(preference: str = "auto") -> str:
    if preference != "auto":
        if preference not in VALID_DEVICES:
            raise ValueError(f"device must be one of {sorted(VALID_DEVICES)} or 'auto'")
        return preference
    if importlib.util.find_spec("torch") is None:
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
