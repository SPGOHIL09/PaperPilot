import pytest

from paperpilot.utils.device import VALID_DEVICES, resolve_device


def test_auto_returns_valid_device() -> None:
    assert resolve_device("auto") in VALID_DEVICES


def test_explicit_device_passthrough() -> None:
    assert resolve_device("cpu") == "cpu"


def test_invalid_device_raises() -> None:
    with pytest.raises(ValueError):
        resolve_device("tpu")
