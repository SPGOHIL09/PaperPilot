import pytest
from pydantic import ValidationError

from paperpilot.training.schema import TrainExample


def example(**kw: object) -> TrainExample:
    data: dict[str, object] = {
        "example_id": "e1",
        "query_id": "synth:abc",
        "source": "synthetic",
        "paper_id": "p1",
        "anchor": "what rank?",
        "positive_id": "p1#0003",
        "positive": "T\nS\n\nwe set r = 8",
        "negative_ids": ["p2#0001"],
        "negatives": ["T2\nS\n\nother"],
    }
    return TrainExample.model_validate(data | kw)


def test_round_trip() -> None:
    ex = example()
    assert TrainExample.model_validate_json(ex.model_dump_json()) == ex


def test_source_values() -> None:
    assert example(source="qasper_train").source == "qasper_train"
    with pytest.raises(ValidationError):
        example(source="qasper")
