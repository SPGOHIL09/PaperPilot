from paperpilot.evaluation.schema import EvalQuery


def test_eval_query_round_trip() -> None:
    q = EvalQuery(
        query_id="synth:0123456789ab",
        query="Which optimizer does the method use?",
        positive_chunk_ids=["2106.09685#0007"],
        answer="AdamW",
        source="synthetic",
        paper_id="2106.09685",
        evidence=["We train with AdamW."],
    )
    assert EvalQuery.model_validate_json(q.model_dump_json()) == q
