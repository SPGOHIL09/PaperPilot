from types import SimpleNamespace

import pytest

from paperpilot.evaluation.filters import (
    dedup,
    evidence_in,
    has_deictic,
    lexical_overlap,
    tokenize,
)


def test_tokenize_matches_bm25_settings() -> None:
    # Lower-cased, stopwords dropped, stemmed (like indexing/bm25.py).
    assert tokenize("The Adapters are trained") == ["adapt", "train"]


def test_lexical_overlap() -> None:
    passage = "LoRA freezes the pretrained weights and trains low-rank adapters."
    assert lexical_overlap("LoRA freezes weights", passage) == pytest.approx(1.0)
    # bm25s' English stopword list keeps question words: which, weight, doe, lora, freez
    assert lexical_overlap("Which weights does LoRA freeze?", passage) == pytest.approx(3 / 5)
    # what, memori, footprint, lora -> only "lora" is in the passage
    assert lexical_overlap("What is the memory footprint of LoRA?", passage) == pytest.approx(1 / 4)
    assert lexical_overlap("What is it?", passage) == 0.0  # only stopwords
    assert lexical_overlap("Quantum chromodynamics", passage) == 0.0


@pytest.mark.parametrize(
    "question",
    [
        "What does this paper propose for long contexts?",
        "Which dataset do the authors use?",
        "According to the passage, what is the rank?",
        "What is the main finding of this work?",
        "How large is the model in this study?",
        "What does the proposed method improve over baselines?",
        "What loss is described in this section?",
        "How does our method handle noise?",
    ],
)
def test_has_deictic_true(question: str) -> None:
    assert has_deictic(question)


@pytest.mark.parametrize(
    "question",
    [
        "What rank does LoRA use for the attention weights of GPT-3?",
        "How does the proposed method LoRA reduce trainable parameters?",
        "Which workflow does FlashAttention use to tile the softmax?",
        "What does the paper by Hu et al. call low-rank adaptation?",
    ],
)
def test_has_deictic_false(question: str) -> None:
    assert not has_deictic(question)


def test_evidence_in() -> None:
    passage = "We freeze W0. LoRA trains A and B (rank r = 4) [12]. Results follow."
    assert evidence_in("LoRA trains A and B (rank r = 4).", passage)
    assert evidence_in("lora  TRAINS a and b rank r 4", passage)
    assert not evidence_in("Adapters add latency at inference time.", passage)
    assert not evidence_in("", passage)


def test_short_evidence_must_be_contiguous() -> None:
    passage = "The rank of the update is low; the model trains fast."
    assert evidence_in("the model", passage)
    assert not evidence_in("model rank", passage)  # both words present, not in sequence
    assert not evidence_in("the mod", passage)  # whole words only


def test_evidence_in_tolerates_small_changes() -> None:
    passage = " ".join(f"w{i}" for i in range(20))
    evidence = " ".join(f"w{i}" for i in range(19)) + " changed"  # 19/20 words = 0.95
    assert evidence_in(evidence, passage)
    assert not evidence_in(evidence, passage, min_overlap=0.99)


def _q(query: str, paper_id: str = "p1") -> SimpleNamespace:
    return SimpleNamespace(query=query, paper_id=paper_id)


def test_dedup_exact_and_near_duplicates_keep_first() -> None:
    items = [
        _q("What rank does LoRA use for GPT-3?"),
        _q("what rank does LoRA use for  GPT-3?"),  # exact after normalising
        _q("What rank does LoRA use for GPT-3 models?"),  # near duplicate: Jaccard 6/7
        _q("How many GPUs train GPT-3?"),
        _q("What rank does LoRA use for GPT-3?", paper_id="p2"),  # other paper: kept
    ]
    kept = dedup(items)
    assert kept == [items[0], items[3], items[4]]


def test_dedup_custom_key_and_threshold() -> None:
    items = [("a", "alpha beta gamma delta"), ("a", "alpha beta gamma epsilon")]
    kept = dedup(items, key=lambda x: x[1], group=lambda x: x[0], threshold=0.9)
    assert kept == items  # Jaccard 3/5 = 0.6 < 0.9
    assert dedup(items, key=lambda x: x[1], group=lambda x: x[0], threshold=0.5) == items[:1]
    assert dedup([], key=lambda x: x[1]) == []
