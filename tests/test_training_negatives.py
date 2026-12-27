from collections import Counter

from paperpilot.config import Settings
from paperpilot.indexing.schema import Chunk
from paperpilot.training.negatives import NegativeRules, select_negatives

RULES = NegativeRules(
    margin=0.95, max_rank=100, skip_neighbours=1, answer_max_words=6, coverage_threshold=0.3
)
EVIDENCE = ["we fine tune the low rank adapters on the summarization benchmark"]


def chunk(paper: str, pos: int, text: str = "unrelated filler text about something else") -> Chunk:
    return Chunk(chunk_id=f"{paper}#{pos:04d}", paper_id=paper, title="T", section="S", text=text)


POS = chunk("p1", 10, EVIDENCE[0])


def run(
    cands: list[tuple[Chunk, float]], n: int = 1, answer: str | None = None
) -> tuple[list[Chunk], Counter[str]]:
    return select_negatives(EVIDENCE, [POS], cands, 0.8, RULES, n=n, answer=answer)


def test_from_settings() -> None:
    rules = NegativeRules.from_settings(Settings(_env_file=None))  # type: ignore[call-arg]
    assert rules == RULES


def test_accepts_clean_candidate() -> None:
    good = chunk("p2", 3)
    chosen, rejected = run([(good, 0.5)])
    assert chosen == [good]
    assert rejected == Counter()


def test_is_positive() -> None:
    chosen, rejected = run([(POS, 0.8)])
    assert chosen == [] and rejected == Counter({"is_positive": 1})


def test_adjacent_to_positive() -> None:
    cands = [(chunk("p1", 9), 0.5), (chunk("p1", 11), 0.5), (chunk("p1", 12), 0.5)]
    chosen, rejected = run(cands, n=3)
    assert [c.chunk_id for c in chosen] == ["p1#0012"]
    assert rejected == Counter({"adjacent_to_positive": 2})


def test_adjacent_needs_same_paper() -> None:
    chosen, _ = run([(chunk("p2", 11), 0.5)])
    assert len(chosen) == 1


def test_evidence_coverage() -> None:
    text = "intro words " + EVIDENCE[0] + " and more"
    chosen, rejected = run([(chunk("p2", 1, text), 0.5)])
    assert chosen == [] and rejected == Counter({"evidence_coverage": 1})


def test_contains_short_answer() -> None:
    c = chunk("p2", 1, "Results on the XSum Dataset are reported below")
    chosen, rejected = run([(c, 0.5)], answer="xsum  dataset")
    assert chosen == [] and rejected == Counter({"contains_short_answer": 1})


def test_short_answer_ignores_yes_no_and_long_answers() -> None:
    c = chunk("p2", 1, "yes we did use the very long answer phrase here today ok")
    assert run([(c, 0.5)], answer="Yes")[0] == [c]
    long = "we did use the very long answer phrase"  # 8 words > 6
    assert run([(c, 0.5)], answer=long)[0] == [c]
    assert run([(c, 0.5)], answer=None)[0] == [c]


def test_too_similar() -> None:
    chosen, rejected = run([(chunk("p2", 1), 0.77), (chunk("p2", 2), 0.76)])
    assert [c.chunk_id for c in chosen] == ["p2#0002"]  # 0.76 == 0.95 * 0.8 is allowed
    assert rejected == Counter({"too_similar": 1})


def test_max_rank() -> None:
    rules = NegativeRules(max_rank=2)
    cands = [(POS, 0.8), (chunk("p1", 11), 0.5), (chunk("p2", 1), 0.4)]
    chosen, rejected = select_negatives(EVIDENCE, [POS], cands, 0.8, rules)
    assert chosen == []
    assert sum(rejected.values()) == 2


def test_returns_fewer_than_n_and_stops_at_n() -> None:
    cands = [(chunk("p2", i), 0.5) for i in range(5)]
    assert len(run(cands[:1], n=3)[0]) == 1
    chosen, _ = run(cands, n=2)
    assert [c.chunk_id for c in chosen] == ["p2#0000", "p2#0001"]


def test_deterministic() -> None:
    cands = [(chunk("p1", 11), 0.5), (POS, 0.9), (chunk("p3", 2), 0.6), (chunk("p2", 5), 0.3)]
    first = run(cands, n=2, answer="foo")
    for _ in range(3):
        assert run(cands, n=2, answer="foo") == first
