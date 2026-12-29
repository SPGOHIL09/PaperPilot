"""Static checks of the Part 8 e2e script and its fixture corpus (no Docker, network, tokenizer)."""

import json
import math
import os
import re
from pathlib import Path

from paperpilot.indexing.chunker import chunk_paper
from paperpilot.indexing.pipeline import read_jsonl_papers
from paperpilot.ingest.schema import Paper

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "docker" / "ci-e2e.sh"
FIXTURE = ROOT / "tests" / "fixtures" / "e2e"
CHUNK_RANGE = (40, 120)  # the script checks the same range with the real tokenizer (48 chunks)


def count_tokens(texts: list[str]) -> list[int]:
    """Stand-in for the bge-small tokenizer: about 1.3 word pieces per English word."""
    return [math.ceil(1.3 * len(t.split())) for t in texts]


def _papers() -> list[Paper]:
    return list(read_jsonl_papers(FIXTURE / "papers.jsonl"))


def test_fixture_papers_follow_the_paper_schema() -> None:
    papers = _papers()
    assert 6 <= len(papers) <= 10
    ids = [p.paper_id for p in papers]
    assert len(set(ids)) == len(ids)
    for p in papers:
        assert p.paper_id.startswith("9901.")  # fake ids, not real arXiv papers
        assert p.abstract.strip() and p.title.strip()
        assert 2 <= len(p.sections) <= 3
        assert all(s.heading != "Abstract" for s in p.sections)  # not repeated in sections
        assert p.text_source in ("ar5iv", "pdf")


def test_fixture_chunks_into_the_expected_range() -> None:
    settings_max, settings_overlap = 300, 50  # Settings.chunk_max_tokens / chunk_overlap_tokens
    chunks = [
        c for p in _papers() for c in chunk_paper(p, count_tokens, settings_max, settings_overlap)
    ]
    assert CHUNK_RANGE[0] <= len(chunks) <= CHUNK_RANGE[1]
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_fixture_queries_point_at_fixture_papers() -> None:
    ids = {p.paper_id for p in _papers()}
    queries = json.loads((FIXTURE / "queries.json").read_text())["queries"]
    assert 3 <= len(queries) <= 4
    for q in queries:
        assert q["query"].strip()
        assert q["paper_id"] in ids
    assert len({q["paper_id"] for q in queries}) == len(queries)


def test_e2e_script_is_strict_and_cleans_up() -> None:
    text = SCRIPT.read_text()
    assert os.access(SCRIPT, os.X_OK)
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text
    assert "trap cleanup EXIT" in text
    assert "down -v" in text and 'rm -rf "$WORK"' in text
    assert "PROJECT=ppe2e" in text and '-p "$PROJECT"' in text
    assert "IMAGE=${IMAGE:-paperpilot-api:dev}" in text


def test_e2e_script_checks_the_release_and_the_refusal() -> None:
    text = SCRIPT.read_text()
    assert "reranker digest" in text  # the strict refusal the negative case looks for
    assert "PAPERPILOT_SERVE_STRICT=true" in text
    assert "release-bad.json" in text
    assert "serve push-index --from" in text
    assert "serve smoke" in text
    assert "10001" in text
    # The e2e release lives in the temp dir only; the repo's release file is only read.
    decl = "REPO_RELEASE=$ROOT/configs/release.json"
    assert text.count(decl) == 1 and "$ROOT/configs" not in text.replace(decl, "")
    assert not re.search(r'>\s*"?\$REPO_RELEASE', text)
    # ports only on localhost; the API's host port is not the default 8000
    assert "API=http://127.0.0.1:$E2E_PORT" in text
    assert "E2E_PORT=${E2E_PORT:-18000}" in text
    assert "ports: !reset []" in text  # Qdrant is not published


def test_e2e_script_pulls_qdrant_before_the_first_up() -> None:
    text = SCRIPT.read_text()
    pull = text.index("compose pull --quiet qdrant")
    assert pull < text.index("compose up ")
    assert pull < text.index("compose run ")
    # The API image under test is never pulled: every up/run uses --pull never.
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        if "compose up " in line or "compose run " in line:
            assert "--pull never" in line, line
    pulls = [line for line in text.splitlines() if "compose pull" in line]
    assert len(pulls) == 1 and "pull --quiet qdrant" in pulls[0]  # only the qdrant service


def test_e2e_script_curls_have_timeouts() -> None:
    text = SCRIPT.read_text()
    assert "CURL=(curl --connect-timeout 5 --max-time 30)" in text
    code = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    for line in code:
        if "curl" in line and not line.startswith("CURL="):
            raise AssertionError(f"bare curl: {line}")
    assert text.count('"${CURL[@]}"') >= 5


def test_e2e_script_retries_the_bundle_build_and_checks_the_refusal_exit() -> None:
    text = SCRIPT.read_text()
    assert "BUNDLE_ATTEMPTS=3" in text
    assert "until docker run" in text and '"$attempt" -lt "$BUNDLE_ATTEMPTS"' in text
    assert 'restart: "no"' in text
    assert "{{.State.Status}} {{.State.ExitCode}}" in text
    assert "--entrypoint sha256sum" in text and "/app/configs/release.json" in text
    assert 'sha256 "$REPO_RELEASE"' in text
