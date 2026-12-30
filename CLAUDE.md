# PaperPilot

RAG over AI research papers (arXiv cs.CL / cs.LG / cs.AI) with a fine-tuned retriever and full MLOps.
Portfolio project: every part should end in something measurable and demo-able.

## How work is organized
- The project is split into small parts (roadmap table in README.md). Each part is done on its own
  branch `part-<n>-<slug>` and merged to `main` via PR. Mark the part ✅ in README when done.
- A part should be workable independently: rely on the interfaces below, not on another part's internals.

## Conventions
- Package lives in `src/paperpilot/`; one subpackage per area (ingest, indexing, evaluation, training, serving).
- All config goes through `paperpilot.config.Settings` (env prefix `PAPERPILOT_`). No hard-coded paths or keys.
- Each part exposes its entry point as a Typer sub-command in `cli.py` (e.g. `paperpilot ingest`).
- Use `utils.device.resolve_device()`; code must run on both Colab (CUDA) and Mac (MPS).
- LLM calls go through LiteLLM using `settings.llm_model` (default: local Ollama `ollama_chat/qwen2.5:7b`;
  a hosted model such as Groq is an override; key `settings.llm_api_key`). The model string is part
  of the RAG cache key, so changing it misses the cached answers. Part 3 uses `settings.qa_model` for question generation (key
  `settings.llm_api_key`) and `settings.judge_model` for judging (key `settings.judge_api_key`).
- Log every experiment (params, metrics, artifacts) to MLflow.
- `make check` (ruff, mypy, pytest) must pass before a PR. Unit tests must not need network or GPU.
- Data-producing steps are DVC stages in `dvc.yaml` (`uv run dvc repro`); their stats go to
  `metrics/<stage>.json` (committed). The DVC remote is configured per machine in `.dvc/config.local`.
- The user is learning from this project: each part adds `docs/parts/NN-<slug>.md` explaining
  what it does, the concepts it uses, design decisions, and how to talk about it in an interview.
  `docs/concepts.md` is the big-picture guide (one section per major concept); when a part is
  built, update its section (status, specifics, link to the part doc) and add any new concept.
  Every concept (in `concepts.md`) and every part doc ends with a "Go deeper" block: links to read
  (checked to resolve), a book chapter, and a hands-on "Try it" exercise the user runs themselves
  (scripts go in the git-ignored `playground/`).

## Model routing (subagents in `.claude/agents/`)
Delegate work to the subagent that fits instead of doing it in the main conversation:

| Task | Subagent | Model |
|---|---|---|
| Finding code, "where is X", "how does Y work" | code-searcher | Haiku, low |
| Running `make check` / pytest and reporting failures | test-runner | Haiku, low |
| Mechanical edits: renames, boilerplate, Settings fields, docstrings, lint fixes | quick-editor | Haiku, medium |
| Writing or editing code for a scoped task | implementer | Opus, medium |
| Part docs + `concepts.md` + "Go deeper" | docs-writer | Sonnet, high |
| Technical accuracy of the docs vs the code | docs-checker | Opus, medium |
| Reviewing a finished change / a part before its PR | reviewer | Opus, high |
| Designing a new part; hard bugs implementer could not fix | architect | Opus, xhigh |
| Eval failure analysis; training experiment design | ml-analyst | Opus, xhigh |

Rules:
- Search with code-searcher before reading many files yourself.
- Typical flow for a part: architect (plan) → implementer / quick-editor → test-runner → docs-writer → docs-checker → reviewer → PR.
- quick-editor hands back ("Needs implementer") when a task needs design or new logic; pass it on, don't retry it on Haiku.
- If a subagent fails a task once, move it up one level (Haiku → Sonnet → Opus → architect on Opus xhigh). Don't retry the same model three times.
- architect and ml-analyst (Opus xhigh) are the most expensive: architect once per part and as the last escalation; ml-analyst after an eval or training run.
- Use reviewer for larger changes or after a failed fix, not for every small edit.

## Data contracts between parts
- Part 1 writes `data/processed/papers.jsonl`: one paper per line
  `{paper_id, title, authors, abstract, categories, published, sections: [{heading, text}], text_source}`
  (schema: `paperpilot.ingest.schema.Paper`; `text_source` is `ar5iv` or `pdf`; the abstract is
  not repeated in `sections`; headings of subsections look like `Method > Low-Rank Updates`).
- Part 2 writes chunks `data/processed/chunks.jsonl`:
  `{chunk_id, paper_id, title, section, text}` (schema: `paperpilot.indexing.schema.Chunk`;
  `chunk_id` is `<paper_id>#<position>`, so changing the chunker renumbers chunks). It indexes them
  into Qdrant collection `settings.qdrant_collection` and a BM25 index (`settings.bm25_dir`).
  Search through `paperpilot.indexing.search.Retriever` (`load_retriever(settings)`); anything that
  embeds chunks (e.g. Part 5 training) must use `Chunk.embedding_text()`.
- Model libraries (PyTorch, sentence-transformers) are the optional `ml` extra
  (`uv sync --extra ml`); CI and unit tests run without them.
- Part 3 writes `data/eval/{train,val,test}.jsonl`:
  `{query_id, query, positive_chunk_ids, answer, source, paper_id, evidence}` (schema:
  `paperpilot.evaluation.schema.EvalQuery`; `source` is `qasper` or `synthetic`; `answer` may be
  null), split by paper_id (no paper appears in more than one split). Labels are stored as
  evidence text and re-mapped to chunk ids by the `eval_label` stage, so re-chunking only means
  rerunning it.
- Part 8 owns `configs/release.json` (schema `release-v1`, `paperpilot.release.schema.ReleaseFile`):
  `{schema, production, releases: {r<n>: {retriever, reranker|null, evaluated_with, gate: {verdict,
  protocol_commit, evidence}, created_at, reason}}, events: [...]}`. Releases are append-only and only
  `paperpilot release promote|rollback` move `production`. Serving picks models as explicit
  `PAPERPILOT_RETRIEVER` / `PAPERPILOT_RERANKER` > production release > `Settings` defaults
  (`paperpilot.release.runtime.effective_models`). Evidence lives under `metrics/release/<id>/`;
  `paperpilot release gate --all` recomputes the gate files and CI fails on drift. Merge Part 8 PRs
  with a merge commit only (squash or rebase breaks the protocol/evidence commit checks). Re-chunking
  rewrites `data/eval/test.jsonl` labels via `eval_label`, which trips the gate's E6 check for released
  candidates: treat it as a new release decision, not a quiet rerun.
