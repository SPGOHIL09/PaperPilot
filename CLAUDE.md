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
- LLM calls go through LiteLLM using `settings.llm_model` (default: free Groq tier; Ollama for local).
- Log every experiment (params, metrics, artifacts) to MLflow.
- `make check` (ruff, mypy, pytest) must pass before a PR. Unit tests must not need network or GPU.

## Data contracts between parts
- Part 1 writes `data/processed/papers.jsonl`: one paper per line
  `{paper_id, title, authors, abstract, categories, published, sections: [{heading, text}]}`.
- Part 2 writes chunks `data/processed/chunks.jsonl`:
  `{chunk_id, paper_id, section, text}` and indexes them into Qdrant collection `settings.qdrant_collection`.
- Part 3 writes `data/eval/{train,val,test}.jsonl`: `{query, positive_chunk_ids, answer?, source}`,
  split by paper_id (no paper appears in more than one split).
