# PaperPilot

**Production RAG over AI research papers, with a retriever fine-tuned on the domain and a full MLOps pipeline.**

Ask questions like *"How does LoRA differ from prefix tuning, and which works better on small models?"* and get answers grounded in arXiv papers, with citations.

The point of the project: off-the-shelf embedding models struggle with dense ML jargon. PaperPilot fine-tunes its own retriever, measures the gain on the [QASPER](https://allenai.org/data/qasper) benchmark, and ships it with experiment tracking, evaluation gates in CI/CD, deployment and monitoring.

## Architecture

```mermaid
flowchart LR
    A[arXiv API] --> B[Ingest & parse]
    B --> C[Chunk]
    C --> D[(Qdrant: vector + BM25)]
    C --> E[Synthetic Q&A + QASPER]
    E --> F[Fine-tune embedder]
    F -->|MLflow registry| D
    U[User] --> G[FastAPI /query]
    G --> D
    D --> H[Rerank]
    H --> I[LLM answer + citations]
    I --> U
    G --> M[Tracing, metrics, drift]
    M -->|feedback| F
```

## Roadmap

| # | Part | Status |
|---|------|--------|
| 0 | Project setup: uv, config, CLI, lint, tests, CI | ✅ |
| 1 | [Data ingestion](docs/parts/01-ingest.md): arXiv API, HTML/PDF parsing, DVC | ✅ |
| 2 | [Chunking & hybrid search](docs/parts/02-chunk-index.md): Qdrant + BM25, RRF | ✅ |
| 3 | [Evaluation dataset](docs/parts/03-eval-dataset.md): QASPER + LLM-written synthetic questions (4,205), split by paper, retrieval metrics with bootstrap CIs, first baseline | ✅ |
| 4 | [Baseline RAG pipeline](docs/parts/04-rag-baseline.md): dense top-5 + qwen2.5:7b with `[n]` citations; answer quality vs oracle context (strict correctness 0.445 vs 0.625 with `correct-v2`, gap +0.180 [0.111, 0.246]; 0.600 vs 0.720 with the lenient `correct-v1`; retrieval is the lever), judge audit (`correct-v1` failed the pre-set 24/30 bar, `correct-v2` passed narrowly; audit labels are 29/30 by Claude, faithfulness judge not audited), faithfulness-judge bug found in review and fixed, null prompt-tuning result under a pre-registered protocol; runs logged to MLflow | ✅ |
| 5 | Fine-tune the embedding model | ⬜ |
| 6 | Fine-tune a reranker *(stretch)* | ⬜ |
| 7 | Serving: FastAPI, Docker Compose, UI | ⬜ |
| 8 | CI/CD with evaluation gate & model promotion | ⬜ |
| 9 | Cloud deployment | ⬜ |
| 10 | Monitoring, drift detection, retraining loop | ⬜ |
| 11 | Showcase: results table, demo video | ⬜ |

Each part has a write-up in [docs/parts/](docs/parts/): what it does, the concepts behind it,
and the design trade-offs.

New to RAG or MLOps? Start with the [concept guide](docs/concepts.md): the big ideas and how
they fit together.

## Results

*Filled in after Part 5.*

| Retriever | Recall@5 | MRR@10 | nDCG@10 | Answer correctness |
|-----------|----------|--------|---------|--------------------|
| bge-small (baseline) | – | – | – | – |
| bge-small (fine-tuned) | – | – | – | – |

## Quickstart

```bash
make install            # uv sync --extra ml + pre-commit hooks
cp .env.example .env    # defaults use local Ollama: ollama pull qwen2.5:7b llama3.1:8b (Groq key optional)
uv run paperpilot info  # show active config
make check              # lint + typecheck + tests
uv run dvc repro        # rebuild the pipeline: ingest -> chunk -> index
uv run dvc metrics show # corpus, chunk and index statistics
uv run paperpilot search "How are the LoRA matrices initialized?"
```

## Tech stack

Python 3.12 · uv · sentence-transformers · Qdrant · LiteLLM · MLflow · DVC · FastAPI · Docker · GitHub Actions · Prefect · Langfuse

## Data credits

- **QASPER** (Dasigi et al., 2021, [*A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers*](https://arxiv.org/abs/2105.03011), Allen Institute for AI) provides the human-written evaluation questions and evidence. It is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). PaperPilot's `data/eval/{val,test}.jsonl` contain questions and evidence text derived from it (queries are extended with the paper title; evidence is mapped to our chunks).
