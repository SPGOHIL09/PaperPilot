# PaperPilot

**RAG over AI research papers, with a retriever fine-tuned on the domain, measured honestly, and an MLOps pipeline that runs on your own machine.**

Ask questions like *"How does LoRA differ from prefix tuning, and which works better on small models?"* and get answers grounded in arXiv papers, with citations.

The point of the project: a RAG system whose retriever is fine-tuned on the domain and measured honestly. PaperPilot fine-tunes its own retriever (the hypothesis was that off-the-shelf embedding models struggle with dense ML jargon; Part 5 did not isolate that, it measured the gain on the [QASPER](https://allenai.org/data/qasper) benchmark and what part of it is the query format) and a cross-encoder reranker (Part 6, where most of the gain turned out to need no training), and comes with experiment tracking and evaluation gates in CI/CD. It runs locally; deploying it to the cloud is the next step (see the end of this page).

## Architecture

```mermaid
flowchart LR
    A[arXiv API] --> B[Ingest & parse]
    B --> C[Chunk]
    C --> D[(Qdrant: vector + BM25)]
    C --> E[Synthetic Q&A + QASPER]
    E --> F[Fine-tune embedder]
    F -->|MLflow registry| D
    U[User] --> G[FastAPI /v1/ask]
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
| 5 | [Fine-tune the embedding model](docs/parts/05-finetune-embedder.md): four bge-small variants (synthetic vs QASPER-train questions, in-batch vs mined hard negatives) chosen by a pre-registered rule; winner `qtr-hn` lifts dense Recall@5 on 1,284 held-out QASPER test questions from 0.548 to 0.712 (+0.164 [0.139, 0.189]), only about a third of the val gain is shown to be better question-to-passage matching (the model also partly learned the `(paper: title)` query format; the rest is not shown to be anything else); end-to-end strict correctness +0.033 [-0.021, 0.087], not significant; `base` stays the default retriever until Part 8 | ✅ |
| 6 | [Cross-encoder reranker](docs/parts/06-reranker.md): reranks the `base` dense top 50; three candidates (off-the-shelf `ms-minilm` and `bge-rr-base`, and `ft-minilm`, `ms-minilm` fine-tuned on 1,882 QASPER-train questions) chosen by a pre-registered rule with a new p95 latency limit (`bge-rr-base` failed it at 1.38 s); winner `ft-minilm` lifts Recall@5 on 1,284 held-out QASPER test questions from 0.548 to 0.842 (+0.294 [0.262, 0.326]) at p95 0.178 s per query, but the off-the-shelf cross-encoder alone gives +0.189 on test (64% of the gain) and on val only about 40% of fine-tuning's extra is shown to be question-to-passage matching (the rest is the query template and QASPER's label habits); val end-to-end strict correctness +0.168 [0.103, 0.231] with the unsupported-answer guardrail failing on interval width; registered as a candidate, `none` stays the default reranker until Part 8 | ✅ |
| 7 | [Serving](docs/parts/07-serving.md): a versioned FastAPI `/v1` API (search, cited answers, SSE streaming, feedback) with typed errors, 429 backpressure and startup guards, a static UI with clickable citations, a CPU-only non-root container next to Qdrant under Compose (1.58 GB arm64, 1.68 GB amd64 emulated; CI amd64 1.71 GB), and a verified private bundle (a clean-clone run on the same Mac reached a streamed, cited answer; the vectors were pushed from this Mac's index, not the bundle). Parity with the offline val rankings: P1 868/868 same top-10 order, P3 (`ft-minilm`) 99.88% same top-5 set; **P2 failed first** (Qdrant server with default HNSW: 96.43% against 98%) and passed after a disclosed post-hoc fix (`m=32`, `ef_construct=512`). Search p95 25.1 ms (server, rerun; 16.0 ms in the first run); **time to first token p95 6.26 s against a 2.5 s limit (missed; a diagnostic measured Ollama's prompt evaluation as 4.76 s of the 4.78 s median first token)**; the CPU container's search p95 missed on the first run (158 ms against 100 ms) but passed on the rerun (46.5 ms), so that miss did not reproduce and is unexplained (on a busy laptop a single p95 moved by several times between runs: 3.4x for the container; so p95 values are indicative); defaults stay `base` / `none` until Part 8 | ✅ |
| 8 | [CI/CD with evaluation gate & model promotion](docs/parts/08-promotion-ci.md) (merged, PRs #8 and #9): a release manifest in git (`configs/release.json`, `r1` = `base` / no reranker is the `production` release) with `paperpilot release gate / promote / rollback / sync-registry`, a pre-registered gate recomputed in CI from committed evidence, serving that reads the release (env override > release > defaults), and a CI pipeline that publishes a private image by digest only after an end-to-end test (the first push to `main` published an image; the package itself, its tags and attestations are not inspected yet). **First decision: a null result, `r2` (`base` + `ft-minilm`) is not promoted and `r1` stays.** Strict correctness on 339 fresh confirm questions +0.180 [0.129, 0.233] (R1 passed), but the unsupported-answer guardrail failed on interval width (upper bound +0.0657 against < +0.05; 0.1272 to 0.142, a paired test finds no difference, p about 0.62, and this sample is too small for the rule). The container parity and latency checks (D1, D2) were not run, so the digest chain (E2) is missing. Thread sweep: 8 torch threads had the lowest p50 (1,155 ms against 1,913 ms for torch's default of 11; load-confounded), now the compose default | ✅ |
| 9 | Cloud deployment | ⬜ |
| 10 | Monitoring, drift detection, retraining loop | ⬜ |
| 11 | Showcase: results table, demo video | ⬜ |

Each part has a write-up in [docs/parts/](docs/parts/): what it does, the concepts behind it,
and the design trade-offs.

New to RAG or MLOps? Start with the [concept guide](docs/concepts.md): the big ideas and how
they fit together.

## Results

Test split, dense search. Retrieval metrics are on the 1,284 QASPER test questions (404 papers);
answer correctness (`correctness_strict`, judge `correct-v2`) is on 200 test questions. Details and
caveats in [the Part 5 write-up](docs/parts/05-finetune-embedder.md#results) and
[the Part 6 write-up](docs/parts/06-reranker.md#results).

| Retrieval setup | Recall@5 | MRR@10 | nDCG@10 | p95 reranker latency (50 candidates, MPS) | Answer correctness (strict, n=200) |
|-----------|----------|--------|---------|------|--------------------|
| bge-small (baseline, the default) | 0.548 | 0.356 | 0.383 | - | 0.463 |
| bge-small fine-tuned (`qtr-hn`, candidate) | **0.712** (+0.164 [0.139, 0.189]) | 0.503 (+0.147) | 0.532 (+0.149) | - | 0.495 (+0.033 [-0.021, 0.087], not significant) |
| bge-small top 50 + fine-tuned cross-encoder reranker (`ft-minilm`, candidate) | **0.842** (+0.294 [0.262, 0.326]) | 0.662 (+0.306) | 0.657 (+0.274) | 0.178 s | 0.588 (+0.125 [0.057, 0.191]; report-only run, the `unsupported_answer` guardrail still fails on interval width) |

The reranker row is measured against the baseline row on the same candidates (the `base` top 50),
not on top of `qtr-hn`; whether the two stack was not run. In the reranker row, an off-the-shelf
`ms-minilm` alone gives +0.189 [0.160, 0.219] and the larger `bge-reranker-base` +0.103 but at 1.37 s
p95; the off-the-shelf share is 64% of the test gain (53% on val, global, full query; about two
thirds only when it reads the raw question within the stage-1 paper). The `ft-minilm` answer figure is
the same 200 test questions as the other rows (on val: strict correctness 0.445 to 0.613, +0.168
[0.103, 0.231], with the unsupported-answer guardrail failing on interval width). Both fine-tuned
rows are in-distribution for QASPER's query format.

Read the embedder row with these caveats: every QASPER query ends in `(paper: "<title>")`. Without that suffix
the whole-index gain is +0.006 [-0.009, 0.020], but that view sits at a floor (Recall@5 about 0.15
for every model). On val, about a third of the +0.152 is a within-paper question-to-passage gain; the
test two-stage view (paper found with the full query, passages ranked with the raw question,
+0.075) is an upper bound for that part. The answer-side unsupported-answer
guardrail did not pass on test (interval too wide at n=200). Future work is listed in the
[Part 5 doc](docs/parts/05-finetune-embedder.md#future-work) and the
[Part 6 doc](docs/parts/06-reranker.md#future-work).

## Quickstart

```bash
make install            # uv sync --extra ml + pre-commit hooks
cp .env.example .env    # defaults use local Ollama: ollama pull qwen2.5:7b llama3.1:8b (Groq key optional)
uv run paperpilot info  # show active config
make check              # lint + typecheck + tests
uv run dvc repro        # rebuild the pipeline: ingest -> chunk -> index (Part 6's stages were run by hand and recorded with `dvc commit`; only the `@qtr-hn` view-(c) stages have no lock entry, so a repro of them runs view (c). Retraining `ft-minilm` gives a new weights digest, and `reranker final` then refuses the old selection until `reranker select` is rerun)
uv run dvc metrics show # corpus, chunk and index statistics
uv run paperpilot search "How are the LoRA matrices initialized?"
```

Serve it (Part 7; needs the index, `ollama pull qwen2.5:7b`, and, for the reranker,
`models/reranker/ft-minilm`; details in the [Part 7 write-up](docs/parts/07-serving.md)):

```bash
uv run --extra ml paperpilot serve check   # load the service, run the startup guards (no HTTP)
uv run --extra ml paperpilot serve api     # http://127.0.0.1:8000 : the UI at /, Swagger at /docs
uv run paperpilot serve smoke              # health, ready, models, search, a streamed cited answer
PAPERPILOT_RERANKER=ft-minilm uv run --extra ml paperpilot serve api    # a candidate: labelled `candidate` in every response

# In containers (OrbStack or Docker): bundle -> Compose -> vectors -> smoke.
# The default bundle (354 MB) carries no vectors; add --with-index (about 1.1 GB) to ship them.
uv run paperpilot serve bundle --reranker ft-minilm --archive   # build the private bundle (arXiv text: keep it private)
uv run paperpilot serve fetch <bundle path or URL>              # verify every sha256, install in build/serving
docker compose up -d                                            # Qdrant + the CPU API (host Ollama via host.docker.internal)
uv run paperpilot serve push-index --to http://127.0.0.1:6333   # copy the vectors from this machine's embedded index, once
# On a clean machine, from a bundle made with --with-index (unit-tested, not run against Docker):
#   uv run paperpilot serve push-index --from build/serving/data/index/qdrant --to http://127.0.0.1:6333
#   (or the `docker compose run ... push-index --from /seed/qdrant` recipe in the compose.yaml header)
uv run paperpilot serve smoke
```

## Tech stack

Python 3.12 · uv · sentence-transformers · Qdrant · LiteLLM · MLflow · DVC · FastAPI · Docker · GitHub Actions · Prefect · Langfuse

## Data credits

- **QASPER** (Dasigi et al., 2021, [*A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers*](https://arxiv.org/abs/2105.03011), Allen Institute for AI) provides the human-written evaluation questions and evidence. It is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). PaperPilot's `data/eval/{val,test}.jsonl` contain questions and evidence text derived from it (queries are extended with the paper title; evidence is mapped to our chunks).

## Next step: cloud deployment

PaperPilot runs on your own machine today: everything above works locally (Quickstart), and the
container setup in Part 7 runs under Docker Compose. The next step is deploying it to the cloud.
That work is paused; it lives on the `part-9-cloud-deploy` branch (draft PR) and is not part of
`main`.
