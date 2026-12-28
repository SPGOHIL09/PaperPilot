# Part 7: Serving (HTTP API, static UI, container, private bundle)

**Status: protocol only.** This file currently holds the **Goal** and **Protocol (pre-registered)**
sections. They were written before any parity or latency measurement ran, and they state decisions
and thresholds, not results. The commit that adds this file is recorded as `protocol_commit` in
`metrics/serving/*.json`; later edits to this file do not move it.

## Goal

Turn the retrieval, reranking and generation code that the CLI and the evals already use into an
HTTP service, and make that service **production ready and runnable on another computer**.

What "done" means:

- One HTTP service that serves **the same code** the CLI and the evals use (no second
  implementation). The retriever, the reranker and the LLM are chosen by `Settings`, and the
  service reports the **model digests** it is serving.
- It runs natively on this Mac (MPS, with embedded Qdrant or a native Qdrant server) and
  **CPU-only in a container** next to a Qdrant server.
- A static HTML/JS page, served by FastAPI, streams answers with clickable `[n]` citations and
  passage cards.
- A clean checkout of the repo plus a **private bundle** reaches a working service with
  `docker compose up` (the "fresh machine test", F1 below, done on a clean clone under OrbStack).
- Defaults stay `base` retriever and `none` reranker until Part 8. A candidate (for example
  `ft-minilm`) can be turned on only through the environment and is labelled `candidate` in
  responses.

Decisions approved by the project owner: **OrbStack** as the local container runtime, a **static
page** served by FastAPI as the UI, a **private model/index bundle** for distribution.

### What "production ready" means in Part 7

In scope:

- a small, CPU-only, non-root image with pinned dependencies;
- health and readiness endpoints;
- all configuration through environment variables, and no secrets in the image;
- typed errors, request ids and timeouts;
- 429 backpressure when the service is busy;
- an optional API key;
- request and feedback logs;
- startup guards that refuse a wrong index or model;
- CI that builds the image.

Not in Part 7 (left to Part 8, 9 or 10): TLS and a domain, per-IP rate limits, autoscaling, a
managed cloud deployment, metrics/traces/drift monitoring, registry-driven promotion, public
hosting.

## Protocol (pre-registered)

### API

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness |
| `GET /ready` | readiness (index and models loaded, guards passed) |
| `GET /v1/models` | the retriever, reranker and LLM in use, with digests and the `candidate` label |
| `GET /v1/papers` | the paper catalog |
| `POST /v1/search` | retrieval (and optional reranking) only |
| `POST /v1/ask` | retrieval + generation, one JSON reply |
| `POST /v1/ask/stream` | the same, streamed as server-sent events (SSE over POST via `fastapi.sse`) |
| `POST /v1/feedback` | thumbs/comment on an answer, written to the feedback log |

Request and response bodies are pydantic schemas carrying `citations`, `passages`, `timings` and
`models`.

**Typed errors** (every error body has a machine-readable code and the request id):

| Status | Codes |
|---|---|
| 401 | `unauthorized` |
| 404 | `unknown_paper` |
| 422 | `validation_error`, `mode_unavailable`, `context_too_long` |
| 429 | `busy`, `llm_rate_limited` |
| 500 | `internal_error` |
| 502 | `llm_bad_reply` |
| 503 | `llm_unavailable`, `not_ready` |
| 504 | `llm_timeout` |

**Concurrency model:** one uvicorn worker; one lock around retrieval; a semaphore around
generation that returns 429 `busy` instead of queueing without bound.

### Startup guards

Run at startup; with `serve_strict` set, a failed guard stops the service instead of logging.

1. **Manifest check:** the index manifest must match the configured retriever and collection.
2. **Vector-space self-check:** re-embed 16 stored points with the configured model; the minimum
   cosine similarity to the stored vector must be **>= 0.999**. This catches a wrong or modified
   embedding model against an index built by another one.
3. **Optional expected digests:** if the environment gives expected model digests, the loaded
   models must match.

**Paper-scoped questions** use the format that was measured in Parts 4 to 6, the
` (paper: "<title>")` suffix on the question. There is **no hard filter** on `paper_id`.

### Index in containers and distribution

- **Index in containers:** a Qdrant server run by Compose. `serve push-index` **copies the existing
  vectors** (no re-embedding) into the server; the manifest is stored in the collection metadata.
- **Bundle:** `serve bundle` creates a private bundle with the models, the BM25 index, the paper
  catalog, a Qdrant snapshot or a push source, and `bundle.json` with a sha256 per file and the
  model digests. `serve fetch` downloads and verifies it from `Settings.serve_bundle_url` (a path,
  a `file://` URL or `https`). Another computer then needs only the repo, the bundle and an LLM
  endpoint.
- **Licensing:** the bundle contains arXiv paper text, so it is **private**. A public release
  would be models plus a rebuild script only.
- **LLM:** any LiteLLM endpoint, set by configuration. On a Mac, a host Ollama reached through
  `host.docker.internal` (Docker cannot use Metal); a hosted model with a key; a mock for tests and
  CI.

### Thresholds (set now; val only, the test split is never touched)

A **parity** miss blocks the PR. A **latency** miss is reported and analysed, not hidden.

**Parity**

| ID | Setup | Reference | Pass |
|---|---|---|---|
| P1 | embedded Qdrant, `base`, dense, no rerank, native MPS, all 868 QASPER val queries | `data/eval/rankings/val-base.jsonl` | same top-10 **order** on **>= 99%** of queries; Recall@5 **equal** |
| P2 | Qdrant server (HNSW), same queries | same file | same top-5 **set** on **>= 98%**; Recall@5 within **0.005** |
| P3 | `ft-minilm` on `base` candidates (server, MPS) | `data/rerank/val/base/ft-minilm.jsonl` | same top-5 **set** on **>= 97%**; a CPU run is reported only |

**Latency and footprint** (measured on this Mac)

| ID | Measurement | Threshold |
|---|---|---|
| L1 | `/v1/search`, dense, no rerank, server mode, concurrency 1, n=200, first 20 warm-up queries excluded | p95 **<= 100 ms** (embedded reported alongside) |
| L2 | `/v1/search` with `ft-minilm` | p95 **<= 350 ms** on MPS; on CPU (`PAPERPILOT_DEVICE=cpu`, a proxy for the container) reported, and flagged if above Part 6's 1.0 s limit |
| L3 | `/v1/ask/stream` with a warm local Ollama, n=50 | time-to-first-token p95 **<= 2.5 s**; total p95 reported |
| L4 | time to ready | reported: native embedded, native server, container |
| L5 | `/v1/search`, concurrency 4 | requests/s and p95 reported |

**Packaging and the fresh-machine test**

| ID | Check | Pass |
|---|---|---|
| C1 | CI amd64 image | **<= 2.0 GB**, non-root, `/health` answers within **15 s** with no models mounted |
| C2 | `paperpilot serve smoke` natively; the CI compose smoke | both pass |
| F1 | **fresh-machine test:** a clean clone of the repo on this Mac under OrbStack, with no repo `data/` or `models/`, only the bundle and an LLM endpoint | reaches a **streamed, cited answer** using only documented commands |

Also required: `make check` green; every endpoint and every error path has a `TestClient` test; an
**OpenAPI snapshot test** protects the contract.

### Disclosures

- Parity numbers use val queries that the model-selection work also used. They are a parity
  check, **not a held-out claim**.
- **CPU latency has never been measured before Part 7**; the 1.0 s limit comes from Part 6's MPS
  measurement.
- **Hybrid search with the reranker was never measured**, so the default stays dense.
- Raw-question global retrieval (no paper title) sits at a floor, so the UI **must not show
  headline numbers**.
- Embedded Qdrant locks its folder: CLI `search` and `ask` fail while the API runs embedded.
- **Never point eval commands at the Qdrant server**: they write DVC-tracked outputs.
- Serving uses only an **in-process answer cache**, never `data/rag/llm_cache`.
- The weights and the index exist only on this Mac until the bundle is distributed.

### Defaults and registration

Defaults stay `base` / `none` until Part 8. Candidates are reachable only through the environment
and are labelled `candidate`; promotion through a registry is Part 8.

### Run isolation

Part 7 never writes Part 4, 5 or 6 outputs. Its metrics go to `metrics/serving/`.

### Pre-registration order

This section is committed **before any parity or latency run**. These may come before it: code,
unit tests, the image build, `serve push-index` and bundling. The commit hash of this protocol is
recorded as `protocol_commit` in `metrics/serving/*.json`.

## Results, concepts, design decisions, interview notes, Go deeper

To be written after the parity and latency runs. This file stays protocol-only until then.
