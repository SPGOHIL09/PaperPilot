# Part 7: Serving (HTTP API, static UI, container, private bundle)

This file was written in two steps. The **Goal** and **Protocol (pre-registered)** sections were
committed (`6e709c1`) before any parity or latency measurement ran; they state decisions and
thresholds, not results, and are kept as they were, except for one clarification note in the
bundle bullets (marked as added later). Everything after the Protocol was written after the runs.
`6e709c1` is recorded as `protocol_commit` in `metrics/serving/*.json` (the code takes it from the
commit that added this file, so later edits do not move it).

**Status: done on this branch.** Every number is in: the CI amd64 image size (C1) came from the PR's CI run
(1.71 GB). After the first runs, the metrics files were rerun on the final code (commit
`d241726`): the parity files, the embedded and server base runs and the CPU rerank run carry that
commit in `app_git_commit`. Three files do not: `bench-native-mps-server-rerank.json` stays at the
earlier rerun on `528287a` (it holds the L3 stream run, which was not repeated);
`bench-docker-cpu-server.json` says `app_git_commit: "unknown"` because the image was built
earlier and not rebuilt (see Results); and `parity-native-mps-server-hnsw-default.json`, the
hand-renamed copy of the first, failing P2 run, also says `"unknown"`. Latency moved noticeably
between the first runs and the rerun (several times for the container); both are reported. Two diagnostics (`diag-ttft.json`,
`diag-container-embed.json`) were added afterwards and change two explanations I had written as
guesses.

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

> *Clarification added after the runs; the text above is unchanged.* "a Qdrant snapshot or a push
> source" and "needs only the repo, the bundle and an LLM endpoint" were looser than what F1
> showed. The default bundle holds **no vectors** (`bundle.json` records `qdrant.included: false`),
> so F1 as run pushed them with `serve push-index` from this Mac's embedded index. Part 7 has no
> command that creates or restores a Qdrant snapshot. Added afterwards: the opt-in
> `serve bundle --with-index` (about 1.1 GB) ships the embedded index folder `data/index/qdrant`
> plus `data/index/manifest.json`, and `serve push-index --from <bundle>/data/index/qdrant` seeds a
> Qdrant server from it, so a clean machine can seed itself; `compose.yaml` documents the recipe.
> That exact path is unit-tested but was not run against Docker. See F1 in the Results.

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

## The result in 30 seconds

- The HTTP service runs **the same code** as the CLI and the evals, and the parity checks show it
  returns the same rankings. Over the 868 QASPER val questions: embedded Qdrant gives the same
  top-10 **order** for 868 of 868 (P1, Recall@5 0.5138 on both sides); the `ft-minilm` reranker
  behind the API gives the same top-5 **set** for 867 of 868 (P3, 99.88%, Recall@5 0.818 on both
  sides).
- **One pre-registered check failed first.** P2 (Qdrant server, HNSW) with Qdrant's default index
  settings matched the exact ranking's top-5 set on only 96.43% of questions (limit 98%) and
  lost 0.0069 Recall@5 (limit 0.005); on the synthetic questions it lost 0.0324. The fix was made
  **after** the miss: a larger HNSW graph (`m=32`, `ef_construct=512`, rebuilt in about 3 minutes)
  gave 100% and identical Recall@5. The thresholds did not move, the first result is kept in
  `metrics/serving/parity-native-mps-server-hnsw-default.json`, and the fix is a deviation, not a
  clean pass.
- Latency on this Mac (current rerun): `/v1/search` against a Qdrant server takes a p95 of
  **25.1 ms** (limit 100 ms; embedded Qdrant, a different code path: 279 ms, report-only). With
  `ft-minilm` the p95 is 209.0 ms on MPS (limit 350 ms) and 1,018.9 ms on CPU, which is now above
  Part 6's 1.0 s flag (report-only). **One latency limit is missed:** streamed answers reach the
  first token at a p95 of **6,261 ms against 2,500 ms** (p50 5,150 ms). A diagnostic that called
  Ollama directly measured why: about 4.76 s of a 4.78 s median first token is Ollama evaluating
  the roughly 1,500-token prompt (about 318 tokens/s); retrieval (about 0.29 s) is separate.
  **Latency varied run to run** on this interactive laptop (a load average of about 3 to 4 was
  seen during the session; it was not recorded per run). The first
  results missed a second limit, the CPU container's search p95 of 158 ms against 100 ms; the rerun
  gave 46.5 ms and **did not reproduce the miss**. I cannot say what caused the 158 ms (machine
  load is the likeliest, not shown), and I do not claim it is fixed. No miss blocks the PR under
  the protocol; none was reported away.
- It runs in a **non-root, CPU-only container** (1.58 GB arm64, 1.68 GB amd64 under emulation,
  against 2.0 GB) next to a Qdrant server under Docker Compose. A **fresh-machine test** (a clean
  clone, a verified 354 MB private bundle, Compose, vectors pushed, Ollama on the host) ended in a
  streamed, cited answer. Honest limit: it was the same Mac, and the vectors were pushed from this
  Mac's embedded index because the default bundle carries none. A later option,
  `serve bundle --with-index`, lets a clean machine seed itself; it is unit-tested but was not run
  against Docker.
- The default retriever stays `base` and the default reranker `none` until Part 8. Candidates are
  switched on only through the environment and are labelled `candidate` in every response.

## What the part produces

| Artifact | What it is |
|---|---|
| `src/paperpilot/serving/` | the API, its logic, startup guards, Qdrant push, bundle, benchmark, parity and smoke tools, and the static UI (`ui/`) |
| `docker/api.Dockerfile`, `compose.yaml`, `.github/workflows/ci.yml` (job `docker`) | the CPU-only non-root image, the Qdrant + API stack, and the CI job that builds the amd64 image and checks it |
| `tests/test_serving_*.py`, `tests/fixtures/openapi_v1.json` | unit and `TestClient` tests, and the OpenAPI snapshot that protects the contract (no network, no GPU) |
| `metrics/serving/parity-<profile>.json` | the parity checks: `native-mps-embedded` (P1), `native-mps-server` (P2, passing run), `native-mps-server-rerank` (P3). `parity-native-mps-server-hnsw-default.json` is not a profile: it is a hand-renamed copy of the failed first P2 run (its `profile` field still says `native-mps-server`), kept on purpose |
| `metrics/serving/bench-<profile>.json` | the latency runs: `native-mps-embedded`, `native-mps-server`, `native-mps-server-rerank` (stream), `native-cpu-server-rerank`, `docker-cpu-server` |
| `metrics/serving/diag-ttft.json`, `diag-container-embed.json` | two diagnostics run after the benchmarks, not protocol checks: where the first-token wait goes (Ollama called directly, 20 val queries) and why query embedding is slow inside the container (thread count) |
| MLflow experiment `serving` | one run per parity or benchmark invocation, with the protocol commit and the served model digests as tags (local store, not committed) |
| `build/serving/` (git-ignored, private) | the bundle: models, BM25 index, paper catalog, `bundle.json` with a sha256 per file |
| `data/serving/requests-YYYYMMDD.jsonl`, `feedback.jsonl` | the request and feedback logs (default `serve_log_dir`) |
| `playground/part7_try_it.py` | the hands-on exercises at the end of this file (git-ignored) |

Commands (all under `paperpilot serve`; run from the repo root):

```bash
uv run --extra ml paperpilot serve check          # load the service as the API would, run the guards, print /v1/models
uv run --extra ml paperpilot serve api            # http://127.0.0.1:8000 : UI at /, Swagger at /docs
uv run paperpilot serve smoke                     # health, ready, models, search, a streamed cited answer (--no-llm skips it)
uv run paperpilot serve openapi > openapi.json    # the contract; nothing is loaded
uv run paperpilot serve push-index --to http://127.0.0.1:6333 [--force]   # copy the vectors from this machine's embedded index into a Qdrant server
uv run paperpilot serve push-index --from build/serving/data/index/qdrant --to http://127.0.0.1:6333   # same, from a fetched bundle made with --with-index
uv run paperpilot serve bundle --reranker ft-minilm --archive              # build the private bundle (+ .tar and .sha256), no vectors (354 MB)
uv run paperpilot serve bundle --reranker ft-minilm --with-index --archive # also ship data/index/qdrant + data/index/manifest.json (about 1.1 GB)
uv run paperpilot serve fetch <path | file:// | https://...>               # verify every sha256, install in build/serving
uv run --extra ml paperpilot serve parity --profile native-mps-server      # P1/P2/P3 against the committed rankings (val only)
uv run paperpilot serve bench --profile native-mps-server --endpoint search --n 200   # latency (also stream, ask)
docker compose up -d                              # Qdrant + API (needs the bundle in build/serving and the vectors pushed)
```

Configuration is environment variables only (`PAPERPILOT_*`, through `Settings`): for example
`PAPERPILOT_QDRANT_LOCATION=http://qdrant:6333`, `PAPERPILOT_RERANKER=ft-minilm`,
`PAPERPILOT_DEVICE=cpu`, `PAPERPILOT_SERVE_API_KEY`, `PAPERPILOT_SERVE_STRICT`,
`PAPERPILOT_SERVE_MAX_CONCURRENT_ANSWERS` (default 2), `PAPERPILOT_LLM_API_BASE`. No secret is in
the image or in `compose.yaml` (keys are passed through from the shell).

**What one request looks like.** `POST /v1/ask/stream` answers with server-sent events in this
order: `meta` (request id, the query actually sent to the retriever, models used), `passages` (the
retrieved context, **before** generation starts), any number of `token` events, then `answer` (the
full `AskResponse` with citations, timings and the `cached` flag). A failure after the stream has
opened arrives as one `error` event carrying the status and the typed code. Each passage carries
its `score`, `score_kind` (`cosine`, `bm25`, `rrf` or `reranker`), its `stage1_rank` and, after the
answer, whether it was `cited`. The UI shows the passage cards while the LLM is still reading.

The page has a light and a dark theme. It follows the system setting until the toggle in the top-right
corner is used; that choice is kept in memory only, so a reload goes back to the system theme. At
first only the question card is visible; the Answer, Passages and Models panels appear with the first
question. Errors and the "LLM was not reachable" warning show inside the question card, because the
Answer panel is still hidden when the page loads.

How the code is organised (`src/paperpilot/serving/`):

| Module | Role |
|---|---|
| `app.py` | FastAPI app: routes, request-id middleware, error handlers, API-key dependency, SSE endpoint, the static UI mount |
| `service.py` | `ServingService`: search, ask and the streamed events, with the retrieval lock and the generation semaphore; the in-process answer cache. It calls `Retriever.search`, `RerankingSearcher` and `RagPipeline`, so no second implementation exists |
| `schemas.py`, `errors.py` | request and response bodies; the typed errors (status, code, message) |
| `loader.py`, `qdrant.py` | build the service and run the startup guards; connect to a Qdrant server, `push_collection`, `selfcheck`, the HNSW constants |
| `llm.py`, `redact.py` | streaming LiteLLM client (retry only before the first token), provider errors mapped to typed errors, secrets redacted |
| `requestlog.py` | JSONL request and feedback logs |
| `bundle.py`, `fetch.py` | build and verify the private bundle |
| `parity.py`, `bench.py`, `smoke.py` | P1-P3, L1-L5 and C2, writing `metrics/serving/*.json` and MLflow runs |
| `ui/` | `index.html`, `app.js`, `sse.js`, `math.js` (added in Part 11), `style.css`: plain JS, no build step, no external requests |

## Results

All numbers are on the val split (the test split is never touched in Part 7), on this Mac
(Apple silicon, MPS), from `metrics/serving/*.json` unless stated. Latencies are client-side wall
time; p95 is nearest rank. "QASPER" is the 868 human-written val questions; "synthetic" the 185
LLM-written ones. The parity gate is decided on the QASPER questions.

### Parity (a miss here blocks the PR)

| ID | Setup | Reference | Result | Status |
|---|---|---|---|---|
| P1 | embedded Qdrant, `base`, dense, MPS | `data/eval/rankings/val-base.jsonl` | same top-10 **order** 868/868 (100%, limit 99%); Recall@5 0.5138 on both sides; synthetic 185/185 | **pass** |
| P2, first run | Qdrant server, Qdrant default HNSW (`m=16`, `ef_construct=100`) | same file | same top-5 **set** 837/868 = **96.43%** (limit 98%); Recall@5 0.5069 against 0.5138, **-0.0069** (limit 0.005); synthetic 148/185 = 80.0%, Recall@5 -0.0324 | **fail** |
| P2, after the fix | same, collection rebuilt with `m=32`, `ef_construct=512` | same file | 868/868 = 100%; Recall@5 identical; synthetic 185/185 | pass, **after a post-hoc fix** |
| P3 | server, `ft-minilm` over `base` candidates, MPS | `data/rerank/val/base/ft-minilm.jsonl` | same top-5 set 867/868 = **99.88%** (limit 97%); Recall@5 0.818 on both sides; synthetic 179/185 = 96.76% | **pass** |

A CPU run of P3 (reported only in the protocol) was not made. The three passing parity files were
rerun on the final code (`d241726`) and gave the same results as the first runs (P1 100%, P2 100%,
P3 99.88%). `parity-native-mps-server-hnsw-default.json` is a hand-renamed copy of the first,
failing P2 run, so it still says `app_git_commit: "unknown"`.

**The P2 story, in order.** (1) Embedded Qdrant (P1) searches by brute force, so it can match the
offline ranking exactly, and does. (2) A Qdrant *server* builds an HNSW graph, an approximate
index, and with Qdrant's defaults it returned a different top-5 *set* for 31 of 868 QASPER
questions. About 6 of the 868 lost their hit (446 hits became 440). (3) The result was written to
`parity-native-mps-server-hnsw-default.json` (a hand-renamed copy of that run's
`parity-native-mps-server.json`, whose `profile` field still says `native-mps-server`) and the
check was marked `fail`. (4) The collection
was rebuilt with a larger graph, `m=32` and `ef_construct=512` (constants `HNSW_M` and
`HNSW_EF_CONSTRUCT` in `serving/qdrant.py`; the search-time effort defaults to `ef_construct`,
which is why a bigger build also searches harder), pushed with `--force` (about 3 minutes), and
the same check rerun: 100%.

Read it with these qualifiers:
- This is a **deviation made after a pre-registered miss**. The thresholds (98%, 0.005) were not
  changed, but the fix was chosen after seeing the failure, on the same val questions that judge it,
  so the pass is weaker evidence than a first-time pass would have been.
- Two knobs changed at once (`m` and `ef_construct`), and the search effort followed
  `ef_construct`, so I cannot say which one mattered.
- Why the default graph misses is my reading, not something I tested: the chunks of one paper
  (about 87 per paper on average, `metrics/chunk.json`) sit close together, so the fifth and sixth results of a question are often a
  near tie, and an approximate search that skips one true neighbour changes the top-5 set.
- Parity is checked on the dense mode only (the reranker check uses the same dense stage 1), on
  val questions that Part 5 and 6 used for selection. It is a parity check, **not a held-out
  claim**.

### Latency and footprint (a miss is reported, not hidden)

| ID | Setup | Result | Limit | Status |
|---|---|---|---|---|
| L1 | `/v1/search`, dense, Qdrant server, MPS, c=1, n=200 | p50 22.4 ms, **p95 25.1 ms** (first run: 16.0 ms) | 100 ms | **pass** |
| L1, alongside | same, embedded Qdrant | p50 226.2 ms, p95 279.0 ms (first run: 148.3 ms) | report | report-only |
| L1, container | same, `docker-cpu-server` (embedding on CPU in the OrbStack VM, no reranker) | p50 41.5 ms, **p95 46.5 ms** (max 50.2). **First run: p50 87.3 ms, p95 158.5 ms (max 328.6), a miss that did not reproduce** | 100 ms | **pass on the rerun; the first run missed** |
| L2 | `/v1/search` + `ft-minilm`, MPS | p50 200.2 ms, p95 **209.0 ms** (the `528287a` run kept; first run: 230.6 ms) | 350 ms | **pass** |
| L2, CPU | same, `PAPERPILOT_DEVICE=cpu` (native, proxy for the container) | p50 944.8 ms, p95 **1,018.9 ms** (first run: 976.4 ms) | flag above 1,000 ms | **flagged** (report-only), by 19 ms |
| L3 | `/v1/ask/stream`, warm local Ollama `qwen2.5:7b`, `ft-minilm`, n=50 | time to first token p50 5,150 ms, **p95 6,261 ms**; total p50 6,725 ms, p95 8,619 ms; 50 of 50 ok, 0 cached | TTFT p95 2,500 ms | **miss** |
| L4 | time to ready (sum of the service's own startup steps) | 29.6 s embedded; 7.7 s server; 8.5 s server + reranker; 7.8 s CPU + reranker; 4.3 s container. The retriever step, which loads the model (and, embedded, opens the local index), took 23.5 s embedded, 6.2 s server, 5.5 s CPU and 3.3 s container; in the first runs the retriever step was 15.6 s embedded, 16.9 s server and 4.3 s container (totals 17.6, 20.4 and 8.1 s). Compared step to step, the retriever step moved from 16.9 to 6.2 s on the server and from 15.6 to 23.5 s embedded, so it varies a lot between runs on the same Mac and the cause is not isolated | report | report-only |
| L5 | `/v1/search`, c=4 | see the table below | report | report-only |

**Which commit produced which file.** The base runs (`bench-native-mps-embedded.json`,
`bench-native-mps-server.json`), the CPU rerank run (`bench-native-cpu-server-rerank.json`) and the
three parity files were rerun on the final code, commit `d241726`, and say so in `app_git_commit`.
Two files differ. `bench-native-mps-server-rerank.json` (L2 on MPS, L3, its L4 and the L5 row below)
stays at the earlier rerun on `528287a` (after the review fixes); it holds the search and the
stream runs together, with Ollama up throughout, and was not repeated. `bench-docker-cpu-server.json`
was rerun against the already-built container, and still says `app_git_commit: "unknown"`, because
the image was built earlier and not rebuilt for the rerun, so I cannot tie it to a commit from the
file. Every backup copy of the first-run files is stamped `app_git_commit: "unknown"`, so the first
runs are `"unknown"`-stamped; they are quoted in brackets above only as the variance record, and the
committed files now hold the rerun. One first-run figure cannot be checked from the files: the
230.6 ms MPS rerank L2 p95 (the backup of that file equals the current one), so it comes from my
notes of the first run, not from a file.

**Run-to-run variance.** The same benchmark gave different numbers on two occasions on an
interactive laptop (a load average of about 3 to 4 was seen during the session, not recorded per
run; other work was running): embedded search p95 148 -> 279 ms (1.9x); server L1 16.0 -> 25.1 ms
(1.6x); CPU rerank L2 976 -> 1,018.9 ms (this crossed the 1.0 s flag); MPS rerank L2 230.6 ms
(first run) against 209.0 ms (`528287a`, kept). The container went the other way: L1 p95 158.5 ->
46.5 ms (3.4x), and L5 (concurrency 4) p95 971 -> 161.7 ms (6x), throughput 8.0 -> 27.2 requests/s
(3.4x). I read this as noise from machine load, which I did not control or measure; it is not
shown. On a shared machine a single p95 can be off by several times (3.4x for the container L1 here,
6x at c=4). Repeat the run, report the spread, keep the threshold fixed. No threshold changed because
of the variance. No latency check gates anything (only parity does); for the latency checks with a
pass/fail limit on MPS (L1, L2) the verdict was the same on both runs, and the CPU rerank is
report-only on both (it is only now flagged). The one verdict that did flip is the container's L1,
from a miss to a pass.

**L3, the one that matters to a user.** Retrieval plus reranking takes a few tenths of a second,
so almost all of the 5.1 s median wait is **after** the passages are chosen. I first wrote that this
was the 7B model reading its prompt in Ollama and said I had not timed it. It is now measured
(`diag-ttft.json`: 20 val QASPER questions, k=5, reranker on, the API's prompt sent straight to
Ollama, Ollama's own timings): median first token 4,777 ms, of which **prompt evaluation was 4,760
ms**; the prompt was about 1,518 tokens (p50), evaluated at about 318 tokens/s; decoding ran at about
29 tokens/s (a median of 53.5 tokens in 1.8 s); model load was about 1 ms except in the first row
(5.8 s, the max). Retrieval in the same script took 286 ms median (p95 421 ms), which is separate and
also higher than the L2 figure, another sign of how much the machine's load matters. 4.78 s plus
0.29 s is about 5.06 s, close to the 5.15 s the API measured over 50 questions. The diagnostic's
20 questions are val QASPER questions 21 to 40, a subset of the 50 that L3 used (the benchmark takes
`queries[warmup:warmup+n]`, questions 21 to 70). The benchmark file keeps no per-query timings, so
the two cannot be compared question by question and the agreement is only rough. So "prompt prefill dominates the first token" is a measurement
now, not an inference, and the L3 miss (p95 6.26 s against 2.5 s) stands: the first-token p95 is
the same story, with the p95 of prompt evaluation alone at 5.4 s. Levers I have **not**
applied: a shorter prompt or fewer passages (prefill time follows prompt length), a faster model or
a GPU, and prompt (prefix) caching. On the last: Ollama already reuses a matching KV prefix
automatically, but that helps little here because only the instruction header is shared between
questions (the passages differ), and Ollama documents `prompt_eval_duration` as the time spent
evaluating uncached prompt tokens. What the design does about it: the `passages` event arrives
before generation, so the UI shows the cited sources while the model is still reading. The limit
was missed by about 2.5 times at p95 and the cause is the generator, not the serving code. Under the
protocol a latency miss is reported and analysed, and does not block the PR.

**L1 in the container.** Docker on a Mac cannot use Metal, so the container embeds queries on CPU
inside the OrbStack Linux VM. The first run's L1 was a miss (p95 158.5 ms against 100 ms; p50 87 ms,
and at c=4 the max reached 2.1 s). **The rerun did not reproduce it**: p95 46.5 ms, passing. So
the 158 ms miss is unexplained, with machine load the likeliest cause, unproven, and I report both
runs rather than calling it fixed. I had guessed that the container's CPU was simply slower inside
the Linux VM. A diagnostic (`diag-container-embed.json`: single-query embedding on CPU, 59 val
questions after one warm-up, the same code and the served base weights) **corrects that guess**: query embedding
took a p50 of **48.8 ms in the container with torch's default 11 threads**, against 10.2 ms on the
host (5 threads) and **10.3 ms in the container with `OMP_NUM_THREADS=5`** (15.4 ms with 2). So the
container is not a slower CPU; it is the thread count (too many threads for the work): torch used
11 threads for one short query. The mechanism, as I understand it and did not test: with 11 threads
each small operation is split into tiny pieces and all of them must finish before the next one
starts, so the slowest thread sets the pace; on a busy host some cores are not really free, so
threads wait on each other, and capping the pool removes the stragglers. That explains at most
about 40 ms (48.8 - 10.3) of per-request time, not the whole 158 ms, and the diagnostic file says
so. Nothing was changed because of it: no thread cap exists in the code, the Dockerfile or
`compose.yaml`; capping torch threads in the image or in `Settings` is a candidate follow-up, not
done. Cautions: the diagnostic was a stand-alone script, not the API, and no timestamp was recorded
for it. The rerun's whole-request p50 (41.5 ms) is below the diagnostic's embedding-only p50
(48.8 ms), so the two do not line up. The likeliest reading is that the cost of 11 threads depends
on how busy the host is, and the diagnostic and the rerun ran at different times; so "about 40 ms"
is a bound under the diagnostic's conditions, not a constant. The diagnostic loaded the served base embedder
(`BAAI/bge-small-en-v1.5`, the `Settings` default through `make_encoder`, from the bundle mounted in
the container); its first note wrongly said `qtr-hn` and was corrected. The script was not saved in
the repo. The protocol gave CPU
a reporting rule for L2 but none for L1, so the container profile fell under the 100 ms limit meant
for MPS.

**L5, concurrency 4** (`/v1/search`, n=200, same questions at each level; current rerun, with the
first run's container figures quoted separately below):

| Profile | c=1 requests/s | c=4 requests/s | p50 c=1 -> c=4 | p95 at c=4 |
|---|---|---|---|---|
| MPS, embedded Qdrant | 4.25 | 4.62 | 226.2 -> 885.2 ms | 991.9 ms |
| MPS, Qdrant server | 44.2 | 47.8 | 22.4 -> 83.9 ms | 88.4 ms |
| MPS, server + `ft-minilm` (`528287a`) | 5.01 | 5.01 | 200.2 -> 796.4 ms | 830.5 ms |
| CPU native, server + `ft-minilm` | 1.06 | 1.05 | 944.8 -> 3,791.0 ms | 3,981.8 ms |
| container (CPU), server (`app_git_commit` unknown) | 24.0 | 27.2 | 41.5 -> 146.0 ms | 161.7 ms |

For the container the first run had 10.1 -> 8.0 requests/s, p50 87.3 -> 428.2 ms and a p95 of
971.2 ms at c=4; the rerun has 2.4 to 3.4 times the throughput and a p95 about 6 times lower, and the
drop in rate at c=4 did **not** reproduce either (it rose from 24.0 to 27.2). I have no explanation
for either run beyond machine load and the thread count above.

Four clients do **not** do four times the work: throughput stays flat (44.2 to 47.8 requests/s on
the server), which is what serialised work looks like, and each request waits about four times as
long (p50 22.4 -> 83.9 ms, 3.7 times). The retrieval lock is the designed serialisation point:
query encoding, search and reranking share one model each, so they run one at a time. Two cautions.
Little's law (47.75 per second x 83.1 ms mean = about 4 in flight) only confirms that the numbers
are consistent with 4 closed-loop clients; with 4 client threads the count is 4 by construction,
so it does not prove the lock is the cause. And one MPS device would serialise the work too; I did
not run a version without the lock. More clients only lengthen the queue, which is why generation is
limited separately and returns 429 instead of waiting (see the concurrency model in the Protocol).

### Packaging and the fresh-machine test

| ID | Check | Result | Status |
|---|---|---|---|
| C1, local | image size (uncompressed filesystem), non-root, `/health` with an empty bundle | **1.58 GB** (arm64), **1.68 GB** (amd64, emulated); uid 10001 verified; `/health` 200 in about 1 s | under 2.0 GB, pass locally |
| C1, CI amd64 | the PR's `docker` job (fails above 2.0 GB; asserts `/health` within 15 s of the API container start) | **1.71 GB** (CI run of PR #7), non-root uid 10001, `/health` within 15 s and `/ready` 503 asserted and passing | pass |
| C2 | `paperpilot serve smoke` natively (with the reranker) and in the container | all checks pass, including a streamed answer whose citations resolve to the streamed passages | native and local container: pass; the CI compose job passed on the PR run but only checks `/health`, `/ready` 503 and `docker compose config`, not the full smoke |
| F1 | clean `git clone`, the bundle fetched with `serve fetch`, Compose, `serve push-index`, host Ollama, a streamed cited answer | smoke OK incl. the streamed cited answer; container non-root; UI page served | reached a streamed, cited answer, **with a deviation**: the vectors came from this Mac's embedded index, not the bundle (same Mac) |

Details worth knowing:
- The bundle is 354 MB: `ft-minilm`, the `bge-small` Hugging Face snapshot, the BM25 index and the
  paper catalog. `serve fetch` verified every file's sha256 (and the model-weights digests) before
  installing. Compose ran Qdrant `v1.20.4` and the API; the vectors were pushed once with
  `serve push-index`.
- **The honest limit of F1:** it ran on the same Mac, and F1 as run pushed the vectors from this
  Mac's embedded index, because the default bundle holds no vectors. Afterwards the opt-in
  `serve bundle --with-index` (about 1.1 GB: `data/index/qdrant` plus `data/index/manifest.json`)
  and `serve push-index --from <bundle>/data/index/qdrant` were added, so a clean machine can seed
  itself; the `compose.yaml` header documents the recipe
  (`docker compose run --rm --user "$(id -u):$(id -g)" -v "$PWD/build/serving/data/index:/seed" api paperpilot serve push-index --from /seed/qdrant`,
  then `docker compose restart api`). That exact path is covered by unit tests but was **not run
  against Docker**, and there is still no Qdrant snapshot tooling.
- **CI's size check matches the protocol.** The `docker` job fails above 2.0 GB (C1), checks the
  non-root uid and `docker compose config`, asserts that `/health` answers within 15 s of the API
  container start, and that `/ready` answers 503 with an empty bundle and `serve_strict` off. (The
  full `serve smoke` is run locally, not in CI.)

### Scorecard

| ID | Verdict |
|---|---|
| P1, P3 | pass |
| P2 | failed first; passes after a disclosed post-hoc fix (HNSW `m=32`, `ef_construct=512`, tuned on the same val queries that produced the failure) |
| L1 | pass on MPS (25.1 ms on the rerun, 16.0 ms on the first); embedded reported (279 ms); container **missed on the first run (158.5 ms) and passed on the rerun (46.5 ms)**: the miss did not reproduce and is unexplained |
| L2 | pass on MPS (209.0 ms); CPU 1,018.9 ms on the rerun (976 ms first), **flagged** above 1.0 s, report-only |
| L3 | **miss** (6,261 ms against 2,500 ms); prompt evaluation in Ollama measured as the cause (4,760 of 4,777 ms median) |
| L4, L5 | reported |
| C1 | pass: local 1.58 GB arm64 / 1.68 GB amd64 (emulated); CI amd64 1.71 GB |
| C2 | native smoke and a local container smoke pass; the CI compose job (health 200, ready 503, compose config) passes; it does not run the full smoke |
| F1 | reached a streamed, cited answer, with a deviation: the vectors came from this Mac's embedded index, not the bundle (same Mac) |

## Limits (what this does not show)

- **The pre-registered P2 check missed first.** The fix is a disclosed deviation (see Results). A
  future change to the index build settings should be written into the protocol *before* the run.
- **Parity is not a held-out claim.** The val questions were also used for model selection in
  Parts 5 and 6, and parity is only checked for dense mode and the `ft-minilm` reranker.
- **Hybrid search with the reranker was never measured**, so the API's default mode stays dense;
  the reranker default stays `none` until Part 8 decides promotion.
- **The UI shows no headline numbers on purpose.** QASPER-trained models depend on the
  ` (paper: "<title>")` suffix on the question; a raw question without a paper sits at a floor
  (Part 5 and 6). Paper-scoped questions in the UI add that suffix; there is no hard filter on
  `paper_id`.
- **The stage-1 score is not logged after reranking.** A reranked response carries the stage-1
  *rank* but not the stage-1 *score*, and the request log keeps `top_reranker_score` only. Adding
  the score changes the API contract (the OpenAPI snapshot) and was left out.
- **Readiness is a startup state.** `/ready` reports whether the guards passed at startup; it does
  not probe Qdrant or the LLM on each call. By the code, with Qdrant down `/health` and `/ready`
  stay 200 and searches fail through the catch-all handler as `internal_error` (500); I did not
  trigger it. The Compose health check inherits this.
- **Not every metrics file is stamped with the final commit.** The parity files and the base and
  CPU benchmark files were rerun on `d241726`; the reranked MPS file is at `528287a`; the Docker
  file says `app_git_commit: "unknown"` (image built earlier, not rebuilt); and
  `parity-native-mps-server-hnsw-default.json` is the hand-renamed first failing run, also
  `"unknown"`. No client-polled time to ready was recorded either (`time_to_ready_s` is `null` in
  every file; L4 is the sum of the service's own startup steps, and the container figure excludes
  container start).
- **Latency is noisy on this machine.** The benchmarks ran on an interactive laptop with other
  work on it (a load average of about 3 to 4 was seen during the session, not recorded per run),
  and the same benchmark moved by several times between two runs for the container (3.4x at L1,
  6x at c=4 p95); the container L1 miss did not reproduce. Single p95 numbers are indicative; a
  quiet, dedicated machine and repeated runs would be needed for tighter claims. The container's
  torch thread count (default 11) was found to slow query embedding by about 40 ms under the
  diagnostic's conditions (not a constant), and was left unchanged.
- **`/health` answers only after loading finishes**, so it is a "the process is up and loaded"
  signal, not an early liveness probe during a slow startup.
- **Bundle integrity is self-attested.** The sha256 values in `bundle.json` and the `.sha256` file
  come from the same source as the files, so they catch corruption and partial downloads, not a
  malicious source; there is no signature.
- **Images are pinned by tag, not digest** (`python:3.12.16-slim-bookworm`, uv 0.13.10), so a
  re-tagged upstream image could change a rebuild.
- **Embedded Qdrant locks its folder**, so CLI `search` and `ask` fail while the API runs in
  embedded mode. The embedded base index has no manifest (Part 5's note; the embedded profile's
  `chunks_digest` is null), so there the vector self-check is the only startup guard on the index.
- **The base embedder's digest is `BAAI/bge-small-en-v1.5@unpinned`** (a name, not weights), so the
  manifest guard cannot catch changed hub weights for it. The bundle pins a snapshot revision and
  records its weights sha256, and the vector self-check would catch a model that no longer
  reproduces the index. Eval commands must never be pointed at the Qdrant server (they write
  DVC-tracked outputs).
- **Part 6's view (c)** (`@qtr-hn` stages in `dvc.yaml`) has still never been run.
- **No TLS, no per-IP rate limits, no autoscaling, one shared API key**: out of scope by the
  Protocol (Parts 8 to 10). The bundle is **private**: it contains arXiv paper text and models
  trained on it; a public release would be models plus a rebuild script.
- **Fresh-machine test on one machine** (see F1). The L3 miss is now explained by a measurement
  (prompt evaluation in Ollama, `diag-ttft.json`, 20 questions, Ollama called directly rather than
  through the API). The container's first-run L1 miss (158 ms) is **not** explained: the rerun
  passed, and the thread-count diagnostic accounts for at most about 40 ms of it (under its own
  conditions).
- Serving uses only an in-process answer cache (256 entries) and never writes `data/rag/llm_cache`.

## Design decisions and rejected alternatives

| Decision | Why | Rejected |
|---|---|---|
| One service that calls the existing `Retriever`, `RerankingSearcher` and `RagPipeline` | The API cannot drift from what the evals measured; parity (P1-P3) tests exactly that | A separate "serving" implementation of search or the prompt (two codes to keep equal) |
| Parity tests against committed rankings, with thresholds fixed in advance | A refactor or a different index could change answers silently; a number says whether it did | Eyeballing a few queries; tolerance chosen after the run |
| Server HNSW built with `m=32`, `ef_construct=512` (constants in `qdrant.py`) | Qdrant's defaults missed P2 (96.43%); the larger graph gave 100% at about 3 minutes of build time | Keeping the defaults and relaxing the threshold (moves the goalposts); forcing exact search on the server (`exact=true`; not measured, so I cannot say what it would cost; the 279 ms embedded figure (148 ms in the first run) is a different code path, see 13.5) |
| One uvicorn worker, one lock around retrieval, a non-blocking semaphore around generation (default 2 slots) that fails with 429 `busy` | The models and locks live in one process; a bounded slot count protects the LLM and gives callers an immediate, typed answer instead of an unbounded queue | Several workers (each would load its own models; my reasoning, not tested); queueing generation without a bound |
| `/v1` prefix, pydantic schemas, typed errors with a code and the request id, and an OpenAPI **snapshot test** | Clients can rely on machine-readable codes; changing the contract must be a visible diff in `tests/fixtures/openapi_v1.json` | Free-form error strings; an unversioned path |
| Server-sent events over **POST** (`fastapi.sse`), with a small fetch-based parser in `sse.js` | Tokens reach the user as the LLM writes them; the browser's `EventSource` supports only GET, so the page reads the response stream itself | WebSockets (a heavier protocol for one-way output; not tried); waiting for the whole answer |
| Validate the request in a dependency before the stream opens; later failures are `error` events | A bad paper or mode still gets a real 404/422 status; after the first byte the status is already 200 | Sending every failure as an event |
| Send the `passages` event before generation | The UI can show sources during the 4 to 6 s the model reads its prompt; passages are the same context the LLM gets | Sending them with the answer |
| Retry the LLM only before the first token | Once text reached the user a retry would repeat it | Retrying mid-stream |
| Liveness `/health` never touches models; readiness `/ready` reports the startup guards. The image `HEALTHCHECK` uses `/health`; Compose uses `/ready` | A request must not depend on a model call to say the process is alive, but traffic should wait for ready. Known gap: `/health` itself answers only after loading finishes, so it is not an early probe during a slow startup | One endpoint for both |
| Startup guards (manifest, vector self-check, expected digests) with `serve_strict` on by default | A wrong model or index returns plausible garbage with no error (12.4); refusing to start is cheaper | Logging a warning and serving anyway (still available with `serve_strict=false`, then `/ready` says 503) |
| `serve push-index` **copies** the stored vectors (no re-embedding) and writes the manifest only after the count and 32 sampled points are verified | Same vectors as the offline index, so parity is about search, not about embedding; a missing manifest marks an unfinished push | Re-embedding 232k chunks in the container; trusting the copy without a check |
| The private bundle (`bundle.json`, sha256 per file, safe tar extraction, weights digests); no vectors by default (354 MB), opt-in `--with-index` (about 1.1 GB, with `data/index/manifest.json`) read by `serve push-index --from` | Another computer verifies every byte before use; paper text keeps it private; most users already have or can rebuild the index, so the big part is optional | Baking models into the image (size, licensing); a public bundle; Qdrant snapshots (no tooling built); always shipping vectors (3x the size) |
| Review fixes: paper-scoped questions give the model the suffixed query too (the answer-cache key follows it); the SSE stream is an async generator closed in a shielded scope, plus a request-scoped `stream_guard`, so a client disconnect releases the generation slot; one shared LLM rate limiter (`serve_llm_rpm`) for `/v1/ask` and the stream; `fetch` follows only https redirects (http only for localhost) and drops `Authorization` when the origin changes; a `RedactingFilter` on the uvicorn, LiteLLM and serving loggers; request ids must match `[A-Za-z0-9_-]{8,64}`; `/v1/papers` needs the key when one is set (`/v1/models`, `/health`, `/ready` stay open); an empty `PAPERPILOT_X=` counts as unset for the optional fields in `config.py` only (`qdrant_api_key`, `llm_api_base`, `llm_api_key`, `judge_api_key`, `llm_mock_response`, `serve_api_key`, `serve_bundle_url`, `serve_expected_embedder_digest`, `serve_expected_reranker_digest`; an empty `serve_log_dir` keeps its default), and the Compose LLM base default applies only when unset | Each closes a gap found in review (the first column lists them): scoped questions retrieved with one query and answered with another, an SSE stream that could outlive its client, two separate LLM rate budgets, a credential that could follow a redirect to another host, secrets in logs, unvalidated request ids, an open catalog endpoint, and an empty variable overriding a default | Leaving them as documented limits |
| A CPU-only, multi-stage, non-root image from the locked dependencies, with CUDA wheels, mlflow, datasets and ingest-only parsers pruned and build-time assertions | The pruned image is 1.58 to 1.68 GB; the build asserts `torch.version.cuda is None` and fails if a `site-packages` entry name starts with `nvidia`, `triton`, `mlflow` or `cuda` (it does not check the other pruned packages such as datasets, accelerate or the ingest parsers) | `uv sync` in the image (it would pull the `nvidia-*` wheels); running as root |
| Compose: ports on `127.0.0.1` only, bundle mounted read-only, read-only root filesystem, `cap_drop: ALL`, `no-new-privileges`, 3 GB memory limit, secrets passed through the shell | A small attack surface with no secret in the file | Publishing ports on all interfaces; baking keys into the image |
| Host Ollama through `host.docker.internal` on a Mac | Docker cannot use Metal, so a containerised LLM would run on CPU | An Ollama container on the Mac (kept as an optional profile for Linux with an NVIDIA GPU) |
| An in-process LRU answer cache, never `data/rag/llm_cache` | Serving must not write a DVC-tracked Part 4 output | Sharing the eval cache |
| The UI is a static page served by FastAPI, plain JS, `textContent` only, API key kept in memory | No build step and nothing to inject; approved in the protocol | A separate front-end app |

## Concepts used in this part

Each has a subsection in [concepts.md](../concepts.md#13-serving-from-a-model-to-a-service):
API contracts, OpenAPI and a versioned `/v1` (13.1); server-sent events and time-to-first-token
(13.2); liveness versus readiness (13.3); bounded concurrency and 429 backpressure (13.4); exact
versus approximate (HNSW) search, as measured (13.5); training-serving skew and parity tests
(13.6); startup guards (13.7); container images (13.8); Compose networking, volumes and health
checks (13.9); config-selected models, digests and the private bundle (13.10); benchmark variance,
diagnosing a miss and the thread count (13.11). It also reuses the
index manifest guard (12.4), registry aliases (12.5), the pre-registered ship rule (11.6), the
latency budget (8.5), run isolation (12.3) and exact versus approximate search from section 6.

Three short explanations you need in your head:
- **Parity is a test, not a hope.** The CLI and the evals produced `val-base.jsonl`. The API sends
  every one of the 868 QASPER questions to `/v1/search` and compares: same top-10 order (P1) or
  same top-5 set (P2, P3). A match rate and a Recall@5 difference turn "it should be the same"
  into 868 of 868. The failure is informative: the only thing that changed between P1 and P2 was
  the index (exact scan against an HNSW graph), so the difference points at approximation.
- **Why four clients are not faster.** Each request needs the embedding model, Qdrant and
  (optionally) the cross-encoder. These share one model object, so a lock lets one request use it
  at a time (by design; one MPS device would also serialise, and I did not test without the lock).
  Throughput is then fixed by the work per request: 1 / 22.6 ms (the mean) = 44 requests/s
  measured at c=1, 47.8 at c=4, and latency is queueing time on top. The semaphore on generation is the
  other half: there the work is slow (about 6 s), so waiting would pile up, and the service says
  429 at once.
- **Time to first token is not total time.** In a stream the user sees text after the *first*
  token, so the number that matters is how long the model reads the prompt (prefill), not how long
  it writes (decode). Here the median wait is 5.1 s of a 6.7 s answer: most of the time is
  spent before anything appears, which is why showing the passages first is a real UX gain. It is
  measured, not assumed: calling Ollama directly, prompt evaluation was 4.76 s of a 4.78 s median
  first token (about 1,518 tokens at about 318 tokens/s), while decoding ran at about 29 tokens/s.
  So prompt length, not output length, is the lever for this number.
- **Do not trust one latency run on a shared machine.** The same benchmark gave a p95 of 158 ms and
  then 46.5 ms for the container (3.4x), and 148 ms and then 279 ms for embedded search. A single
  p95 can be off by several times. Repeat the run, report the spread, keep the threshold fixed, and
  do not explain a number you did not isolate.

## How to explain it in an interview

**30-second pitch.** "I turned a RAG pipeline into a production-style service: a versioned FastAPI
API with typed errors, request ids, 429 backpressure and server-sent-event streaming, a static
page with clickable citations, and a CPU-only non-root container next to Qdrant under Compose, with
a verified private bundle so another machine can run it. The part I'd stress is verification.
Before running anything I pre-registered parity and latency thresholds, then showed that the
service returns the same rankings as my offline evals: the same top-10 order for 868 of 868
questions with embedded Qdrant and the same top-5 set for 99.88% with the fine-tuned reranker. One check failed first:
Qdrant's default HNSW index gave 96.4% against a 98% bar. I fixed it with a larger graph, kept the
failed run in the repo and called it a post-hoc deviation. And one latency target was missed:
time to first token is about 6 seconds against 2.5, and I measured why: the local 7B model spends
4.8 of those seconds reading a 1,500-token prompt. I report that as a miss instead of moving the
limit. I also report that my latency numbers moved by several times between two runs on a busy
laptop (3.4x for the container), and that a container miss did not reproduce, rather than picking
the better run."

**Likely questions.**
- *What does "production ready" mean in your project, and what doesn't it?* A small CPU-only
  non-root image with pinned dependencies, liveness and readiness, configuration only through
  environment variables and no secrets in the image, typed errors with request ids, timeouts,
  429 backpressure, an optional API key, request and feedback logs, startup guards, and CI that
  builds the image. Not included: TLS, per-IP rate limits, autoscaling, managed cloud, traces and
  drift monitoring; those are Parts 8 to 10.
- *How do you know the API gives the same results as your evaluation?* Parity tests against the
  committed offline rankings: P1 embedded 868 of 868 same top-10 order and equal Recall@5; P3 with
  the reranker 867 of 868 same top-5 set, Recall@5 0.818 on both sides. They are on val, so a
  parity check, not a held-out claim.
- *P2 failed. What happened?* The Qdrant server uses an approximate HNSW index. With the defaults
  (`m=16`, `ef_construct=100`) it matched the exact top-5 set on 96.43% of questions, under the
  98% bar, and lost 0.0069 Recall@5. I rebuilt it with `m=32`, `ef_construct=512` and got 100%.
  That fix was after the miss, with unchanged thresholds, on the same val questions; two knobs
  changed together so I can't say which mattered. I kept the failing file in the repo.
- *Why does approximate search differ from exact search?* HNSW walks a layered graph toward the
  query and can miss a true neighbour. A bigger graph (`m`) and more effort (`ef`) cost build time,
  memory and latency but raise recall. I have no clean exact-versus-HNSW timing: the embedded
  index (279 ms p95 in the rerun, 148 ms in the first run) is Python local-mode brute force in the
  same process and the server (25.1 ms in the rerun, 16.0 ms first) is Rust over HTTP, both measured end to end including query encoding, and server-side `exact=true`
  was not measured. The chunks of one paper (about 87 per paper) are near each other, so a top-5 set
  near its boundary is fragile (my reading).
- *Why SSE and not WebSockets?* Output is one-way text, SSE is plain HTTP, and FastAPI supports it
  (the response sets `X-Accel-Buffering: no` and a 15 s keep-alive comment so a proxy does not
  buffer or time it out). The catch: the browser's `EventSource` only does GET, and the question
  needs a POST body, so the page reads the response stream with `fetch` and a small parser.
- *Your first-token time is 6 s. Why, and what would you do?* Search plus rerank is a few tenths of
  a second; the rest is the 7B model in Ollama reading the prompt. I measured it by calling Ollama
  directly with the API's prompt on 20 val questions: median first token 4.78 s, of which 4.76 s is
  prompt evaluation (about 1,518 tokens at about 318 tokens/s); decode is about 29 tokens/s and model
  load is about 1 ms once warm. The page shows the passages first. The levers, none applied: a
  shorter prompt or fewer passages, a faster model or a GPU, prompt caching. The miss stands.
- *The container's search was 158 ms then 46 ms. Which is true?* Both are measured: the first run
  missed the 100 ms limit and the rerun passed at 46.5 ms (the image was not rebuilt, so that file
  still says `app_git_commit: "unknown"`). The miss did not reproduce and I cannot explain it;
  machine load is likely, not shown. A separate diagnostic showed the container embeds a query in
  48.8 ms with torch's default 11 threads against 10.3 ms with `OMP_NUM_THREADS=5` (host: 10.2 ms),
  so my first guess, "a slower CPU in the Linux VM", was wrong: it is the thread count (too many
  threads for one short query). That explains at most about 40 ms under the diagnostic's conditions
  (not a constant, and the diagnostic has no timestamp), not 158, and I did not change anything. A
  cap on torch threads in the image or `Settings` is the follow-up.
- *Liveness against readiness?* Liveness says the process answers and must never depend on models,
  or a slow load would get it killed. Readiness says it can serve: here, that the guards passed at
  startup. The image health check is liveness; the Compose health check of the API uses readiness. A limit I know: my
  readiness is a startup state, not a live probe of Qdrant.
- *How do you protect the service from overload?* A bounded semaphore around generation with a
  non-blocking acquire, so the 3rd concurrent answer gets 429 `busy` immediately; a lock around
  retrieval because the models are shared. I did not add a retry-after header or per-client limits.
- *Why is throughput flat at 4 clients?* Requests/s stays about 45 (44.2 at c=1, 47.8 at c=4) and
  latency grows about 3.7x (22.4 ms to 83.9 ms p50), which is what serialised work looks like. The retrieval lock is the
  designed serialisation point, but one MPS device would serialise too and I did not run without the
  lock, so I can't separate the two. Little's law only shows the numbers are consistent with 4
  closed-loop clients, not why.
- *What is in your image, and why is it small?* Locked dependencies exported from `uv.lock`, with
  the CUDA torch wheels swapped for the CPU wheel, mlflow, datasets and ingest parsers pruned, and
  torch's test and include folders removed; multi-stage so build tools stay out. 1.58 GB (arm64)
  and 1.68 GB (amd64, emulated) locally, and 1.71 GB amd64 in CI, against a 2.0 GB target. The image runs
  as uid 10001; Compose adds a read-only filesystem and drops all capabilities.
- *How does a new machine run it?* `serve fetch` the private bundle (every sha256 and weights
  digest verified), `docker compose up`, seed the vectors, point at an LLM. I proved it on a clean
  clone on the same Mac, where the vectors were pushed from my embedded index because the default
  bundle has none. Since then `serve bundle --with-index` (about 1.1 GB) ships the index folder and
  `serve push-index --from <bundle>/data/index/qdrant` seeds Qdrant from it; that path is
  unit-tested but I have not run it against Docker. Also be honest that the sha256 values come from
  the same source as the files, so they catch corruption, not a malicious source.
- *What stops a wrong model from serving garbage?* Startup guards: the index manifest must match
  the configured model, collection and dimension; 16 stored vectors are re-embedded and must have a
  cosine of at least 0.999 with the stored ones; optional expected digests. With `serve_strict` the
  service refuses to start. Limit: the base embedder's digest is a name, so the vector self-check
  is the real guard there.
- *What would you do next?* Part 8's evaluation gate and promotion; a hosted LLM and cloud
  deployment (Part 9); a live readiness probe, Qdrant snapshots for the fresh-machine path, and
  logging the stage-1 score; traces and drift monitoring (Part 10).
- *What would you do differently?* Put the index build settings in the protocol, record a
  client-polled time to ready, rebuild the image before the container benchmark so that file is
  stamped (it says `app_git_commit: "unknown"`), benchmark on a quiet machine with repeated runs
  (the container's p95 moved 3.4x between two runs), cap torch threads in the container, pin images by
  digest, and sign the bundle.
- *What did review change?* Paper-scoped questions now give the model the suffixed query too (as in
  Part 4), not only the retriever; the SSE stream is an async generator closed explicitly on client
  disconnect; there is one shared LLM rate limiter for `/v1/ask` and the stream; `serve fetch` drops
  credentials on a cross-host redirect and refuses non-https ones; a log filter redacts secrets;
  request ids must match `[A-Za-z0-9_-]{8,64}` or are replaced; `/v1/papers` needs the API key when
  one is set; an empty environment value counts as unset; and the CI docker job fails at 2.0 GB.

**Process lessons.** Pre-register the thresholds; a miss then means something and the fix has to
be disclosed as a deviation. Test the service against the offline results it claims to reproduce.
Keep the failing run. Report a missed latency target with its likely cause, and then measure the
cause when you can (the first-token wait started as an inference and became a measurement; the
"slower CPU in the container" guess turned out to be wrong). Repeat latency runs: a miss that does
not reproduce is a finding, not something to hide or to declare fixed. Check what your
tooling keeps: an earlier draft of this part had a latency run missing from its metrics file (a
merge rule dropped it), and only a rerun on the final commit put both runs in one committed file.

## Go deeper: read, then try it

### Read
- API contracts and errors: the [OpenAPI Specification 3.1](https://spec.openapis.org/oas/v3.1.0);
  FastAPI [Testing](https://fastapi.tiangolo.com/tutorial/testing/) and
  [Concurrency and async / await](https://fastapi.tiangolo.com/async/) (why sync endpoints run in a
  threadpool); [RFC 9457: Problem Details for HTTP APIs](https://www.rfc-editor.org/rfc/rfc9457.html)
  (the standard take on machine-readable errors); [AIP-185: API Versioning](https://google.aip.dev/185);
  Stripe, [APIs as infrastructure: future-proofing Stripe with versioning](https://stripe.com/blog/api-versioning).
- Streaming: FastAPI [Server-Sent Events](https://fastapi.tiangolo.com/tutorial/server-sent-events/);
  MDN, [Using server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events);
  the [HTML Standard, 9.2 Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html);
  LiteLLM [Streaming + Async](https://docs.litellm.ai/docs/completion/stream); Ollama
  [Streaming](https://docs.ollama.com/api/streaming).
- Health and overload: Kubernetes,
  [Liveness, Readiness and Startup Probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/);
  Google SRE, [Handling Overload](https://sre.google/sre-book/handling-overload/) and
  [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/);
  MDN, [429 Too Many Requests](https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/429);
  Python [semaphore objects](https://docs.python.org/3/library/threading.html#semaphore-objects);
  [Little's law](https://en.wikipedia.org/wiki/Little%27s_law); Dean and Barroso,
  [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/).
- Approximate search: the [HNSW paper](https://arxiv.org/abs/1603.09320); Qdrant
  [Indexing](https://qdrant.tech/documentation/concepts/indexing/) and
  [Search](https://qdrant.tech/documentation/concepts/search/) (`hnsw_ef`, `exact`) and
  [Snapshots](https://qdrant.tech/documentation/concepts/snapshots/);
  [ANN-Benchmarks](https://ann-benchmarks.com/) (recall against speed across algorithms).
- Skew and parity: Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
  (the training-serving skew rules, #29 to #37); Breck et al.,
  [The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/);
  Google Cloud, [MLOps: continuous delivery and automation pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning).
- Containers: Docker [multi-stage builds](https://docs.docker.com/build/building/multi-stage/),
  [building best practices](https://docs.docker.com/build/building/best-practices/) and the
  [Dockerfile reference](https://docs.docker.com/reference/dockerfile/#healthcheck) (`HEALTHCHECK`);
  [Using uv in Docker](https://docs.astral.sh/uv/guides/integration/docker/); PyTorch
  [Get Started](https://pytorch.org/get-started/locally/) (CPU wheels); OWASP
  [Docker Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Docker_Security_Cheat_Sheet.html);
  The Twelve-Factor App, [Config](https://12factor.net/config).
- Compose and the Mac: Docker Compose
  [startup order](https://docs.docker.com/compose/how-tos/startup-order/),
  [networking](https://docs.docker.com/compose/how-tos/networking/) and the
  [services reference](https://docs.docker.com/reference/compose-file/services/) (`healthcheck`,
  `depends_on`, `read_only`, `cap_drop`); OrbStack
  [container networking](https://docs.orbstack.dev/docker/network) (`host.docker.internal`);
  Uvicorn [deployment](https://uvicorn.dev/deployment/); Hugging Face
  [cache layout](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) (what the bundle copies).

### Book
Chip Huyen, *Designing Machine Learning Systems*, ch. 7 (model deployment and prediction service)
and ch. 8 (distribution shifts, monitoring); Chip Huyen, *AI Engineering*, ch. 9 (inference
optimization: latency and time to first token) and ch. 10 (architecture and user feedback);
Michael Nygard, *Release It!* (2nd ed.), ch. 5 (stability patterns: timeouts, bulkheads, fail
fast); Martin Kleppmann, *Designing Data-Intensive Applications*, ch. 1 (describing performance:
percentiles and tail latency).

### Try it
The script is [`playground/part7_try_it.py`](../../playground/part7_try_it.py) (git-ignored; if it
is missing, the exercises are short enough to rewrite). Run from the repo root. Exercises 1 to 3
need no running service.

1. **Read the failed check (5 min).** `uv run python playground/part7_try_it.py parity` prints
   every parity file. Find the P2 row that failed and the one that passed. How many questions is
   -0.0069 of 868? Which two numbers failed, and against which thresholds?
2. **Why four clients are not faster (5 min).** `uv run python playground/part7_try_it.py lock`
   reads the benchmark files and prints throughput and p50 at c=1 and c=4. Predict the ratio of the
   two p50s if the work were fully serialised, then compare it with the table. Which profile is
   furthest from that ratio (the container, at about 3.5), and what could cause it? Then compare the
   `diag-container-embed.json` thread counts: why would 11 threads for one short query be slower
   than 5?
3. **Approximate search by hand (10 min, numpy only).** `uv run python playground/part7_try_it.py ann`
   builds a toy clustered index over 50,000 vectors and prints "same top-5 set" against the share of
   data scanned. At how many probes does it reach 98%? Make the clusters fuzzier (the `0.7` spread)
   and watch the cost of the same recall grow. HNSW is a graph, but `m`, `ef_construct` and `ef` are
   its version of probes.
4. **Typed errors (5 min, API running, no LLM).** Start `uv run --extra ml paperpilot serve api`,
   then `uv run python playground/part7_try_it.py errors`. Which cases give 422, which 404? Why does
   the invalid request id come back replaced? Then, against the Compose stack (or a native API
   started with `PAPERPILOT_QDRANT_LOCATION=http://127.0.0.1:6333`; the plain native `serve api`
   uses embedded Qdrant, so stopping Qdrant would change nothing), run `docker compose stop qdrant`
   and see what `/health` and `/ready` say while a search fails.
5. **Watch a stream (10 min, API and Ollama running).**
   `uv run python playground/part7_try_it.py stream` prints a clock next to each kind of event.
   How long until the passages, how long until the first token? Ask the same question twice: what
   changes and why (`cached`)? Compare your first-token time with the 5.1 s median measured here.
6. **Trigger a 429 (10 min, API and Ollama running).** Restart the API with
   `PAPERPILOT_SERVE_MAX_CONCURRENT_ANSWERS=1`, then
   `uv run python playground/part7_try_it.py busy -n 6`. Count the 200s and the 429 `busy`. Read
   `ServingService._answer_slot` and say why the 429s come back immediately.
7. **What the self-check catches (10 min, needs `--extra ml`).**
   `uv run --extra ml python playground/part7_try_it.py skew` re-embeds 16 chunks after five small
   changes (dropping the heading, a query prefix on a document, lower-casing, ...) plus an
   unchanged control, and prints the
   minimum cosine against 0.999. Which changes would the guard catch? Would a threshold of 0.9
   have? Compare with `retriever.selfcheck.min_cos` in `GET /v1/models`.
8. **Build and break the image (30 min, OrbStack).** `docker build -f docker/api.Dockerfile -t
   paperpilot-api:dev .`, then `docker run --rm paperpilot-api:dev id -u` (expect 10001) and
   `docker image ls`. In a scratch copy of the Dockerfile change the `grep -v` pattern to
   `'^torch'` so the `nvidia-*` and `triton` requirements stay, and rebuild: how much bigger is the
   image, and which build-time assertion fires?
