# Part 8: Promotion and CI (release manifest, evaluation gate, image publishing)

This file is committed in two steps. The **Goal** and **Protocol (pre-registered)** sections are
committed **before any measurement** of this part (the confirm-set runs, the container parity and
latency runs, the thread sweep). They state decisions and thresholds, not results. Everything
else (results, concepts, design decisions, interview notes, "Go deeper") is added later, after the
runs: *(sections after results are added later)*.

Decisions in this file were made by the project owner on 2026-12-28.

## Goal

Add a **release process** on top of the serving code from Part 7: a candidate model is promoted to
production only if a written, pre-registered rule set passes, the promotion is recorded in git, and
CI refuses to publish an image that does not match that record. The part ends with the first
release decision, whichever way it goes.

What "done" means:

- **A release manifest, `configs/release.json`, is the source of truth.** It lives in git and holds:
  the releases (append-only), a `production` pointer to one of them, and a list of events
  (promotions and rollbacks). A release names the retriever, the reranker, their model digests and
  the evidence files behind them.
- **One CLI group, `paperpilot release`,** with `gate`, `promote`, `rollback`, `sync-registry` and
  `show`. `gate` evaluates the rules and writes `metrics/release_gate.json` (and a per-release
  `r<n>-gate.json`). `promote` and `rollback` move the `production` pointer and append an event.
  `sync-registry` mirrors the manifest into MLflow.
- **The MLflow alias `production` mirrors the release.** The manifest is the authority; MLflow is a
  view of it and is rebuilt from it by `sync-registry`, never the other way round.
- **Serving reads the release.** Precedence, highest first: an explicit `PAPERPILOT_RETRIEVER` /
  `PAPERPILOT_RERANKER` environment variable, then the `production` entry of the release manifest,
  then the `Settings` defaults. The `Settings` defaults stay `base` / `none` on purpose: they are
  the offline baseline that works with no manifest and no weights.
- **The release digest becomes the expected digest,** so a service started with `serve_strict` (the
  Part 7 startup guard) refuses weights that are not the ones the release names.
- **A torch thread cap, `serve_torch_threads`,** is a new setting, so the container does not
  oversubscribe CPU cores. Its compose default is chosen by the thread sweep T0 below.
- **CI** (GitHub Actions) has these jobs:
  - `check`: ruff, mypy, pytest (the existing `make check`).
  - `gate`: **recomputes the verdict from the committed evidence** and fails if
    `git diff --exit-code metrics/release_gate.json` shows a difference. CI does not re-measure
    anything; it re-runs the decision on the recorded numbers.
  - `docker`: build the amd64 image; check C1 (size <= 2.0 GB, non-root); run an end-to-end script
    (see "The end-to-end script" below).
  - `publish`: push the **private** image `ghcr.io/spgohil09/paperpilot-api:sha-<short>` on pushes
    to `main` (a manual `workflow_dispatch` pushes the `sha-` tag only), run the e2e script again
    **against the pushed image by digest**, and only then retag it `:main`, and only if `check`,
    `gate` and the e2e all passed.
  - Permissions: `contents: read` by default; `packages: write` only in the push job; the built-in
    `GITHUB_TOKEN` only (no personal tokens, no other secrets).
- **The first release decision.** `r1` is the baseline (`base` retriever, `none` reranker). `r2` is
  the proposal (below). The gate decides whether `r2` is promoted.

### Honest framing

- **CI checks the decision and the plumbing, not the measurement.** The quality and latency numbers
  are produced on the owner's Mac (and in a container on the Mac). CI recomputes the *verdict* from
  those committed files and checks that the image starts, refuses wrong weights and answers a
  request. It cannot tell whether a committed number is true; it can tell whether the rules were
  applied to it correctly and whether the files were changed after the fact (rules E1-E6).
- **Enforcement location.** The repository is private. On a private repository under GitHub Free
  (the owner's plan is **unconfirmed**; assumed Free), branch protection cannot require status
  checks. So the check that matters is **inside the publish job**: an image is retagged `:main`
  only after `check`, `gate` and the e2e passed in that same workflow run. A person with write
  access can still merge a failing PR; what they cannot do through this workflow is get a
  `:main` image out of it.

### Out of scope for Part 8

- The L3 time-to-first-token miss from Part 7 (streamed answers), a hosted LLM, bundle signing and
  Qdrant snapshots: **Part 9**.
- Request and feedback drift monitoring, stage-1 (retrieval) logging, dashboards: **Part 10**.
- Any use of the **test split** (Part 8 never opens it; see E6), any retraining, any new model, any
  change of the Part 4 prompt, k, retrieval mode or judges.
- Public hosting, TLS, a domain, autoscaling, canary or percentage rollouts, a deployment target
  that consumes the image (the part publishes the image; it does not run it anywhere).
- Re-measuring quality in CI, and signing images.

## Protocol (pre-registered)

### The proposal

- **`r1` = baseline:** `base` dense retriever, no reranker. This is the Part 7 default.
- **`r2` = proposal:** `base` dense retriever plus the `ft-minilm` reranker, reranking the **top-50**
  `base` dense candidates (the setup measured in Part 6 and checked for parity in Part 7).
- The owner chose `r2` as the first promotion candidate. Nothing else is proposed in Part 8.

### Outcome rule (decided now)

- If **any blocking rule fails**, `r1` stays in production, `r2-gate.json` records which rule failed,
  and Part 8 ships the **mechanism together with a documented null result**. This is a successful
  outcome of the part, not a failure of it.
- **No tuning after seeing the results.** A fix after a miss (a different reranker depth, a
  different prompt, a different threshold) is a **disclosed deviation**: it gets a **new release
  id** and **fresh evidence**, is labelled as post-result in the doc, and does not replace the
  recorded miss.
- Thresholds are constants in `src/paperpilot/release/rules.py`, not `Settings` and not editable
  from the command line.

### Rules

"Blind" means the outcome was not known when this protocol was written. "Blocking" means a miss
stops promotion.

**Manifest rules (not blind: both are known to pass)**

| ID | Rule |
|---|---|
| M1 | Each non-baseline component of the release (here the `ft-minilm` reranker) is the recorded **eligible winner** of its selection file (Part 6), with the **same digest**. |
| M2 | A **final test run** exists with the same digest, and its primary-metric CI lower bound is **> 0**. (Recorded in Part 6; Part 8 does not run the test split.) |

**Answer-quality rules on the confirm set**

The confirm set is the Part 4 `confirm` subset: **339 questions, 126 papers**, papers disjoint
from the baseline and tune sets. It has never been run (`paperpilot eval answers --subset confirm`).
Both sides must be run, because neither `r1` nor `r2` has a confirm-set run.

| ID | Blind | Rule |
|---|---|---|
| R0 | yes | The comparison matches the claim: **A = r1, B = r2**, **339 questions**, same question ids on both sides, **same judges**. Any other pairing is not evidence for the release. |
| R1 | yes | `correctness_strict` on the confirm set: **B - A >= +0.03** and the paired **paper-level bootstrap** 95% CI **lower bound > 0** (10,000 resamples, seed 13). Both runs use the `rag-v1` prompt, k=5, dense mode, the `qwen2.5:7b` generator, and the `correct-v2` and `faithful-v2` judges. |
| R2 | yes | **Every `compare-answers` guardrail passes**, unchanged from Part 4: unsupported-answer rate upper CI bound of B - A **< +0.05**; median answer length of B **<= 1.25x** A; the share of answered rows with a valid citation drops by **<= 0.05**; p95 live generation latency of B **<= 2x** A. Latency may be **n/a** (when either run was cached); the other three may not. |

The +0.03 threshold is the Part 4 rule for reaching a confirmation run, reused as the bar for
promotion.

**Container rules (container = CPU, Qdrant server, Part 7 HNSW constants fixed)**

| ID | Blind | Kind | Rule |
|---|---|---|---|
| T0 | yes | decision rule, report-only | **Thread sweep** in the container: reranked `/v1/search` over `serve_torch_threads` in {default, 2, 4, 8} on val QASPER questions **221-320** (questions 201-220 as warm-up). Pick the **lowest p50**; if candidates are within **5%** of it, take the **fewer threads**. The result becomes the compose default for `serve_torch_threads`. Nothing passes or fails here. |
| D1 | yes | blocking | **Parity.** The container with the release config against `data/rerank/val/base/ft-minilm.jsonl` on **all 868 val QASPER questions**: same top-5 **set** on **>= 97%** of questions, and **\|Delta Recall@5\| <= 0.005**. |
| D2 | yes | blocking | **Latency.** Container, reranked `/v1/search`, concurrency 1, val QASPER questions **21-220** (the first 20 questions as warm-up, as in Part 7 L1), **3 runs back to back** with the load average recorded. The **median of the three p95 values must be <= 1,500 ms.** A run is rerun only if it had errors, at most **2 reruns** in total. |

Where 1,500 ms comes from: the owner chose it. Part 6's limit was 1.0 s, set from an MPS
measurement; native CPU later measured about 1.02 s p95 (1,018.9 ms on the final Part 7 rerun). The
owner **rejected 1.0 s as likely to fail** for a container and set 1,500 ms. That makes D2 a
looser bar than Part 6's rule 5, and this doc says so rather than hiding it. The container has
never been measured for reranked search; D2 is blind in that sense.

**CI rules**

| ID | Rule |
|---|---|
| C1 | The CI amd64 image is **<= 2.0 GB** and runs as a **non-root** user. (Part 7's amd64 image measured 1.71 GB.) |
| C3 | The e2e script passes (see below), both on the freshly built image and, in `publish`, on the pushed image by digest. |

**Integrity rules (checked by `release gate`, recomputed by the CI `gate` job)**

| ID | Rule |
|---|---|
| E1 | The manifest matches its schema, and `production` points to an existing release. |
| E2 | **Digest chain:** the release digest = the selection-file digest (Part 6) = the final-test digest = the digest the service reported in the D1 and D2 runs. |
| E3 | **Evidence is committed after the protocol:** each evidence file was first committed after the commit that added this file, and that protocol commit is an **ancestor** of the commit being checked. The code records the protocol commit as the commit that added `docs/parts/08-promotion-ci.md`, so later edits to this file do not move it (the Part 7 method). |
| E4 | The recorded **sha256** of every evidence file matches the file. |
| E5 | **Releases are append-only** relative to `main`: no release present on `main` is changed or removed. |
| E6 | **No test-split file is modified since the protocol commit.** Part 8 never opens the test split. |

### The end-to-end script

The e2e script runs on CI with a **fixture corpus** (a few tiny papers) and **public stand-in
models**: `bge-small` as the retriever and `ms-marco-MiniLM` as the reranker, a **mock LLM**. It:

1. builds and starts the compose stack with a Qdrant server;
2. seeds the server with `serve push-index --from <fixture index>`;
3. starts the API with `serve_strict` and checks that `/ready` and `/v1/models` report the expected
   digests and a search and an ask (mock LLM) return a cited answer;
4. starts it again with a **wrong expected digest** and checks that startup is **refused**.

It does **not** cover: the promoted weights, retrieval quality, a real LLM, latency, index scale,
HNSW behaviour (the fixture is too small to build a meaningful graph), or MPS.

### Disclosures

- **M1 and M2 outcomes were known before this protocol.** They are listed so the gate is complete,
  not as evidence of anything blind.
- **The confirm set is blind for answers but not for retrieval.** Parts 5 and 6 used all of val
  (confirm questions included) to compute Recall@5 and to select the reranker. R1 and R2 only
  concern generated answers, which were never run on these questions; but `ft-minilm` was
  selected with retrieval results from these papers.
- **R2 relies on the faithfulness judge, which has never been audited,** and the
  unsupported-answer guardrail penalises a system that abstains less (a reranker that surfaces
  more evidence makes the generator answer more often, which can increase the unsupported rate).
- **A null result is a real possibility.** The unsupported-answer guardrail failed on interval
  width for `ft-minilm` in both Part 6 runs (upper bounds **0.0725** and **0.055** against 0.05).
  With 339 questions the interval is narrower than with 200, but nothing here guarantees it passes.
- **Confirm-set runs append to the DVC-tracked `data/rag/llm_cache`.** That folder needs
  `dvc commit` and `dvc push` afterwards. The runs also write per-run folders under
  `data/rag/runs/`.
- **CI cannot re-measure quality.** It trusts numbers produced on the owner's Mac and checks only
  that they are internally consistent, unmodified and applied to the rules correctly.
- **The e2e does not cover** the promoted weights, retrieval quality, a real LLM, latency, index
  scale, HNSW behaviour or MPS (see above).
- **Branch enforcement is weaker than it looks** because the plan is unconfirmed and assumed Free
  (see "Honest framing").
- **Deferred:** the L3 TTFT miss, a hosted LLM, bundle signing and Qdrant snapshots to Part 9;
  drift monitoring and stage-1 logging to Part 10.

### Pre-registration order

This file is committed **before** any of these: a confirm-set run (`eval answers --subset
confirm`), a container parity or latency run (D1, D2), the thread sweep (T0). These may come
**before or after** it: the `release` package and its unit tests, the CLI group, the CI rework, the
Dockerfile and compose changes, the fixture e2e script, and the `serve_torch_threads` setting
(its compose default stays unset until T0 has run).

Planned step order:

1. Commit this file (the protocol commit).
2. Write the `release` package (`rules.py` with the constants above, manifest schema, gate,
   promote, rollback, show), the `serve_torch_threads` setting, serving reads the release, and unit
   tests. `sync-registry` against a local MLflow.
3. CI rework (`check`, `gate`, `docker`, `publish`) and the fixture e2e script; check it locally
   under OrbStack.
4. Measure, in this order: **T0** (thread sweep, sets the compose default), then **D1** and **D2**
   with the release config in the container, then the two **confirm-set** runs (A = `r1`,
   B = `r2`) and `compare-answers`.
5. Write the evidence files, run `release gate`, and let the verdict stand: promote `r2` if every
   blocking rule passes, otherwise record the null result in `r2-gate.json`.
6. Run `dvc commit` and `dvc push` for the cache, push, let CI run, and publish the private image
   from `main`.
7. Write the remaining sections of this doc (results, concepts, design decisions, interview notes,
   "Go deeper") and update `docs/concepts.md`.
