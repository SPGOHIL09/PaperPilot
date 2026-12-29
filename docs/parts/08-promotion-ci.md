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

### Amendment 1 (before any measurement)

Decided by the project owner on 2026-12-28, in a later commit than the protocol commit (`bf66913`).

**This amendment is additive.** The protocol text above is unchanged from the protocol commit: no
threshold, rule or sentence was edited. The amendment records what the gate code does that the
original text left open or got wrong, and where the evidence files live. Where it says "supersedes"
it names a place in the original text and says which reading applies from now on. Editing this file
does not move the protocol commit, because E3 uses the commit that first *added* the file.

#### Status: nothing has been measured

At the time of this amendment:

- **No confirm-set run** has happened: there is no `data/rag/runs/val-confirm-*` folder.
- **No container parity (D1), container latency (D2) or thread sweep (T0) run** has happened.
- `metrics/release/r2/` holds **only** `gate.json`, the incomplete gate file: the verdict is
  `incomplete`, D1 and D2 are `missing`, and E2 is `missing` because no run has recorded a digest.
  `metrics/release/r1/gate.json` is the baseline's gate file. The Part 7 files under
  `metrics/serving/` are unchanged and are not Part 8 evidence.
- The commit list of the branch, `bf66913` (protocol), `2d4b22e` (manifest schema, runtime
  precedence, Settings fields), `8689633` (the gate), `8a66d8c` and `d117f91` (the fixes below), has
  no commit that adds a confirm, parity, bench or thread-sweep file. The drafter of this amendment
  checked the working tree and the reflog; it could not run `git log` itself, so the owner should
  confirm with `git log --stat -- metrics/release` before the first measurement.

#### 1. Why

A code review of the gate **before any measurement** found that it could pass wrongly. The review
found, among others:

- **It failed open on NaN.** A recorded `NaN` did not make a rule fail; now a non-finite or invalid
  number fails.
- **It could not verify how the runs were made.** `compare-answers --out` did not record the seed,
  the judges, the generator or the rerank depth (and the rest of the run settings), so the gate
  could not check "same judges", seed 13, the `qwen2.5:7b` generator or the top-50 depth.
- **E5 compared the manifest with itself** on a push to `main` (the base was the commit being
  checked), so "append-only" passed trivially.
- Related fixes in the same two commits (from their messages and the code that resulted): the
  guardrail decision is now one shared function between `compare-answers` and R2, the evidence is
  per release, and D1's 97% is integer arithmetic.

The fixes landed in commit `8a66d8c` (compare-answers records the run settings; the guardrail
decision became one shared function, `paperpilot.evaluation.guardrails.guardrail_status`) and
`d117f91` (gate fixes: fail closed, per-release evidence, `--all`, exact guardrails). None of them
changes a threshold.

#### 2. What the gate now reads and does (no threshold changed)

- **`compare-answers --out` records the run settings.** Besides the numbers it writes `seed`
  (`settings.eval_seed`), `allow_judge_mismatch`, `warnings` and `runs.a` / `runs.b`, each with:
  `subset`, `sample`, `seed`, `llm_model`, `judge_model`, `prompt_versions`, `k`, `search_mode`,
  `retriever`, `model_digest`, `reranker`, `reranker_digest`, `chunks_digest`, `cache_only`,
  `rerank_candidates` and `live_calls` (the live generation calls in the compared context).
- **R0** checks, for **both** sides: subset `confirm`, `sample` 339, prompt versions
  `rag-v1` / `correct-v2` / `faithful-v2`, `k` 5, search mode `dense`, generator
  `ollama_chat/qwen2.5:7b`, the recorded retriever and reranker equal to the release's, and
  `rerank_candidates` 50 on B (none on A). It also requires: the **same judge model on both
  sides**, `allow_judge_mismatch` false, **no warnings**, context `retrieved`, 339 paired questions,
  126 papers, and run folder names equal to the Part 4 names of these runs (see section 4).
- **R1** additionally requires the compare seed and both runs' seeds to equal **13**, 10,000
  resamples, and the primary metric `n` to be **339** scored pairs. A `NaN` or missing number fails.
- **R2** decides each guardrail with the **same function** as `compare-answers`, with **no
  tolerance**, and the result must **equal the status `compare-answers` recorded**. `n/a` fails,
  except latency when a run was cached (`cache_only` true or zero live calls).
- **D1** uses integer arithmetic: `100 * matches >= 97 * queries` (868 questions), and the recall
  difference is taken on the recorded 4-decimal values as `Decimal`. The parity check must be the
  one against `data/rerank/val/base/ft-minilm.jsonl`, run on CPU against the Qdrant **server** in a
  container profile (`docker-...`), with the served retriever `base`, reranker `ft-minilm` and
  50 candidates.
- **D2** accepts only runs of `/v1/search` with 200 questions and 20 warm-up, a recorded load
  average, and the same served block as D1. A run with errors is a rerun and does not count; there
  must be exactly three runs without errors and at most two reruns.
- **E2 chains more than the reranker digest.** The reranker digest must be equal across: the
  release, the Part 6 selection file, the Part 6 final-test file, the confirm run B, and the
  digest the service reported in D1 and in every error-free D2 run. The **chunks digest** must be
  equal across confirm A, confirm B, D1 and D2. The **retriever id** must equal the release's,
  compared **without the `@unpinned` suffix**. **Disclosure: the retriever weights themselves are
  not pinned**; the service adds `@unpinned` to a stock model id because it has no weight digest
  for it. E2 shows that the same retriever *name* was used throughout, not that the same
  *weights* were.
- **E3 also freezes two Part 6 files.** `metrics/reranker_selection.json` and
  `metrics/reranker/final_test.json` must be **unchanged since the protocol commit** (and present in
  it), in addition to each Part 8 evidence file being first committed after the protocol commit.
- **M2 is stricter:** the final-test file must have `split` equal to `test`, `reopened` equal to
  `false`, the candidate recorded as the winner with the same digest, and CI lower bound > 0.
- **E5 uses an explicit base.** In CI the gate is given `--base-ref` (the PR base, or the push's
  `before` commit). A base that resolves to **HEAD** is refused (`missing`, so the verdict is not
  `pass`). Releases must be unchanged, first and in order, and the base **events must be a prefix**
  of the current events (append-only).
- **`release gate --all`** recomputes **every** release in the manifest and every pre-registered
  proposal, fails on any committed gate file that differs from the recomputation, fails on gate
  files that belong to no release, and fails on a `fail` or `incomplete` verdict of the production
  release only.

#### 3. Evidence paths are per release (supersedes the unnumbered names above)

The evidence of release `r2` lives at:

| File | Used by |
|---|---|
| `metrics/release/r2/confirm_answers.json` | R0, R1, R2, E2 (the `compare-answers --out` file) |
| `metrics/release/r2/parity-docker-cpu-release.json` | D1, E2 |
| `metrics/release/r2/bench-docker-cpu-release.json` | D2, E2 |
| `metrics/release/r2/diag-threads.json` | T0 |
| `metrics/release/r2/gate.json` | the gate file of `r2` (`r1` has `metrics/release/r1/gate.json`) |

This **supersedes** these sentences of the original text, which name no evidence path of their own
or use the old gate-file names: the Goal's "a per-release `r<n>-gate.json`" and the Outcome rule's
"`r2-gate.json` records which rule failed". Read both as **`metrics/release/r<n>/gate.json`**
from now on. `metrics/release_gate.json` (the production release's gate) is unchanged.

#### 4. The two confirm runs and the comparison

A = `r1` (the base retriever, no reranker). B = `r2` (the base retriever plus the `ft-minilm`
reranker over the top 50). The flags below are from `paperpilot eval answers --help` as coded in
`src/paperpilot/cli.py`. Settings defaults supply the rest: `rag-v1`, `k=5`, `dense`, `correct-v2`,
`faithful-v2`, the `qwen2.5:7b` generator, the `llama3.1:8b` judge and `settings.eval_seed` 13.

```bash
# A = r1: base retriever, no reranker (retrieved context only)
uv run --extra ml paperpilot eval answers --subset confirm --contexts retrieved \
    --retriever base --reranker none
# B = r2: base retriever + ft-minilm over the top 50 (PAPERPILOT_RERANK_CANDIDATES defaults to 50)
uv run --extra ml paperpilot eval answers --subset confirm --contexts retrieved \
    --retriever base --reranker ft-minilm
# the comparison the gate reads
uv run paperpilot eval compare-answers \
    val-confirm-rag-v1-k5-dense-retrieved \
    val-confirm-rag-v1-k5-dense-retrieved-rr_ft-minilm \
    --context retrieved --out metrics/release/r2/confirm_answers.json
```

- The run folder names are what `run_name` produces for these settings; the gate accepts the names
  with or without the `-retrieved` suffix (both contexts or retrieved only).
- Do **not** pass `--cache-only`, `--allow-judge-mismatch`, `--sample`, `-k`, `--mode`,
  `--prompt-version`, `--judge-version` or `--faithful-version`, and do not set
  `PAPERPILOT_LLM_MODEL`, `PAPERPILOT_JUDGE_MODEL` or `PAPERPILOT_EVAL_SEED` to non-default values:
  each would change what the runs record or their folder names, and the gate would fail R0 or R1.
- There is **no command-line flag for the rerank depth**. It comes from `settings.rerank_candidates`
  (default 50), is recorded as `rerank_candidates` in the run's metrics, and is checked by R0.

**TODO: not determined from the code, so not decided here.**

- The exact commands of the **D1 parity run, the D2 back-to-back bench and the T0 thread sweep**
  that write `parity-docker-cpu-release.json`, `bench-docker-cpu-release.json` and
  `diag-threads.json` (including how `load_average` and the `back_to_back` list are recorded).
  They must be added to this amendment, or a further one, before those runs.
- Which judge model the owner will use for both confirm runs: the commands above use the Settings
  default (`ollama_chat/llama3.1:8b`); the gate only requires it to be the same on both sides.

#### 5. Operating constraints

- **Merge the PR with a merge commit only.** A squash or rebase merge rewrites the protocol commit
  and the evidence commits into new SHAs. E3 (evidence committed after the protocol commit) and the
  drift check (the gate files are recomputed on those SHAs) would then break.
- **The CI `gate` job needs `fetch-depth: 0`** (the gate refuses a shallow clone, because it
  cannot find the protocol commit), **the dev dependencies** (PyYAML, which E6 uses to read
  `dvc.lock`) and **`--base-ref`** (the PR base, or the push's `before`). The CI rework has not
  been done yet, so this describes what the job must do; it is not yet in `.github/workflows/ci.yml`.
- **The `release_gate` DVC stage** (`paperpilot release gate --all --write`) **exits 1 on `main`**
  unless a distinct base exists, because the default base (`origin/main`, then `main`) is then the
  commit being checked and E5 is `missing`. Run it on a branch, or pass `--base-ref`.

#### 6. Known remaining gaps

- **D2's thread count is checked by hand** until the service reports `torch_threads`; the gate
  does not read it.
- **The protocol section's text is not checked for unchanged-since-commit.** The gate finds the
  protocol commit from the file's first addition, but nothing compares this section's text with
  that commit. The only guard is review of the diff, which for this file should show additions
  after `bf66913` and no edited line.
- **The gate cannot verify the question ranges** (val QASPER 221-320 for T0, 21-220 for D2, with
  their warm-ups) **or that the three D2 runs were made back to back.** It checks counts (`n` 200,
  `warmup` 20) and that a load average was recorded.
- **The recorded settings (seed, judges, generator and so on) are as the tooling wrote them,** not
  independently audited. E3 and E4 catch a file changed after it was committed, not a file whose
  contents were wrong when it was written.
- **The retriever weights are not pinned** (see E2 above).

### Amendment 2 (before any measurement)

Decided by the project owner on 2026-12-28, in a later commit than Amendment 1 (`37363e7`) and the
protocol commit (`bf66913`).

**This amendment is additive.** The protocol text and Amendment 1 above are unchanged from their
commits: no threshold, rule or existing sentence was edited, and no rule changes. It only pins how
the three container measurements (D1, D2 and T0) are produced, because the tools that write them
did not exist when the protocol was written. Editing this file does not move the protocol commit
(E3 uses the commit that first *added* the file).

#### Status: nothing has been measured

At the time of this amendment:

- `metrics/release/r2/` holds **only** `gate.json` (still the incomplete gate file of Amendment 1).
  `metrics/release/r1/` holds only its own `gate.json`. There is no `confirm_answers.json`,
  `parity-docker-cpu-release.json`, `bench-docker-cpu-release.json` or `diag-threads.json`.
- **No confirm run folder exists**: there is no `data/rag/runs/val-confirm-*` folder (the run
  folders there are the earlier `tune-*`, `val-baseline-*`, `val-tune-*` and `test-baseline-*`
  runs of Parts 4 to 6).
- There is no `playground/t0/` folder, so no T0 bench file exists either. The files under
  `metrics/serving/` are the Part 7 files and are not Part 8 evidence.
- The reflog of the branch lists these commits since the protocol: `2d4b22e`, `8689633`, `8a66d8c`,
  `d117f91`, `37363e7` (Amendment 1), `f4ae20b` (promote, rollback, sync-registry), `9e97583`
  (serving reads the release) and `a7fed8b` (the bench tooling this amendment describes). By their
  messages none of them adds a measurement file.
- The drafter of this amendment had no shell: it listed the folders and read the reflog, but could
  not run `ls` or `git log --stat -- metrics/release data/rag/runs`. The owner should run
  `ls metrics/release/r2` and `git log --stat -- metrics/release data/rag/runs` before the first
  measurement and confirm the two statements above.

#### 1. Why

The protocol says what D1, D2 and T0 must show, but the writers of their evidence files did not
exist: `serve bench` had no `--offset`, `--repeat`, `--max-reruns` or `--out`, `serve parity` had no
`--out`, there was no `serve assemble-sweep`, and the service did not report its thread count or
its release. They were added in `a7fed8b` and `9e97583` (with `tests/test_serving_evidence.py`,
which feeds the files they write through the real `check_d1`, `check_d2` and `check_t0`). This
amendment pins the exact commands, so that the evidence is made one way, decided before it is
made. **No rule or threshold changes**: T0's pick (lowest p50, within 5% take fewer threads), D1's
97% and 0.005, and D2's 1,500 ms on the median of three p95 values are the constants in
`src/paperpilot/release/rules.py`, as in the protocol.

#### 2. T0: the thread sweep (four container starts)

One container start per setting, with the release config (CPU, Qdrant server, `base` retriever,
`ft-minilm` reranker over the top 50). `PAPERPILOT_SERVE_TORCH_THREADS` is **unset** for `default`,
and set to `2`, `4` and `8` for the other three. For each start, run this bench (replace
`<setting>` by `default`, `2`, `4` or `8`):

```bash
uv run paperpilot serve bench --url http://127.0.0.1:8000 --profile docker-cpu-threads \
    --endpoint search --concurrency 1 --offset 200 --n 100 --wait-ready 600 \
    --out playground/t0/bench-<setting>.json
```

Then assemble the four files into the T0 evidence:

```bash
uv run paperpilot serve assemble-sweep default=playground/t0/bench-default.json \
    2=playground/t0/bench-2.json 4=playground/t0/bench-4.json 8=playground/t0/bench-8.json \
    --out metrics/release/r2/diag-threads.json
```

- `--offset 200 --n 100` means the **warm-up is val QASPER questions 201-220** and the **measured
  questions are 221-320** (1-based, in file order; the first 20 questions after the offset warm
  up). `--concurrency 1` is explicit because the single-run default is levels 1 and 4.
- `--wait-ready 600` polls `/ready` for up to 600 seconds first and records the time to ready.
- `--out` writes this one run only to that path (not to `metrics/serving/`), and **refuses to
  overwrite** an existing file.
- `assemble-sweep` refuses a sweep unless: all four settings are given once, each file is a
  single-run bench of `/v1/search` with a concurrency-1 level, `n` is 100, `warmup` 20 and `offset`
  200, a reranker was served, a **numbered setting reported exactly that thread count** in
  `/v1/models` (`torch_threads`), and all four served the same models (device, retriever, Qdrant,
  reranker, LLM and digests) in the same search mode. It records the thread count each service
  **reported**; for `default` that is whatever torch chose in the container. It prints the choice
  of `choose_threads` on stderr, but the choice is the gate's (rule T0, report-only: nothing
  passes or fails).
- The four bench files in `playground/t0/` are git-ignored and **not committed**. The sweep file
  records each one's path and sha256 (`source`, `source_sha256`) and copies its numbers, so a
  reader can see which bytes were assembled, but cannot re-open them from the repository.
- **After T0 and before D1 and D2**, the compose default for `serve_torch_threads` is set to the
  T0 choice (the lowest p50; if candidates are within 5% of it, the fewer threads), in **its own
  commit**. If the choice is `default`, the compose default stays unset. D1 and D2 then run with
  that default.

#### 3. D1: parity in the container

On the running container, with the compose default from T0:

```bash
uv run paperpilot serve parity --url http://127.0.0.1:8000 --profile docker-cpu-release \
    --out metrics/release/r2/parity-docker-cpu-release.json
```

- Do **not** pass `--check`: with a reranker loaded the check is chosen from `/v1/models` as P3
  (`ft-minilm` on `base`). It sends every val query (QASPER and synthetic) with k=10, dense mode
  and reranking on, and compares with `data/rerank/val/base/ft-minilm.jsonl`. D1 reads the
  **868 val QASPER questions** of the file. P3's own status in the file is `report-only` on a CPU
  device; the verdict is `check_d1`'s, not that status.
- `--out` writes the file alone to that path and refuses to overwrite it.

#### 4. D2: back-to-back latency in the container

On the **same running container**, **after D1**:

```bash
uv run paperpilot serve bench --url http://127.0.0.1:8000 --profile docker-cpu-release \
    --endpoint search --concurrency 1 --n 200 --repeat 3 --max-reruns 2 \
    --out metrics/release/r2/bench-docker-cpu-release.json
```

- Offset 0 (the default) means the **warm-up is questions 1-20** and the **measured questions are
  21-220**. Do **not** pass `--mode`: the service's default search mode is used and recorded, and
  reranking is on by default.
- `--repeat 3` runs the whole bench three times back to back and writes
  `{"back_to_back": [...]}`: every run in the order it was made, errored runs included. With
  `--max-reruns 2`, one more run follows each run with errors, at most twice, and then the runs
  stop. `--repeat` and `--max-reruns` need `--out`, and only concurrency 1 is allowed. The gate
  recounts the runs from the file: exactly three error-free runs, at most two errored runs.
- Every run records `load_average` (1, 5 and 15 minutes) at its start and `load_average_end` at its
  end.

#### 5. Not fixed here

The **container-start sequence** is not decided in this amendment: `docker compose up`,
`serve push-index` into the container's Qdrant, how the release file and the bundle reach the
container, and how the image tag and digest are recorded. It is finalized with the Dockerfile and
compose step and recorded in a short Amendment 3 or in the results section, **before any run**.
Until then these three commands say what is run against a running container, not how it is
started.

#### 6. Fixed by this amendment

- **The judge model of the confirm runs** is the Settings default, `ollama_chat/llama3.1:8b`, on
  both sides. (The gate only requires the same judge on both sides; this removes the TODO of
  Amendment 1 section 4.)
- **`PAPERPILOT_DATA_DIR` stays relative** (the default `data`), because D1 matches the recorded
  reference path string `data/rerank/val/base/ft-minilm.jsonl` exactly. The parity and bench
  commands run from the repository root, on the Mac, against the container's URL.
- **`PAPERPILOT_PROTOCOL_COMMIT` is not set.**
- **`--out` never overwrites.** An evidence file is written once. A rerun of a measurement needs a
  **deliberate deletion** of the file first, and that deletion and the reason for it **must be
  disclosed in the results**.

#### 7. Checked by hand, not by the gate (disclosures)

The gate cannot see these, so the owner checks them and the results section says what was found:

- That the `default` start really had `PAPERPILOT_SERVE_TORCH_THREADS` **unset**. The sweep records
  only the count the service reported.
- D2's `offset` (0) and its recorded thread count, and that the **thread count of D2 equals the T0
  choice**. The gate does not read `torch_threads`.
- Whether the **container restarted between D1 and D2** (the service reports startup and the
  thread count, but nothing compares them across files).
- That D2's recorded `mode` is the search mode intended (the gate does not read it).
- That the **load average is the host Mac's, not the container's**: the client (`serve bench`)
  runs on the Mac and reads its own `os.getloadavg()`; the container runs in a VM under it.
- The **question ranges and the back-to-back-ness** beyond what is recorded: for D2 and T0 the
  gate checks `n` and `warmup`, a recorded load average and the error counts. It cannot check
  that the questions were 21-220 or 221-320 (T0's `assemble-sweep` does check `offset` 200), nor
  that the three runs were made without a pause.
- **Recorded `protocol_commit` fields are not all Part 8's.** The sweep file and the
  `{"back_to_back": ...}` wrapper record Part 8's protocol commit. The single-run bench files
  and each run inside `back_to_back`, and the parity file, record the commit that added
  `docs/parts/07-serving.md`, since those writers are the Part 7 tools. E3 uses git, not this
  field.

#### 8. What was added to the existing outputs (additive keys)

The Part 7 bench and parity files keep every key they had. The new keys are:

- In a bench run (`runs.<endpoint>`): `offset`, `load_average` and `load_average_end`. In the bench
  file's top level: `measured_at`, `load_average` and `load_average_end` (those of the run just
  made). With `offset` above 0, the `queries` text says how many questions were skipped; with 0 it
  is the Part 7 text.
- In the `served` block (bench and parity): `torch_threads` (torch's intra-op thread count as
  reported by `/v1/models`, `None` if torch is not installed) and `release` (the id, the file's
  sha256 and the overrides, or `None`).
- New file shapes: `{"back_to_back": [...], "repeat", "max_reruns", "errored_runs", "protocol",
  "protocol_commit", "note", "profile"}` for D2, and `{"sweep": {"default" | "2" | "4" | "8":
  {"threads", "latency_ms", ...}}, "path", "mode", "n", "warmup", "offset", "served", ...}` for T0.

### Amendment 3 (before any measurement)

Decided by the project owner on 2026-12-28, in a later commit than Amendment 2 (`8662c2f`),
Amendment 1 (`37363e7`) and the protocol commit (`bf66913`).

**This amendment is additive.** The protocol text, Amendment 1 and Amendment 2 above are unchanged
from their commits: no threshold, rule or existing sentence was edited, and no rule changes. Where
this amendment corrects or supersedes a sentence of an earlier section, section 2 quotes the earlier
wording and says which reading applies from now on. The amendment also closes the item that
Amendment 2 left open ("5. Not fixed here"): the container-start sequence for the real runs
(section 4). Editing this file does not move the protocol commit (E3 uses the commit that first
*added* the file).

#### Status: nothing has been measured

At the time of this amendment:

- `metrics/release/r2/` holds **only** `gate.json`, and `metrics/release/r1/` holds only its own
  `gate.json`. There is no `confirm_answers.json`, `parity-docker-cpu-release.json`,
  `bench-docker-cpu-release.json` or `diag-threads.json`.
- **No confirm run folder exists**: the folders under `data/rag/runs/` are the earlier `tune-*`,
  `val-baseline-*`, `val-tune-*` and `test-baseline-*` runs of Parts 4 to 6, and none has
  `confirm` in its name.
- There is no `playground/t0/` folder, so no T0 bench file exists either.
- The reflog of the branch lists these commits since Amendment 2: `41a631e` (Dockerfile release
  copy, compose), `91ef62d` (e2e fixture corpus and `docker/ci-e2e.sh`), `0b2c684` (CI gate job,
  e2e in the docker job, private GHCR publish), `ab05812` (review fixes for release and serving
  code) and `e8bbf88` (review fixes for CI, compose and the e2e script). By their messages none of
  them adds a measurement file. The `git status` snapshot of the drafting session was clean at its
  start.
- **What the drafter could not verify.** The drafter had no shell: it listed the folders and read
  the reflog (`.git/logs/HEAD`) and the code as it is at `e8bbf88`, but it could not run `ls`,
  `git log --stat` or `git status` itself, and it did not see the diffs of `ab05812` and `e8bbf88`
  as diffs (so "what the fixes changed" is described from the resulting code, not from the diffs).
  Before the first measurement the owner should run
  `ls metrics/release/r2`, `ls data/rag/runs | grep confirm` and
  `git log --stat e5dbd26..HEAD -- metrics data/rag` and confirm that they show nothing new.

#### 1. Why

After the CI workflow, the compose file and the e2e script were written, the whole branch went
through a review (the reviewer role of this project). The owner's account of it is that it found
**2 blocking and about 9 should-fix issues**; this amendment does not reproduce the review. The
fixes are in `ab05812` (release and serving code) and `e8bbf88` (CI, compose and the e2e script).
**No threshold or rule changed.** The constants in `src/paperpilot/release/rules.py` that the drafter
read still have the protocol's values: R1 +0.03 with the CI lower bound above 0, D1 97% and 0.005,
D2 1,500 ms on the median of three p95 values with at most two reruns, T0 within 5%, C1 2.0 GB.
What changed is how reliably the tools refuse a run that would be unsound, and what the sentences
of the earlier sections say about CI (section 2). Section 3 lists the new safeguards so that the
results can say which ones were in force when the evidence was made.

#### 2. Corrections to earlier text (nothing is edited; this is what applies now)

**a. CI is no longer "not done".** Amendment 1, section 5, says: "The CI rework has not been done
yet, so this describes what the job must do; it is not yet in `.github/workflows/ci.yml`." That was
true when it was written. The rework is now committed (`0b2c684`, fixed in `e8bbf88`). The `gate`
job does what section 5 said it must: `fetch-depth: 0`, the dev dependencies (`uv sync --locked`),
and `--base-ref` (the PR base for a pull request, the push's `before` commit for a push, and
`HEAD^1` for a manual run or an all-zero `before`). It runs
`paperpilot release gate --all --base-ref ... --summary`. **The workflow has still never run on a real
runner**; it is checked only by reading it and by running `docker/ci-e2e.sh` locally.

**b. `assemble-sweep` compares less and requires more.** Amendment 2, section 2, says that it
refuses a sweep unless "all four served the same models (device, retriever, Qdrant, reranker, LLM
and digests) in the same search mode". In the code now (`serving/evidence.py`,
`same_search_models`) it compares **device, retriever, Qdrant, reranker and the LLM name, and the
digests except the Ollama digest**: `/v1/search` never calls the LLM, and a container start may
see a different Ollama pull, so the Ollama digest is irrelevant to this measurement. The LLM name is
still compared. In addition, each input file must have a **profile starting with `docker-`**, exactly
**one concurrency level, `[1]`**, and **no failed request** (a setting with errors is rerun into a
new file). Read Amendment 2's sentence with these rules.

**c. The publish order of the Goal is superseded.** The Goal says: "`publish`: push the **private**
image `ghcr.io/spgohil09/paperpilot-api:sha-<short>` on pushes to `main` (a manual
`workflow_dispatch` pushes the `sha-` tag only), run the e2e script again **against the pushed image
by digest**, and only then retag it `:main`, and only if `check`, `gate` and the e2e all passed."
That put a tag on the image before the e2e had run. From now on the job (`publish`, which `needs`
`check`, `gate` and `docker`) does this, in order:
1. build the amd64 image and **push it by digest only** (`push-by-digest=true`, no tag, with
   provenance and SBOM);
2. pull it **by digest** and run `docker/ci-e2e.sh` on `repo@digest`;
3. only after the e2e passed, add the tag **`sha-<short>`** (`docker buildx imagetools create`);
4. add **`:main` only on a `push` event to `main`**, and only if `git ls-remote origin
   refs/heads/main` still equals the commit being published (a newer push owns `:main`).
   A manual run from a branch pushes the `sha-` tag only, and a manual run never moves `:main`.
The third-party actions of the `publish` job are pinned by commit SHA; the other jobs use version
tags. `packages: write` is still only on `publish`, and only the built-in `GITHUB_TOKEN` is used.

**d. The `gate` job does not use `git diff`.** The Goal says it "fails if
`git diff --exit-code metrics/release_gate.json` shows a difference". The job runs
`release gate --all`, which compares **every** committed gate file with the recomputation in
Python, fails on a gate file that belongs to no release or proposal, and fails on a `fail` or
`incomplete` verdict of the production release. The intent is the same; the check is wider.

**e. Rollback is gated.** The Goal says: "`promote` and `rollback` move the `production` pointer
and append an event." It does not say that a rollback is checked. (The coordinator's note on this
amendment says the earlier design did not re-gate a rollback; those words are not in this file, so
this amendment states the rule rather than quoting them.) From now on `release rollback` **refuses a
target that does not recompute to `baseline` or `pass`** as the production release of the new
manifest. There is **no force flag**. It also needs a base for E5 (`--base-ref`), and it **writes both
gate files** (`metrics/release/<to>/gate.json` and `metrics/release_gate.json`), then the manifest.
The way out of a bad production is a rollback to the baseline, whose evidence is none.

**f. The e2e script differs from its description.** The protocol's "The end-to-end script" says it
starts the API "again with a **wrong expected digest**" and checks that "a search and an ask (mock
LLM) return a cited answer". As built (`docker/ci-e2e.sh`): the refusal is provoked with a **release
file whose reranker digest is wrong** (`PAPERPILOT_RELEASE_FILE=/e2e/release-bad.json`; the
release digest becomes the expected digest), and the script checks that the logs name the reranker
digest, that `/ready` never answers 200 and that the container exits non-zero. The cited answer is
checked by `paperpilot serve smoke` inside the container (a search and a **streamed** cited mock
answer). It also compares the image's baked `/app/configs/release.json` with the checkout's file,
runs the e2e as the non-root uid 10001, and uses its own compose project (`ppe2e`) with
`--pull never` for the image under test. The fixture release it writes is a test fixture, not a
promotion, and never touches `configs/release.json`.

#### 3. New safeguards in the tooling (disclosure)

None of these changes a rule. They make the tools refuse to produce evidence that could mislead.

- **`.partial` markers.** `serve bench --out`, `serve bench --repeat ... --out` and
  `serve parity --out` write `<out>.partial` when they start (status `running`; for `--repeat` also
  the runs made so far, rewritten after each run). It is removed only after `out` was written. If the
  measurement dies (an exception or Ctrl-C), it stays, marked `aborted` with the reason, and **the
  next run with that `--out` is refused** until the marker is **deleted deliberately**. The deletion
  and its reason **must be disclosed in the results**. `assemble-sweep` has no marker (it only reads
  files and writes once).
- **`--out` never overwrites.** The check runs before the measurement, and the file is created
  exclusively at the end. Rerunning a measurement needs a deliberate deletion of the file, which is
  also disclosed (as in Amendment 2, section 6).
- **`promote` needs T0 and a base.** It refuses, before writing anything, if
  `metrics/release/r2/diag-threads.json` does not exist (T0 is report-only in the gate, but the
  compose thread default comes from it) and if E5 has no base to compare with (pass `--base-ref`).
  It gates the proposal, and only on `pass` appends the release, moves `production`, appends a
  `promote` event, **re-gates the new manifest in memory** (it must still pass, else nothing is
  written) and writes the gate files before the manifest, each atomically. On `fail` or
  `incomplete` it writes only `metrics/release/r2/gate.json` (the null-result record) and exits 1.
- **`sync-registry` is stricter.** It takes `--base-ref`, and it refuses: `configs/release.json`
  with uncommitted changes, a `metrics/release_gate.json` that is not byte-equal to the gate
  recomputed now (or is the gate of another release, or has a verdict other than `baseline` or
  `pass`), a registry version that does not exist, and a version whose `model_digest` tag differs
  from the release's digest. Everything is checked before anything is changed.
- **The manifest ties `production` to its events.** The `ReleaseFile` validator requires that the
  first event starts at the lowest-numbered release, that each event starts where the previous one
  ended, and that `production` is where the last event ended (the first release when there are
  none). A hand-edited pointer that the events do not explain no longer loads.
- **Serving checks which release it reads.** When it serves from a bundle with the default
  `release_file` (the image's `/app/configs/release.json`) and the bundle holds its own
  `release.json`, a bundle file whose sha256 **differs** from the image's makes `serve_strict`
  startup **refuse** (without strict, a warning) unless `PAPERPILOT_RELEASE_FILE` is set
  explicitly. An explicitly set release file that does not exist, or any invalid release file,
  fails startup in strict and non-strict mode alike; only a missing file at the default path is
  ignored (the Part 7 behaviour).

#### 4. The container-start sequence for the real runs

This fixes the item "Not fixed here" of Amendment 2. It is derived from `docker/ci-e2e.sh` (which
passes locally), `compose.yaml`, the Part 7 F1 recipe and the code read for this amendment. The
commands of D1, D2 and T0 themselves are those of Amendment 2, sections 2 to 4, unchanged.

**What is decided, and why:**

- **The image** is built on this Mac from a clean checkout with
  `GIT_COMMIT=$(git rev-parse HEAD) docker compose build api`, so `/v1/models` reports
  `app.git_commit` equal to that commit (the loader reads `$GIT_COMMIT`, baked by the Dockerfile).
  **It is the Mac's native architecture** (Part 7 recorded 1.58 GB arm64 for the local build), not the
  amd64 image of CI. D1 and D2 measure the local image under OrbStack; the amd64 image is checked
  only for size, user and the e2e. The image ID is recorded in the results. **One image is used for
  T0, D1 and D2**: the commits made between them (the T0 file and the compose default) change no file
  of the image, which is checked by hand (step 5 of the commands below).
- **The bundle** is `serve bundle --reranker ft-minilm`, with **no `--with-index` and no
  `--from-release`**. The bundle has no `release.json`, so the service reads the image's baked
  `/app/configs/release.json`, whose production is `r1`. A bundle made `--from-release` would
  ship the same file (production is still `r1`), but it would add nothing. `--with-index` is not
  used because the vectors are pushed from this Mac's embedded index (next point).
- **The vectors** are copied into the container's Qdrant server with
  `serve push-index --to http://127.0.0.1:6333` from **this Mac's embedded index**
  (`data/index/qdrant`), exactly as in Part 7 F1. **They do not come from the bundle.** The parity
  reference `data/rerank/val/base/ft-minilm.jsonl` was computed from that same embedded index, so
  this is the source D1 needs. The `--with-index` path was added after F1 and has not been run
  against Docker (Part 7); it is not used here.
- **`r2` is served as an override of `r1`.** Production is `r1`, so `PAPERPILOT_RERANKER=ft-minilm`
  is an explicit override. `/v1/models` therefore shows **reranker label `candidate`** and
  **`release.overrides == ["reranker"]`** with `release.id == "r1"`, and retriever label `default`.
  **This is expected and not a fault**; the gate does not read the label or the release block
  (`served_problems` checks the device `cpu`, Qdrant `server`, retriever `base`, reranker
  `ft-minilm` and 50 candidates). Both are recorded in the served block of the evidence files.
- **Strict startup verifies the weights.** `PAPERPILOT_SERVE_STRICT=true` and
  `PAPERPILOT_SERVE_EXPECTED_RERANKER_DIGEST=32ca15db9e5a11837697782757fa9af46fa1c270867c018d94c8e66a7beee009`
  (the full `model_digest` of `ft-minilm` in `metrics/reranker_selection.json`, the winner). The
  release names no sha256 for the base retriever (its digest is the hub id), so no expected embedder
  digest is set; the retriever weights stay unpinned, as disclosed in Amendment 1, section 2.
- **Inside the container** `PAPERPILOT_DATA_DIR` is `/bundle/data` (the Dockerfile's `ENV`; compose
  does not pass the host's value). Amendment 2's "`PAPERPILOT_DATA_DIR` stays relative" is about the
  **host shell** that runs `serve parity` and `serve bench`, from the repository root.
  `PAPERPILOT_PROTOCOL_COMMIT` stays unset (host).
- **Host Ollama is not needed** for T0, D1 and D2: they call only `/v1/search`, and the startup
  probe of Ollama never fails startup. Keep Ollama stopped during these runs so that it does not
  use memory or CPU. It is needed for the confirm runs, which run on the Mac natively (MPS), not in
  Docker, **after** D2 and with the container stopped.
- **Thread setting per start.** For T0 the container is **recreated** for each setting, in the
  order of Amendment 2: `default` (variable unset), `2`, `4`, `8`. After T0 the compose default is
  committed; then one start with that default serves **D1 and then D2 on the same running
  container**, with no restart in between.
- **The machine is otherwise idle only as far as the owner can make it** (close other heavy
  applications; no builds or tests running). This is **checked by hand and disclosed**; the tools
  record the host's load average at the start and end of each run, and the results quote `uptime`
  before each measurement. (Optional, a suggestion, not from the code: run the sessions under
  `caffeinate -i` so the Mac does not sleep.)

**The commands, in order** (repository root, on the Mac, `uv` available, OrbStack running):

```bash
# 0. Preflight. Nothing here may print anything unexpected.
git status --porcelain                          # must print nothing (clean tree)
git rev-parse HEAD                              # H0: record it; the image is built at H0
ls metrics/release/r2                           # gate.json only
ls data/rag/runs | grep confirm                 # must print nothing
ls data/rerank/val/base/ft-minilm.jsonl data/eval/val.jsonl   # both present (dvc pull if not)
grep -sE '^[[:space:]]*PAPERPILOT_(SERVE_TORCH_THREADS|RETRIEVER|RERANKER|RELEASE_FILE|SERVE_EXPECTED_[A-Z_]+|SERVE_STRICT|LLM_MOCK_RESPONSE|BUNDLE_DIR|IMAGE|SERVE_PORT|PROTOCOL_COMMIT)=' .env   # active lines only: must print nothing
env | grep -E '^PAPERPILOT_(SERVE_TORCH_THREADS|RETRIEVER|RERANKER|RELEASE_FILE|SERVE_EXPECTED_[A-Z_]+|SERVE_STRICT|LLM_MOCK_RESPONSE|BUNDLE_DIR|IMAGE|SERVE_PORT|PROTOCOL_COMMIT)='   # must print nothing
docker info --format 'cpus={{.NCPU}} mem={{.MemTotal}}'         # record: the VM the container runs in

# 1. The bundle: the ft-minilm reranker and the base embedder, BM25, catalog; no vectors, no release.
uv run paperpilot serve bundle --reranker ft-minilm
grep -c '"digest": "32ca15db9e5a11837697782757fa9af46fa1c270867c018d94c8e66a7beee009"' build/serving/bundle.json   # must print 1

# 2. The image, built at H0; record its ID and revision label.
GIT_COMMIT=$(git rev-parse HEAD) docker compose build api
docker image inspect paperpilot-api:dev --format '{{.Id}}'      # record: the image ID
docker image inspect paperpilot-api:dev --format '{{index .Config.Labels "org.opencontainers.image.revision"}}'   # must equal H0
docker run --rm --entrypoint sha256sum paperpilot-api:dev /app/configs/release.json
shasum -a 256 configs/release.json              # the two hashes must be equal (r1 is read from the image)

# 3. Qdrant alone (the API would fail strict startup on an empty server), then the vectors.
docker compose up -d --no-build --wait qdrant
uv run paperpilot serve push-index --to http://127.0.0.1:6333   # record "Pushed N points"; no embedded process may hold data/index/qdrant

# 4. T0: one start per setting (default = variable unset), then the bench, in this order.
mkdir -p playground/t0
for s in default 2 4 8; do
  if [ "$s" = default ]; then t=(-u PAPERPILOT_SERVE_TORCH_THREADS); else t=(PAPERPILOT_SERVE_TORCH_THREADS=$s); fi
  env "${t[@]}" PAPERPILOT_RERANKER=ft-minilm PAPERPILOT_SERVE_STRICT=true \
      PAPERPILOT_SERVE_EXPECTED_RERANKER_DIGEST=32ca15db9e5a11837697782757fa9af46fa1c270867c018d94c8e66a7beee009 \
      docker compose up -d --no-build --force-recreate api || break
  for _ in $(seq 120); do curl -sf http://127.0.0.1:8000/ready >/dev/null && break; sleep 5; done
  curl -sf http://127.0.0.1:8000/ready >/dev/null || { echo "NOT READY: setting $s"; break; }
  curl -sf http://127.0.0.1:8000/v1/models | python3 -I -c 'import json,sys; d=json.load(sys.stdin); print(d["app"]["git_commit"], d["device"], d["retriever"]["name"], d["retriever"]["label"], d["retriever"]["qdrant"], d["retriever"]["points"], d["reranker"]["name"], d["reranker"]["label"], d["reranker"]["digest"], d["reranker"]["candidates"], d["release"], d["torch_threads"])'
  uptime
  uv run paperpilot serve bench --url http://127.0.0.1:8000 --profile docker-cpu-threads \
      --endpoint search --concurrency 1 --offset 200 --n 100 --wait-ready 600 \
      --out playground/t0/bench-$s.json || break
done
uv run paperpilot serve assemble-sweep default=playground/t0/bench-default.json \
    2=playground/t0/bench-2.json 4=playground/t0/bench-4.json 8=playground/t0/bench-8.json \
    --out metrics/release/r2/diag-threads.json    # stderr prints the T0 choice

# 5. Commit the T0 file, then the compose default in its own commit (Amendment 2, section 2):
#    git add metrics/release/r2/diag-threads.json && git commit ...
#    edit compose.yaml (only if the choice is not `default`), then: git commit ...
#    Verify that only these two files changed since the image was built:
git diff --name-only <H0> HEAD                  # metrics/release/r2/diag-threads.json and compose.yaml only

# 6. One start with the committed default. The shell variable must stay unset.
env -u PAPERPILOT_SERVE_TORCH_THREADS PAPERPILOT_RERANKER=ft-minilm PAPERPILOT_SERVE_STRICT=true \
    PAPERPILOT_SERVE_EXPECTED_RERANKER_DIGEST=32ca15db9e5a11837697782757fa9af46fa1c270867c018d94c8e66a7beee009 \
    docker compose up -d --no-build --force-recreate api
for _ in $(seq 120); do curl -sf http://127.0.0.1:8000/ready >/dev/null && break; sleep 5; done
# Run the /v1/models one-liner of step 4 again: git_commit == H0, device cpu, retriever base default server,
# points == N of step 3, reranker ft-minilm candidate 32ca...e009 50, release id r1 with overrides ["reranker"],
# torch_threads == the T0 choice (for `default`: record what torch chose).
docker compose ps
docker image inspect paperpilot-api:dev --format '{{.Id}}'      # must equal the ID of step 2
docker inspect --format '{{.State.StartedAt}} restarts={{.RestartCount}}' "$(docker compose ps -q api)"
uptime

# 7. D1 (Amendment 2, section 3).
uv run paperpilot serve parity --url http://127.0.0.1:8000 --profile docker-cpu-release \
    --out metrics/release/r2/parity-docker-cpu-release.json

# 8. D2, same running container, after D1 (Amendment 2, section 4).
uptime
uv run paperpilot serve bench --url http://127.0.0.1:8000 --profile docker-cpu-release \
    --endpoint search --concurrency 1 --n 200 --repeat 3 --max-reruns 2 \
    --out metrics/release/r2/bench-docker-cpu-release.json
docker inspect --format '{{.State.StartedAt}} restarts={{.RestartCount}}' "$(docker compose ps -q api)"   # must equal step 6
docker compose ps

# 9. Stop the stack (keep the volume), then the confirm runs of Amendment 1, section 4, with host Ollama up.
docker compose down
```

Notes on the sequence:

- `docker compose up` passes the variables above because `compose.yaml` lists them
  (`PAPERPILOT_RERANKER`, `PAPERPILOT_SERVE_EXPECTED_RERANKER_DIGEST`,
  `PAPERPILOT_SERVE_TORCH_THREADS`, ...); `env -u` removes the thread variable for `default`. The
  `.env` file is read by compose too, which is why step 0 checks it.
- `docker compose down` is without `-v`: the Qdrant volume with the pushed vectors is kept, so a
  rerun after an aborted measurement does not repush. A deliberate deletion of the volume is
  disclosed like any other.
- If a measurement aborts, nothing is overwritten and nothing is silently retried: read
  `<out>.partial`, delete it on purpose, delete a half-written `--out` only if it exists, and say
  so in the results (section 3). For T0 and D2 the protocol's own rerun rules stay as written.
- **TODO (not determined from the code, to be fixed in the compose-default commit):** the exact
  text of the compose default. The line today is `PAPERPILOT_SERVE_TORCH_THREADS:` (a pass-through).
  A default would be `PAPERPILOT_SERVE_TORCH_THREADS: ${PAPERPILOT_SERVE_TORCH_THREADS:-<n>}`; with
  that form a shell variable still overrides it, which is why step 6 uses `env -u`. If the T0
  choice is `default`, the line stays as it is.
- **TODO:** how long D1 takes is not known (it sends every val query, QASPER and synthetic,
  with reranking over 50 candidates). Plan for a long run and do not interrupt it.

#### 5. Commit order for the evidence

The gate recomputes E3 ("evidence first committed after the protocol commit") from git. Evidence
that is present but not yet committed makes E3 **`missing`**, so a gate file written then would be
wrong as soon as the evidence is committed, and CI would report drift. Therefore:

1. Commit this amendment (before any run).
2. After T0: commit `metrics/release/r2/diag-threads.json`; then, in **its own commit**, the
   compose default (Amendment 2, section 2).
3. Commit the remaining **evidence files first**: `parity-docker-cpu-release.json`,
   `bench-docker-cpu-release.json` and `confirm_answers.json` (one commit, or one per file), with no
   gate file in it.
4. **Then** run `uv run paperpilot release gate --all --write --base-ref <main sha>`
   (`<main sha>` = `git rev-parse main`; a base that resolves to HEAD is refused) and commit the gate
   files (`metrics/release/r1/gate.json`, `metrics/release/r2/gate.json`,
   `metrics/release_gate.json`) in a **second commit**. One combined commit would let E3 read
   `missing` in the committed gate file and `pass` once the evidence is in git.
5. **Promote only after both commits exist and the gate says `pass` for `r2`.**
   `uv run paperpilot release promote --id r2 --reranker ft-minilm --reason "<why>" --base-ref
   <main sha>` writes the manifest and the gate files; run `release gate --all --base-ref <main sha>`
   without `--write` (it must exit 0), then commit them. `release sync-registry --base-ref
   <main sha>` runs after that commit, because it refuses an uncommitted manifest.
6. If `r2` fails or is incomplete, only the second commit (the null-result gate file) is made, and
   the outcome rule of the protocol applies unchanged.
7. **Merge the PR with a merge commit only** (Amendment 1, section 5): a squash or rebase rewrites
   the protocol and evidence commits and breaks E3 and the drift check.

#### 6. Remaining gaps (checked by hand, not by the gate)

- **The workflow has never run on a real runner.** Pull requests trigger `check`, `gate` and
  `docker`; `publish` can only run on a push to `main` or a manual `workflow_dispatch`, so the
  publish path (push by digest, e2e on the digest, tags) is untested until then. That a manual run
  can be started from a branch before the file is on `main` has not been checked.
- **The e2e's Hugging Face retry** (the bundle build inside the container retries up to three times)
  has been exercised only on the success path.
- **GHCR package linking and visibility are unverified**: that the pushed package is private and
  attached to this repository has not been checked on GitHub.
- **The measured container is the Mac's native-architecture image**, not CI's amd64 image (section 4).
- **D2's recorded `mode`** is the service default, recorded by the tool; the gate does not read it
  and the owner checks it is the intended mode (Amendment 2, section 7).
- **The `default` thread setting really had the variable unset** is a hand check (step 0 and the
  `env -u` in step 4); the sweep file records only the count the service reported.
- **That D1 and D2 ran on one container without a restart** is checked by hand with the two
  `docker inspect` lines of steps 6 and 8; nothing in the gate compares them.
- **The machine being idle** is a hand check; the load average is the host Mac's, as in
  Amendment 2, section 7.
- **The confirm-set runs** are produced by the `eval answers` and `eval compare-answers` commands of
  Amendment 1, section 4, unchanged, with the judge of Amendment 2, section 6.
