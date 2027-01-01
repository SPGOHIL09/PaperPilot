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

---

# After the runs (written after the measurements)

Everything **above this line** is frozen: the Goal, the Protocol and Amendments 1 to 3 were
committed before the measurements they describe and are not edited. Everything **below** was written
after the runs, from the committed evidence files and the code at the branch head. Where a sentence
below says a number "from the gate file", the file is `metrics/release/r2/gate.json` (or the file
it names). Where it says "from code", it was read in the source and not re-run.

## The result in 30 seconds

- **The first release decision is a null result: `r2` is not promoted, `r1` stays in production.**
  `r2` = the `base` retriever plus the `ft-minilm` reranker over the top 50. The gate verdict is
  `fail`, because one blocking, blind rule failed: **R2**, the unsupported-answer guardrail.
- **The reranker did help on the main metric (R1 passed).** On the 339 confirm questions
  (126 papers, never run before), strict answer correctness went from **0.4469 to 0.6268**,
  **+0.180**, paired paper-level bootstrap 95% CI **[0.129, 0.233]**. The bar was +0.03 with a CI
  lower bound above 0.
- **But the guardrail failed on interval width.** The unsupported-answer rate went from 0.1272
  to 0.142 (**+0.015**), and the upper bound of the CI of that difference is **+0.0657** against a
  limit of **below +0.05**. The other three guardrails pass (answer length 1.03x, citation rate
  0.996 to 1.0, p95 generation latency 1.09x).
- **The container checks D1 (parity) and D2 (latency) were not run, so E2 (digest chain) is
  `missing`.** R2 is blind and blocking and had already decided the verdict, so a long container
  session (D1's duration was never measured) for a verdict that could not change was not run. Said
  plainly: for `r2` the container behaviour is **unmeasured**.
- **The thread sweep T0 was run (report-only):** 8 torch threads had the lowest p50 (1,155 ms)
  against 1,913 ms for torch's default of 11. The compose default is now
  `PAPERPILOT_SERVE_TORCH_THREADS=8`.
- **The mechanism is the deliverable and it did its job:** it refused to promote (`r2 not promoted
  (fail)`), wrote only the null-result gate file, and left `configs/release.json` untouched.

## What was run, in which order

Commits on the branch after the amendments (from the branch history):

| Commit | What |
|---|---|
| `8c5a9fb` | Confirm-set evidence for `r2` (`metrics/release/r2/confirm_answers.json`): R1 pass, R2 fail |
| `fa87e1d` | The `r2` gate file with verdict `fail` |
| `6466fb8` | T0 thread sweep (`metrics/release/r2/diag-threads.json`) |
| `64f8400` | Compose default `serve_torch_threads = 8` (its own commit, as Amendment 2 required) |
| `f2a9d88` | The `r2` null-result gate file written by `release promote` (R2 fail, T0 recorded) |

Deviation from Amendment 3, section 4 (disclosed): the amendment ordered the container measurements
(T0, then D1 and D2) **before** the confirm runs, and the preflight step 0 checks that no confirm
folder exists. In fact the **confirm runs happened first**, then T0, and D1 and D2 were skipped. The
gate does not check the order of measurements, so this is not visible in the gate file; it is
visible in the commit order above. It does not change any threshold or the verdict.

## Results

### The confirm set: answer quality (R0, R1)

A = `r1` (base retriever, no reranker), B = `r2` (base + `ft-minilm`, top 50). Same 339 questions,
same 126 papers, same generator (`ollama_chat/qwen2.5:7b`), same judge (`ollama_chat/llama3.1:8b`) on
both sides, prompts `rag-v1` / `correct-v2` / `faithful-v2`, k=5, dense mode, seed 13, 10,000
paper-level bootstrap resamples. Both runs made 339 live generation calls (nothing cached). From
`metrics/release/r2/confirm_answers.json`:

| Metric | A (`r1`) | B (`r2`) | B - A | 95% CI |
|---|---|---|---|---|
| **`correctness_strict`** (primary; abstentions count as 0) | 0.4469 | 0.6268 | **+0.1799** | [0.1286, 0.2331] |
| `correctness` (the judge's score on all rows; an abstention can be judged correct) | 0.4602 | 0.6357 | +0.1755 | [0.1257, 0.2265] |
| `abstained` | 0.3068 | 0.1563 | -0.1504 | [-0.2000, -0.1018] |
| `token_f1` | 0.1658 | 0.2254 | +0.0596 | [0.0357, 0.0824] |
| `faithfulness` (n = 224 answered pairs) | 0.8214 | 0.8304 | +0.0089 | [-0.0577, 0.0769] |

R0 (the comparison is the claimed one) **passed**. R1 (**B - A >= +0.03**, CI lower bound > 0)
**passed**: +0.1799 and 0.1286.

One thing to read carefully: `correctness_strict` forces an abstention to 0 (see concepts 10.6), so
part of this gain is that `r2` **answers more often** (abstentions 30.7% to 15.6%). It is not only
better answers. Among answered questions the correctness also rose, roughly 0.645 to 0.743 (my
arithmetic: 0.4469 / (1 - 0.3068) and 0.6268 / (1 - 0.1563), not a recorded metric). The same
effect is what hurts R2, below.

### The guardrails (R2)

| Guardrail | A | B | Value | Limit | Status |
|---|---|---|---|---|---|
| unsupported-answer rate | 0.1272 | 0.142 | upper CI of B - A = **0.0657** | **< +0.05** | **FAIL** |
| median answer length (words) | 29.0 | 30.0 | 1.0345x | <= 1.25x | pass |
| citation rate among answered | 0.9957 | 1.0 | +0.0043 | drop <= 0.05 | pass |
| p95 live generation latency (s) | 8.272 | 9.055 | 1.0947x | <= 2x | pass |

The decision is made by the one shared function `paperpilot.evaluation.guardrails.guardrail_status`,
used by both `compare-answers` and the gate (rule R2), with no tolerance, and the gate also checks that its
answer equals the status `compare-answers` recorded. The point estimate (+0.0148) is well under 0.05;
the **rule is on the upper end of the interval**, and the interval is too wide (see the analysis).

### The whole gate for `r2`

From `metrics/release/r2/gate.json` (verdict `fail`, failed `["R2"]`):

| Rule | Status | Note |
|---|---|---|
| M1 | pass | `ft-minilm` is the eligible winner, same digest (known before the protocol) |
| M2 | pass | final test CI lower bound 0.2619 > 0 (known before the protocol) |
| R0 | pass | 339 questions, 126 papers, same judges |
| R1 | pass | +0.1799, CI lower bound 0.1286 |
| **R2** | **fail** | unsupported-answer upper bound 0.0657 >= 0.05 |
| T0 | pass (report-only) | compose default 8 threads |
| D1, D2 | **missing** | not run |
| E1 | pass | schema |
| E2 | **missing** | no digest recorded from D1 or D2 |
| E3 | pass | evidence first committed after the protocol commit `bf66913` |
| E4 | n/a | a proposal: the files are hashed, nothing recorded yet |
| E5 | pass | append-only against the base |
| E6 | pass | no test-split file changed |

The verdict logic (`gate._verdict`): any blocking `fail` gives `fail`; otherwise any blocking
`missing` gives `incomplete`; otherwise `pass`. R2 failed, so `fail`. Had R2 passed, the verdict would
have been `incomplete` because D1, D2 and E2 are missing, and `promote` would still have refused.

## Analysis of the R2 miss (ml-analyst; analysis, not a rule change)

This is an analysis run **after** the verdict, on the committed evidence and the raw answers of the
two runs. It does not change the verdict and nothing here may be used to re-score R2. The paired
counts below were computed by the analyst from the two runs' per-question answers (not committed);
I checked that they are consistent with the committed rates (43 / 338 = 0.1272 and 48 / 338 = 0.142)
but did not re-derive them from the raw answers.

**Paired counts.** The four cells sum to 338, one fewer than 339. By the code (`answer_eval.py`) the
unsupported-answer metric is `None`, so the question drops out, when an answered question has no
usable faithfulness verdict; that is the likeliest reason, I did not check which question it was.

| | B unsupported | B not unsupported |
|---|---|---|
| **A unsupported** | 13 | 30 |
| **A not unsupported** | 35 | 260 |

- **The two systems disagree on 65 questions (30 + 35) and split almost evenly.** McNemar's test
  on 30 against 35 gives p about 0.62: no evidence of a real difference in either direction. The
  point estimate +0.015 is 5 questions out of 338.
- **Why the interval is wide.** The paired difference has a standard error of about **0.026**
  (the paper-level bootstrap; questions of one paper are not independent). The upper bound is about
  difference + 1.96 x 0.026, so it sits near +0.05 even when the true difference is 0: **if the true
  difference were exactly zero the rule would pass only about 48% of the time** (the analyst's
  figure; a coin flip). With 339 questions this rule cannot reliably clear a +0.05 limit.
- **How many questions would be enough.** At the observed +0.015, the expected upper bound is
  0.015 + 1.96 x SE, which reaches 0.05 at SE about 0.0179; since SE scales as 1 / sqrt(n),
  that is about 339 x (0.026 / 0.0179)^2, about **710 questions** (the analyst's script gives about
  709; a back-of-envelope normal approximation gives about 715). Note what that means: at 710 the **expected** bound is just at the limit, so
  the rule would still be close to a coin flip at the observed difference; more than 710 would be
  needed to pass reliably.
- **The mechanism is structural.** The metric (`answer_eval.py`) is 1 for an answer that was judged
  not faithful and **0 for an abstention**, averaged over all questions. `r2` abstains much less
  (30.7% to 15.6%). **61 questions went from abstain to answered**, and 10 of those answers were
  judged unsupported (the analyst's counts; the net fall of the abstain rate, 0.150 x 339 = 51,
  implies about 10 moved the other way, my arithmetic). Every extra answer is a new chance to be
  unsupported, so the metric partly penalises answering at all. Per answered question the rate
  **fell**: the unsupported share among answered rows went from **0.184 to 0.168** (about 43 / 234
  and 48 / 285).
- **The faithfulness judge is a weak ruler.** Of `r2`'s answered "unsupported" rows, the **mean
  correctness score is 0.72** (the correctness judge scores 1, 0.5 or 0; it is a mean score, not a
  share of fully correct answers) and **77% cite a chunk that is a labelled positive**: answers
  that the correctness judge mostly rates correct and that cite the gold passage, yet are "not
  faithful", suggest the judge (`llama3.1:8b`, `faithful-v2`) is often wrong there. That judge has **never been audited by hand** (Part 4 audited only the correctness
  judge), so this is a hypothesis about a questionable label, not a measured error rate.
- **It is a recurring pattern.** In **four of the five** end-to-end answer comparisons of a fine-tuned
  model so far, the same guardrail failed on interval width: upper bounds **0.069** (Part 5, the
  `qtr-hn` retriever, test, 200 questions), **0.0725** and **0.055** (Part 6, `ft-minilm`, val and
  test) and now **0.0657** (Part 8, `ft-minilm`, confirm), with point differences near zero. The
  fifth, Part 5's val run, passed (upper bound +0.031), and those questions had also selected the
  winner, so it is not independent evidence. The protocol's own disclosures said a null result was a
  real possibility and cited the two Part 6 bounds.
- **A pooled estimate was computed, descriptively and post hoc.** Inverse-variance pooling of the three
  `ft-minilm` comparisons (Part 6 val +0.005, upper bound 0.0725; Part 6 test -0.010, 0.055; Part 8
  confirm +0.0148, 0.0657; the standard errors backed out of the upper bounds; Part 5 not included)
  gives about +0.005 [-0.029, +0.040] (the analyst's figure). It is **not evidence for the gate**: it
  was computed after seeing the failure, mixes different questions, and the rule was pre-registered
  on one comparison. It is listed only because it shows what a bigger sample might say.

**What this does not mean.**

- Not "the reranker does not help": R1 is clear (+0.180, interval entirely above 0).
- Not "the guardrail is wrong, so promote anyway": changing the rule or reading the result
  differently after the miss is exactly what the protocol rules out. The rule stands and `r2` is
  not promoted.
- Not "the reranker makes answers less faithful": the data **cannot exclude** an increase as large
  as +6.6 points, and cannot show an increase either (McNemar p about 0.62).

**Follow-up (not tuning on this set):** (1) hand-audit the faithfulness judge (Part 4 did this for the
correctness judge: it failed its bar once and was fixed); a judge that mislabels correct, well-cited
answers makes the guardrail unreliable in either direction. (2) Then a **new pre-registered
comparison** with a new release id on **700 or more fresh questions** and the **unchanged rule**. Where
those questions come from is not decided: the confirm set is now spent for `r2`, the baseline and
tune sets were used earlier, and the test split is closed to Part 8 (E6). Any such release is a
disclosed deviation with fresh evidence and does not replace this recorded miss.

## T0: the thread sweep (report-only)

One container start per setting, reranked `/v1/search` at concurrency 1 on val QASPER questions
221-320 (201-220 warm-up), release config (CPU, Qdrant server, `base` + `ft-minilm`, 50 candidates).
From `metrics/release/r2/diag-threads.json`:

| Setting | Threads reported | p50 (ms) | p95 (ms) | Host load average (1 min) at start |
|---|---|---|---|---|
| default (variable unset) | 11 | 1,912.9 | 4,783.2 | 11.91 |
| 2 | 2 | 2,281.5 | 2,540.9 | 9.87 |
| 4 | 4 | 1,249.6 | 1,393.5 | 6.95 |
| **8** | **8** | **1,155.0** | **1,232.9** | 6.61 |

**The rule (T0):** take the lowest p50 (1,155.0 ms at 8 threads); candidates within 5% of it
(up to 1,212.7 ms) would lose to a setting with fewer threads. 4 threads (1,249.6 ms) is outside the
band, so the choice is **8** (`choose_threads` in `rules.py`). The compose line is now
`PAPERPILOT_SERVE_TORCH_THREADS: ${PAPERPILOT_SERVE_TORCH_THREADS-8}` (first committed as `:-8` in
`64f8400`, then changed to `-8`, without the colon, in a later commit): **unset gives 8; set to a number
gives that number; set but empty gives torch's own default** (one thread per core). A shell variable
still overrides the default. `/v1/models` has an additive `torch_threads_set` boolean (true when
`serve_torch_threads` set the count, false when torch's default is in force; from `loader.py`), the bench
`served` block records it, and `serve assemble-sweep` now requires the `default` entry of a sweep to
report `torch_threads_set` false. **The committed `r2` sweep predates that field**, so it records no
`torch_threads_set`; the gate's own check (`check_t0`) is unchanged and still passes it. That the `default`
run really had the variable unset (it was started with `env -u`) therefore stays a **by-hand check** for `r2`.
Torch's own default inside this container was 11 threads (reported by the service; torch sizes it from the
cores it sees in the Docker VM).

**What it shows.** Too many threads is slow (11 threads: p50 1.65x the 8-thread value, p95 3.9x) and
too few is also slow (2 threads: p50 1.98x), because a 50-pair cross-encoder is real compute, not the
single short query of Part 7's diagnostic. This agrees in direction with Part 7's finding that one
thread per core is slow (concepts 13.11).

**Caveats (read before quoting the numbers).**

- **The host was busy during the first two runs.** The load average at the start of `default` was
  11.91 and of `2` was 9.87, against about 6.6 to 7 for `4` and `8` (recorded in the file; it is
  the **host Mac's** load, not the container's). The `default` and `2` numbers are probably
  inflated, as the `default` run's p95 (4.8 s) against its p50 (1.9 s) also suggests.
- **Confounded by order.** The settings ran in a fixed order (default, 2, 4, 8) and the machine got
  quieter through the sweep (load 11.9, 9.9, 7.0, 6.6), so a later setting had an easier machine.
  I cannot separate "8 threads is better than 4" (1,155 against 1,250 ms, 8%) from "the machine was
  quieter". One run per setting, no repeats. The rule was applied as pre-registered; the evidence
  for the exact choice between 4 and 8 is weak.
- **It is one Docker VM, and the cap is not clamped.** The VM reported 11 default threads. The code
  calls `torch.set_num_threads(8)` with the value it is given and does not cap it at the container's
  CPUs, so on a 2 to 4 core host 8 threads would oversubscribe. This is my reading, not a test; set the
  variable to your core count. Note too that production `r1` has no reranker, yet it now runs with a
  thread setting chosen on `r2`'s reranked workload.
- **T0 is not D2.** The 8-thread p95 of 1,233 ms is one run on questions 221-320 under load. D2 (median of three
  back-to-back p95 values against 1,500 ms on questions 21-220) was not run, so this does not show that
  D2 would have passed.

## What was not measured

- **D1 (container parity) was not run.** There is no `parity-docker-cpu-release.json`: nobody has
  compared the container's `ft-minilm` rankings with `data/rerank/val/base/ft-minilm.jsonl` on the 868
  val QASPER questions. Part 7 compared the native process (P3: 99.88% same top-5 set).
- **D2 (container latency) was not run.** There is no `bench-docker-cpu-release.json`. The 1,500 ms
  bar for a reranked container search is untested.
- **E2 (the digest chain) is therefore `missing`** in the gate file: it needs the digest the
  service reported in D1 and D2. The reranker digest does chain through the release, the Part 6
  selection, the final test and confirm run B (all 32ca...e009), and the chunks digest agrees across
  confirm A and B and T0 (b1377d...); but the rule needs all its links, so it is `missing`.
- **Why they were skipped:** R2 is blind and blocking and had failed, so the verdict was already
  `fail`; D1 and D2 take a long container session and could not change it. The cost is real: the part
  ships **no container evidence** for `r2`. If `r2` (or a successor) is ever tried again, D1, D2 and E2
  must be run first for a promotion to be possible at all. The tooling that writes them (`serve parity
  --out`, `serve bench --repeat --out`, `serve assemble-sweep`) exists and is tested on fixtures
  (`tests/fixtures/release/`, `tests/test_serving_evidence.py`), but has produced real evidence only for T0.
- **The CI workflow was not exercised on a real runner** by the measurements; see "Unverified until
  the PR merges".

## How promote, rollback and sync-registry work

All three are under `paperpilot release` (`src/paperpilot/release/cli.py`; logic in `promote.py`
and `registry.py`). The manifest is `configs/release.json` (schema `release-v1`, `production: r1`,
one release `r1` = `base` retriever, no reranker, verdict `baseline`, empty `events`).

**`release gate`** recomputes the verdict from the committed evidence (read-only unless `--write`):

```bash
uv run paperpilot release gate --release r2 --base-ref main   # one release or proposal; exit 1 on fail
uv run paperpilot release gate --all --base-ref main          # what CI runs; exit 1 on drift, orphan files, or a fail / incomplete PRODUCTION verdict
uv run paperpilot release show                                 # print the production release
```

`--base-ref` is the git ref E5 compares the manifest with (the PR base or the push's `before`). An
**explicit** `--base-ref` that resolves to HEAD still gives E5 `missing`, because comparing a file with
itself proves nothing: `--base-ref main` works only before the merge (on `main` after the merge, `main`
is HEAD, so E5 is `missing`, `r1` recomputes `incomplete` and the gate files drift). **Without
`--base-ref`** the base is the first of `origin/main`, `main` that resolves, and **if that is HEAD
itself (`main` after a merge) the gate now uses HEAD's first parent, `HEAD^1`**, which is what CI does
on a push (`gate._base` in `gate.py`; tested with a real git merge commit in
`tests/test_release_gate.py`). So on `main` after the merge, plain `release gate --all` does the right
thing, and `--base-ref HEAD^1` is the explicit way to say the same. Also: **`release gate --write`
writes nothing and exits 1 when E5 is `missing`**, so a `dvc repro` of the `release_gate` stage with
no usable base cannot leave drifted gate files behind. Never add `--write` while learning: it
rewrites the gate files.

**`release promote`** (from code, `promote.promote`):

```bash
uv run paperpilot release promote --id r2 --reranker ft-minilm \
    --reason "why" --base-ref main
```

1. Refuses before writing anything if: `r2` already exists in the manifest (append-only); `r2` is not
   a pre-registered proposal (`rules.PROPOSALS`) or the retriever and reranker differ from it; the
   reason is empty; `metrics/release/r2/diag-threads.json` (T0) does not exist; or E5 has no base.
2. Evaluates the gate for the proposal.
3. **On `fail` or `incomplete`:** writes **only** `metrics/release/r2/gate.json` (the null-result record),
   leaves the manifest untouched, prints every check and `wrote metrics/release/r2/gate.json`, then
   `Error:` lines for each blocking check that is not `pass`, then `Error: r2 not promoted (fail)`, and
   exits 1. This is what happened.
   (The printed lines are reconstructed from the code; the terminal output was shown to you when you ran it.)
4. **On `pass`:** appends release `r2` (with the digests, the registry reference of the Part 6
   registered version, the evidence file hashes and the protocol commit), moves `production`, appends
   a `promote` event, **re-gates the new manifest in memory** (it must still pass or nothing is
   written), then writes the gate files and, last, the manifest, each atomically (temp file plus
   `os.replace`). An interruption can leave new gate files (CI reports drift) but never a moved
   `production` without its gate files.

**No event is written for a refusal.** The manifest's `events` list records promotions and
rollbacks only. A refused promotion changes nothing in it, so "we tried and the gate said no" is
recorded in the `r2` gate file and **in this document**, not in the manifest.

**`release rollback`** (from code, `promote.rollback`):

```bash
# illustrative: today production is already r1, so this is refused ("r1 is already production")
uv run paperpilot release rollback --to r1 --reason "why" --base-ref main
```

Moves `production` to an existing release and appends a `rollback` event, but only if the target
recomputes to `baseline` or `pass` as production of the **new** manifest. **There is no force flag.**
The way out of a bad production is always a rollback to the baseline (`r1`), which needs no
evidence. It writes the target's gate files, then the manifest. Rollback has only been exercised in
unit tests (`tests/test_release_promote.py`, including a promote then rollback round trip);
nothing has been promoted for real, so no real rollback has happened.

**`release sync-registry`** (from code, `registry.sync_registry`): mirrors the committed production
release onto MLflow, one way (manifest to registry, never back).

```bash
uv run paperpilot release sync-registry --base-ref main
```

It refuses unless `configs/release.json` is committed, `metrics/release_gate.json` is valid JSON (a
corrupt file is a clean `RegistryError`, not a traceback) and byte-equal to
the gate recomputed now (verdict `baseline` or `pass`), the registry version exists and its
`model_digest` tag equals the release's digest. Everything is checked before anything is changed. It
then sets the alias `production` on the registered versions the release names (`paperpilot-embedder`,
`paperpilot-reranker`), removes the alias where the component is a baseline (no version), tags the
version with `release_id` and `released_at`, and logs a run in the MLflow experiment `release`. With
production `r1` (all baseline) it would remove any `production` alias and log a run. It is tested
with a fake client and an MLflow adapter test; I did not see evidence of a run against the real
registry in this part.

**How serving reads the release** (`release/runtime.py`, `serving/loader.py`):

- **Precedence, highest first:** an explicit `PAPERPILOT_RETRIEVER` / `PAPERPILOT_RERANKER`
  (the field is in the settings' `model_fields_set`), then the `production` entry of the release file,
  then the `Settings` defaults (`base` / `none`).
- **`/v1/models` has a `release` block** `{id, file_sha256, overrides}` and `torch_threads`; every
  response's `models.release_id` is the production release id; the request log (`requestlog.py`)
  records `release_id`. A model that is an env override of the release is labelled `candidate`. The T0
  runs show this: `release.id` is `r1`, `overrides` is `["reranker"]`, the reranker label is
  `candidate`, because `r2` was served by setting `PAPERPILOT_RERANKER=ft-minilm` on top of
  production `r1`.
- **The release digest becomes the expected digest:** when the served model is the release's and
  the release digest is a sha256 (the reranker's), strict startup refuses weights that differ. The
  `base` retriever's "digest" is a hub id, not a sha256, so no retriever weight check is added
  (disclosed: the retriever weights are unpinned).
- **Which release file:** the bundle's `release.json` when serving from a bundle, unless
  `PAPERPILOT_RELEASE_FILE` is set. If the bundle's file differs from the image's baked
  `/app/configs/release.json`, strict startup refuses.
- **`serve_torch_threads`** (Settings, optional, at least 1) caps torch's threads before any model
  loads; `/v1/models` reports the effective count.

## CI and the publish pipeline

`.github/workflows/ci.yml` has four jobs; permissions default to `contents: read`.

| Job | Runs on | What it does |
|---|---|---|
| `check` | PR, push to `main`, manual | `uv sync --locked`, ruff (lint and format check), mypy, pytest. Unit tests need no network or GPU. |
| `gate` | PR, push to `main`, manual | Full-history checkout (`fetch-depth: 0`; the gate refuses a shallow clone). Works out a base ref (the PR base, the push's `before`, or for a manual run the merge base with `origin/main`, `HEAD^1` when that is HEAD, i.e. a dispatch from `main`, failing closed when there is no merge base), then `release gate --all --base-ref ... --summary`: recomputes every release and proposal from the committed evidence and fails on a fail or incomplete production verdict, a committed gate file that differs from the recomputation, or a gate file that belongs to no release. It re-measures nothing. |
| `docker` | PR, push to `main`, manual | Builds the amd64 image; C1 (<= 2.0 GB measured with `du`, non-root uid 10001); imports; compose config and an empty-bundle smoke (`/health` 200 within 15 s, `/ready` 503); then `docker/ci-e2e.sh` (C3). |
| `publish` | push to `main`, or a manual run | `needs` check, gate, docker. See below. |

**The end-to-end script** (`docker/ci-e2e.sh`) builds a fixture bundle from 8 synthetic papers with
public stand-in models (`bge-small`, `ms-minilm`) and a mock LLM, starts the compose stack with a
Qdrant server, seeds it, starts the API strict and checks `/ready`, `/v1/models` (release,
labels, digest, thread count), a search and `serve smoke` (a streamed cited mock answer) and the
non-root user. Then it restarts the API with a release whose **reranker digest is wrong** and checks the
service never becomes ready, names the digest in its logs and exits non-zero. It proves the plumbing
and the refusal, not the promoted weights, retrieval quality, a real LLM or latency.

**Publish order (Amendment 3, section 2c; from the workflow):**

1. Build the amd64 image and **push it by digest only**: `push-by-digest=true`, **no tag**, with
   provenance and SBOM attestations. The image exists only as `repo@sha256:...`.
2. Pull it **by that digest** and run the e2e script on `repo@digest`.
3. Only after the e2e passed, add the tag `sha-<short>` (`docker buildx imagetools create`).
4. Add `:main` **only on a push to `main`**, and only if `git ls-remote origin refs/heads/main` still
   equals the commit being published (a newer push owns `:main`). A manual run from another branch
   gets the `sha-` tag only and never moves `:main`.

Note the precise wording: the image is published **on push to `main`**; a manual `workflow_dispatch`
can also run `publish` (any branch) but then only pushes the `sha-` tag. The third-party actions in
`publish` are pinned by commit SHA; only `publish` has `packages: write`; the only credential is
the built-in `GITHUB_TOKEN`. A running `main` run is never cancelled (`concurrency` with `cancel-in-progress` off for `main`), but
a queued one is replaced by a newer push (GitHub keeps one pending run per group), and the `ls-remote`
guard keeps `:main` from moving backwards.

**Merge with a merge commit only.** Squash and rebase merges create new commit SHAs, which rewrites the
protocol commit and the evidence commits. E3 ("evidence committed after the protocol commit, which is
an ancestor of HEAD") and the drift check would then break. Said plainly: **a squash or rebase merge
permanently breaks the gate on `main`** (E3 and all three committed gate files). My reading is that no
later commit repairs it, because the protocol commit it depends on is no longer in the history. The
reviewer reproduced the break in a throwaway clone; I did not run it. In the GitHub merge dialog choose "Create a merge commit".

**Enforcement lives in the `publish` job.** The repository is private and the GitHub plan is
unconfirmed (assumed Free). GitHub's branch protection and required status checks on private
repositories are plan-dependent, so a person with write access could still merge a PR whose `gate`
failed. What they cannot do through this workflow is get a `:main` image out of it: `publish` runs
only if `check`, `gate` and `docker` passed in the same workflow run.

### Unverified until the PR merges

The workflow has never run on a real runner. These are checked only by reading the workflow and by
running the e2e script locally:

- pushing **by digest** to GHCR and pulling it back;
- running the e2e **by digest** on the pushed image;
- the `sha-<short>` tag, then the `:main` retag and the `ls-remote` guard;
- that the package is **private** and **linked** to the repository;
- that **attestations** (provenance, SBOM) survive the retag;
- the **Hugging Face retry path** in the e2e bundle build (only the success path was exercised);
- that a manual `workflow_dispatch` can be started from a branch before the file is on `main`. The
  expectation (not a verified fact) is that it **cannot**: GitHub offers a manual run only for a workflow
  file whose `workflow_dispatch` trigger exists on the default branch, so a manual publish from a branch
  is impossible before the merge.

**Update after the merge** (this note moved here from the README in Part 11). Part 8 was merged as PRs
#8 and #9, and the first push to `main` published an image. The package itself, its tags and its
attestations have not been inspected yet.

## Disclosures

- **A null result, accepted in advance.** The protocol's outcome rule called it a successful result
  of the part; `r1` stays; the miss is recorded and not tuned away.
- **Order deviation:** the confirm runs ran **before** the container measurements, against
  Amendment 3's step order. Disclosed above; no rule or threshold depends on it.
- **D1, D2 skipped; E2 missing.** See "What was not measured".
- **No event for a refusal.** The manifest cannot say "r2 was tried"; this document and
  `metrics/release/r2/gate.json` do.
- **T0 is confounded** by host load and order (above), and it is one Docker VM.
- **One-off items from Amendment 3, "Remaining gaps"** still stand: the workflow never ran on a real
  runner; the e2e HF retry path was exercised on success only; GHCR linking and visibility are
  unverified; the measured container is the Mac's native-architecture image, not CI's amd64 one; that
  the `default` thread setting really had the variable unset is a hand check; the recorded settings are as
  the tooling wrote them, not independently audited; the retriever weights are not pinned (E2 shows the
  same retriever **name**, not the same weights).
- **The faithfulness judge has never been audited**, and R2 depends on it. The analysis above
  suggests it mislabels some correct, well-cited answers; that is a hypothesis.
- **The confirm runs append to the DVC-tracked `data/rag/llm_cache`**, which needs `dvc commit` and
  `dvc push` (protocol disclosure). I did not check whether that was done.
- **Merge-commit-only is a requirement you must remember at merge time**; nothing enforces it, and
  a squash or rebase merge permanently breaks the gate on `main` (see "CI and the publish pipeline").
- **Branch enforcement is weak on a Free plan**; the real check is in `publish`.
- **The `release_gate` DVC stage** (`dvc.yaml`) now lists the two `r2` evidence files individually
  (`confirm_answers.json` and `diag-threads.json`; not the directory, which also holds the stage's own
  `r2/gate.json` output). The D1 and D2 files are not listed because they were never measured. The
  stage runs `release gate --all --write`, which writes nothing and exits 1 when E5 is `missing`.
- **Known gaps, not fixed** (found in review and in the later commits):
  - `torch.set_num_threads(8)` is not capped at the container's CPUs: a 2 to 4 core host would
    oversubscribe, and `r1` (no reranker) now runs with a setting chosen on `r2`'s reranked workload.
  - If `PAPERPILOT_PROTOCOL_COMMIT` is set, Part 8 evidence would be stamped with another part's label
    (for example Part 5's). That is a recorded label only; E3 uses git, not the field.
  - `publish` does not check that the tag points at `$DIGEST` after `imagetools create`.
  - A later re-chunk rewrites the labels in `data/eval/test.jsonl` through the `eval_label` stage, which
    would trip E6.
  - The `default` thread run of `r2` is checked by hand (the sweep predates `torch_threads_set`).
  - A manual `workflow_dispatch` from a branch is expected to be impossible before the merge (above).
- **A cosmetic bug (reported, not re-run by me):** `serve bundle --with-index` prints a hard-coded
  `~1.1 GB` before it copies (`INDEX_SIZE` in `bundle.py`) and then a computed size afterwards
  (`stats["index_bytes"] / 1e9`), which was reported as `0.00 GB` on a small fixture index. The two lines look
  contradictory; the bundle itself is not affected.
- **Deferred:** the L3 time-to-first-token miss, a hosted LLM, bundle signing and Qdrant snapshots to
  Part 9; drift monitoring and stage-1 logging to Part 10.

## Design decisions and rejected alternatives

| Decision | Why | Rejected |
|---|---|---|
| The release manifest `configs/release.json` in git is the source of truth; MLflow is a view rebuilt by `sync-registry` | A promotion is a reviewable diff; CI can recompute it; the registry state lives outside git and cannot be diffed | MLflow alias as the authority (not in the PR, not recomputable in CI, no history in git) |
| Thresholds are constants in `rules.py`, not `Settings` or CLI flags | A config change or a flag cannot move the goalposts after seeing a result | `PAPERPILOT_*` thresholds; a `--min-delta` option |
| Pre-registered protocol, amendments only **add** | The record shows what was decided before the numbers existed, and what changed afterwards | Editing the protocol text |
| CI recomputes the **verdict** from committed evidence and re-measures nothing | CI has no Ollama, no MPS and no GPU, and LLM answers are not bit-reproducible; recomputing a decision is cheap and deterministic | Re-running the evals in CI |
| Fail closed (NaN, missing, wrong type, digest mismatch, a base equal to HEAD all fail or are `missing`) | A gate that passes when unsure is not a gate (Amendment 1 found one that failed open on NaN) | Treating unknown as pass; tolerances on recorded numbers |
| Evidence integrity: sha256 per file (E4), first committed after the protocol commit (E3), releases and events append-only against `main` (E5), no test-split change (E6) | The numbers cannot be quietly replaced or the history rewritten | Trusting the working tree |
| `promote` on a miss writes only the null-result gate file; no manifest change | A failed attempt must not change production, and must leave a record | Writing an event or a failed release into the manifest |
| Rollback is gated and has no force flag; the escape hatch is the baseline | The emergency path must not be a way round the rules | A `--force` option |
| Env override > release > Settings defaults | You can still try a candidate (labelled `candidate`) without touching the release; `Settings` defaults stay `base` / `none` for the no-manifest offline case | Release above env (a candidate could not be tried); defaults taken from the release only |
| Publish by digest first, tag after the e2e, `:main` last and only if `main` has not moved | The image that was tested is the image that is tagged; a failed e2e leaves no tag at all | Tagging on push and testing after; `:latest` |
| Merge commits only | Keeps the protocol and evidence SHAs intact | Squash or rebase merges |
| Enforcement inside the `publish` job | The GitHub plan is unconfirmed, so branch protection might not exist | Relying on required status checks |
| T0 is report-only, with a tie rule that favours fewer threads | It sets a default; it is not a quality claim | Making it a pass/fail gate |
| Skip D1 and D2 once R2 had failed | They cannot change a `fail` verdict and cost a long container session | Running everything for completeness |

## Concepts used in this part

Each has a subsection in [concepts.md](../concepts.md#14-cicd-and-model-promotion): the release manifest
as the source of truth (14.1); the pre-registered gate and why blind rules (14.2); evidence integrity
(14.3); fail closed (14.4); null results are results (14.5); publishing images by digest and
immutable tags (14.6); rollback (14.7); thread tuning and container latency (14.8). It also reuses
the pre-registered protocol (10.9), guardrail metrics (10.10), the paired paper-level bootstrap and
ship rule (10.3, 11.6), registry aliases (12.5), startup guards (13.7), container images (13.8),
config-selected models and digests (13.10) and benchmarking honestly (13.11).

Three short explanations to have ready:

- **"Blind" and "blocking".** A rule is *blind* if its outcome was not known when it was written;
  *blocking* if a miss stops promotion. M1 and M2 were known to pass (so the gate marks them
  `known_before_protocol`); R0 to R2, D1, D2 were blind. The point is that the strongest evidence
  is the rules you could have failed.
- **Why the CI `gate` job does not re-run the evals.** It re-runs the *decision* on the recorded
  numbers and checks they are unmodified (sha256, first committed after the protocol, append-only).
  It cannot tell that a number is true; it can tell that the rules were applied correctly to
  committed files.
- **Why a wide interval fails the rule.** The rule asks for the *upper end* of the interval to be below
  +0.05. With 339 questions the interval is about +/- 0.05 wide on this metric, so even a true
  difference of zero leaves the upper end around +0.05. The rule is a test of "is the harm small and
  well measured", and this sample could not measure it well enough.

## How to explain it in an interview

**30-second pitch.** "In Part 8 I built the release process: a manifest in git is the source of
truth for what runs in production, and a candidate is promoted only if a pre-registered rule set
passes. CI recomputes the verdict from committed evidence and refuses to publish an image otherwise;
images are pushed by digest, end-to-end tested, and only then tagged. The first decision was a null
result, which I'd planned for. My candidate, a fine-tuned reranker, raised strict answer
correctness by 0.18 with a confidence interval entirely above zero, but it failed one guardrail:
the unsupported-answer rate's interval ran up to +6.6 points against a 5-point limit. I didn't relax
the rule. The gate refused, wrote the null result, and the old release stays. An analysis showed the
sample was too small for that rule (a coin flip even at zero true difference) and that the
faithfulness judge, which was never audited, probably mislabels some good answers. The next step is
to audit the judge and re-run on 700+ fresh questions, as a new release."

**Likely questions.**

- *Walk me through a release.* Evidence is committed under `metrics/release/<id>/`; `release gate`
  recomputes the verdict (rules M, R, D, E); `release promote` re-checks, and only on pass appends the release, moves
  `production`, records an event and writes gate files before the manifest; CI's `gate` job
  recomputes it again and fails on any difference; the `publish` job tags the image only after tests
  on the pushed digest.
- *Your candidate failed. Why call that a success?* The goal of the part was a process that makes the
  right call, including "no". Pre-registration said in advance that a null result is a successful
  outcome. The alternative, loosening the guardrail after seeing 0.0657, would have made every
  future gate meaningless.
- *Did the reranker help?* On the main metric, yes: +0.180 [0.129, 0.233] on 339 fresh questions, and
  abstentions fell from 31% to 16%. What the data can't show is that it does not increase unsupported answers by more than 5 points:
  the upper bound is 6.6. Part of the gain is answering more often, because strict correctness counts an abstention as wrong.
- *Is your guardrail badly designed?* It has a real weakness I can name: the metric counts abstentions
  as zero, so a system that answers more is penalised, and it relies on an unaudited LLM judge. That is
  a reason to audit the judge and to re-run with a larger sample, not a reason to change the rule after the
  fact. Per answered question, the unsupported share actually fell (0.184 to 0.168).
- *What does McNemar tell you?* Of 65 questions where the two systems disagree on "unsupported", 30
  went one way and 35 the other (p about 0.62): no evidence of a difference. The interval is wide
  because the sample is small, not because the effect is large.
- *How many questions would you need?* About 710 for the expected upper bound to reach the limit at
  the observed +0.015, i.e. still roughly a coin flip, so more than that to pass reliably. I'd put a
  power calculation in the protocol next time.
- *What does CI actually check?* The plumbing and the decision: lint, types, tests; that the committed
  gate files equal a fresh recomputation; that the image builds, is under 2.0 GB, is non-root, and
  passes an e2e that includes refusing a wrong weights digest. It cannot check that a committed number is true.
- *What stops a bad model reaching production?* Two things: the gate (a blocking rule fails, so
  `promote` writes nothing) and the startup guard (`serve_strict` refuses weights whose digest is not
  the release's).
- *Why publish by digest?* A tag can be moved; a digest names exact bytes. The image is pushed with
  no tag, tested at `repo@digest`, and only then tagged. If the test fails there is no tag to
  mistake for good. A retag does not rebuild.
- *Why merge commits only?* Evidence is checked against the protocol commit by git ancestry. Squash
  and rebase merges rewrite SHAs and the check would break.
- *What have you not verified?* D1 and D2 for the container, the whole publish path on a real runner,
  GHCR privacy and linking, a real rollback and a real `sync-registry`. I'd say that up front.
- *What did the thread sweep show?* 8 threads had the lowest p50 (1,155 ms) against 1,913 ms for torch's
  default of 11. But the host was busier during the first two runs and the load fell through the
  sweep, so the 4 against 8 comparison (8%) is confounded; I'd re-run with the order shuffled and a quiet
  machine.
- *What would you do differently?* Put a power calculation in the protocol (Parts 5 and 6 had already
  shown the guardrail's bound near 0.05); audit the faithfulness judge before pre-registering a rule
  that depends on it; run the container measurements in the planned order; keep the order of the measurement steps
  as protocol text.

**Process lessons.** A rule you can fail is worth more than one you cannot. Write the rule, then the
code, then the evidence, in that order, and make the order checkable (E3). Fail closed. Keep the
miss and explain it; do not tune it away. Say what you did not measure.

## Go deeper: read, then try it

### Read
- Pre-registration and forking paths: Center for Open Science,
  [Preregistration](https://www.cos.io/initiatives/prereg); Gelman and Loken,
  [The garden of forking paths](https://sites.stat.columbia.edu/gelman/research/unpublished/forking.pdf)
  (PDF; why choosing the analysis after seeing the data inflates the evidence);
  Ioannidis, [Why Most Published Research Findings Are False](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.0020124).
- Power and paired tests: Wikipedia, [Power of a test](https://en.wikipedia.org/wiki/Power_of_a_test);
  [McNemar's test](https://en.wikipedia.org/wiki/McNemar%27s_test).
- Delivery pipelines: Martin Fowler, [Continuous Delivery](https://martinfowler.com/bliki/ContinuousDelivery.html)
  and [Deployment Pipeline](https://martinfowler.com/bliki/DeploymentPipeline.html); Google SRE book,
  [Release Engineering](https://sre.google/sre-book/release-engineering/) and the workbook's
  [Canarying Releases](https://sre.google/workbook/canarying-releases/) (a progressive rollout is what
  this project does not do).
- Fail closed: OWASP, [Fail securely](https://community.owasp.org/Fail_securely).
- Images and digests: the OCI image spec,
  [descriptors and digests](https://github.com/opencontainers/image-spec/blob/main/descriptor.md);
  Docker, [pin base image versions](https://docs.docker.com/build/building/best-practices/#pin-base-image-versions),
  the [image exporter](https://docs.docker.com/build/exporters/image-registry/) (`push-by-digest`),
  [`buildx imagetools create`](https://docs.docker.com/reference/cli/docker/buildx/imagetools/create/)
  and [build attestations](https://docs.docker.com/build/metadata/attestations/) (SBOM, provenance).
- GitHub: [security hardening for Actions](https://docs.github.com/en/actions/security-guides/security-hardening-for-github-actions)
  (pin third-party actions to a commit SHA), [`GITHUB_TOKEN`](https://docs.github.com/en/actions/security-for-github-actions/security-guides/automatic-token-authentication),
  [workflow `permissions`](https://docs.github.com/en/actions/writing-workflows/workflow-syntax-for-github-actions#permissions),
  [concurrency](https://docs.github.com/en/actions/writing-workflows/choosing-what-your-workflow-does/control-the-concurrency-of-workflows-and-jobs),
  [merge methods](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/about-merge-methods-on-github),
  [protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches),
  [GitHub's plans](https://docs.github.com/en/get-started/learning-about-github/githubs-plans) and the
  [Container registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry).
- Threads: PyTorch, [Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
  ("Utilize OpenMP").
- ML-specific: Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
  (rule 9: detect problems before exporting models).

### Book
Jez Humble and David Farley, *Continuous Delivery*, ch. 5 (the deployment pipeline) and ch. 10
(deploying and releasing applications); Chip Huyen, *Designing Machine Learning Systems*, ch. 9
(continual learning and test in production) and ch. 10 (MLOps infrastructure); Chip Huyen,
*AI Engineering*, ch. 3 and 4 (evaluation); Kohavi, Tang and Xu, *Trustworthy Online Controlled
Experiments*, ch. 7 (metrics, including guardrails) and ch. 17 (the statistics, including power).
(Chapter numbers for the two newly cited books are from memory of the tables of contents; check them.)

### Try it
Save the snippets as scripts in the git-ignored `playground/` and run them from the repository root.
None of them writes evidence, gate files or the manifest.

1. **Read the gate without changing it (5 min).**
   ```bash
   uv run paperpilot release show
   uv run paperpilot release gate --release r2 --base-ref main; echo "exit $?"
   uv run paperpilot release gate --all --base-ref main; echo "exit $?"
   ```
   Do **not** add `--write`. As written, `--base-ref main` suits the branch before the merge. On `main`
   after the merge an explicit `--base-ref main` resolves to HEAD (E5 `missing`), so there drop the flag
   (the default base then falls back to `HEAD^1`, as CI does on a push) or pass `--base-ref HEAD^1`.
   Expected from reading the code (I have not run it): the first prints the baseline `r1`; the second
   prints each check for `r2` and exits 1 (verdict `fail`); the third exits 0 because only a fail or
   incomplete *production* verdict fails `--all` and the committed gate files equal the recomputation.
   Which line of the `r2` output names the reason, and which three checks say `missing`?
2. **Tamper with the evidence in memory (10 min).** Save as `playground/part8_tamper.py`:
   ```python
   import json
   from pathlib import Path
   from paperpilot.release.rules import Doc, check_r1, check_r2

   data = json.loads(Path("metrics/release/r2/confirm_answers.json").read_text())
   print("as committed:", check_r2(Doc("x", "0" * 64, data)).status)  # fail

   g = data["guardrails"]["unsupported_answer"]
   g["value"] = 0.049  # change only the number
   print("number changed:", check_r2(Doc("x", "0" * 64, data)).detail)  # still fail: why?
   g["status"] = "pass"  # change the status too
   print("both changed:", check_r2(Doc("x", "0" * 64, data)).status)  # pass
   data["primary"]["correctness_strict"]["ci_low"] = float("nan")
   print("NaN:", check_r1(Doc("x", "0" * 64, data)).status)  # fail (fail closed)
   ```
   Run `uv run python playground/part8_tamper.py`. The gate accepts a doctored file that is
   internally consistent. What, in the real pipeline, stops you doing this to the committed file?
   (Hint: E3 and E4 in `evidence.py`, and CI's drift check.)
3. **Why 339 questions could not clear the bar (15 min, numpy).** Save as
   `playground/part8_power.py` (a normal-approximation sketch that ignores paper clustering, so it is
   a little optimistic):
   ```python
   import numpy as np

   rng = np.random.default_rng(0)
   disc = 65 / 338  # share of questions where A and B disagree


   def pass_rate(n: int, true_diff: float, reps: int = 20000) -> float:
       p_b, p_a = (disc + true_diff) / 2, (disc - true_diff) / 2
       c = rng.multinomial(n, [p_a, p_b, 1 - disc], size=reps)
       d = (c[:, 1] - c[:, 0]) / n
       se = np.sqrt(((c[:, 0] + c[:, 1]) / n - d**2) / n)
       return float(np.mean(d + 1.96 * se < 0.05))


   for n in (339, 700, 1000, 2000):
       print(n, round(pass_rate(n, 0.0), 2), round(pass_rate(n, 0.015), 2))
   ```
   Columns: the rule's pass rate when the true difference is 0 and when it is +0.015. By my hand
   calculation expect roughly 0.55 and 0.31 at n = 339 (the analyst's 48% used the wider paper-level SE),
   rising to about 0.86 and 0.56 at 700 and about 0.95 and 0.71 at 1,000. How many questions give 90%
   at +0.015? What does that say about how to size a guardrail?
4. **Read the thread sweep critically (10 min).**
   ```python
   import json

   d = json.load(open("metrics/release/r2/diag-threads.json"))
   for k, v in d["sweep"].items():
       print(k, v["threads"], v["latency_ms"]["p50"], v["latency_ms"]["p95"], v["load_average"][0])
   ```
   Compare p50 with the starting load average. If you could re-run the sweep, how would you design it
   to separate the thread effect from the machine's load (order, repeats, a quiet host)? Then run the
   Part 7 thread exercise in `docs/concepts.md` 13.11 on your own machine.
5. **Why a merge commit matters (10 min, plain git).** Save as `playground/part8_merge_demo.sh`:
   ```bash
   set -e; cd "$(mktemp -d)"; git init -q -b main
   git config user.name demo; git config user.email demo@example.com
   git commit -q --allow-empty -m base
   git switch -q -c feat
   echo p > protocol; git add protocol; git commit -q -m protocol; P=$(git rev-parse HEAD)
   echo e > evidence; git add evidence; git commit -q -m evidence
   git switch -q main; git switch -q -c merged;  git merge -q --no-ff feat -m "merge commit"
   git merge-base --is-ancestor "$P" HEAD && echo "merge commit: protocol commit IS an ancestor"
   git switch -q main; git switch -q -c squashed; git merge -q --squash feat; git commit -q -m squashed
   git merge-base --is-ancestor "$P" HEAD || echo "squash: protocol commit is NOT an ancestor"
   ```
   Then read `check_e3` in `src/paperpilot/release/evidence.py`: which line would fail after a squash?
6. **A digest is not a tag (15 min, Docker; optional).** `docker buildx imagetools inspect
   python:3.12-slim` prints the digest of a tag today. Pull by that digest
   (`docker pull python@sha256:...`) and by the tag; are they the same image? Then, if you want the
   full flow, run a throwaway local registry (`docker run -d -p 5000:5000 registry:2`), push a tiny
   image by digest with a buildx `docker-container` builder using
   `--output type=image,name=localhost:5000/demo,push-by-digest=true,push=true`, add a tag with
   `docker buildx imagetools create -t localhost:5000/demo:v1 localhost:5000/demo@sha256:<digest>` and
   inspect both. (I did not run this recipe; the builder may need `--driver-opt network=host` to reach
   `localhost:5000`.) Which step does the `publish` job do between the push and the tag, and why?
