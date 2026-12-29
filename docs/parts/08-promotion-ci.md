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
