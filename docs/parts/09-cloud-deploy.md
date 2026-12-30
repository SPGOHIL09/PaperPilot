# Part 9: Cloud deployment (Cloud Run, Qdrant Cloud, a hosted LLM)

This file is committed in two steps. The **Goal** and **Protocol (pre-registered)** sections are
committed **before any cloud measurement** of this part (the parity run, the latency runs, the
cold-start trials, the scheduled-smoke window, the hosted-generator comparison). They state
decisions and thresholds, not results. Everything else (results, concepts, design decisions,
interview notes, "Go deeper") is added later, after the runs: *(sections after results are added
later)*.

Decisions in this file were made by the project owner on 2026-12-30.

How to read the flags in this file. **guess** marks a number nobody measured or derived: the owner
picked it, and it may be wrong. **inherited** marks a number copied from an earlier part's
pre-registered rule. A fact with a URL was read on that page on 2026-12-30. A fact marked **not
verified** was not found in a source or in the code; it is a belief, listed again under "Not
verified".

## Goal

Put the Part 7 service on the internet at an HTTPS address, running **exactly the image that CI
tested**, with a spending ceiling, a way back, and numbers that say how it behaves there. The part
ends with a deployed service and a measured cost line in the README, whichever way the rules go.

What "done" means:

- **A public HTTPS URL** (`*.run.app`, no custom domain). A visitor with no key can **search** and
  read cited passages. A visitor with the key the owner shares gets a **streamed, cited answer**.
- **The service runs production release `r1`** (the `base` retriever, no reranker), as the
  CI-tested image, by **digest**. `r2` stays not promoted (Part 8), and CPU reranking at about 1 s
  is out of scope.
- **A manual workflow, `deploy.yml`,** with three actions run from `main`: `deploy`, `rollback`
  and `pause`. `deploy` takes an image **digest**: it creates a revision with **no traffic**, smoke
  tests it on its tagged URL, shifts traffic, and smoke tests again. `rollback` restores the
  previous digest and smoke tests it. Model rollbacks stay `paperpilot release rollback` in git.
- **Results land in `metrics/deploy/*.json`** and are logged to MLflow experiment `deploy`.
- **A measured cost line** (what the window actually billed) goes into the README.
- **A new data contract, `configs/deploy.json`,** committed by the owner: bundle URI and sha256,
  Qdrant collection, point count, `chunks_digest`, region, service name, `llm_model`.

### Honest framing

- **The hosted generator is not the evaluated generator.** Part 4 and Part 8 measured answer
  quality with `ollama_chat/qwen2.5:7b` (the Ollama build, a 4-bit quantization the code does not
  pin). The cloud demo calls `deepinfra/Qwen/Qwen2.5-7B-Instruct` through LiteLLM. Same model
  family, different weights file and serving stack. The Part 8 gate rule R0 pins
  `ollama_chat/qwen2.5:7b` (`CONFIRM_GENERATOR` in `src/paperpilot/release/rules.py`), so **a
  hosted answer is never release evidence**. G1 below measures the difference on 200 questions
  and decides the README wording; it does not promote or demote anything.
- **A public URL measures the plumbing, not the model.** Q1 shows the cloud returns the same
  rankings as the offline evaluation. It says nothing new about retrieval quality, which Parts 5
  and 6 measured.
- **Free tiers move.** Several free offerings changed in 2026 (the owner's list: a Groq Llama model
  retired on 2026-08-16, Hugging Face free Docker Spaces, Oracle A1 halved, Hetzner +38%; **not
  verified here**, taken from the owner's brief). So the provider is a config change
  (`llm_model`, `qdrant_location`), not an assumption of the code.

### Out of scope for Part 9

- **Promoting `r2`**, any reranker, GPU, or a self-hosted LLM in the cloud.
- **Scaling beyond 0 to 1 instances,** canary or percentage rollouts, multi-region.
- **Image or bundle signing.** GitHub artifact attestations on private repositories need GitHub
  Enterprise Cloud: "To use artifact attestations in private or internal repositories, you must be
  on a GitHub Enterprise Cloud plan"
  (https://github.com/actions/attest-build-provenance). Keyless cosign would write the repository's
  identity to a public transparency log (the owner's reasoning, **not verified here**). The digest
  and the sha256 pins below replace signing; they are integrity pins, not a signature.
- **Drift monitoring and dashboards:** Part 10. This part only adds the fields Part 10 needs
  (`auth`, the `bench-` request-id prefix).
- **Making the repository public.**

## Protocol (pre-registered)

### What is deployed (decided)

| Piece | Decision | Why / source |
|---|---|---|
| API host | Google Cloud Run, **min 0, max 1** instance, region chosen at bootstrap and recorded in `configs/deploy.json` | Scale to zero is the default: "By default, container instances have service-level minimum instances turned off, with a setting of `0`" (https://docs.cloud.google.com/run/docs/configuring/min-instances). |
| Vector store | **Qdrant Cloud free tier**, seeded with the existing `paperpilot serve push-index --to https://...` (key in `PAPERPILOT_QDRANT_API_KEY`) | The free cluster is 1 GB RAM, 0.5 vCPU, 4 GB disk, and needs a credit card on the billing screen (https://qdrant.tech/documentation/cloud/create-cluster/). |
| LLM | **DeepInfra `Qwen/Qwen2.5-7B-Instruct`**, LiteLLM string `deepinfra/Qwen/Qwen2.5-7B-Instruct`, `llm_api_base` **unset**, key from Secret Manager | LiteLLM: "set `model=deepinfra/<any-model-on-deepinfra>` as a prefix", key in `DEEPINFRA_API_KEY` (https://docs.litellm.ai/docs/providers/deepinfra); how the service passes the key (`llm_api_key`) is existing Part 7 behaviour. |
| Visibility | `POST /v1/search` **public**; generated answers (`/v1/ask`, `/v1/ask/stream`), `/v1/papers` and `/v1/feedback` need the **API key** the owner shares | `/health`, `/ready`, `/v1/models` stay open (they reveal the commit and digests; accepted). |
| UI | The key is read from the URL fragment `#key=`; search works without one; Ask asks for one | A fragment is not sent to the server. It stays in browser history (accepted; **disclosed**). |
| Domain | none: the `*.run.app` address | |
| Deploy | manual `deploy.yml` (deploy / rollback / pause), run from `main`, by digest | |
| Bootstrap | a documented `gcloud` script **run by the owner**; no Terraform | |
| CORS | stays off; the UI is served by the API on the same origin | `serve_cors_origins` defaults to empty (`src/paperpilot/config.py`). |
| Logging | query text is logged with a notice in the UI; **never** IPs, keys or answer text | The current log (`src/paperpilot/serving/requestlog.py`) stores `query`, ids, models, timings and `answer_len`, not the answer text or an IP. |
| Spend caps | Cloud Run spend ceiling about **$5**; DeepInfra token spend about **$2/month** | Owner's numbers (guess). See "Spend caps" below for what the platforms actually enforce. |
| Instance size | **Memory 2 GiB** (decided 2026-12-30 from the measurement in "Sizing"). **CPU count not decided here:** set in step 3 and recorded in `configs/deploy.json` before any measurement; the memory measurement says nothing about CPU | `r1` peaked at 947 MiB on this Mac (`metrics/deploy/diag-memory.json`), so 1 GiB leaves almost no headroom. Cloud Run's minimum is 512 MiB on second generation (https://docs.cloud.google.com/run/docs/configuring/services/memory-limits). Cloud Run's own memory accounting was **not measured**. |
| How the bundle reaches `/bundle` | **not decided here.** Two documented options: a read-only Cloud Storage volume mount (`--add-volume ...type=cloud-storage,...,readonly=true`; "a mount that takes over 30 seconds causes the service to fail to start"; cold starts "slightly longer", https://docs.cloud.google.com/run/docs/configuring/services/cloud-storage-volume-mounts) or `serve fetch` at start (the filesystem is in memory, so the bundle then counts against instance memory: "writing to it uses the instance's memory", https://docs.cloud.google.com/run/docs/container-contract). Whichever is chosen in step 3 is recorded in `deploy.json` before any measurement | |

### Sizing (computed from the code and one doc; none of it measured on Qdrant Cloud)

- **Vectors:** 232,670 chunks (`metrics/index.json`, `chunks_indexed`) x 384 dimensions x 4 bytes =
  **357 MB**.
- **HNSW graph** (`m=32`, `ef_construct=512`, the constants `HNSW_M` and `HNSW_EF_CONSTRUCT` in
  `src/paperpilot/serving/qdrant.py`, which `push-index` uses when it creates the collection):
  Qdrant's capacity page gives `hnsw_size = base * m * 2 * 4 bytes * 1.2`
  (https://qdrant.tech/documentation/guides/capacity-planning/), which is **about 71 MB** here. The
  owner's brief said about 60 MB; that is the same formula without the 1.2 factor.
- **RAM:** vectors plus graph in Qdrant's default `cached` tier come to **about 0.43 GB** by that
  page's formulas. The owner's brief used an older "x1.5 on the vectors" rule (about 0.54 GB); the
  current capacity page **does not contain that rule** (checked 2026-12-30), so it is **not
  verified**. Both fit under 1 GB; neither counts Qdrant's own process overhead or the keyword
  payload index on `paper_id` that `push-index` creates (payload indexes default to `pinned` RAM;
  their size was not estimated).
- **Disk:** payload is stored on disk (`on_disk_payload=True` in `push_collection`); the page's
  formula is `disk_size = base * avg_payload_size * 1.5`. The brief's figure is **about 231 MB**
  payload and about 0.7 GB disk at steady state, with a **1.5 GB peak that is a guess**. The free
  cluster has 4 GB.
- **Bundle:** `r1`'s bundle is about **270 MB** per the brief (bge-small 128 MB plus BM25 136 MB;
  not re-measured here; the Part 7 bundle with `ft-minilm` was 354 MB per `docs/parts/07-serving.md`).
- **API memory (measured on the owner's Mac, 2026-12-30; `metrics/deploy/diag-memory.json`).** `r1`
  (no reranker) with Qdrant as a container: **630 to 947 MiB** over 65 samples taken every 2 s
  during search at concurrency 1 and 4 and streamed answers at concurrency 1 and 2; **773 to 1,309
  MiB** with the `ft-minilm` reranker added (not deployed in Part 9). No OOM kill, no restart. Read
  with care: it is a Docker VM on a Mac, not Cloud Run; answers used a local Ollama as a stand-in
  for the hosted LLM; `docker stats` is container memory, and a Cloud Storage mount or an in-memory
  bundle (see the bundle row above) would add to it; the stream runs at concurrency 2 mostly hit the
  answer cache. The same measurement put Qdrant's container at 134 MiB, which says nothing about
  Qdrant Cloud's 1 GB cluster (its data sits in page cache that `docker stats` does not count).
- **Does it fit in 1 GB, and how long does the index build take on 0.5 vCPU?** Unknown until the
  push. That is the single largest risk (see Risks).

### Outcome rule (decided now)

- If **any blocking rule fails** (Q0, Q1, Q5), the public URL is **not** put in the README, the
  service is **paused** with the `pause` action, and Part 9 ships the **mechanism together with a
  documented null result**. This is a successful outcome of the part, not a failure of it, as in
  Part 8.
- A miss on a **limit** (Q2) or a **report-only** rule (Q3, Q4, Q6, Q7, G1) does not stop the
  deployment. It is **reported in the README and the results doc, not hidden**, and it changes the
  README wording (Part 7's L3 missed and was reported the same way).
- **No tuning after seeing the results.** A fix after a miss (another HNSW setting, another
  instance size, another prompt, another threshold, another LLM) is a **disclosed deviation**: it
  gets a **new evidence file name** (suffix `-post-result`), **fresh measurements**, a label saying
  it was chosen after a result, and it does **not replace** the recorded miss.
- Thresholds are constants in code, not `Settings` and not CLI options (the Part 8 rule): proposed
  location `src/paperpilot/deploy/rules.py`. **This document does not create that code**; the
  location is a proposal.

### Rules

"Blind" means the outcome was not known when this protocol was written. **Every rule here is
blind:** nothing in Part 9 has been run. "Blocking" means a miss triggers the outcome rule above.
"Limit" means a miss is reported and does not gate. "Report-only" means the number is reported and
nothing passes or fails on it (the numbers marked guess give it a flag, not a gate).

| ID | Kind | Rule | Threshold status |
|---|---|---|---|
| Q0 | blocking | **What runs is what CI tested.** On the serving revision: (a) its image digest equals the digest the CI `publish` job pushed and ran the e2e script against (printed in that run's summary; the `sha-<short>` tag resolves to it); (b) `/v1/models` `app.git_commit` equals that image's `org.opencontainers.image.revision` label; (c) `release.id` is `r1`, `release.file_sha256` equals the sha256 of `configs/release.json` on `main` at that commit, `release.overrides` is empty, reranker is `none`; (d) `retriever.points` is **232,670** and `retriever.chunks_digest` equals `configs/deploy.json`; (e) the bundle sha256 (a new `/v1/models` field, step 2) equals `configs/deploy.json`. Checked by the deploy smoke, and again by every scheduled smoke | exact match; no number to guess |
| Q1 | blocking | **Parity through the public URL.** `paperpilot serve parity` against the deployed URL on **all 868 val QASPER questions** (k=10, as Part 7's parity sends), reference `data/eval/rankings/val-base.jsonl`: same top-5 **set** on **>= 98%** of questions and **\|Delta Recall@5\| <= 0.005**. A failed request counts as a non-match | **inherited** from Part 7 P2 (`RULES["P2"]` in `src/paperpilot/serving/parity.py`: set, top 5, 0.98, 0.005) |
| Q2 | limit | **Time to first token from the Mac.** `/v1/ask/stream` with the key, concurrency 1, **n = 50** (val QASPER questions 21 to 70, questions 1 to 20 as warm-up), a **warm** instance: **p95 <= 2.5 s**. The p50, the p95 of total time and the number of cached answers are reported | **inherited** from Part 7 L3 (2.5 s). L3 missed under local Ollama (6,261 ms); nothing says a hosted model will pass |
| Q3 | report-only | **Public search latency from outside Google's network.** `/v1/search`, n = **200** (val QASPER questions 21 to 220, 1 to 20 warm-up), concurrency 1, from the Mac over the internet: **p95 <= 300 ms** | **guess** (Part 7 measured p95 about 25 to 47 ms with a local server, no network and no Qdrant Cloud in the path) |
| Q4 | report-only | **Cold start.** After **>= 20 idle minutes**, time from the first request until `/ready` answers 200; **5 trials**; **median <= 30 s** | **guess** (both numbers); Cloud Run cold-start time for this image **not verified** |
| Q5 | blocking | **A bad revision never gets traffic, and rollback is fast.** (a) `verify-image` refuses an image whose `sha-<short>` tag does not resolve to the requested digest, and an image whose revision label is not an ancestor of `origin/main`; (b) a revision created with a deliberately wrong expectation (a wrong bundle sha256 in the smoke's `--expect-*`) is smoke-tested on its tag URL, fails, and **never receives traffic** (the serving revision keeps 100% before and after); (c) `rollback` to the previous digest plus its smoke passes in **<= 5 minutes** (from the first step of the workflow run to the last smoke check, from the step timestamps) | (a) and (b) are exact; the **5 minutes is a guess** |
| Q6 | report-only | **Scheduled smoke.** Every **6 hours** for **14 days**, `paperpilot serve smoke --no-llm --expect-*` against the public URL (so no key is stored in GitHub): **>= 95%** of scheduled runs pass. The run waits up to **180 s** for the service to answer (a cold start is a normal case here) | **guess** (6 h, 14 days, 95%, 180 s) |
| Q7 | report-only | **Cost.** Billed cost over the 14-day window **<= $1**, and spend caps **configured** (the report says which kind, see below). GCP billing and DeepInfra usage are reported **separately** | **guess** ($1) |
| G1 | report-only | **Hosted vs evaluated generator.** On the **200 baseline val questions** (Part 4's baseline subset: 200 questions, 147 papers, a seeded sample of val QASPER, `docs/parts/04-rag-baseline.md`): A = the existing cached `ollama_chat/qwen2.5:7b` run, B = `deepinfra/Qwen/Qwen2.5-7B-Instruct`, same prompt `rag-v1`, k=5, dense, same judges (`correct-v2`, `faithful-v2`). The `correctness_strict` difference B - A with the paired **paper-level bootstrap** 95% CI (10,000 resamples, seed 13, the Part 8 constants). **Flagged if the CI lower bound is < -0.05** | the **-0.05 margin is a guess**. Cost about **$0.02**, per the brief |

G1 is a one-sided check with a margin close to the width of the interval, so read a "flag" carefully.
Part 4 records that 200 questions give intervals of "about +-0.06 on a level" (single-run levels, not
a paired difference; the paired width is **not known in advance**). If the paired interval is that
wide, a true difference of zero would put the lower bound near -0.06 and be **flagged**. So a flag
means "not shown to be equivalent", not "shown to be worse". The README wording is decided now:

- **flagged:** the README says the hosted generator is **not shown equivalent** to the evaluated
  one, and that quality numbers in the README are for `ollama_chat/qwen2.5:7b`;
- **not flagged:** the README says **no drop larger than 0.05** was detected on 200 questions, and
  still says the quality numbers are for `ollama_chat/qwen2.5:7b`.

### Measurement procedure

**Order** (decided now; each step is on the serving revision unless stated):

1. **Q0 and Q5** first: the deploy mechanics (deploy, the two refusals, a second deploy, a
   rollback). It ends with the verified revision serving.
2. **Q1** (868 search requests, with the key).
3. **Q3** (search, from outside).
4. **Q2** (streamed answers, warm).
5. **Q4** (cold trials). Last of the latency and parity checks, because each trial restarts the
   instance and a later warm run would need a fresh warm-up.
6. **G1** (offline; does not touch the service, so it may run at any time before the README is
   written).
7. The **Q6 window** starts after Q4 and runs 14 days.
8. **Q7** at the end of the window.

**Ranges and seeds.** Q1: all 868. Q2: questions 21 to 70 (`--offset 0 --n 50`, warm-up 1 to 20,
the `serve bench` numbering). Q3: questions 21 to 220 (`--offset 0 --n 200`). Q4: no questions (the
trial is the first request after idle). G1: the Part 4 baseline subset; bootstrap seed 13 and
10,000 resamples. No new random sampling is introduced in Part 9.

**Who sends the traffic.** Q1, Q2 and Q3 are sent by the Mac **with the key**, and carry request ids
starting with `bench-`. The service logs them as `auth=bench` and **does not apply the public
per-client and global search limits to them** (otherwise 868 requests would hit the public limit).
So **the rate limiter itself is not measured** in Q3; its cost is expected to be small and is
**not verified**.

**Reruns.** A run with **errors** (a non-200 response, a timeout, a failed trial) may be rerun, **at
most 2 reruns per rule**, and every rerun is **disclosed** with the reason; the errored run stays in
the evidence file. A **slow** run is never rerun. This mirrors Part 8's D2 rule (2 reruns,
**guess** that 2 is right for Cloud Run). Details:

- **Q2:** every answer must report `cached: false`. Answers cached in the service's in-process LRU
  (`serve_answer_cache_size`, 256) would flatten the numbers; a run with cached answers is not
  usable and is redone after a restart, counted as a rerun.
- **Q4:** a trial counts as cold only if `/v1/models` `app.started_at` is later than the start of
  the idle period; a trial that hit a warm instance is **discarded and redone after a longer idle**,
  not counted as an error rerun. A trial that errors is replaced (counted).
- **G1:** a provider error on a question is retried by the existing evaluation code; if errors
  remain, the run is repeated (counted).

**Evidence files** (names are proposals): `metrics/deploy/q0-deploy.json`, `q1-parity.json`,
`q2-ttft.json`, `q3-search.json`, `q4-coldstart.json`, `q5-rollback.json`, `q6-scheduled.json`,
`q7-cost.json`, `g1-compare.json`, each logged to MLflow experiment `deploy`. Each records the
commit, the image digest, the instance size and the `/v1/models` body at the time. The measured
numbers go in these files and in the results sections added after the runs, not in this file.

### The deploy pipeline (decided)

- **`verify-image`** (`paperpilot deploy verify-image`, new in step 2) **refuses** unless all hold:
  the `sha-<short>` tag resolves to the digest given; the image's revision label is an **ancestor of
  `origin/main`**; the image's baked `/app/configs/release.json` equals `main`'s. (The Dockerfile
  already copies the manifest to that path and labels the image with `GIT_COMMIT`, in
  `docker/api.Dockerfile`.)
- **Copy and deploy.** Copy the image from GHCR to Artifact Registry **by digest** (`crane` or
  `skopeo`) and assert the digest is **unchanged** (whether `crane` preserves it on copy is **not
  verified**); `gcloud run deploy --image ...@sha256:... --no-traffic --tag sha-...`; smoke the
  **tag URL**; shift traffic; smoke again. Cloud Run documents this flow: `--no-traffic --tag
  TAG_NAME`, a tag URL that "lets you directly test the new revision at a specific URL, without
  serving traffic", `update-traffic --to-tags`, and a rollback with `update-traffic --to-revisions
  REVISION=100`, which "updates the routing configuration immediately" without re-running health
  checks (https://docs.cloud.google.com/run/docs/rollouts-rollbacks-traffic-migration).
- **Smoke** (`paperpilot serve smoke`, existing, `src/paperpilot/serving/smoke.py`) gains
  `--expect-*` flags in step 2: commit, release id and release-file sha256, bundle sha256, 232,670
  points, no env overrides. Today it checks `/health`, `/ready`, `/v1/models` (only the retriever and
  reranker names), `/v1/search` and the streamed answer. It cannot check any of the Q0 fields yet.
- **Authentication to Google Cloud:** GitHub OIDC to Workload Identity Federation, with the
  provider's attribute condition restricted to **`ref == refs/heads/main`** and to the owner's
  account by its numeric id. Google documents an attribute condition of this form and says the
  owner check is required, because "GitHub uses one issuer URL for all organizations"
  (https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines).
  There are no long-lived cloud keys in GitHub. This condition plus the manual trigger **replace**
  environment secrets and required reviewers, which a private repository on GitHub Free does not
  get: "Users with GitHub Free plans can only configure environments for public repositories"
  (https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments).
  The owner's plan is **unconfirmed**; Free is assumed (as in Part 8).
- **`pause`** takes the service out of public use. Its exact mechanism is decided with `deploy.yml`
  in step 4 and recorded there.

### Security and abuse decisions

All counters are **in memory**, which is correct for a single instance and wrong for more than one.

- **Per-client answer limit and a daily answer budget** (step 2): new Settings
  `serve_answers_per_client_hour` and `serve_answer_budget_per_day`; keyed users only (answers are
  behind the key), so these protect against a leaked key.
- **Per-client search limits and a global search limit** for unkeyed callers, for example 60 per
  minute and 1,000 per day per client (**guess**, the numbers are not derived from anything). The
  global limit is a number to be chosen at step 2 (**not decided**).
- **Client IP** comes from the platform's `X-Forwarded-For` entry, **not the leftmost**. The Cloud
  Run container contract does not document that header (checked 2026-12-30); the only statement
  found is a community answer that "the last address is the one Cloud Run appends, so a caller can
  only add entries in front of it" (https://discuss.google.dev/t/cloud-run-which-client-ip-can-i-safely-use-for-rate-limiting/409611;
  a user, not Google). So **the rule is unproven**. Before the limiter is relied on, the owner sends
  a request with a spoofed `X-Forwarded-For` to the deployed service and records what arrives
  (step 3 evidence, `metrics/deploy/diag-client-ip.json`). The setting is `serve_client_ip_header`.
  People behind one network address share one limit.
- **Request log:** a new `auth` field (`public`, `keyed`, `bench`) so Part 10 can separate bot
  traffic. Query text is logged; the UI says so. **No IP, key or answer text is logged.** The
  container's disk is in memory, so the log goes to **stdout** (new `serve_log_sink`), not
  `/logs`.
- **Budget errors** from the LLM provider (402 and 403) are mapped to **one clear typed code**. Today
  a 429 or `RateLimitError` becomes `llm_rate_limited`; `AuthenticationError` and
  `PermissionDeniedError` become `llm_unavailable`; any other status below 500 becomes
  `llm_bad_reply` (`map_error` in `src/paperpilot/serving/llm.py`). The passages are sent **before**
  generation (the `passages` event precedes the tokens), so a user still sees sources when answers
  are paused.
- **Daily budgets reset whenever the instance restarts,** because they live in memory and the
  service scales to zero. They are a brake, not a ceiling. The ceilings are the platform caps below.

### Spend caps (what is verified)

- **Google Cloud.** "Setting an alerts-only budget doesn't automatically cap Google Cloud or Google
  Maps Platform usage or spending." A budget can instead send notifications to a Pub/Sub topic to
  automate a response, and the page gives disabling billing as an example. A separate **spend cap**
  budget exists "if supported for your service" (https://docs.cloud.google.com/billing/docs/how-to/budgets).
  The page I read **does not say whether Cloud Run supports it**, so the owner's "spend cap" is
  **not confirmed to be enforceable for Cloud Run**. The bootstrap script sets the strongest option
  available and **Q7 reports which kind it got** (enforced cap, automated billing shutdown, or
  alerts only). `max-instances = 1` bounds compute either way.
- **DeepInfra.** The pricing page says "You can also set a spending limit to avoid surprises" and
  that "Pre-paid accounts draw down their balance as they go" (https://deepinfra.com/pricing). A
  per-key monthly limit with the amount spent so far is in the billing API
  (https://docs.deepinfra.com/api-reference/billing/get-key-limits). The page states **no minimum
  top-up**. The $2 per month figure is the owner's.

### The LLM, costed

- **Price per million tokens: unverified.** DeepInfra's own pricing page does not list the 7B model
  (it lists Qwen2.5-72B-Instruct at $0.36 in and $0.40 out per million, https://deepinfra.com/pricing),
  and DeepInfra's model page for Qwen2.5-7B-Instruct returned HTTP 404 when fetched. Third-party
  pages disagree: **$0.04 in and $0.10 out** (the brief's figure; attributed to LiteLLM by one
  aggregator) against **$0.12 in and $0.24 out** (another aggregator, dated 2026-12-18). Neither is
  from DeepInfra. **Whether DeepInfra still serves this model id is also not verified.** Step 0
  includes one real call and a look at the billing page; if the model id is gone, the choice of
  hosted model is a **disclosed deviation** before any measurement (no rule is affected).
- **Cost per answer** with the Part 7 prompt (about 1,520 tokens in, 55 out, per the brief; Part 7
  measured about 1,518 tokens at the median): at $0.04 / $0.10 that is about **$0.07 per 1,000
  answers**; at $0.12 / $0.24 about **$0.20 per 1,000**. A $2 token cap is then roughly 30,000 or
  10,000 answers. G1's 200 generations are about $0.01 to $0.04 (judge calls not counted; the judge
  model's price was not looked up).
- **Privacy of the question.** The visitor's question and the five retrieved passages go to
  DeepInfra. Its retention policy for this model was **not checked**.

### Disclosures

- **No Part 9 outcome was known** when this file was written. Q1 has a precedent: Part 7's P2 failed
  with Qdrant's default HNSW and passed only after `m=32`, `ef_construct=512`. The cloud collection
  is built by the same `push-index` with the same constants, but the HNSW graph is **rebuilt**
  elsewhere, on a 0.5 vCPU cluster, so it is **not identical** to the one measured in Part 7. That
  is why the bar is 98% and not 100%. The query encoder also runs on **CPU in the cloud**, while
  Part 7's reference rankings were made on the Mac.
- **Q1 is not a held-out claim.** The 868 val questions were also used for model selection in
  Parts 5 and 6 (Part 7 said the same about its parity checks). It tests that the deployment does
  not change rankings.
- **Q3, Q4, Q6 and Q7 thresholds are guesses.** They are there so a number gets read against
  something. A miss changes wording, not the verdict.
- **Q2 uses one network path** (the Mac to the public URL). It includes the internet, Cloud Run's
  front end, DeepInfra and the service. It is the user's wait, not the model's speed.
- **The rate limiter is not measured** (bench traffic bypasses the public limits, above), and its
  client-IP rule is unproven until the spoof test.
- **Open search serves arXiv text verbatim** to anyone. That is a scraping and licensing exposure
  the owner accepts; the UI and README say what the data is.
- **Queries are logged** and sent to a third-party LLM host when a keyed visitor asks.
- **The key sits in the URL fragment,** so it can end up in browser history and screenshots. It is
  not sent to the server. The current UI keeps a typed key in page memory only
  (`src/paperpilot/serving/ui/app.js`); whether the `#key=` change keeps that is a step 2 detail.
- **Integrity pins are not signatures.** The digest and bundle sha256 prove "this is what was
  tested", not "this was built by me"; whoever can change `main` and the bucket can change both.
- **`serve_max_k` does not cap `/v1/search` today.** It caps only `/v1/ask`
  (`ServingService._ask_k`); `search` passes the request's `k` through up to `MAX_K = 50`
  (`src/paperpilot/serving/service.py`, `schemas.py`). The decision "public search stays at
  `serve_max_k` 10" therefore needs a code change in step 2. Q1's k=10 is unaffected.
- **Today every query endpoint needs the key when `serve_api_key` is set**, `/v1/search` included
  (`dependencies=keyed` in `src/paperpilot/serving/app.py`). Public search needs a code change in
  step 2 that the Settings list in the brief does not name (a setting or a separate dependency).
- **Qdrant Cloud snapshots cannot be uploaded or restored there** (the owner found conflicting docs;
  **not re-verified**), so recovery from a lost cluster is `push-index` again. A free cluster is
  "suspended after 1 week" and "deleted after 4 weeks of inactivity if not reactivated"
  (https://qdrant.tech/documentation/cloud/create-cluster/).

### Risks

- **The index may not fit or may build very slowly on the free cluster** (1 GB, 0.5 vCPU). The
  push is the first real test. `push-index` copies vectors and verifies the point count and 32
  sampled points; it does not wait for the HNSW build to finish, so a new `--wait-indexed` flag is
  planned (step 2). If the index does not fit, the Qdrant tier is a **disclosed deviation** with
  fresh numbers.
- **Cluster suspension.** The 7-idle-day suspension may fire during the Q6 window if the scheduled
  smoke does not count as use. A smoke every 6 hours does search Qdrant through the API, but
  **whether that counts as activity is not verified**. A suspended cluster makes Q6 fail and the
  recovery is reactivation or `push-index` again; either is reported.
- **Startup limit.** Cloud Run requires an instance to "listen for requests within 4 minutes after
  being started" (https://docs.cloud.google.com/run/docs/container-contract). The service loads
  models, runs its startup guards and its self-check in the app's lifespan **before** it serves
  (`create_app` in `src/paperpilot/serving/app.py`), so a slow bundle mount or a slow Qdrant Cloud
  round trip at start could exceed it. Cold-start time is **not verified**.
- **Threads.** The compose default is 8 torch threads (the Part 8 sweep on the Mac). A Cloud Run
  instance has a different CPU count. Step 2 caps the thread count at the container's CPU count
  (read from the cgroup) and reports it as `cpus` in `/v1/models`; the T0 sweep is not repeated.
- **Free tiers change.** See the framing above; also the current GitHub Actions minutes quota for a
  private repository is **not verified** (the Q6 schedule uses 56 short runs, a **guess** of the
  cost).
- **Hosted generator differs** from the evaluated one (G1 measures it).

### Not verified

Said plainly so none of it is read as fact:

- Groq free-tier numbers; the 2026 free-tier changes listed above (the owner's list).
- Whether Qdrant Cloud issues **read-only API keys** (the plan gives the service one). The service
  itself writes nothing to Qdrant (only `push-index` does).
- Whether a weekly or 6-hourly smoke counts as activity for Qdrant Cloud.
- Cloud Run's cold-start time for this image, and how long an instance idles before it is stopped
  (the 20-minute idle in Q4 is a guess).
- Whether the spend cap can be enforced on Cloud Run.
- Whether `crane` or `skopeo` keeps the digest on copy.
- DeepInfra: whether the model id is served, its price, its minimum top-up, its quantization and
  its retention.
- The current GitHub Actions minutes quota.
- How `gcloud` names the deployed image digest on a revision (the field Q0(a) reads); checked in
  step 4.
- The Part 8 image package itself: the README says the first push to `main` published an image but
  that the package, its tags and attestations "are not inspected yet". Step 0 inspects them.
- Cloud Run's accounting of the API's memory (the 947 MiB peak is from a Mac), and `r1`'s bundle size on this commit.

### Pre-registration order

This file is committed **before** any of these: the Q0 and Q5 deploy runs, Q1, Q2, Q3, Q4, G1, the
start of the Q6 window. These may come **before or after** it: the code changes in step 2, the
gcloud bootstrap and the Qdrant cluster and push (step 3), `deploy.yml` (step 4), the owner's RSS
measurement and the GHCR inspection (step 0), and the one real call to DeepInfra.

Planned step order (each code step is a small PR; the owner runs everything that creates cloud
resources):

0. **Owner, before step 1 is final:** `gh auth refresh -s read:packages` and inspect the GHCR
   package of the Part 8 image; measure the API's resident memory with `docker stats` on the
   compose stack (**done 2026-12-30**: the assistant ran it on the owner's Mac, `metrics/deploy/diag-memory.json`); make one call to DeepInfra with the model id and read the price on the billing
   page.
1. **Commit this protocol** (the protocol commit).
2. **Implementer (code):** cap torch threads at the container CPU count (cgroup) and report `cpus`;
   the bundle sha256 in `/v1/models`; the stdout log sink; per-client search limit, global limit,
   answer limit, daily answer budget and the budget-error mapping; open `/v1/search` and cap its
   `k`; `serve smoke --expect-*`; `paperpilot deploy verify-image`; `serve push-index
   --wait-indexed`; the UI changes (open search, key from `#key=`, a notice that queries are
   logged); the OpenAPI snapshot; Settings fields `serve_log_sink`, `serve_answers_per_client_hour`,
   `serve_answer_budget_per_day`, `serve_client_ip_header`.
3. **Owner runs the documented `gcloud` bootstrap** (budget and spend cap, Artifact Registry, bucket,
   secrets, Workload Identity Federation), creates the Qdrant cluster, pushes the vectors, uploads
   the bundle, runs the client-IP spoof test, and commits `configs/deploy.json`.
4. **`deploy.yml` and the scheduled smoke.**
5. **Measure in the protocol order:** Q0 and Q5, Q1, Q3, Q2, Q4, G1; start the Q6 window; Q7 at the
   end.
6. **Results docs and the concepts section:** add the results, concepts, design decisions,
   interview notes and "Go deeper" to this file; update `docs/concepts.md`; put the measured cost
   line in the README.
