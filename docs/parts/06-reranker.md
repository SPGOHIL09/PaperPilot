# Part 6: Reranking the retrieved passages (cross-encoder)

This file was written in two steps. The **Goal** and **Protocol (pre-registered)** sections were
committed (`8d9dafe`) before any reranker or candidate file touched the val split; they state
decisions, not results, and are kept as they were. Everything else was written after the runs.
(`metrics/reranker_selection.json` records that hash. The selection run took it from
`PAPERPILOT_PROTOCOL_COMMIT`; the code's fallback is now "the commit that added this file", which
is `8d9dafe` and does not move when this file is edited later. `reranker select` also refuses to
overwrite a selection that was recorded with a different protocol commit.)

## Goal

Does a cross-encoder that reranks the `base` dense top-50 improve the top-5 passages sent to the
LLM, and does fine-tuning it on QASPER-train beat an off-the-shelf one?

The part ends in three commands: `paperpilot reranker select` (val, applies the ship rule),
`paperpilot reranker final` (test, once) and `paperpilot ask ... --reranker <name>` (use a
reranker when answering).

**Headroom on val** (`base` dense retrieval, QASPER, 868 questions): hit@1 0.183, hit@5 0.514,
hit@10 0.719. So the gold passage is often in the top 10 but not the top 5, which is room for a
reranker to fill. About 90% of the top-10 chunks come from the gold paper, so the reranker is
mostly a **within-paper passage ranker**: it does not need to find the paper, it needs to pick the
right passage among passages of the right paper.

**Honest prior (a guess made now, not a result).**
- Off-the-shelf reranker: +0.05 to +0.15 QASPER Recall@5. A null result is possible.
- Fine-tuned: a further +0.03 to +0.10, partly from learning the ` (paper: "<title>")` suffix that
  every QASPER query carries.
- The gain overlaps with what `qtr-hn` (Part 5) already gives, so the two may not add up.
- An answer-level effect is probably not significant at n=200, so the end-to-end run is a no-harm
  check, not a gate.

## The result in 30 seconds

- A cross-encoder fine-tuned from `cross-encoder/ms-marco-MiniLM-L6-v2` (22.7M parameters) on 1,882
  QASPER-train questions (`ft-minilm`), reranking the `base` dense top 50, raises Recall@5 on the
  1,284 held-out QASPER **test** questions from 0.548 to 0.842, **+0.294 [0.262, 0.326]**. MRR@10
  goes 0.356 to 0.662 and nDCG@10 0.383 to 0.657. Scoring 50 candidates takes a p95 of 0.178 s per
  query on this Mac (MPS). On the synthetic test questions the gain is +0.191 [0.136, 0.248].
- More than half of the gain is not fine-tuning. The off-the-shelf `ms-minilm` alone, used the way it
  is served (full query, global), gives +0.160 on val (53% of +0.304) and +0.189 on test (64% of
  +0.294). On val the pieces, measured post hoc inside the stage-1 paper, are about +0.007 from
  keeping only that paper, **+0.192 from an off-the-shelf cross-encoder** reading the raw question
  (two thirds of +0.304), +0.069 from fine-tuning, and +0.036 from the full templated query.
- What fine-tuning adds over the same model off the shelf is +0.144 [0.115, 0.174] on val, and only
  about 40% of that is shown to be question-to-passage matching: about 30% is avoiding abstract
  chunks (QASPER marks the abstract as gold for 0.21% of positives) and about 30% is coping with the
  `(paper: "<title>")` query template. On synthetic (LLM-written) questions fine-tuning adds
  nothing measurable (+0.016, not significant).
- The bigger off-the-shelf `bge-rr-base` (278M) gains +0.105 on val and is **ineligible**: p95
  1.38 s against the 1.0 s limit (new rule 5).
- End to end on 200 val questions, strict correctness goes 0.445 to 0.613, **+0.168 [0.103,
  0.231]**, and the generator abstains less (24.5% to 16.5%). That check is not independent of
  selection, and the unsupported-answer guardrail **failed on interval width** (upper bound 0.0725
  against 0.05), so it does not establish "no harm". On 200 test questions (report-only) strict correctness goes
  0.463 to 0.588, **+0.125 [0.057, 0.191]**, abstentions 25.0% to 17.0%; the guardrail still fails
  (upper bound 0.055 against 0.05, point difference -0.010).
- `ft-minilm` is registered in MLflow as `paperpilot-reranker` (alias `candidate`, version 1).
  The default reranker stays `none` until Part 8.

## What the part produces

| Artifact | What it is |
|---|---|
| `models/reranker/ms-minilm/`, `models/reranker/bge-rr-base/`, `metrics/reranker/fetch-<name>.json` | the two off-the-shelf rerankers at pinned hub revisions, DVC stages `fetch_reranker@<name>` |
| `data/train/reranker/examples.jsonl`, `dev.jsonl`, `metrics/reranker_data.json` | training and dev examples (`RerankExample`) and the data-build stats, DVC stage `reranker_data` |
| `models/reranker/ft-minilm/`, `metrics/reranker/train-ft-minilm.json` | the fine-tuned reranker and its run (loss and dev curves, digests, library versions), DVC stage `train_reranker@ft-minilm`. The model directory is a cached DVC output (the fetched models are not), and it lives only on this machine until `dvc push` (the DVC remote is a local one) |
| `models/reranker/ft-minilm-seed14/`, `-seed15/`, `metrics/reranker/train-ft-minilm-seed{14,15}.json` | the report-only seed retrains (not DVC stages) |
| `data/rerank/<split>/base/candidates.jsonl`, `none.jsonl`, `<reranker>.jsonl`, `<reranker>-rawq.jsonl`, `<reranker>-d20.jsonl` | stage-1 top-50 candidates, the "no rerank" rows, and each reranker's rows and report-only views. `val-base-rawq.jsonl` and `val-base-twostage.jsonl` are Part 5's bi-encoder views of the same stage 1, written here for view (d). DVC stages `rerank_candidates@base` and `eval_reranker@base-<name>` (val only). The Part 6 stages were run by hand and recorded with `dvc commit`. `dvc.yaml` also defines the `@qtr-hn` versions (`rerank_candidates@qtr-hn`, `eval_reranker@qtr-hn-<name>`, view (c)); these are the only stages with no lock entry, so a repro of them runs view (c) |
| `metrics/reranker/val/base/candidates.json`, `<reranker>.json` | candidate recall at 5, 10, 20, 50; each reranker's paired comparison with `none`, latency, truncation, digests, report-only views |
| `metrics/reranker_selection.json` | the pre-registered selection: paired diffs, eligibility, winner, `protocol_commit`, registered version (DVC stage `select_reranker`) |
| `metrics/reranker/answers_val.json` | the end-to-end no-harm check (200 val questions) |
| `metrics/reranker/final_test.json`, `metrics/reranker/test/base/*.json` | the one test-split run, with the `report_only` views |
| `metrics/reranker/final_test_answers.json` | the end-to-end comparison on 200 test questions (not written yet, see Results) |
| MLflow experiment `reranker`, registered model `paperpilot-reranker` | runs; `ft-minilm` is version 1 with alias `candidate`. This lives in the local MLflow store, not in the committed metrics |

Commands (the DVC stages call the same ones):

```bash
uv run --extra ml paperpilot reranker fetch ms-minilm              # pinned revision -> models/reranker/ms-minilm
uv run --extra ml paperpilot reranker fetch bge-rr-base
uv run --extra ml paperpilot reranker data --dump-negatives 40     # examples + 40 blind audit items
uv run --extra ml paperpilot reranker train --config ft-minilm     # -> models/reranker/ft-minilm
uv run --extra ml paperpilot reranker train --config ft-minilm --seed 14   # report-only retrain (also 15)
uv run --extra ml paperpilot reranker candidates --split val --stage1 base   # val only
uv run --extra ml paperpilot reranker eval --split val --stage1 base --reranker ft-minilm   # val only
uv run --extra ml paperpilot reranker select                       # protocol -> winner, MLflow alias
uv run --extra ml paperpilot reranker final --candidate ft-minilm  # test, once (all three rerankers)
uv run --extra ml paperpilot ask "How are the LoRA matrices initialized?" --reranker ft-minilm
```

The end-to-end answer comparisons (flags: check `--help`; `--reranker` is also accepted by `search`,
`ask` and `eval answers`):

```bash
# val: the same 200 baseline questions, retrieved contexts, ft-minilm against the default run
uv run --extra ml paperpilot eval answers --split val --contexts retrieved --reranker ft-minilm
uv run --extra ml paperpilot eval compare-answers baseline val-baseline-rag-v1-k5-dense-retrieved-rr_ft-minilm \
    --out metrics/reranker/answers_val.json
# test (report-only): against the existing test-baseline-rag-v1-k5-dense run
uv run --extra ml paperpilot eval answers --split test --final --contexts retrieved --reranker ft-minilm
```

How the code is organised (`src/paperpilot/reranking/`):

| Module | Role |
|---|---|
| `names.py`, `fetch.py` | reranker names; `HUB_RERANKERS` with pinned commit shas; `local_digest` (sha256 of `model.safetensors`) |
| `data.py`, `schema.py` | `RerankExample` building, negative sampling, dev slice, leakage and dev-separation checks, audit dump |
| `configs.py`, `trainer.py` | the immutable `ft-minilm` config; BCE training, dev curve, best checkpoint |
| `model.py`, `search.py` | `CrossEncoderReranker` (Identity activation, raw logit) and `RerankingSearcher`: top 50 from the retriever, order by reranker score, ties by stage-1 rank |
| `evaluate.py` | candidates, the `none` rows, the paired comparison, latency (rule 5 counts only a measurement made on MPS), report-only views; `run_eval` checks the split and `none.jsonl` digests against the candidates metrics |
| `select.py`, `pipeline.py` | the ship rule (constants, not `Settings`), selection, MLflow registration, `reranker final` |
| `pyfunc.py` | the `mlflow.pyfunc` wrapper (the sentence-transformers MLflow flavour does not support `CrossEncoder`) |

How "the test split is opened once" is enforced (behaviour of the final code):
- `reranker final` needs a `metrics/reranker_selection.json` with a winner, refuses a `--candidate`
  that is not that winner, and refuses when any of the three rerankers' `model.safetensors` digest
  differs from the one recorded at selection.
- `reranker final` is the **only** way into the test split. `reranker candidates` and `reranker
  eval` are val-only: `--split test` exits with status 2 and points to `reranker final` (they have
  no `--final` or `--reopen`).
- Any existing Part 6 test output (under `data/rerank/test/`, `metrics/reranker/test/`, or
  `metrics/reranker/final_test*`, `.prev` copies included) counts as an opening: a second run, or a
  run that crashed half way, needs `--reopen`. `reranker final` takes a snapshot of the opened
  outputs once and passes it down, so the second and third rerankers of one run are not mistaken
  for a reopening, while a second run on an opened split is refused without `--reopen`. A reopening
  keeps the old files as `<name>.<timestamp>.prev` and is recorded in the result (`reopened`,
  `reopened_at`). `final_test.json` records `reopened: false`.
- The default Part 4 answer run is pinned to `--reranker none` in `dvc.yaml` and never reranks.
  Part 6 writes no Part 4 or Part 5 metrics or run outputs, with one exception noted under
  Limits: reranked answer runs append to the shared LLM cache `data/rag/llm_cache`.

## Protocol (pre-registered)

### Pipeline
1. Stage 1: `base` dense retrieval, top 50 candidates.
2. Stage 2: the cross-encoder scores each candidate; **its score alone** orders them. Ties are
   broken by the stage-1 rank. No score fusion with the dense score.
3. The top 5 go to the LLM (or to the metric).

The reranker input is `(query, Chunk.embedding_text())`, truncated to `max_length` 512, with the
Identity activation (the raw logit is the score). The query is **as received**, i.e. with the
` (paper: "<title>")` suffix; scoring with the raw question is report-only (see below).

### The grid
| Name | Model | Size | Role |
|---|---|---|---|
| `ms-minilm` | `cross-encoder/ms-marco-MiniLM-L6-v2` (off-the-shelf) | 22.7M | cheap baseline |
| `bge-rr-base` | `BAAI/bge-reranker-base` (off-the-shelf) | ~278M | larger reranker |
| `ft-minilm` | `ms-minilm` fine-tuned on QASPER-train | 22.7M | tests fine-tuning |

Hub models are downloaded to `models/reranker/<name>` with **pinned revisions**.

Rejected: `bge-reranker-v2-m3` (latency), fine-tuning `bge-rr-base`, ModernBERT. (Only the
latency reason was recorded when the grid was approved; the reasons for the other two are to be
written with the design decisions after the runs.)

### Training data (`ft-minilm` only)
Only QASPER-train (2,092 queries, the same labelled set Part 5 built) is used. Examples have a new
schema, `RerankExample`.

- **Negatives:** 7 per query, sampled uniformly (seeded) from the stage-1 top-50 candidates that
  pass rules 1 to 4 of Part 5's negative filter: (1) is a positive, (2) is adjacent to a positive,
  (3) evidence coverage, (4) contains the short answer verbatim. The 0.95 margin rule (5) is **off**.
- **Dev slice:** 10% of the QASPER-train papers, chosen by a hash of the paper id. It is evaluated
  every quarter epoch, and the best checkpoint by dev nDCG@10 is kept.
- **Leakage rule:** the stage may only touch train-split corpus papers and QASPER-train papers, or
  it raises. The val and test splits are never read by the data or training stages.
- **Negatives audit:** 40 blind (query, passage) triples, labelled by Claude. Weakness, stated up
  front: the labeller is a model, not a person, and 40 items is a small sample. The bar is **15%
  false negatives** (a negative that actually answers the question).
- **Pre-declared fallback:** if the audit fails the bar, put the 0.95 margin rule back and re-audit
  **once**. No further rounds.

### Training recipe (fixed, not searched)
Loss: binary cross-entropy with `pos_weight = neg/pos` (to balance 1 positive against 7 negatives).
Learning rate 2e-5, batch 16, at most 2 epochs, warmup 0.1, weight decay 0.01, seed 13, fp32 (eager
attention on MPS). No hyperparameter search. The dev slice picks a checkpoint, not a configuration.

### Ship rule (decided now)
Compared on the val split, dense, `base` + reranker against `base` with no reranking **on the same
50 candidates**. Differences are paired by query with a paper-level bootstrap (whole papers
resampled, 10,000 resamples, seed 13, 95% percentile interval). A reranker is **eligible** only if
all hold:
1. QASPER Recall@5 gain **>= +0.03** and the bootstrap CI **lower bound > 0**;
2. synthetic Recall@5 diff **>= -0.02**;
3. QASPER MRR@10 diff **>= 0**;
4. QASPER `recall_frac@5` diff **>= 0**;
5. **(new in Part 6)** reranker **p95 latency <= 1.0 s/query** at N=50 candidates, measured on this
   Mac (MPS, Ollama stopped).

Rules 2 to 4 are guardrails on the point estimate of the paired difference.

**Winner:** the highest primary gain (QASPER Recall@5) among the eligible rerankers. Rerankers
within 0.01 of it go to the cheaper one, in the order `ms-minilm` < `ft-minilm` < `bge-rr-base`.
**If nothing is eligible, that is a null result and `none` stays the default.**

The thresholds live as constants in `reranking/select.py`, not in `Settings`, so a config change
cannot move the goalposts.

### Report-only views (decide nothing)
- (a) the raw question (no title suffix) as the reranker query;
- (b) rerank depth 20 instead of 50;
- (c) stage 1 = `qtr-hn` instead of `base`;
- (d) `base` + reranker against Part 5's bi-encoder two-stage view;
- (e) `paper_top1` after reranking;
- (f) CPU latency of the winner; **H2**: `ft-minilm` minus `ms-minilm` (does fine-tuning beat the
  same model off the shelf?); and a 2-seed retrain of `ft-minilm` to see the seed spread.

### End-to-end check
- **Val:** Part 4's baseline-200 question set with `--reranker <winner> --contexts retrieved`, against
  the default run (no reranker). This is a **no-harm check** with Part 4's guardrails, not a
  significance gate: n=200 is too small to show a small gain. The 200 questions come from val
  QASPER, which selected the winner, so it is not independent of selection. The confirm set is
  **not used**.
- **Test:** the same 200-question run on test, against the existing
  `test-baseline-rag-v1-k5-dense`, **pre-registered as report-only**.

### Test split
One command, `reranker final --candidate <winner>`, scores **all three** rerankers on the `base`
test candidates; the non-winners are report-only. Running it again needs `--reopen`, and each
reopening is recorded. **Any existing test output counts as an opening.** It refuses a model whose
digest differs from the one that was selected. No decision uses test numbers.

### Defaults and registration
The default reranker stays `none` until Part 8. A winner is registered as the
`paperpilot-reranker` alias candidate via `mlflow.pyfunc`, not switched on.

### Run isolation
Part 6 never writes Part 4 or Part 5 outputs. Its test outputs live under `metrics/reranker/` and
`data/rerank/test/`.

### Disclosures
- Part 6's design was **partly informed by Part 5's test-split views**. Those numbers were seen
  before this protocol was written.
- `bge-reranker-base`'s training data may include QASPER; this cannot be ruled out.
- Val selected Part 5's embedder but no reranker.

### Pre-registration order
This section is committed **before any reranker or candidate file touches val**. These may come
before it: code, unit tests, model fetching, the data build and its audit, training (which is
val-free), and a latency pilot on train-split queries. The commit hash of this protocol
(`protocol_commit`) is recorded in the selection file.

## Results

All differences are reranker minus `none` (the stage-1 order) on the same 50 candidates, with a
95% interval from a paired bootstrap that resamples whole papers (10,000 resamples, seed 13).
Recall@5 is the hit rate (any gold chunk in the top 5). "QASPER" is the human-written benchmark
questions (868 on val, 273 papers; 1,284 on test, 404 papers); "synthetic" is the LLM-written
questions (185 on val, 231 on test).

### The prior against the result
The protocol wrote down a guess before the runs. It was too cautious.

| Guess in the Goal section | Result |
|---|---|
| off-the-shelf reranker +0.05 to +0.15 QASPER Recall@5; a null result is possible | `ms-minilm` +0.160 on val, +0.189 on test; `bge-rr-base` +0.105, +0.103 |
| fine-tuned: a further +0.03 to +0.10, partly from learning the title suffix | `ft-minilm` over `ms-minilm`: +0.144 on val; about 40% of it is shown to be matching, the rest is template and label habits (post hoc, below) |
| the gain overlaps with `qtr-hn`, so the two may not add up | the gains do overlap (`ft-minilm` recovers 86% of the questions `qtr-hn` recovered, post hoc); stacking `qtr-hn` as stage 1 was not run |
| an answer-level effect is probably not significant at n=200 | on val it is: +0.168 [0.103, 0.231] (but not independent of selection) |

### Data build (`metrics/reranker_data.json`)
- Queries: the 2,092 labelled QASPER-train queries Part 5 built (rebuilt with Part 5's code and
  checked against its chunks and pool digest: they match). The dev slice is 81 of the 887
  QASPER-train papers (about 10%: a hash threshold of 0.1 on the paper id, which gave 9.1%): 210 dev examples on 75 papers. The
  other 1,882 queries on 747 papers are the training examples.
- Candidates: the `base` model's top 50 over Part 5's pool (167,135 chunks: 142,758 train-split
  corpus chunks plus 24,377 QASPER-train chunks, so about 27 chunks per QASPER-train paper). The
  positive is somewhere in that top 50 for 95.5% of training queries (96.2% for dev).
- Negatives: of the 50 candidates a query has about 44.2 survivors on average. Rules 1 to 4
  rejected 2,359 positives, 3,471 neighbours of a positive, 64 for evidence coverage and 618 for
  containing the short answer (the margin rule 5 is off: 0 `too_similar`), and 4,335 candidates
  from dev papers were dropped. Seven negatives per query were then sampled uniformly: 13,174
  training negatives, every query has all 7. **41% of them are from the query's own paper**
  (dev: 38%), which is what the retriever's top 50 looks like over papers of about 27 chunks.
- Pairs: each positive and each negative is one (query, passage) pair: 15,728 pairs, of which 2,554
  positive (1.36 positives per query, since many queries have several gold chunks) and 13,174
  negative, so `pos_weight` = 13,174 / 2,554 = **5.158**. (Not 7: seven is the negatives per query.)
- Leakage check: 0 val/test papers in the examples, 0 non-train papers, 0 dev papers in a training
  example (the stage raises otherwise).
- **Negatives audit: 40 blind (query, passage) triples, labelled by Claude** (a model, not a
  person), under the 15% bar set in advance. **0 were clear false negatives and 3 were
  borderline, so at most 3 of 40 (7.5%) if every borderline counts against us.** The
  pre-declared fallback (put the margin rule back) was not needed. Honest limits: 40 items is a
  wide interval, and the labeller read each passage truncated to about 650 characters, so an
  answer later in a passage could be missed, which biases the count down. 23 of the 40 were from the
  query's own paper. A borderline example: "What are three new proposed architectures?" against
  an Introduction chunk that lists "3) new architectures that perform style transfer ..." without
  naming them.

### Training `ft-minilm` (`metrics/reranker/train-ft-minilm.json`)
2 epochs of 983 steps (batch 16) = 1,966 steps in 733 s (about 12 minutes) on MPS in fp32, eager
attention. Weighted BCE loss (mean since the last log) goes 0.93, 0.73, 0.65, 0.60, 0.53, 0.57, 0.57,
flat through epoch 2. The dev curve (nDCG@10 of the reranker over the 7 negatives plus the
positives of each dev query, every quarter epoch of 246 steps):

| Step | 0 (the off-the-shelf model) | 246 | 492 | 738 | 984 | 1230 | 1476 | 1722 | 1966 |
|---|---|---|---|---|---|---|---|---|---|
| dev nDCG@10 | 0.843 | 0.877 | 0.872 | 0.880 | 0.895 | 0.894 | 0.894 | 0.898 | 0.898 |

The kept checkpoint is the last step (1966); it beats step 1722 by 0.0001, a tie. The overfit flag
(Part 5's: loss fell while dev fell) is false.

### Stage 1: candidate recall (the ceiling)
Hit rate of the `base` dense top-k candidates (`metrics/reranker/{val,test}/base/candidates.json`).
The candidate file agrees with the stage-1 retrieval eval's ranking for 1,053 of 1,053 val
queries.

| QASPER | k=5 | k=10 | k=20 | k=50 |
|---|---|---|---|---|
| val (868) | 0.514 | 0.719 | 0.859 | **0.952** |
| test (1,284) | 0.548 | 0.751 | 0.898 | **0.961** |

A reranker of these 50 cannot recover a question whose gold chunk is not among them: 42 of the 868
val questions (4.8%).

### The grid on QASPER val (868 questions)
`none` = 0.514 Recall@5, MRR@10 0.325, nDCG@10 0.372.

| Reranker | R@5 | Diff vs none [95% CI] | MRR@10 diff | `recall_frac@5` diff | Synthetic R@5 diff | p95 latency | Eligible? |
|---|---|---|---|---|---|---|---|
| `ms-minilm` (off the shelf) | 0.674 | +0.160 [0.122, 0.198] | +0.110 | +0.138 | +0.184 [0.120, 0.251] | 0.177 s | yes |
| **`ft-minilm`** | **0.818** | **+0.304 [0.267, 0.342]** | +0.281 | +0.293 | +0.200 [0.141, 0.263] | 0.200 s | **yes, winner** |
| `bge-rr-base` (off the shelf) | 0.619 | +0.105 [0.063, 0.146] | +0.049 | +0.086 | +0.200 [0.138, 0.267] | **1.380 s** | **no: latency** |

How the rule played out (`metrics/reranker_selection.json`, `protocol_commit` `8d9dafe`):
- `ms-minilm` and `ft-minilm` passed all five conditions. `bge-rr-base` passed rules 1 to 4 and
  failed only rule 5: p95 1.38 s against 1.0 s. Plainly: without the latency rule `ft-minilm`
  would still have won (+0.304 against +0.105), so the new rule decided nothing about the winner;
  it only made the larger model ineligible.
- The winner is `ft-minilm`, +0.144 above the next one, far outside the 0.01 tie band, so the
  "cheaper first" rule did not apply. It was registered as `paperpilot-reranker` version 1, alias
  `candidate`.
- Latency is the time spent in `reranker.score` for the 50 candidates of one query, after one
  untimed warm-up query, with retrieval and chunk loading excluded (the timed call includes a
  tokenizer pass that counts truncated pairs). In the code rule 5 is only satisfied when the
  recorded device is MPS and the depth is 50: a measurement on another device fails the rule with
  a reason. All three val evals ran on MPS. `bge-rr-base` has 12x the
  parameters and about 7x the latency. The protocol asked for Ollama to be stopped during the
  measurement; the metrics file does not record whether it was, so that is unverified.
- Truncation at 512 tokens: 0 of 52,650 (query, chunk) pairs for the MiniLM models, 17 for
  `bge-rr-base`. Chunks are at most 300 tokens plus the title and heading.

### Seeds
`ft-minilm` retrained with seeds 14 and 15 (report-only, same examples, same sampled negatives, only
the training seed changes; 638 s and 633 s). Same val candidates, same paired bootstrap.

| Seed | QASPER R@5 diff vs none | Synthetic R@5 diff | Kept checkpoint (step) |
|---|---|---|---|
| 13 (registered) | +0.304 [0.267, 0.342] | +0.200 [0.141, 0.263] | 1966 |
| 14 | +0.298 [0.259, 0.339] | +0.189 [0.129, 0.254] | 1476 |
| 15 | +0.302 [0.262, 0.341] | +0.195 [0.134, 0.259] | 1722 |

The spread is 0.006 (standard deviation about 0.003), about 1/50 of the gain; Part 5's bi-encoder
spread was about 1/7. Read this narrowly: the seed changes the training order and dropout, not the
data or the negative sample (that is seeded by the data stage), and the model starts from a
reranker that already has a trained scoring head, so there is less initial randomness than in
Part 5. The registered seed is the best of the three by 0.002 to 0.006, so its val number is
slightly lucky.

### End-to-end check on val (the no-harm check)
Part 4's answer evaluation (qwen2.5:7b, judge `correct-v2`, prompt `rag-v1`, k=5, dense, retrieved
contexts) on the 200 baseline questions from 147 papers, `ft-minilm` reranking against the default
run (`metrics/reranker/answers_val.json`):

| Metric | none | ft-minilm | Diff [95% CI] |
|---|---|---|---|
| `correctness_strict` | 0.445 | 0.613 | **+0.168 [0.103, 0.231]** |
| `correctness` | 0.455 | 0.630 | +0.175 [0.110, 0.239] |
| abstained | 24.5% | 16.5% | -0.080 [-0.130, -0.030] |
| `token_f1` | 0.210 | 0.256 | +0.045 [0.016, 0.077] |
| faithfulness (n=143) | 0.804 | 0.790 | -0.014 [-0.106, 0.078] (not significant) |

Guardrails: answer length 0.91x, citation rate 0.993 to 1.0 and p95 answer latency 8.3 s to 10.0 s
(1.2x, limit 2.0x; the reranker's own 0.2 s is a small part of that, the rest is not decomposed)
pass. **The unsupported-answer guardrail FAILED**: the rate barely moved (0.151 to 0.156, +0.005)
but the upper bound of the interval is 0.0725 against the 0.05 limit, because 200 questions give a
wide interval. It is the same failure, on the same cause, as Part 5's test check. So this does
**not** establish that reranking is harmless for unsupported answers, and the faithfulness judge
behind that guardrail is still not hand-audited (Part 4). Two more caveats: the 200 questions come
from val QASPER, which selected the winner, so this is not independent of selection; and the
yes/no rows (n=21) are too few to read.

One more reading. The analyst predicted +0.17 for this run before seeing its results (the run was still in progress), by applying Part 4's
hit/miss correctness gap (0.697 when retrieval hit, 0.222 when it missed) to the retrieval gain on
these 200 questions (Recall@5 0.47 to 0.83). The result, +0.168, matches. Part 5's same
back-of-envelope gave about +0.08 (observed +0.065 on val and +0.033 on test).
The estimate is observational (easy questions both retrieve and answer well), so a match on val is
encouraging but not a law.

### The test split (opened once, `reranker final`)
Dense mode on the `base` test candidates, `metrics/reranker/final_test.json` (`reopened: false`).
The winner is `ft-minilm`; the other two are report-only.

| Source (queries / papers) | Metric | none | ft-minilm | Diff [95% CI] |
|---|---|---|---|---|
| QASPER (1,284 / 404) | Recall@5 | 0.548 | 0.842 | **+0.294 [0.262, 0.326]** |
| | MRR@10 | 0.356 | 0.662 | +0.306 [0.279, 0.332] |
| | nDCG@10 | 0.383 | 0.657 | +0.274 [0.252, 0.296] |
| | `recall_frac@5` | 0.398 | 0.688 | +0.290 [0.262, 0.318] |
| Synthetic (231 / 164) | Recall@5 | 0.623 | 0.814 | +0.191 [0.136, 0.248] |
| | MRR@10 | 0.452 | 0.648 | +0.196 [0.142, 0.250] |
| | nDCG@10 | 0.511 | 0.684 | +0.173 [0.127, 0.221] |

All three rerankers on test (report-only for the two non-winners):

| Reranker | QASPER R@5 diff | QASPER MRR@10 diff | QASPER nDCG@10 diff | Synthetic R@5 diff | p95 latency |
|---|---|---|---|---|---|
| `ms-minilm` | +0.189 [0.160, 0.219] | +0.123 [0.101, 0.146] | +0.133 [0.115, 0.151] | +0.173 [0.117, 0.231] | 0.182 s |
| `ft-minilm` (winner) | +0.294 [0.262, 0.326] | +0.306 [0.279, 0.332] | +0.274 [0.252, 0.296] | +0.191 [0.136, 0.248] | 0.178 s |
| `bge-rr-base` | +0.103 [0.069, 0.136] | +0.058 [0.032, 0.085] | +0.068 [0.047, 0.091] | +0.229 [0.173, 0.288] | 1.368 s |

Reading it:
- The test gain (+0.294) is in line with val (+0.304) and with the three seeds: no sign of
  selection optimism. The other two also repeat (`ms-minilm` +0.160 on val and +0.189 on test,
  `bge-rr-base` +0.105 and +0.103).
- H2 on test (report-only): `ft-minilm` minus `ms-minilm` is 0.842 - 0.738 = +0.104 in Recall@5
  (a point difference; its paired interval was not computed). The val figure is +0.144 [0.115,
  0.174].
- On the synthetic questions the larger `bge-rr-base` is the best of the three (+0.229), and on
  val it has the best synthetic MRR@10. So "the bigger reranker is worse" is only true on the
  QASPER-format queries.
- Test is in-distribution for `ft-minilm`: the QASPER queries carry the same title suffix and the
  same labelling habits as QASPER-train (see Limits).

### Report-only views (registered before the test split was opened, decide nothing)
QASPER, dense, `base` stage 1. Test (all three rerankers; val for `ft-minilm` in the last column):

| View | `ms-minilm` | `ft-minilm` | `bge-rr-base` | `ft-minilm` on val |
|---|---|---|---|---|
| (a) raw question instead of the full query, R@5 diff | -0.312 [-0.342, -0.282] | -0.345 [-0.375, -0.315] | -0.187 [-0.220, -0.153] | -0.370 [-0.408, -0.333] |
| (b) rerank depth 20 instead of 50, R@5 diff | -0.021 [-0.034, -0.009] | -0.035 [-0.052, -0.019] | +0.013 [-0.002, 0.028] | -0.047 [-0.069, -0.026] |
| (e) `paper_top1` (top-1 chunk is from the gold paper): after reranking, stage 1 is 0.949 | 0.998 | 0.998 | 0.986 | 0.992 (stage 1: 0.964) |
| (d) against Part 5's bi-encoder two-stage view (R@5 0.713 on test, 0.673 on val), R@5 diff | +0.024 [-0.003, 0.052] | **+0.129 [0.102, 0.155]** | -0.062 [-0.093, -0.031] | +0.145 [0.112, 0.178] |

How to read them:
- (a) is **not** evidence that `ft-minilm` learned the query format. The rerankers still choose among
  the stage-1 candidates, which were retrieved with the full query and come from several papers
  (on average 48.6% of a val query's candidates are from the gold paper). Without the title the
  question ("Which datasets did they use?") does not say which paper it is about, so every
  reranker falls, the off-the-shelf one too. The view measures paper-finding, the same floor
  problem as Part 5's raw view. The clean version is the within-paper view below.
- (b) depth 50 beats depth 20 for the MiniLM rerankers: the gold chunk often starts at a stage-1
  rank above 20 (see the post-hoc breakdown). `bge-rr-base` is flat.
- (d) `ms-minilm` is not clearly better than Part 5's training-free two-stage trick (paper from
  the full query, passages ranked inside it with the raw question): +0.024 [-0.003, 0.052].
  `ft-minilm` is: +0.129 [0.102, 0.155].
- (e) all three rerankers pick the right paper for the top-1 slot more often than stage 1
  (QASPER: +0.048 for `ft-minilm` and `ms-minilm`, +0.037 for `bge-rr-base`).
- **Not run** (listed as report-only in the protocol): (c) stage 1 = `qtr-hn`, and (f)'s CPU
  latency of the winner. The 2-seed retrain and H2 of (f) were run (above). The stages for (c) are
  defined in `dvc.yaml` (`rerank_candidates@qtr-hn` and the three `eval_reranker@qtr-hn-<name>`)
  but have no lock entry (the other Part 6 stages were run by hand and recorded with
  `dvc commit`): `uv run dvc repro rerank_candidates@qtr-hn` plus those eval stages would run
  view (c).

### Answers on the test split (pre-registered, report-only)
The same 200-question run on test, `ft-minilm` reranking against the existing
`test-baseline-rag-v1-k5-dense`, with the same guardrails. The run was clean (200 answered, 0 cache misses, 0 empty replies, 0
unparseable verdicts). Paired paper-level bootstrap, 10,000 resamples:

| Metric (test, n=200) | default | `ft-minilm` | difference [95% CI] |
|---|---|---|---|
| `correctness_strict` | 0.463 | 0.588 | +0.125 [0.057, 0.191] |
| `correctness` | 0.475 | 0.593 | +0.117 [0.048, 0.186] |
| abstained | 25.0% | 17.0% | -0.080 [-0.144, -0.015] |
| `token_f1` | 0.162 | 0.210 | +0.047 [0.018, 0.077] |
| faithfulness (n=136) | 0.816 | 0.860 | +0.044 [-0.035, 0.125] |

Guardrails (`metrics/reranker/final_test_answers.json`): `unsupported_answer` is 0.151 against 0.141
(point difference -0.010), but the upper confidence bound is 0.055, above the 0.05 limit, so it is
reported as FAIL again, on interval width as in Part 5 and on val. The others pass: answer length
1.08x, citation rate 0.994 against 1.000, p95 answer latency 1.04x. Yes/no accuracy is
informational (0.800 to 0.667, n=15 and 18). This is a stronger answer-level result than Part 5's
(+0.033, not significant), and it matches the val check (+0.168), but n=200 still leaves a
half-width of about 0.07, and no decision uses it.

## Post-hoc analysis (val only)

These checks ran after selection, on the val split that had selected the winner, so they are
exploratory and changed nothing. They were written before the test split was opened (the analyst's
report states that no test file was read) and before the seed retrains and the end-to-end run had
finished. The analyst's full report is `playground/part6_analysis.md` (git-ignored).

**Deviation, disclosed.** The pipeline stores ranked lists, not raw scores, so the within-paper
raw-question view below could not be read from its files. The analyst **re-scored `ms-minilm` and
`ft-minilm` on CPU** (4 threads; 22,204 (question, chunk) pairs per model, about 5.5 minutes each;
same settings as the pipeline: max length 512, Identity activation). It matched the stored MPS rows
exactly: the full-query top 10 is identical on 20 of 20 checked queries for both models, and the
within-paper raw-question prefix agrees on 868 of 868 queries for both. `bge-rr-base` was not
re-scored (about an hour on CPU), so its within-paper suffix effect is unknown.

**1. Where the +0.304 comes from.** Take the stage-1 top-1 paper (the rerankers then see only that
paper's candidates; a gold chunk is among them for 93.3% of queries, which is the ceiling of this
view) and let the reranker read the raw question, with ties broken by stage-1 rank:

| Step | R@5 | Gain |
|---|---|---|
| `none`, global | 0.514 | |
| keep only the stage-1 paper (no model) | 0.521 | +0.007 |
| + off-the-shelf `ms-minilm`, raw question | 0.713 | **+0.192 [0.155, 0.229]** |
| + fine-tuning (`ft-minilm`), raw question | 0.782 | **+0.069 [0.047, 0.092]** |
| + the full templated query, global (the headline) | 0.818 | **+0.036 [0.014, 0.058]** |

The parts add up to +0.304 by construction; read them as approximate, because they interact.
- **Most of the headline is plain cross-encoding**: +0.192 of +0.304 (about two thirds) comes from
  an off-the-shelf MS MARCO model reading the raw question and the passage together, inside the
  stage-1 paper. Measured as it would be served (global, full query) `ms-minilm` gains +0.160 on
  val, 53% of +0.304, and +0.189 on test, 64% of +0.294. "Two thirds" holds for the raw-question
  within-paper step, "more than half" for the served system.
- **The suffix hurts the off-the-shelf model and helps the fine-tuned one**, within the paper (every
  chunk of a paper carries the same title, so the title cannot tell chunks apart there). With the
  full query instead of the raw question: `ms-minilm` 0.713 to 0.664 (-0.050 [-0.074, -0.026]),
  `ft-minilm` 0.782 to 0.804 (+0.022 [0.001, 0.043]). Part 5 found the same thing for the
  bi-encoder (-0.164 within the paper).
- **H2** (`ft-minilm` minus `ms-minilm`, global, full query) is +0.144 [0.115, 0.174]. Rough split:
  about 40% is matching that survives without the template (+0.069 within the paper on raw
  questions, +0.059 [0.040, 0.078] once abstract chunks are removed from both rankings); about 30%
  (about 0.04) is avoiding abstract chunks; about 30% (about 0.04) is the rest of the template
  coping (the difference-in-differences of the suffix effect is +0.071 [0.043, 0.101], and
  +0.040 [0.014, 0.067] once abstracts are removed). The parts interact, so treat the percentages
  as rough.

**2. The abstract artifact.** QASPER's evidence is marked in the full text, which excludes the
abstract, so the gold is almost never an Abstract chunk: 0.21% of QASPER positives (3 queries),
against 4.3% on synthetic val. There is a deeper reason too: QASPER's question writers saw only
the title and abstract, so they asked about things the abstract does not say. The share of top-5 slots that are abstracts is 12.8% for `none`,
13.9% for `ms-minilm`, 12.0% for `bge-rr-base` and **6.6% for `ft-minilm`**. Dropping abstract
chunks from each ranking changes QASPER R@5 by +0.046 (`none`), +0.051 (`ms-minilm`), +0.012
(`ft-minilm`), and synthetic by -0.016 to -0.027. `ft-minilm` also moves its top-1 off
Abstract/Introduction/Conclusion chunks (17.5% of its top-1s, against 52% for `none`). A no-model
section prior estimated on QASPER-train alone (abstract is a bad bet) gets +0.018 to +0.083 on
QASPER across four values of its one parameter alpha (best +0.083 at alpha 0.5; picking the best
alpha would be a val choice) and loses 0.02 to 0.06 on synthetic. So up to about a quarter of the
size of `ft-minilm`'s gain is available from "where QASPER answers usually are", a prior that
does not transfer. Cost of the same habit: `ft-minilm` loses 35 questions
(hit to miss), and for 17 of them the gold chunk is in the Introduction (17% of all gold is).

**3. Synthetic questions.** No suffix, LLM-written: `ft-minilm` minus `ms-minilm` is +0.016
[-0.011, 0.044] in R@5 (5 questions gained, 2 lost), and `bge-rr-base` beats `ft-minilm` on
MRR@10 by +0.067 [0.030, 0.106]. There is little headroom (25 of 185 queries have no gold in the
top 50, and on the reachable 160 `ms-minilm` already scores 0.925), so the data cannot say whether
fine-tuning's matching gain does not transfer or has no room.

**4. Transitions and the ceiling (QASPER val, 868 questions).**

| Versus `none` | miss to hit | hit to miss | Share of `none`'s misses recovered |
|---|---|---|---|
| `ft-minilm` | 299 | 35 | 70.9% of 422 |
| `ms-minilm` | 205 | 66 | 48.6% |
| `bge-rr-base` | 201 | 110 | 47.6% |

Of `ft-minilm`'s 299 recoveries, half started at stage-1 rank 6 to 10, 30% at 11 to 20 and 19% at 21
to 50, which is why depth 20 costs 0.047. On the 826 reachable questions (gold in the top 50)
`ft-minilm` reaches 0.860 (0.140 of headroom on the reachable questions; counted over all 868
questions, 0.134 of headroom is left, from 116 reachable misses, plus the 42 unreachable). The gain is within-paper ordering: for
the 333 questions where `none`'s top 5 were all from the gold paper, `ft-minilm` recovered 78.7%
(`ms-minilm` 52.6%). `ft-minilm` still misses 158 questions: 53 have a chunk adjacent (+-1) to a
gold chunk in the top 5 (an upper bound for chunk-boundary effects; training negatives exclude
neighbours of a positive, so the model was never taught to separate a gold chunk from its
neighbour), 42 are unreachable, 37 are other within-paper misses, and 26 fall in two smaller groups (same
section but not adjacent; gold in the Introduction).

**5. Against Part 5 (val).** `ft-minilm` beats Part 5's `qtr-hn` (a fine-tuned embedder, single
stage, R@5 0.666) by +0.152 [0.120, 0.184]. The off-the-shelf `ms-minilm` is about equal to it
(+0.008 [-0.029, 0.044]) and to the training-free bi-encoder two-stage view (+0.001). Of the 162
questions `qtr-hn` rescued, `ft-minilm` rescues 140 (86%); reranking is nearly a superset.
Expectation for view (c) (stage 1 = `qtr-hn`, not run): 42 questions are unreachable from `base`
and `qtr-hn` has the gold in its top 10 for 18 of them, so at most about +0.02 more; this is an
estimate, not a result.

**6. Leakage and memorisation.** No leakage: 0 shared arXiv ids, 0 identical normalised titles and 0
val gold texts among the training positives and negatives (near-duplicates under different titles
would not be caught). 100 of the 868 val questions (11.5%) appear verbatim in QASPER-train ("What
is the baseline?"); they gain about the same as the rest (contrast +0.018 [-0.091, 0.126]; with 100
queries this only rules out a contrast above about 0.13).

**7. A serving note.** For `ms-minilm`, filtering to the stage-1 paper and passing the raw question
is a free win within the paper (0.713 against 0.674). For `ft-minilm` it costs 0.036, so keep the
full query for it.

**What the analysis does and does not support.**
- Supported (val, post hoc where marked): the headline gain; that most of it survives without the
  suffix when the paper is fixed; H2 with the qualifier above; that off-the-shelf reranking equals
  Part 5's fine-tune and free trick; that the gain is within-paper ordering from stage-1 ranks 6 to
  20; depth 50 over depth 20; no leakage.
- Not supported: "fine-tuning adds 14 points of matching" (only about 0.06 to 0.07 survives
  without the template, and about 0.04 is avoiding abstracts, which QASPER's labels never choose);
  "fine-tuning helps other question styles" (synthetic +0.016, not significant, with little
  headroom); "ft learned the format because the raw question is worse" (the global raw view is a
  paper-finding floor for every reranker); "the bigger off-the-shelf reranker is worse" (only on
  QASPER-format queries; `bge-rr-base` has the best synthetic MRR); "ft learned where answers are
  in papers" as a general fact (partly a dataset prior).

## Limits (what this does not show)
- Val and test are **in-distribution for `ft-minilm`**: the QASPER queries carry the same title
  suffix, the same annotation protocol and the same "never the abstract" labelling as
  QASPER-train. The test split is not a check of generalisation to another question style; the
  synthetic split is the only out-of-style check and shows no extra fine-tuning gain.
- Only **dense** candidates were evaluated. `paperpilot search` defaults to hybrid, so reranking the
  hybrid top 50 was never measured (`ask` defaults to dense, which is what was measured).
- The ceiling is the stage-1 recall: 0.952 on val (0.961 on test); depth 100 was not tried.
- One base model, one recipe, no search over loss, learning rate, epochs or negatives. The
  `pos_weight` and the BCE loss were not ablated. The seed spread covers training order only.
- The negatives audit was labelled by Claude, on 40 items, with passages truncated to about 650
  characters; the margin rule is off by design; neighbours of a positive are excluded from
  training negatives, which leaves a boundary weakness (53 of 158 val misses).
- `bge-rr-base`'s own training data may include QASPER (cannot be ruled out). It was never
  fine-tuned, and its within-paper suffix effect was not measured.
- Latency is p95 of reranker scoring only, on this Mac (MPS), for 50 candidates, one query at a
  time. No CPU latency was measured and no concurrency or batching across queries.
- End to end: n=200, not independent of selection on val, the unsupported-answer guardrail failed on
  interval width, and the faithfulness judge is not hand-audited (Part 4). On 200 test questions the
  gain is +0.125 [0.057, 0.191] and the guardrail still fails by a hair (upper bound 0.055 against
  0.05), so "no harm" is not established there either.
- Part 6's design was partly informed by Part 5's test-split views (disclosed in the protocol). The
  test split has now been opened and must not be used to tune against again.
- MPS training is not bit-exact between runs, so a rerun with the same seed can differ slightly.
  A full retrain of `ft-minilm` (or any DVC repro that reruns `train_reranker`) therefore produces
  a new weights digest; `reranker final` then refuses the old selection until `reranker select`
  is rerun, and the registered model, the val numbers and the test numbers above would belong to
  the old weights.
- The recorded model digest covers `model.safetensors` only, not `config.json` or the tokenizer
  files. The `ft-minilm` weights live only on this machine until `dvc push` (the DVC remote is a
  local one), so a fresh clone cannot reproduce the selected model without them.
- The rule 5 latency is measured around `reranker.score`, which includes a tokenizer pass that
  counts truncated pairs (a small extra cost the served path would not need).
- Deviation noted after the runs (the Protocol's "Part 6 never writes Part 4 or Part 5 outputs"):
  reranked answer runs append to the shared LLM cache `data/rag/llm_cache`, which is a Part 4 DVC
  output. The cache keys differ for different chunk ids, so it is append-only and harmless to the
  baseline's entries, but it is a write to a Part 4 output. Part 4's default run is pinned to
  `--reranker none` in the `eval_answers` command.

## Future work
Ranked by expected gain per cost, from the analyst; these are directions, not promises. Expected
effects are estimates, not results.
1. **View (c): stage 1 = `qtr-hn`** (about 15 minutes; expect +0.00 to +0.02 because only stage-1
   recall changes). The stages exist in `dvc.yaml` but have no lock entry:
   `uv run dvc repro rerank_candidates@qtr-hn` and the matching `eval_reranker@qtr-hn-<name>`
   stages.
2. **Audit the top-ranked abstracts** (50 items by hand): QASPER labels under-credit abstracts, so
   about 0.04 of H2 may be fitting the labels. If at least 20% of top-ranked "wrong" abstracts
   answer the question, report Recall@5 with abstracts excluded as a second view.
3. **Suffix-dropout fine-tune** (strip the title suffix from 50% of training queries, seeded): less
   template reliance; check within-paper raw R@5, the full query, synthetic, abstract share and
   `paper_top1` over 3 seeds.
4. **Neighbour-aware negatives**: allow neighbours of a positive that fail the coverage and answer
   checks, to attack the 53 boundary misses; the audit's false-negative rate must stay under 15%.
5. **A listwise loss** (softmax over 1 positive and 7 negatives) and/or **re-mined negatives** with
   `ft-minilm` (a second round).
6. **Depth 100** (42 unreachable questions, but more distractors and about 0.4 s p95) and
   **3 epochs** (the dev curve is flat; at most about +0.01 expected).
7. **Fine-tune `bge-rr-base`**, or run it in fp16 or at depth 20: the latency would be the risk.
   Rejected in this part's protocol.

Rule for any new round: it needs a **new pre-registered protocol** and a fresh evaluation. For
noise: with two similar fine-tunes (60 to 90 discordant queries) the paired interval half-width at
n=868 is about 0.02, so call a variant better only if it gains at least about 0.025, the paired
interval excludes 0, and it holds over 3 seeds. The test split has been opened, so new model
selection needs data the earlier decisions did not touch (for instance a new held-out set built the
way Part 3 builds them), not this test split.

## Design decisions and rejected alternatives

| Decision | Why | Rejected |
|---|---|---|
| Retrieve a top 50, rerank, send the top 5 | Cross-encoders are too slow for the whole index (about 13 minutes per query for MiniLM, extrapolated from 3.4 ms per pair over 232,670 chunks); 50 pairs take 0.17 s, and R@50 is 0.952 | Cross-encoding the whole index; reranking only the top 20 (loses 0.047) |
| The reranker's score alone orders the candidates (ties by stage-1 rank) | One change in the comparison, no weight to tune on val | Fusing with the dense score (RRF or weighted): not tested, so I cannot say it would not help |
| Input = `(query as received, Chunk.embedding_text())`, 512 tokens, Identity activation | Matches what search sends and what is indexed (title, heading, text); only the order matters, so the raw logit is the score; 0 of 52,650 pairs truncated | Scoring the raw question (report-only view, worse); a sigmoid (no effect on order) |
| Grid: `ms-minilm`, `bge-rr-base`, `ft-minilm` | A cheap baseline, a larger reranker, and the fine-tune of the cheap one, so "does fine-tuning beat off the shelf" has the same model on both sides | `bge-reranker-v2-m3` (latency, as recorded in the protocol); fine-tuning `bge-rr-base` (hours on MPS by the analyst's estimate, and it would keep the same 1.4 s latency, because latency depends on the architecture, which is my reading and not a recorded reason); ModernBERT (the protocol said its reason would be written after the runs, but no reason is recorded in the repo, so none is given here: add it if you remember it) |
| Fine-tune from `ms-minilm` with pointwise BCE and `pos_weight` = neg/pos | The default for labelled (query, passage) pairs in sentence-transformers; the weight stops the 5 negatives per positive from dominating | A listwise or contrastive loss (future work); no `pos_weight` (not ablated) |
| Negatives: 7 per query, sampled uniformly from the base top-50 survivors of rules 1 to 4, margin rule off | The training distribution matches what the reranker sees at inference (41% same-paper negatives, the near-ties of the top 50; my reading of the protocol's choice) | Part 5's margin rule and top 100 (would drop the closest candidates, which are the ones to learn to rank); random pool negatives (easy; not tested here) |
| Train on QASPER-train only | Human-written questions in the benchmark's format, outside our corpus (the protocol records the choice, not the reason; Part 5's grid is the evidence: synthetic-only bi-encoders lost on QASPER) | Mixing in the synthetic questions (not tried) |
| Dev slice: 10% of QASPER-train papers by hash of the paper id, best checkpoint by dev nDCG@10 | Val selects between rerankers and must not also pick checkpoints; a hash is stable and seed-free; dev chunks are never training negatives | Early stopping on val; a fixed number of epochs with no dev |
| Fixed recipe (lr 2e-5, batch 16, 2 epochs, warmup 0.1, weight decay 0.01, seed 13), no search | Each comparison answers one question; the dev slice picks a checkpoint, not a configuration | A hyperparameter search |
| Ship rule from Part 5 plus a p95 latency limit of 1.0 s at N=50 | A reranker that is too slow for an interactive answer is not shippable however accurate; the thresholds are constants in `select.py`, not `Settings` | "Pick the best number on val"; a mean latency |
| Pinned hub revisions, digest = sha256 of `model.safetensors`, checked at select and final | A selected model can be matched to its weights later; a moving hub `main` cannot change a result | Unpinned hub names (Part 5's `@unpinned` mining model is still there) |
| Test: one command, all three rerankers, once; any existing output counts as an opening | Test stays an honest estimate; a crashed run is also an opening | Tuning on test; silently rerunning it |
| `mlflow.pyfunc` wrapper for the registered model | The sentence-transformers MLflow flavour does not support `CrossEncoder` | The built-in flavour |
| Register as `candidate`; default stays `none` until Part 8 | Serving changes only after the CI gate | Switching the default now |
| End-to-end check framed as no-harm on the baseline-200 | n=200 cannot show a small effect, and those questions selected the winner | Treating it as a significance gate |

## Concepts used in this part
Each has a section in [concepts.md](../concepts.md#8-reranking): bi-encoder versus cross-encoder
(8.1); retrieve-then-rerank and the recall ceiling (8.2); pointwise BCE versus contrastive and
listwise losses (8.3); matching training negatives to the inference candidates (8.4); a latency
budget as a ship-rule condition (8.5); early stopping on a train-side dev slice (8.6); the query
template and label artifacts (8.7). It also reuses contrastive negatives and false negatives
(11.2), leakage control (11.4), query-format shortcuts (11.5), the pre-registered ship rule (11.6),
the digest guard (12.4) and registry aliases (12.5, now with a pyfunc model).

Three short explanations you need in your head:
- **What a cross-encoder computes.** It feeds `[CLS] query [SEP] title / heading / chunk text [SEP]`
  through one transformer and reads one number (a logit) from the `[CLS]` position. Nothing about
  the chunk can be precomputed, so 50 candidates cost 50 forward passes per question: 0.17 s for the
  22.7M-parameter MiniLM (about 3.4 ms per pair on MPS) and 1.2 s for the 278M `bge-rr-base`. The
  bi-encoder of Parts 2 and 5 embeds query and chunk separately, so the chunks were embedded once
  offline.
- **The loss and the weight.** Each (query, passage) pair is an independent yes/no: loss =
  `-[w y log s(z) + (1 - y) log(1 - s(z))]` with `s` the sigmoid, `y` the label and `w` = `pos_weight`.
  Here `w` = 13,174 / 2,554 = 5.158, so the 2,554 positives weigh as much as the 13,174 negatives
  (2,554 x 5.158 = 13,174). A model that knew nothing would best predict 0.162 (the share of
  positives) without the weight and 0.5 with it. For a ranker only the order matters, so the weight
  is about the balance of the gradient, not calibration. A softmax over the candidates of one query
  (Part 5's contrastive loss, or a listwise loss) is shift-invariant; BCE is not, so it also trains
  the scale of the scores. `playground/part6_try_it.py bce` prints these numbers.
- **Why the gain is mostly within-paper.** Stage 1 already puts the gold paper first for 96.4% of
  val QASPER queries (the title is in the query). Of the 422 val misses, 333 had a top 5 that was
  entirely from the gold paper. So the job is ordering the passages of one paper (about 27 chunks),
  which a cross-encoder that reads the question and the passage together does better than a
  bi-encoder that compresses each into a vector. The ceiling is stage 1: 42 questions have no gold
  chunk in the top 50.

## How to explain it in an interview

**30-second pitch.** "I added a second stage to a paper-QA RAG system: the dense retriever returns 50
candidates and a cross-encoder reorders them, reading the question and each passage together.
I fine-tuned a 22M-parameter MiniLM cross-encoder on 1,882 human QASPER questions with seven
sampled negatives each, matched to what it sees at inference, and chose between it and two
off-the-shelf rerankers with a rule I committed before running anything, including a latency
limit that ruled out the larger model. On 1,284 held-out QASPER test questions Recall@5 went from
0.55 to 0.84, +0.294 with an interval of 0.26 to 0.33, for 0.18 seconds per query. Then I took the
number apart: more than half of the gain is a plain off-the-shelf cross-encoder (+0.189 on test),
fine-tuning's extra on val is about 14 points of which about 40% (about +0.06) is shown to be real
matching, and the rest is the model avoiding abstract chunks, which the benchmark's labels almost
never mark, and coping with the query template. On
200 val questions answer correctness rose 17 points, but the unsupported-answer guardrail failed
on interval width, so by plan it is registered as a candidate and the default stays off until the
evaluation gate in Part 8."

**Interview-ready line.** "+29 points of Recall@5 on held-out QASPER test (0.548 to 0.842); the
off-the-shelf cross-encoder alone gives +19 (+0.189 on test). On val, fine-tuning's extra +14
points is about 40% question-to-passage matching (about +0.06 that survives without the template
and without abstract chunks); the rest is avoiding abstracts and coping with the query template."
(Do not add the +19 and the val figures: they come from different measurements.)

**Likely questions.**
- *Why a cross-encoder after a bi-encoder?* The bi-encoder embeds the question and each chunk
  separately, which is fast (chunks are embedded once) but compresses each chunk into one vector.
  A cross-encoder reads both together, so it is more accurate, but it needs a forward pass per
  (question, chunk) pair: about 3.4 ms each here, which is 13 minutes per query over our
  232,670 chunks. So: wide and cheap first, narrow and expensive second.
- *What is the ceiling of retrieve-then-rerank?* The recall of stage 1. Our top 50 contains a gold
  chunk for 95.2% of val QASPER questions, so no reranker can exceed 0.952 Recall@5; `ft-minilm`
  reaches 0.818, which is 0.860 if you count only the reachable questions. Depth 20 would lose
  0.047.
- *What loss, and why `pos_weight`?* Pointwise binary cross-entropy on the raw logit, one yes/no per
  (query, passage) pair. There are 5.16 negatives per positive pair, so positives are weighted 5.158
  to balance the gradient. I did not ablate the weight or try a listwise loss, so I cannot say they
  are optimal.
- *How did you choose negatives?* Seven per query, sampled uniformly from the base top 50 after
  removing positives, neighbours of a positive, evidence-overlapping chunks and chunks containing
  the short answer. Uniform over the top 50 gives 41% same-paper negatives, which matches what the
  reranker sees at inference. A blind audit found 0 clear false negatives and 3 borderline of 40
  (at most 7.5% against a 15% bar); the labeller was Claude, not a person.
- *How did you pick the checkpoint and avoid overfitting?* A dev slice of about 10% of QASPER-train
  papers, chosen by a hash of the paper id, scored every quarter epoch; the best dev nDCG@10 is
  kept. In practice it did not matter: 94% of the dev gain was there after epoch 1 and the last
  checkpoints differ by 0.0001. The dev task is easy (8 candidates per query), so it cannot rule
  out under-training on val.
- *Is the +0.30 real?* On held-out test, yes for QASPER-format questions: +0.294 [0.262, 0.326], the
  winner was fixed on val, three seeds agree on val (+0.298 to +0.304). What it measures is the part the
  decomposition separates: the off-the-shelf model alone gives +0.19 on test; on val, fine-tuning's
  extra +0.144 is about 40% matching (about +0.06), the rest avoiding abstracts and coping with
  the template. On LLM-written questions fine-tuning adds nothing measurable over the
  off-the-shelf model (+0.016, not significant).
- *Why not the bigger reranker?* `bge-rr-base` gained +0.105 on val, less than the fine-tuned small
  one, and its p95 was 1.38 s against a limit of 1.0 s. Without that limit the fine-tune would
  still have won; I only say it was worse on QASPER-format queries, since on synthetic questions
  it was the best of the three.
- *Did it improve the answers?* On 200 val questions, strict correctness 0.445 to 0.613, +0.168
  [0.103, 0.231], with fewer abstentions (24.5% to 16.5%). Caveats: those questions selected the
  winner, and the unsupported-answer guardrail failed on interval width (upper bound 0.0725 against
  0.05), so I cannot claim no harm. On 200 held-out test questions it is 0.463 to 0.588, +0.125 [0.057,
  0.191], and the same guardrail fails by a hair (0.055 against 0.05) with the point estimate
  going down (0.151 to 0.141).
- *How does it relate to the fine-tuned embedder of Part 5?* They overlap: the off-the-shelf
  reranker equals Part 5's fine-tune on val, and `ft-minilm` recovers 86% of the questions
  `qtr-hn` recovered. Whether they stack (view c) I did not run.
- *Why register it but not ship it?* The serving default changes only after Part 8's evaluation
  gate; today it is an MLflow candidate alias with its digest, protocol commit and val gain as tags.
- *What would you do next?* Run view (c), audit the abstracts the model avoids, train with the
  title suffix randomly dropped, and add neighbour-aware negatives, each under a new pre-registered
  protocol and fresh held-out data, since this test split has been opened.
- *What would you do differently?* Pre-register the within-paper raw-question view (I had to
  re-score on CPU to get it) and decide the seed retrain's scope up front.

**Process lessons.** Write down the ship rule, including cost, before you see the data. Keep a
same-model off-the-shelf row so "fine-tuning helps" has something to be measured against. Match
training negatives to the candidates the model will rank. Decompose a headline number before you
quote it: here more than half of it needed no training. Report the failed guardrail as it is.

## Go deeper: read, then try it

### Read
- Two-stage retrieval and cross-encoders: sentence-transformers,
  [Retrieve & Re-Rank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html);
  Pinecone, [Rerankers and Two-Stage Retrieval](https://www.pinecone.io/learn/series/rag/rerankers/);
  [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085) (Nogueira and Cho, 2019, the
  paper that started it); [Multi-Stage Document Ranking with BERT](https://arxiv.org/abs/1910.14424)
  (pointwise and pairwise rerankers in a pipeline); Anthropic,
  [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (contextual
  embeddings + contextual BM25 + reranking cut the top-20 failure rate from 5.7% to 1.9%; the
  reranking step alone took it from 2.9% to 1.9%).
- Training a reranker: Hugging Face,
  [Training and Finetuning Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-reranker)
  (BCE, `pos_weight`, hard negatives and the `CrossEncoderRerankingEvaluator` this part uses);
  sentence-transformers [cross-encoder training overview](https://www.sbert.net/docs/cross_encoder/training_overview.html)
  and [cross-encoder losses](https://www.sbert.net/docs/package_reference/cross_encoder/losses.html)
  (BCE and the listwise losses); Transformers
  [Trainer](https://huggingface.co/docs/transformers/main_classes/trainer)
  (`load_best_model_at_end`, `metric_for_best_model`).
- The models: [MS MARCO](https://arxiv.org/abs/1611.09268) (what `ms-minilm` was trained on);
  [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and
  [bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) model cards;
  sentence-transformers [pretrained cross-encoders](https://www.sbert.net/docs/cross_encoder/pretrained_models.html).
- Losses and benchmarks: Burges,
  [From RankNet to LambdaRank to LambdaMART](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/)
  (pairwise and listwise ranking losses); [BEIR](https://arxiv.org/abs/2104.08663) (re-ranking
  models do best zero-shot on average, at a high computational cost);
  [QASPER](https://arxiv.org/abs/2105.03011) (the dataset, and why its evidence rarely is the
  abstract).
- Shortcuts and statistics: [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780);
  Anthropic, [A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals).
- MLflow: [pyfunc API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.pyfunc.html)
  (`PythonModel`, `load_context`, `predict`, `artifacts`) and
  [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/) (aliases).

### Book
Alammar and Grootendorst, *Hands-On Large Language Models*, ch. 8 (semantic search and RAG, the
reranking section); Chip Huyen, *AI Engineering*, ch. 6 (RAG: retrieval optimization and
reranking); Manning, Raghavan and Schutze, *Introduction to Information Retrieval*, section 15.4
(machine learning for ranking); Goodfellow, Bengio and Courville, *Deep Learning*, section 7.8
(early stopping).

### Try it
The script is [`playground/part6_try_it.py`](../../playground/part6_try_it.py) (git-ignored; if it is
missing, the exercises below are short enough to rewrite). Run from the repo root.

1. **The loss (5 min, numpy only).** `uv run python playground/part6_try_it.py bce`. First predict
   what constant probability minimises the loss with and without `pos_weight` (expect about 0.16
   and 0.50). Then compare BCE and a softmax over the 8 candidates on three score lists: a clear
   win, a near-tie, and the clear win with every score shifted by +3. Which loss changes when
   you shift the scores? Why does a ranker not care, and why does BCE?
2. **Cross-encoder against bi-encoder (10 min, needs `--extra ml`, `models/reranker/ms-minilm`).**
   `uv run --extra ml python playground/part6_try_it.py pairs`. Does the order differ between the
   two? Then read the timing: the bi-encoder pays once per document and once per query, the
   cross-encoder pays per pair for every new query. Extrapolate to 232,670 chunks.
3. **Who gained, who lost, and the ceiling (10 min, numpy only).**
   `uv run python playground/part6_try_it.py transitions` reads the val rows. Check the transitions
   (299 / 35 for `ft-minilm`, 205 / 66 for `ms-minilm`, 201 / 110 for `bge-rr-base`), the
   paper-level interval, the candidate recall at 5, 10, 20, 50 (0.514, 0.719, 0.859, 0.952) and the
   share of reachable questions `ft-minilm` puts in the top 5. Compare the paper-level interval with
   a per-query one: which is narrower and why is it the wrong one?
4. **See the suffix effect yourself (15 min, needs `--extra ml`, both fine-tuned and off-the-shelf
   models).** `uv run --extra ml python playground/part6_try_it.py suffix --n 100` ranks the chunks
   of the stage-1 top paper with the full query and the raw question, for `ms-minilm` and
   `ft-minilm` on CPU. Expected from the analysis (868 questions): `ms-minilm` is better with the raw
   question (0.713 against 0.664), `ft-minilm` slightly better with the full one (0.804 against
   0.782). With 100 questions the noise is about +-0.08, so raise `--n` for a sharper answer.
5. **Write the ship rule (20 min, thinking).** Open `metrics/reranker_selection.json`. Apply the five
   conditions by hand to `bge-rr-base`. Then change rule 5 to 2.0 s: who wins now, and does the
   latency rule change the winner? Then set the tie band to 0.2: what happens? Why was it important
   that the rule was committed before the runs?
