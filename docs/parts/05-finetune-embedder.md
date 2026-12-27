# Part 5: Fine-tuning the retriever (embedding model)

**Goal:** make the dense retriever better at finding the chunk that answers a question, by
fine-tuning `BAAI/bge-small-en-v1.5` on question-to-passage pairs, and find out whether it
actually helps. Part 4 showed retrieval is the lever: strict correctness is 0.697 when a gold chunk
is in the top 5 and 0.222 when it is not (oracle gap +0.180 [0.111, 0.246]).

This file was written in two steps. The **Protocol (pre-registered)** section was committed before
any config of the grid was trained or evaluated; it states decisions, not results, and is kept as
it was. Everything from **Results** on was written after the runs.

## The result in 30 seconds

- A fine-tuned `bge-small` (`qtr-hn`: trained on 2,858 human-written QASPER-train question/passage
  rows plus one mined hard negative each) raises dense Recall@5 on the 1,284 held-out QASPER **test**
  questions from 0.548 to 0.712, **+0.164 [0.139, 0.189]**. MRR@10 goes 0.356 to 0.503 and nDCG@10
  0.383 to 0.532.
- The gain is real on this benchmark but **partly an artifact of the query format**: every QASPER
  query ends in `(paper: "<title>")`. Strip that suffix and the gain over the whole index is
  +0.006 [-0.009, 0.020], but that view sits at a floor (Recall@5 about 0.15 for every model, because
  most untitled questions do not identify a paper), so it cannot show format learning either way.
  The evidence for format learning is the within-paper suffix analysis (val) and the "two-stage" view
  (paper found with the full query, passages ranked with the raw question): +0.075 on test, an upper
  bound for the question-to-passage part because it also includes the better paper pick.
- End to end, answer quality moved much less: strict correctness 0.463 to 0.495 on 200 test
  questions, **+0.033 [-0.021, 0.087], not significant**. On val the same check had been +0.065
  [0.008, 0.123]; the test split did not repeat the significance.
- `base` stays the default retriever until Part 8. `qtr-hn` is only registered in MLflow
  (`paperpilot-embedder`, alias `candidate`) as a candidate.

## What the part produces

| Artifact | What it is |
|---|---|
| `data/train/embedder/examples.jsonl`, `qasper_train_chunks.jsonl` | training rows (anchor, positive, hard negative), DVC stage `embedder_data` |
| `metrics/embedder_data.json` | data-build stats: row counts, negative kinds, rejections, leakage check |
| `models/embedder/<name>/` | the four fine-tuned models, DVC stages `train_embedder@<name>` |
| `metrics/embedder/train-<name>.json` | per-run loss, monitor curves, digests, library versions |
| `data/index_runs/<name>/` | one dense Qdrant index per model, with a `manifest.json` (stages `index_embedder@<name>`; `cache: false`, rebuilt from the model) |
| `metrics/embedder/eval-val-<name>.json`, `data/eval/rankings/val-<name>.jsonl` | val retrieval eval per model (stages `eval_embedder@<name>`) |
| `metrics/embedder_selection.json` | the pre-registered selection: paired diffs, eligibility, winner |
| `metrics/embedder_answers_val.json` | the end-to-end no-harm check (200 val questions) |
| `metrics/final_test_retrieval.json`, `final_test-<name>.json` | the one test-split run, with the `report_only` views |
| `metrics/final_test_answers.json` | the end-to-end comparison on 200 test questions |
| MLflow experiment `embedder`, registered model `paperpilot-embedder` | runs; `qtr-hn` is registered with the alias `candidate` (versions 1 and 2 exist because `select` was run twice). This lives in the local MLflow store, not in the committed metrics |

Commands (the DVC stages call the same ones):

```bash
uv run --extra ml paperpilot embedder data                       # build examples + mine negatives
uv run --extra ml paperpilot embedder train --config qtr-hn     # -> models/embedder/qtr-hn
uv run --extra ml paperpilot index --retriever qtr-hn           # dense index of that model
uv run --extra ml paperpilot eval retrieval --retriever qtr-hn  # val rankings and metrics
uv run --extra ml paperpilot embedder select                    # protocol -> winner, MLflow alias
uv run --extra ml paperpilot embedder final --candidate qtr-hn --with-bge-base   # test, once
```

The end-to-end answer comparison on the test split (not part of the protocol, see the deviations
list below) was produced with:

```bash
# base, then qtr-hn: same 200 baseline questions, retrieved and oracle contexts for base
uv run --extra ml paperpilot eval answers --split test --final --contexts retrieved,oracle
uv run --extra ml paperpilot eval answers --split test --final --retriever qtr-hn --contexts retrieved
uv run --extra ml paperpilot eval compare-answers <base-run> <qtr-hn-run> --out metrics/final_test_answers.json
```

(`<base-run>` and `<qtr-hn-run>` are the run directories under `data/rag/runs/`, here
`test-baseline-rag-v1-k5-dense` and `test-baseline-rag-v1-k5-dense-retrieved-ret_qtr-hn`; check the
flags with `--help`.)

`--retriever NAME` is also accepted by `search`, `ask`, `eval retrieval` and `eval answers`; the
default (`settings.retriever`) stays `base`. Without `--final`, asking for the test split raises.

How "the test split is opened once" is enforced in code (the behaviour of the final code):
- `eval retrieval --final` on test refuses to run when `metrics/final_test-<name>.json` already
  exists, unless `--reopen` is passed; the previous file is then kept under a timestamped `.prev`
  name.
- `embedder final` treats any existing test output (`final_test_retrieval.json`,
  `metrics/final_test-*.json` or `data/eval/rankings/test-*.jsonl`) as an opening, so a run that
  crashed half way also counts and the next run needs `--reopen`. Any reopening is recorded
  (`reopened`, `reopened_at`).
- `embedder select` now records each config's `model_digest` and `registered_version` in
  `metrics/embedder_selection.json`, and `embedder final` refuses a candidate whose model digest
  differs. The committed selection file predates this and has no digest, so for it `final` warns
  and checks the index manifest against `train-<name>.json` instead. For the committed result,
  the `qtr-hn` digest (`6015db77…`) was checked by hand and matches the disk, the train metrics,
  the index manifest and `final_test-qtr-hn.json`.

## Protocol (pre-registered)

### Goal and headline metric
Does a fine-tuned embedder beat the off-the-shelf one at dense retrieval on human-written
questions? The headline metric is **dense Recall@5 on QASPER** (the hit rate: 1.0 when any gold chunk
is in the top 5, `hit_at_k` in `evaluation/metrics.py`), on the **val** split, `base`
(`BAAI/bge-small-en-v1.5`) against each fine-tuned model. Differences are paired by query and use a
paper-level bootstrap (whole papers resampled, 10,000 resamples, 95% percentile interval), so a gain
counts only if its whole interval is above 0.

### Data
Everything the models train on comes from the train side only; `val.jsonl` and `test.jsonl` are not
read by the data stage. The stage's stats are in `metrics/embedder_data.json`.

| Source | Queries | Rows (query, positive chunk) | Papers |
|---|---|---|---|
| synthetic (Part 3 `data/eval/train.jsonl`) | 1,637 | 1,752 | 981 |
| QASPER-train | 2,092 | 2,858 | 822 |
| total | 3,729 | 4,610 | |

- **QASPER-train** is the QASPER train split, which Part 3 left unused. Its papers are chunked with
  Part 2's chunker and their questions are labelled with Part 3's evidence aligner. 887 papers kept;
  2,101 questions passed the question filters and 2,092 are labelled (9 unmapped). One paper was
  excluded for being in our corpus (matched by arXiv id; 0 by title). Its chunks (24,377) are a
  training-only mini corpus and are never in the served index.
- **Negative pool:** train-split corpus chunks (142,758 from 1,382 papers) plus the QASPER-train
  chunks: 167,135 chunks. QASPER dev/test papers in the corpus are val/test whatever their hash
  split says, so they are not in the pool.
- **Hard negatives are mined once**, with the base model, from the top 100 pool chunks for each
  query (query prefix added, as at search time). One negative per row. A candidate is rejected if
  any rule fires, checked in this order:
  1. it is a positive of the query;
  2. it is within +-1 chunk position of a positive in the same paper;
  3. its coverage of any of the query's evidence passages is >= 0.3 (`label_fallback_coverage`);
  4. it contains the short answer verbatim (answers of at most 6 words, yes/no excluded);
  5. its score is above 0.95 x the positive's score (`too_similar`).
- **Fallback:** if no candidate survives, the deepest-ranked of the 100 that passes rules 1 to 4 is
  used (it only failed the similarity margin), then a seeded random pool chunk. Of the 4,610 rows,
  **3,399 passed all five rules and 1,211 (26%) used the deeper-rank fallback**; no random fallback
  and no row without a negative. `too_similar` is by far the most common rejection (189,632 of the
  204,691 counted rejections): the margin is strict.
- **Negatives audit:** 40 random triples were labelled blind (is the negative also an answer?).
  **3 of 40 (7.5%) answered the query; the bar, set in advance, was 15%.** The labeller was Claude
  acting as the human, not a person.
- **Leakage rules:** every paper an example touches (query, positive, negative) must be a
  train-split corpus paper or a QASPER-train paper, or the stage raises (`check_leakage`).
  Result recorded: 0 val/test papers in the examples, 0 non-train papers. No leakage was found.

### Training (fixed across the grid, not searched)
Loss `CachedMultipleNegativesRankingLoss`: batch 32 (every other positive and negative in the batch
is a negative for a query), mini-batch 16 (a memory trick, same gradients), scale 50 (1 / temperature
0.02), batch sampler `NO_DUPLICATES` (no two rows with identical text in one batch). Learning rate
2e-5, linear decay, warmup 0.1 of the steps, weight decay 0.01, 3 epochs, seed 13. Precision: fp32 on
MPS (this Mac; eager attention, because PyTorch's fused attention kernel does not support dropout
on MPS), fp16 on CUDA (not used here). No checkpoints, no early stopping, no validation-based
choice of epoch: the model after epoch 3 is the model. Hyperparameters are not part of the grid; the
grid varies **data and negatives only**.

The training script scores a monitor set after every epoch (and before training): 300 train queries
and 300 val QASPER queries, each ranked against the chunks of **its own paper** only. These curves
are **diagnosis only** (underfit, overfit, how the loss moves); they never select a config or epoch.
A named config is immutable once trained (its name is the retriever name and the model path), and a
digest of the config is logged with each run.

### The grid
| Name | Training data (rows) | Negatives | Role |
|---|---|---|---|
| `base` | none (off-the-shelf bge-small) | - | the comparison |
| `syn-inb` | synthetic (1,752) | in-batch only | simplest |
| `syn-hn` | synthetic (1,752) | + 1 mined hard negative | tests hard negatives |
| `qtr-hn` | QASPER-train (2,858) | + 1 mined hard negative | tests human-written questions |
| `mix-hn` | synthetic + QASPER-train (4,610) | + 1 mined hard negative | tests both |
| `bge-base` | none (off-the-shelf `BAAI/bge-base-en-v1.5`) | - | **reference only: never eligible to ship** |

`bge-base` is a larger model (not a fine-tune of ours), included to answer "how much of the gain
could a bigger off-the-shelf model give without training?". `mix-hn` has more rows than the others,
so source and data size are confounded; the learning curve below is the partial check.

### Ship rule (decided now)
A fine-tuned config is **eligible** only if, on the val split compared with `base`, all hold:
1. QASPER dense Recall@5 gain **>= +0.03** and the bootstrap CI **lower bound > 0**;
2. synthetic-val dense Recall@5 diff **>= -0.02** (no collapse on the other source);
3. QASPER MRR@10 diff **>= 0**;
4. QASPER `recall_frac@5` (fraction of the gold chunks in the top 5) diff **>= 0**.

Rules 2 to 4 are guardrails on the point estimate of the paired difference. **Winner:** the highest
QASPER Recall@5 point estimate among the eligible configs; configs within 0.01 of it go to the
simplest, in the order `syn-inb` < `syn-hn` < `qtr-hn` < `mix-hn`. **If no config is eligible, `base`
stays the retriever and the part reports a null result.** `base` stays the default retriever until
Part 8 either way, and a winner is only registered as a candidate, not switched on.

### Checks for overfitting and shortcuts (on the winner, or on all configs where cheap)
- **Epoch curves** from the monitor: do the train and val curves diverge (the code's overfit flag
  compares the final epoch's MRR@10 with the one two epochs earlier: `OVERFIT_WINDOW = 2`)?
- **Synthetic vs QASPER gain gap:** a gain on synthetic val far larger than on QASPER val means the
  model learned the style of LLM-written questions.
- **Lexical-overlap terciles:** val QASPER queries sorted into three equal groups by
  `lexical_overlap(query, positive chunk)` (the Part 3 filter; for several positives, the maximum),
  gain reported per group. A gain only in the high-overlap tercile would mean it learned word
  matching, which BM25 already does.
- **Seed spread:** the winner retrained with 2 extra seeds; if the spread is as large as the gain,
  the gain is not trusted.
- **Learning curve:** the winner trained on 25%, 50% and 100% of its rows, to see whether data size
  or data source is doing the work.

### End-to-end check
The winner is run through Part 4's answer evaluation on the **baseline-200** question set (same
generator, judge and prompt `rag-v1`, k=5, dense) and compared with the base run. This is explicitly
a **no-harm check**, not a significance gate: n=200 gives a CI half-width of about 0.07, too wide to
show a small gain. It also is not independent of selection, because the 200 questions are drawn from
val QASPER, which picked the winner. The **confirm set of 339 questions is not used**.

### Test split
The test split is opened **once**, for the val-selected winner, plus `base` and `bge-base` for
reference. The command is `embedder final`; running it again needs `--reopen`, and each reopening is
recorded. No decision uses test numbers.

#### Report-only views (added before the test split was opened)
Every QASPER query is `question (paper: "<title>")`, so its score mixes finding the paper with
ranking passages inside it, and how a model copes with that format. To show how much of the QASPER
gain is this format effect, `embedder final` also computes three views for each retriever it scores
(base, the winner and, with `--with-bge-base`, bge-base). They use QASPER queries only (synthetic
queries have no suffix), dense mode and the same full index:
- (a) `raw_question`: the same queries with the ` (paper: "...")` suffix stripped
  (`evaluation.qasper.strip_paper_suffix`).
- (b) `two_stage`: stage 1 is the normal full-query ranking. The paper of its top-1 chunk is then
  ranked alone with the raw question (`Retriever.search_paper`). A hit means a gold chunk is in
  that ranking's top 5, and MRR@10 is computed the same way. If stage 1 picked the wrong paper,
  the query is a miss.
- (c) `paper_top1` (diagnostic): the share of queries whose stage-1 top-1 chunk comes from the
  gold paper.

Each view reports recall@5 and MRR@10 per retriever, plus the paired differences (winner minus
base, bge-base minus base) with the same paper-level bootstrap (10k resamples). The results go
under `report_only` in `metrics/final_test_retrieval.json` (labelled `report_only: true`), with
per-query rankings in `data/eval/rankings/test-<name>-{rawq,twostage}.jsonl`. These views never
affect selection, the guardrails or the winner: selection ran on val before they existed and
never reads this file. The same code (`training.views.run_views`) can be run on val for checking.

### What is not being done, and limits
- One base model (bge-small); no search over models, hyperparameters or loss.
- One hard negative per row; negatives are mined once with the base model and not refreshed
  (static mining), so late in training they may be too easy.
- The synthetic train questions are not LLM-judged (Part 3 estimated about 20% flawed).
- The negatives audit was labelled by Claude, not a person, and had 40 items.
- 26% of rows use the deeper-rank fallback negative, which is easier than a margin-passing one.
- MPS training is not bit-exact between runs, so a rerun with the same seed can differ slightly.
- Part 4's lessons apply: judge leniency moves absolute answer scores (use the paired comparison),
  and the faithfulness judge is not hand-audited.

### Decisions already made by the project owner
Include QASPER-train as training data: yes. Hardware: Mac only (MPS, fp32). End-to-end check: the
baseline-200 only. `bge-base` as a reference: yes. A SciFact (out-of-domain) check: no. Who labels
the negatives audit: Claude. Open the test split: once. `base` remains the default retriever until
Part 8. The grid's indexes are DVC outputs with `cache: false` (rebuilt from the model, not stored).

## Results

All differences are candidate minus `base` on the same queries, with a 95% interval from a paired
bootstrap that resamples whole papers (10,000 resamples, seed 13). Recall@5 is the hit rate
(any gold chunk in the top 5).

### Data build (`metrics/embedder_data.json`)
- 4,610 training rows: 1,752 synthetic (1,637 queries, 981 papers) and 2,858 QASPER-train (2,092
  queries, 822 papers). 887 QASPER-train papers were kept; 9 of 2,101 questions could not be
  mapped to a chunk; one paper was dropped for also being in our corpus.
- Hard negatives: 3,399 rows (74%) have a negative that passed all five rules, 1,211 (26%) use the
  deeper-rank fallback, none are random. The rejections show how strict the margin rule is:
  `too_similar` 189,632, `adjacent_to_positive` 6,568, `is_positive` 6,255,
  `contains_short_answer` 1,925, `evidence_coverage` 311. 39% of the chosen negatives come from the
  same paper as the query (`same_paper_share` 0.3924).
- Negatives audit: 40 random triples labelled blind, 3 of 40 (7.5%) also answered the query, under
  the 15% bar set in advance. **The labeller was Claude, not a person**, and 40 items is a wide
  interval.
- Leakage check: 0 val/test papers and 0 non-train papers among everything the examples touch.
- Training cost on this Mac (MPS, fp32): `qtr-hn` 270 steps in 1,124 s (about 19 min); `mix-hn`
  435 steps in 2,117 s.

### The grid on QASPER val (868 questions, 273 papers)
Dense Recall@5; `base` = 0.514.

| Config | Rows | QASPER R@5 | Diff vs base [95% CI] | QASPER MRR@10 diff | Synthetic R@5 diff | Eligible? |
|---|---|---|---|---|---|---|
| `syn-inb` | 1,752 | 0.436 | -0.078 [-0.110, -0.048] | -0.068 | +0.141 [0.077, 0.206] | no (gain below +0.03; MRR and recall_frac guardrails fail) |
| `syn-hn` | 1,752 | 0.490 | -0.024 [-0.059, +0.010] | -0.037 | +0.189 [0.128, 0.253] | no (same reasons) |
| **`qtr-hn`** | 2,858 | **0.666** | **+0.152 [0.121, 0.183]** | +0.140 | +0.054 [0.000, 0.109] | **yes, winner** |
| `mix-hn` | 4,610 | 0.657 | +0.143 [0.113, 0.174] | +0.112 | +0.200 [0.139, 0.263] | yes |
| `bge-base` (reference) | none | 0.515 | +0.001 [-0.035, +0.038] | -0.003 | -0.011 [-0.074, +0.053] | never eligible |

How the rule played out: `qtr-hn` and `mix-hn` both passed all four conditions. `mix-hn` is 0.0092
below `qtr-hn`, inside the 0.01 tie band, but `qtr-hn` is both the highest and the simpler of the
two, so the tie rule changed nothing. In hybrid mode `qtr-hn` gains less
(+0.093) because the BM25 half of the fusion is unchanged; dense stays the headline mode.

What the grid supports:
- Fine-tuning on QASPER-train questions helps a lot on QASPER val (+0.15) and a bigger
  off-the-shelf model does not (`bge-base` +0.001): for this task the training data mattered more
  than a larger model.
- The two synthetic-only models learned to retrieve LLM-written questions (+0.14 and +0.19 on
  synthetic val) and got worse on QASPER. The post-hoc analysis below shows why the QASPER loss
  is mostly about the query format, not about "LLM questions being worse".

What the grid does **not** support: "hard negatives help" (the only pair that tests it, `syn-inb`
versus `syn-hn`, has both models losing on QASPER, and `qtr-hn` was never trained without
negatives), and "human-written questions beat LLM-written ones" (confounded with the query
format, see below).

### End-to-end check on val (the no-harm check)
Part 4's answer evaluation (same generator qwen2.5:7b, judge, prompt `rag-v1`, k=5, dense), the 200
baseline questions from 147 papers (`metrics/embedder_answers_val.json`):

| Metric | base | qtr-hn | Diff [95% CI] |
|---|---|---|---|
| `correctness_strict` | 0.445 | 0.510 | +0.065 [0.008, 0.123] |
| `correctness` | 0.455 | 0.533 | +0.078 [0.020, 0.133] |
| abstained | 24.5% | 21.0% | -0.035 [-0.081, 0.011] |
| `token_f1` | 0.210 | 0.213 | +0.002 [-0.020, 0.025] |
| faithfulness (n=142) | 0.810 | 0.838 | +0.028 [-0.043, 0.102] |

All four guardrails passed (unsupported-answer rate 0.151 to 0.126, upper CI of the difference
+0.031 against the 0.05 limit). This is not independent evidence: the 200 questions come from val
QASPER, which selected the winner. The yes/no rows (n=21) are too few to read.

### The test split (opened once, `embedder final`)
Retrieval, dense mode, `metrics/final_test_retrieval.json`:

| Source (queries / papers) | Metric | base | qtr-hn | Diff [95% CI] |
|---|---|---|---|---|
| QASPER (1,284 / 404) | Recall@5 | 0.548 | 0.712 | **+0.164 [0.139, 0.189]** |
| | MRR@10 | 0.356 | 0.503 | +0.147 [0.129, 0.166] |
| | nDCG@10 | 0.383 | 0.532 | +0.149 [0.134, 0.165] |
| | recall_frac@5 | 0.398 | 0.556 | +0.158 [0.137, 0.179] |
| Synthetic (231 / 164) | Recall@5 | 0.623 | 0.714 | +0.091 [0.039, 0.143] |
| | MRR@10 | 0.452 | 0.533 | +0.082 [0.045, 0.119] |
| | nDCG@10 | 0.511 | 0.594 | +0.083 [0.050, 0.118] |

The reference `bge-base`: QASPER Recall@5 +0.011 [-0.016, 0.037], synthetic -0.035 [-0.094, 0.026]:
nothing measurable. The test gain (+0.164) is in line with val (+0.152) and with the 3-seed mean
(about +0.14): there is no sign of selection optimism. The synthetic gain on test (+0.091) has an
interval above zero, which val's lower bound of 0.000 did not show.

**Report-only views** (pre-registered before the test split was opened; QASPER, dense, full index):

| View | base R@5 | qtr-hn R@5 | Diff [95% CI] |
|---|---|---|---|
| normal query (with the title suffix) | 0.548 | 0.712 | +0.164 [0.139, 0.189] |
| `raw_question` (suffix stripped) | 0.155 | 0.160 | +0.006 [-0.009, 0.020] |
| `two_stage` (paper from the full query, passages from the raw question) | 0.713 | 0.788 | +0.075 [0.053, 0.097] |

Stage 1 picks the right paper for 94.9% of questions with `base` and 99.7% with `qtr-hn` (`paper_top1`,
+0.048 [0.035, 0.061]). `bge-base` is flat in the `raw_question` view (-0.003 [-0.019, 0.013]) and
the `two_stage` view (+0.009 [-0.015, 0.033]); it does pick the right paper somewhat more often than
`base` (`paper_top1` 0.981, +0.032 [0.020, 0.045], significant).

How to read this:
- Without the title, a QASPER question like "Which datasets did they use?" does not say which paper
  it is about, so searching the whole index is almost hopeless for every model (R@5 about 0.15).
  The fine-tune did not change that.
- `base` with the same two-stage trick (no training at all) scores 0.713, about the same as
  `qtr-hn` in the normal single-stage setting (0.712). A cheap retrieval design closes the gap
  the fine-tune closes. (That comparison was not separately tested; it is two numbers from the
  same table.)
- Inside the two-stage view `qtr-hn` still gains +0.075. Part of that is the better stage-1 paper
  pick (a wrong paper is a guaranteed miss; up to about 4.7 points of the gap can come from there,
  my reading of the `paper_top1` row); the rest is better passage ranking inside the right paper.
- The `raw_question` view cannot show format learning either way: it sits at a floor (R@5 about
  0.15 for every model). The evidence for format learning is the within-paper suffix analysis on val
  (below) and the two-stage view.
- The only clean measurement of better question-to-passage matching is the val within-paper
  raw-question gain, +0.047 against the headline +0.152: **about a third**. The test two-stage
  +0.075 is an **upper bound** for that part, because it also contains the better paper pick
  (`paper_top1` +0.048). The model partly learned our query format; the rest of the +0.164 is not
  shown to be anything else.

Answers on the test split (200 questions, 162 papers, `metrics/final_test_answers.json`; same
setup as the val check, `qtr-hn` context against `base` context). **This comparison was not in the
protocol**: it was added after selection, is reported only, and no decision uses it.

| Metric | base | qtr-hn | Diff [95% CI] |
|---|---|---|---|
| `correctness_strict` | 0.463 | 0.495 | **+0.033 [-0.021, 0.087]** (not significant) |
| `correctness` | 0.475 | 0.500 | +0.025 [-0.030, 0.080] |
| abstained | 25.0% | 21.5% | -0.035 [-0.084, 0.015] |
| `token_f1` | 0.162 | 0.188 | +0.025 [0.006, 0.046] |
| faithfulness (n=141) | 0.809 | 0.816 | +0.007 [-0.071, 0.087] |

Guardrails: the **unsupported-answer guardrail FAILED**: the point difference is tiny (0.150 to
0.155, +0.005) but its upper CI bound is 0.069, above the 0.05 limit, because 200 questions give a
wide interval. The other three (answer length 1.07x, citation rate unchanged at 1.0, latency p95
0.93x) passed. We report the FAIL as it is: by the rule set in Part 4 a candidate would not pass
this check. It changes no decision only because `base` stays the default regardless (until Part 8).
It does mean that "no harm" is **not established on test**: the data allow the unsupported-answer
rate to have risen by up to +0.069. The honest summary: retrieval clearly improved, the effect on
answer correctness points the same way (+0.065 on val, +0.033 on test) but is far smaller than the
retrieval gain and, on test, not statistically established. Part 4's hit/miss split predicts
roughly +0.08 (the retrieval hit-rate gain of about 0.16 times the 0.697 versus 0.222 correctness
difference between hits and misses); val (+0.065) matched, test (+0.033) came in under it but
within its interval. Either way the answer gain is much smaller than the retrieval gain: a better
top 5 helps only the questions where retrieval was the problem, and the generator and its
abstention behaviour are the rest.

## Post-hoc analysis (val only, written before the test split was opened)

These checks ran after selection, on the val split that had selected the winner, so they are
exploratory and changed nothing. The analyst's full report is `playground/part5_analysis.md`
(git-ignored).

- **Epoch curves (the monitor, within-paper ranking).** For `qtr-hn` the train and val curves rise
  together and are nearly equal at every epoch (val Recall@5 0.533, 0.630, 0.687, 0.700; train 0.523,
  0.630, 0.683, 0.700; train loss 0.180, 0.081, 0.064). No overfitting; if anything it is slightly
  under-trained at 3 epochs. `syn-inb`'s val curve falls from epoch 1 (overfit flag true). The overfit
  flag has a blind spot: it compares the final epoch with the one two epochs earlier
  (`OVERFIT_WINDOW = 2`, epoch 3 against epoch 1, train rising while val falls). For `syn-hn` the val
  MRR dropped from 0.333 to 0.293 during epoch 1 and recovered only to 0.308, which is outside that
  window, so the flag said false.
- **Lexical-overlap terciles.** If the model had learned word matching (which BM25 already does),
  the gain would sit in the questions that share many words with their passage. It does not: the
  gain is +0.149 in the lowest-overlap tercile (where BM25 scores 0.235), +0.222 in the middle,
  +0.086 in the highest (partly a ceiling effect).
- **Where the gain comes from.** 162 questions went from miss to hit and 30 from hit to miss (38%
  of base's misses recovered, 7% of its hits lost). For 52% of the recovered questions base's top-1
  chunk was the Abstract, Introduction or Conclusion: the fine-tune moved results off the generic
  summary chunks toward method and experiment chunks.
- **The query-format finding.** Base already puts the right paper first for 96.4% of QASPER val
  queries, so the headline number is almost entirely a within-paper ranking test. Inside the
  paper (measured on the proxy index), `base` scores 0.532 with the title suffix and 0.696 without
  it: the suffix costs it 0.164.
  `qtr-hn` halves that penalty. On raw questions the gain within the paper is +0.047 [0.022, 0.073],
  about a third of the headline +0.152, and about zero over the whole proxy pool (+0.001).
  All four configs learned some question-to-passage matching (+0.037 to +0.059 within the paper,
  raw questions); the template decides the headline. That is also why `syn-hn` lost on QASPER: it
  never saw the suffix in training.
- **Seeds.** `qtr-hn` retrained with seeds 14 and 15: +0.133 and +0.127 (registered seed 13: +0.145,
  all on a proxy index). Spread 0.019, about 1/7 of the gain, so the gain is trusted. The
  registered model is the best of the three by about 0.01, so its val number is mildly lucky.
- **Learning curve** (nested subsets of QASPER-train): 25% of the data +0.014 [-0.013, 0.039], 50%
  +0.103, 100% about +0.135. Still rising, so more data would likely help. On the raw-question view
  `syn-hn`'s 1,752 synthetic rows match the full QASPER rows (+0.046 vs +0.045): what QASPER-train
  adds is mostly the query template, not better question/passage pairs.

Deviations from the pre-registered protocol (disclosed):
- The seed and learning-curve runs were scored on a **proxy index of 43,990 chunks** (every chunk of
  the 424 val papers plus 20,000 random others), not the 232,670-chunk full index, to save about 20 minutes per
  model. The proxy was checked against the full index: same ordering of the four configs, positive
  gains underestimated by 0.005 to 0.007, per-query hit agreement 99.0% to 99.7%.
- Those runs used **mini-batch size 8** instead of 16 (mini-batch 16 went into swap and then ran
  out of memory under an 8 GiB MPS cap). CachedMNRL gives the same gradients for any mini-batch size,
  but dropout draws differ, so the runs are not bit-comparable with the grid.
- The monitor used **100 queries per set** (grid: 300). Two aborted attempts were discarded.
- The test split was never read during any of this.
- The end-to-end answer comparison on 200 test questions was not in the protocol; it was added
  after selection, is reported only, and no decision uses it.

## Limits (what this does not show)
- The 15-point headline (+0.152 on val, +0.164 on held-out test) depends on the QASPER query
  template; see the report-only views. Quote it with the qualifier.
- Both val and test QASPER queries carry the same title suffix as QASPER-train, so the test split
  is in-distribution for `qtr-hn` in both question wording and format. The test split is not a
  check of generalisation to a different question style (the project owner decided against an
  out-of-domain check such as SciFact).
- End to end, the effect is small and not significant on test; the unsupported-answer guardrail
  failed on interval width. 200 questions is too few to show a +0.03 effect (the interval half-width is
  about 0.055).
- The negatives audit was labelled by Claude, on 40 items. 26% of rows use a deeper-rank fallback
  negative (easier). Negatives were mined once with the base model and never refreshed.
- One base model, one hyperparameter setting, three seeds for one config only. MPS runs are not
  bit-exact.
- The faithfulness judge behind the unsupported-answer guardrail is still not hand-audited (Part 4).
- The synthetic training questions were not LLM-judged for quality (Part 3 estimated about 20% flawed).

## Future work
The project owner decided Part 5 is finished as it is (no second round). These are directions, not promises:
1. **Query-format dependence.** Train with and without the `(paper: "<title>")` suffix (or with
   randomly dropped suffixes) so the model relies on it less, and evaluate on raw questions and
   two-stage views as first-class numbers, not report-only ones. A serving design with a paper-then-passage
   two-stage search is also a cheap alternative (`base` two-stage already reaches 0.713).
2. **More training data.** The learning curve was unsaturated (25% +0.014, 50% +0.103, 100% +0.135).
   More QASPER-style human questions, or better-filtered synthetic ones in the QASPER format, are the
   obvious lever.
3. **The answer side.** The oracle-versus-retrieved gap (Part 4) and the small end-to-end effect
   say the remaining loss is generation and abstention (the generator abstains on about a fifth of
   questions even with a better top 5), not retrieval. That is a Part 4 style problem (prompt,
   generator, abstention policy), not a bigger embedder.

Rule for any new round: it needs a **new pre-registered protocol** and a fresh evaluation. The
test split has been opened (once, and `embedder final` records any reopening), so it must never be
used to tune against again; new model selection needs data the earlier decisions did not touch,
for instance a new held-out set built the way Part 3 builds them.

## Design decisions and rejected alternatives

| Decision | Why | Rejected |
|---|---|---|
| Grid varies data and negatives only; hyperparameters fixed | Each comparison answers one question; 4 runs on a laptop | A hyperparameter search (more runs, more ways to fool yourself) |
| `CachedMultipleNegativesRankingLoss`, batch 32, scale 50 | Same gradients as a big batch with bounded memory; scale 50 = temperature 0.02 | Plain MNRL (memory), contrastive triplet losses |
| Hard negatives mined once, with the base model, five rejection rules | Cheap and auditable; removes positives, neighbours, evidence overlap, answer-containing chunks and near-duplicates of the positive's score | Re-mining each epoch (ANCE-style), random negatives only |
| Pre-registered ship rule with a margin (+0.03), CI lower bound > 0 and guardrails | A gain must be real and not trade away another source | "Pick the best number on val" |
| Winner chosen on val; test opened once; `--reopen` is recorded | Test stays an honest estimate | Tuning on test, silently rerunning it |
| `bge-base` as a reference row, never eligible | Answers "would a bigger model do it?" without letting it win | Leaving the question open, or letting it compete |
| Train on QASPER-train (outside our corpus), with a train-only mini corpus | Human-written questions; the served index never sees these chunks | Only synthetic data (loses on QASPER, shown above) |
| Report-only query-format views registered before opening test | Honest about what the headline number measures without becoming a post-hoc fishing trip | Adding them after seeing test, or not measuring it |
| Model stays a candidate (`candidate` alias), `base` the default | The serving default changes only after the CI gate in Part 8 | Switching the default now |
| End-to-end check framed as no-harm | n=200 cannot show a small effect (CI half-width about 0.055; the protocol estimated about 0.07) | Treating it as a significance gate |

## Concepts used in this part
Each has a section in [concepts.md](../concepts.md#11-fine-tuning-the-retriever):
contrastive loss and InfoNCE, temperature/scale (11.1); in-batch vs hard negatives and false
negatives (11.2); GradCache (11.3); leakage control for training data (11.4); query-format
shortcut learning (11.5); pre-registration, the ship rule and the paired paper-level bootstrap
(11.6); the index manifest guard (12.4) and model registry aliases (12.5).

Three short explanations you need in your head:
- **The loss.** For each query the model scores every chunk in the batch (the other queries'
  positives and the hard negatives) with `scale x cosine` and applies a softmax: the loss is
  `-log P(my positive)`. A scale of 50 means a cosine gap of 0.06 is worth 3 logits. The gradient
  on each cosine is `scale x (p - y)` (y is 1 for the positive, 0 for negatives). With made-up
  cosines (positive 0.80, negatives 0.74, 0.72, 0.70) the loss is 0.49 at scale 20 and 0.07 at
  scale 50. A higher scale sharpens the softmax, so of the push away from the negatives a larger
  share goes to the hardest one (67% at scale 50 against 47% at scale 20 here), and a query whose
  positive is already ahead contributes little: at scale 50 this query's loss is already 0.07, so it
  is barely pushed at all. `playground/part5_try_it.py infonce` prints the numbers.
- **Why hard negatives are risky.** The chunk most similar to a question is often also a correct
  answer that the labels missed (a false negative). Training pushes it away. The five rules plus
  the 0.95 x positive-score margin are there to avoid that; the audit found 3 in 40 anyway.
- **Why the test numbers are trustworthy but the headline needs a caveat.** Nothing on test was
  used to choose anything (the winner was fixed on val, hyperparameters never tuned), so the
  +0.164 is an unbiased estimate of the gain on QASPER-format questions. What it measures is
  the part the views separate.

## How to explain it in an interview

**30-second pitch.** "I fine-tuned the embedding model of a paper-QA RAG system. I trained four
variants of bge-small contrastively on synthetic and human QASPER questions, with mined hard
negatives, and chose between them with a rule I wrote before running anything: a minimum gain,
a confidence interval that excludes zero, and guardrails. The winner, trained on 2,858 human
question rows, raised Recall@5 on 1,284 held-out QASPER questions from 0.55 to 0.71, +0.164 with
an interval of 0.14 to 0.19, and a larger off-the-shelf model gave nothing. But I also checked what
the number measures. On val, about a third of the gain is better question-to-passage matching
within the paper; the model also partly learned our query format, and the rest of the gain is not
shown to be anything else (a simple two-stage search with no training reaches the same level).
End to end, answer correctness rose by only 3 points on test and that was not
significant, so by plan the original retriever stays the default until an evaluation gate decides
(Part 8)."

**Interview-ready line.** "+15 points on our QASPER eval on val, +16 on the held-out test; on val
about a third of that is shown to be better question-to-passage matching; the model also partly
learned our query format, and the rest is not shown to be anything else."

**Likely questions.**
- *Why contrastive learning, and what is the loss?* The model must tell which chunk in a batch
  answers a question. In-batch negatives are free: with batch 32 and one mined hard negative per
  row, each query sees 31 other positives plus 32 mined negatives, 63 negatives in all (31 without
  hard negatives). The loss is cross-entropy over `scale x cosine` scores.
- *What is temperature and why 50?* The scale is 1/temperature. A higher scale sharpens the
  softmax so the loss concentrates on the hardest negatives. 50 (temperature 0.02) is a low
  temperature of the kind commonly used for contrastive retrieval training (the
  sentence-transformers default scale is 20). I fixed it and did not tune it, so I cannot say it
  is optimal.
- *How did you avoid false negatives?* Five ordered rules (not a positive; not within one chunk of
  a positive; evidence coverage under 0.3; does not contain a short gold answer; score under 0.95
  of the positive's), a fallback that is counted, and a blind audit: 3 of 40 negatives (7.5%)
  actually answered the query. The labeller was Claude, not a person, so it is a sanity check.
- *Why did the synthetic-only models lose on QASPER?* They learned to retrieve LLM-style questions
  (+0.14 to +0.19 on synthetic) but never saw the `(paper: "title")` suffix every QASPER query
  carries. On raw questions inside the paper they gained like the others (+0.04 to +0.05), so it is
  mostly a format effect, not "human beats LLM questions", and I would not claim the latter.
- *Is the gain real?* On the held-out test split, yes, for QASPER-format queries: +0.164 [0.139,
  0.189], the winner was fixed on val, and three seeds agree (+0.13 to +0.145 on a proxy). It is
  not real as "retrieval of any question is 15 points better": strip the suffix and the whole-index
  gain is +0.006 [-0.009, 0.020] (a view at a floor, so it shows little either way), and the only
  clean question-to-passage measurement on val is about a third of the headline.
- *Did it improve the final answers?* Not demonstrably. Strict correctness 0.463 to 0.495,
  +0.033 [-0.021, 0.087]. The unsupported-answer guardrail failed because its interval upper bound
  was 0.069 (point difference +0.005); 200 questions are too few. Val had shown +0.065 [0.008, 0.123],
  which did not repeat on test.
- *Why not ship it?* The decision to switch the default belongs to Part 8's evaluation gate, and
  the end-to-end evidence is not strong yet. It is registered as a candidate.
- *What would you do next?* Train with and without the title suffix, add more QASPER-style data
  (the learning curve was still rising), and work on the answer side (abstention and prompts),
  all under a new pre-registered protocol and a fresh held-out set.
- *What was the seed effect?* Three seeds: +0.127 to +0.145, spread 0.019, about 1/7 of the gain.
  The registered model is the best of the three, so its val number is slightly optimistic.

**Process lessons.** Decide what counts as a win before you see the data. Keep a reference model
that cannot win. Open the test split once and report whatever it says, including the failed
guardrail and the non-significant end-to-end result. Look inside the headline number (query-format
views) before you quote it.

## Go deeper: read, then try it

### Read
- Contrastive loss and temperature: Lilian Weng,
  [Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/);
  [Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) (where InfoNCE comes from);
  [Understanding the Behaviour of Contrastive Loss](https://arxiv.org/abs/2012.09740) (what
  temperature does to hard negatives); Wikipedia, [Softmax function](https://en.wikipedia.org/wiki/Softmax_function)
  (temperature).
- Retrieval training: [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906) (in-batch
  negatives); [ANCE](https://arxiv.org/abs/2007.00808) (mining hard negatives with the model
  itself); [RocketQA](https://arxiv.org/abs/2010.08191) (false negatives are a real problem);
  [NV-Retriever](https://arxiv.org/abs/2407.15831) (positive-aware negative mining, the idea behind our
  0.95 x positive score rule).
- Memory: [Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup](https://arxiv.org/abs/2101.06983)
  (GradCache, the idea behind the cached loss).
- Practice: Hugging Face,
  [Training and Finetuning Embedding Models with Sentence Transformers](https://huggingface.co/blog/train-sentence-transformers);
  sentence-transformers [losses](https://sbert.net/docs/package_reference/sentence_transformer/losses.html),
  [samplers](https://sbert.net/docs/package_reference/sentence_transformer/sampler.html) (`NO_DUPLICATES`)
  and [dataset overview](https://www.sbert.net/docs/sentence_transformer/dataset_overview.html)
  (`mine_hard_negatives`).
- Shortcuts: [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780).
- Statistics: Anthropic, [A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals).
- MLflow: [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/) (aliases).

### Book
Alammar and Grootendorst, *Hands-On Large Language Models*, ch. 10 (creating text embedding models:
contrastive learning, MNRL, hard negatives) and ch. 11 (fine-tuning representation models).

### Try it
The script is [`playground/part5_try_it.py`](../../playground/part5_try_it.py) (git-ignored; if it
is missing, the three exercises below are short enough to rewrite). Run from the repo root.

1. **The loss (5 min, numpy only).** `uv run python playground/part5_try_it.py infonce`. First
   predict how the loss moves from scale 1 to 100. Then look at the false-negative lines: the model
   is pushed away from a chunk that also answers the question. Change the false negative's
   cosine to 0.60 and see how the push-away changes. Why does a high scale make false negatives
   more damaging?
2. **Who won and who lost (10 min).** `uv run python playground/part5_try_it.py transitions` reads
   the val rankings of `base` and `qtr-hn` (written by the eval stages; rerun
   `paperpilot eval retrieval --retriever qtr-hn` if they are missing). Check 162 / 30 miss-to-hit / hit-to-miss, reproduce +0.152 with the paper-level
   interval, and compare it with the per-query bootstrap that ignores papers: which interval is
   narrower, and why is it the wrong one? Read the six printed questions.
3. **See the query-format effect yourself (15 min, needs `--extra ml`).**
   `uv run --extra ml python playground/part5_try_it.py format --n 150` ranks each question's own
   paper's chunks with and without the `(paper: "<title>")` suffix, for `base` and `qtr-hn`.
   Expected from the analysis: `base` loses a lot when the suffix is added, `qtr-hn` loses less.
   With 150 questions the noise is about +-0.08, so raise `--n` for a sharper answer.
4. **Write the ship rule (20 min, thinking).** Open `metrics/embedder_selection.json`, take the
   numbers for `syn-hn` and `mix-hn` and apply the rule by hand, including the tie band. Then change
   the rule (say, require the synthetic guardrail at -0.01). Which configs stay eligible? Why is it
   important that the rule was committed before the runs?
