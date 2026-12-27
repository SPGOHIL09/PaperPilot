# Part 5: Fine-tuning the retriever (embedding model)

**Goal:** make the dense retriever better at finding the chunk that answers a question, by
fine-tuning `BAAI/bge-small-en-v1.5` on question-to-passage pairs, and find out whether it
actually helps. Part 4 showed retrieval is the lever: strict correctness is 0.697 when a gold chunk
is in the top 5 and 0.222 when it is not (oracle gap +0.180 [0.111, 0.246]).

This file is being written in two steps. The **Protocol (pre-registered)** section below was
committed before any config of the grid was trained or evaluated. It states decisions, not results.
The rest of the part doc (results, concepts, design alternatives, interview notes, "Go deeper") is
added after the grid runs.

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
  and no row without a negative. `too_similar` accounts for most rejections (189,632 candidate
  rejections), so most top-100 candidates score above 0.95 x the positive: the margin is strict.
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
  compares the last two epochs' MRR@10)?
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

*Results, concepts, and interview notes are added after the grid runs.*
