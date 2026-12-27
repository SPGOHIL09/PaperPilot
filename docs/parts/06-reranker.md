# Part 6: Reranking the retrieved passages (cross-encoder)

> Status: protocol only. This section is committed before any reranker or candidate file touches
> the val split. Results, concepts, design decisions, interview notes and "Go deeper" are added
> after the runs.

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

## Results, concepts, design decisions, interview notes, Go deeper

To be written after the runs.
