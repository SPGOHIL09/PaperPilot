# Part 3: Evaluation dataset

**Goal:** build the test that every later part is judged by: a set of questions, each labelled with
the chunks that answer it, split so no paper is in two splits, plus the metrics and a first
baseline for the Part 2 retriever.

**Output:**
- `data/eval/{train,val,test}.jsonl`, one question per line:
  ```json
  {"query_id": "synth:dd31ace16ccd",
   "query": "What is the total number of tokens in the WebText dataset after tokenization?",
   "positive_chunk_ids": ["2001.08361#0022"],
   "answer": "2.29e10", "source": "synthetic", "paper_id": "2001.08361",
   "evidence": ["We then apply the reversible tokenizer described in [RWC+19], which yields ..."]}
  ```
- `metrics/qasper_download.json`, `eval_qasper.json`, `eval_synth.json`, `eval_dataset.json`,
  `eval_retrieval.json`: what was kept, dropped and measured
- `data/eval/llm_cache/`: every LLM answer, tracked by DVC (so nobody has to call an LLM again)
- Commands: `paperpilot eval qasper-download | qasper | synth-export | import-responses | synth |
  label | retrieval | show | audit`

**The numbers:** 4,205 questions. Train 1,637 (all synthetic), val 1,053 (868 human-written from
QASPER + 185 synthetic), test 1,515 (1,284 + 231). Baseline on val, human-written questions,
Recall@5: **dense 0.514, hybrid 0.472, BM25 0.384**. That is the number Part 5 has to beat.

## How it works

```mermaid
flowchart LR
    Q[("QASPER<br/>dev and test")] --> A["1. qasper.py<br/>human questions"]
    P[("papers.jsonl")] --> B["2. passages.py, synth.py<br/>an LLM writes one question per passage"]
    B --> F["filters.py, judge.py<br/>rule filters, then an LLM judge"]
    A --> L["3. align.py<br/>evidence text to chunk ids"]
    F --> L
    C[("chunks.jsonl")] --> L
    L --> D[("train, val, test .jsonl")]
    D --> R["4. metrics.py<br/>Recall@5, MRR, nDCG with CIs"]
    I[("Qdrant and BM25")] --> R
```

1. **QASPER** ([qasper.py](../../src/paperpilot/evaluation/qasper.py)). Download the human-written
   questions, keep those about papers we ingested, remember the *evidence text* each annotator
   marked. DVC stages `qasper_download`, `eval_qasper`.
2. **Synthetic questions** ([passages.py](../../src/paperpilot/evaluation/passages.py),
   [synth.py](../../src/paperpilot/evaluation/synth.py), [filters.py](../../src/paperpilot/evaluation/filters.py),
   [judge.py](../../src/paperpilot/evaluation/judge.py)). Pick good passages, have an LLM write one
   question per passage, filter out bad questions. DVC stage `eval_synth`.
3. **Label** ([align.py](../../src/paperpilot/evaluation/align.py),
   [splits.py](../../src/paperpilot/evaluation/splits.py)). Turn each question's evidence text into
   chunk ids and write the three split files. DVC stage `eval_label`.
4. **Score** ([metrics.py](../../src/paperpilot/evaluation/metrics.py)). Run every search mode on
   the val questions and compute Recall@5, MRR@10, nDCG@10 with confidence intervals. DVC stage
   `eval_retrieval`.

All of it is orchestrated by [pipeline.py](../../src/paperpilot/evaluation/pipeline.py) and the
`paperpilot eval ...` commands. Run the stages with `uv run dvc repro` (the LLM answers come from
the cache, so no LLM is called), then:

```bash
uv run paperpilot eval show --split val --n 5
uv run paperpilot eval retrieval --split val --mode all
```

Part 3 also changed Part 1: `ingest` now reads `data/external/qasper/paper_ids.txt` and fetches
those 697 QASPER papers too (694 were written). The corpus grew from ~2,000 to **2,691 papers and
232,670 chunks**, so Part 2's own numbers (208,970 chunks) are from the smaller corpus.

## Code walkthrough: follow questions through the pipeline

### Who calls whom

```
paperpilot eval qasper                       (cli.py)
└── pipeline.py  run_qasper()
    └── for each QASPER paper we ingested: qasper.py  qasper_questions()

paperpilot eval synth-export / import-responses / synth
└── pipeline.py  run_synth_export()   requests not cached yet -> batches/synth_requests.jsonl
                                      (Colab notebook answers them -> responses.jsonl)
    run_import()          responses.jsonl -> data/eval/llm_cache/synth.jsonl
    run_synth()
    ├── plan_passages()   passages.py  select_passages() per non-QASPER paper
    ├── build_candidates()   cached answer -> synth.parse_response() -> rule filters -> dedup
    └── judge_candidates()   val/test only: judge.build_judge_request() -> parse_standalone()

paperpilot eval label
└── pipeline.py  run_label()
    ├── align.py  match_evidence()      evidence text -> chunk ids (word 5-grams)
    ├── splits.py check_disjoint()      fails if a paper is in two splits
    └── writes train/val/test.jsonl, metrics/eval_dataset.json, an MLflow run

paperpilot eval retrieval
└── pipeline.py  run_retrieval()
    ├── check_chunks_digest(), check_positives_indexed(), check_positives_text()   guardrails
    ├── Retriever.search(query, k=10, mode)  (Part 2) for every question and mode
    └── score_query() -> aggregate() -> metrics.bootstrap_ci()  per source, 95% CI by paper
```

### Step 1: a human question becomes a `Question`
QASPER (Dasigi et al., 2021) has questions written by NLP researchers who read only a paper's
**title and abstract**, then answered by other annotators who read the full text and marked the
sentences that support the answer. A real val row:

```
query:    which multilingual approaches do they compare with?
          (paper: "Cross-lingual Pre-training Based Transfer for Zero-shot Neural Machine Translation")
evidence: ["We compare our approaches with related approaches of pivoting, multilingual NMT (MNMT)
           BIBREF19, ...", "The results show that our approaches consistently outperform ..."]
```

`qasper_questions()` does four things:
1. Drops questions nobody could answer (`unanswerable`: 59 in dev), questions whose only evidence is
   a figure or table caption (`FLOAT SELECTED`, 34), and questions without evidence (18). Our chunks
   hold body text only.
2. Takes the **union of the evidence over annotators** (their highlighted sentences, or the whole
   paragraph when nothing was highlighted).
3. Appends the paper's title to the question: `question (paper: "title")`. "Which multilingual
   approaches do they compare with?" means nothing in a corpus of 2,691 papers.
4. Maps QASPER's `dev` split to our `val` and `test` to `test`. QASPER's `train` split is left out
   (more on that in the design table).

### Step 2: a passage becomes a synthetic question
1. **Pick passages** (`select_passages`). A passage is one or more paragraphs of a section merged to
   120-350 words, taken from `papers.jsonl`, *not* from our chunks, so the questions don't depend
   on how Part 2 chunks. Boilerplate sections (references, checklists, ethics), debris (tables,
   LaTeX, mostly numbers), a second abstract passage, and neighbours of an already-picked passage are
   skipped. Each paper gets 5 (train), 3 (val) or 4 (test) passages, picked with a random generator
   seeded by `sha256(seed:paper_id)`, so adding papers never changes another paper's picks.
2. **Ask the generator** (Qwen2.5-14B-Instruct, AWQ 4-bit). The prompt asks for one search question
   in JSON `{question, answer, evidence}` where `evidence` is one sentence copied verbatim, or
   `{"skip": true}` when the passage has no clear fact. 2,099 of 9,026 passages were skipped.
3. **Parse** the reply (`extract_json_object`). A fix for LaTeX like `\operatorname` (an invalid
   JSON escape) cut the unparseable replies from 186 to 6.
4. **Rule filters**, in this order (counts from `metrics/eval_synth.json`):

   | Filter | Rejects | Why |
   |---|---|---|
   | evidence shorter than 6 words | 43 | a short sentence ("the model") matches many chunks |
   | evidence not in the passage | 27 | the LLM invented the quote |
   | deictic ("this paper", "the authors") | 308 | the searcher never sees the passage |
   | not 8 to 30 words | 8 | |
   | lexical overlap with the passage > 0.7 | **4,370** | copied wording flatters BM25 |
   | near-duplicate in the same paper | 3 | Jaccard of content words >= 0.7 |

   Of 6,921 generated questions, 2,162 survived.
5. **The judge** (val and test only). See the next section; it kept 416 of 519.

A surviving question, with its evidence, is a `Question`; step 3 turns the evidence into chunk ids.

### The judge, and how we measured it
Why judge at all? A synthetic question like "What does the concrete artifact contain?" is useless
to a searcher: it points at something only the passage names. If such questions sit in the *test*
set, no retriever can answer them and the scores are noise. So val and test questions go through
an LLM judge (Llama 3.1 8B, a different model family than the generator, run locally with Ollama).
Train questions only pass the rule filters.

The first judge was easy to build and **wrong**. The story is the interesting part:

| Step | What happened |
|---|---|
| judge-v1: one prompt, "is it answerable and standalone?" | Accepted **516 of 519** questions. A 6-question control of deliberately bad questions showed it *could* reject, so it was not broken, just lenient. |
| Audit of 50 questions (labelled by Claude as a second model, not by a human) | About **80% precision**. The failures were questions about things the passage never names: "the concrete artifact", "the CUDA operator". |
| Stricter single prompt | Over-rejected good questions. |
| Separate prompts, tuned on the audit set | Looked great (95% on the tuning set), then a **fresh** set of 50 new questions gave 81%. We had overfit the prompt to the 50 items we were looking at. |
| judge-v4 (final) | One call that sees **only the question**, like a searcher. The model fills in two fields, `name` (the named method/model/dataset) and `kind` ("general" or "detail"). **Code** decides. The "is it answerable" call was dropped: on the fresh set it rejected 5 clearly answerable questions and caught no bad one, and the verbatim-evidence filter already covers it. |
| Bigger judge | With the v4 prompt, Gemma 3 12B did not beat Llama 3.1 8B on the fresh set (precision 0.78 vs 0.84, about 3 questions apart: within noise). The 81% above is the earlier two-prompt judge on the same set. |

The deciding code is `parse_standalone` in [judge.py](../../src/paperpilot/evaluation/judge.py):
a deictic question never passes; a question passes if the extracted name really appears in the
question *with a capital letter or digit* (so "the encoder" is not a name, and a model that
"capitalizes" `differential privacy learning` into a pseudo-name is not fooled, because we check
the question's own text); otherwise it passes only if `kind` is "general".

**Final measurement**, on a blind 50-question sample drawn once and never used for tuning: of the
questions the judge kept, **79.5% were good (35 of 44; 95% CI 0.65-0.89)**. With no judge at all, the
same sample was 74% good (37 of 50). The judge rejected 6 of the 50: 4 bad and 2 good, so it
caught 4 of the 13 bad questions. The two numbers come from the same 50 questions (paired, not
independent), and with 50 questions we cannot claim more than "somewhat cleaner". Expect roughly one in five synthetic val/test
questions to be flawed. That is the main reason QASPER is the headline.

### Step 3: evidence text becomes chunk ids
The label is stored as **text** (`evidence`), and `run_label()` maps it to chunk ids. Why not store
chunk ids from the start? Chunk ids are positions (`paper#0024`), so re-chunking renumbers
them (Part 2's design table says exactly this). Because the evidence text survives, re-chunking
only means rerunning `eval_label`.

The mapping is not a string search, because QASPER's text and ours differ (`BIBREF19` vs `[19]`,
LaTeX, punctuation). `align.py`:
1. **Normalizes** both sides to lowercase words: drops `BIBREF3`-style placeholders, LaTeX commands
   and punctuation.
2. **Counts word 5-grams.** A 12-word evidence sentence has 8 five-grams. If 6 of them occur in a
   chunk, coverage is 6/8 = 0.75.
3. A chunk is a **positive** when coverage >= 0.6 (`label_min_coverage`). A sentence in the 50-token
   overlap of two chunks gives both.
4. If no chunk reaches 0.6 (e.g. a paragraph cut in half by the chunker: each half has coverage
   ~0.5), every chunk with coverage >= 0.3 (`label_fallback_coverage`) counts.
5. Evidence under 5 words must appear as an exact sequence (no 5-grams exist); evidence matching
   more than 3 chunks says nothing about *where* the answer is, so it is dropped as ambiguous.
6. Questions whose evidence matches nothing are dropped and counted: 2.0% of QASPER, 0.3% of the
   synthetic questions (`unmapped_rate`).

Only chunks of the question's own paper are considered. Then `check_disjoint` fails the stage if a
paper ended up in two splits (`papers_in_two_splits: 0` in the metrics).

### How papers get their split
`assign_split(paper_id, seed, ratios)` hashes `sha256("13:<paper_id>")` into a number in [0, 1) and
picks train / val / test by the 0.7 / 0.15 / 0.15 edges. The split depends on the paper id alone, so
it never changes when papers are added (a shuffle of the whole list would reshuffle everything).
QASPER papers are the exception: they go to val (QASPER dev) or test (QASPER test) by QASPER's own
split and get **no** synthetic questions, so the two sources never share a paper.

### Step 4: scoring retrieval
`run_retrieval()` loads the Part 2 retriever and, for every val question and each mode (dense,
BM25, hybrid), takes the top 10 chunks and scores them with `score_query()`:

| Metric (per question) | Meaning |
|---|---|
| `recall@5` (**hit rate**, the headline) | 1 if *any* positive is in the top 5 |
| `recall_frac@5` | the *share* of the positives that are in the top 5 |
| `mrr@10` | 1 / rank of the first positive, 0 if not in the top 10 |
| `ndcg@10` | credit for every positive found, smaller the lower it is ranked |

`aggregate()` averages them per source (QASPER, synthetic) and over all, with a **95% bootstrap
confidence interval that resamples whole papers**. Before scoring it runs three guardrails:
the chunks file the labels were made from must be the one the index was built from (`chunks_digest`),
every positive chunk id must exist in the index, and the indexed text of the positives must
contain the evidence (coverage ≥ 0.3; the stage fails if more than 1% of queries don't). Labels and index from different chunkers fail loudly instead of scoring
silently wrong.

### Each file's one job

| File | Its one job |
|---|---|
| [schema.py](../../src/paperpilot/evaluation/schema.py) | `Question` (evidence as text) and `EvalQuery` (positives as chunk ids, the contract with Parts 4-5) |
| [qasper.py](../../src/paperpilot/evaluation/qasper.py) | Downloads QASPER; turns annotated answers into questions |
| [passages.py](../../src/paperpilot/evaluation/passages.py) | Chooses good passages to write questions about |
| [synth.py](../../src/paperpilot/evaluation/synth.py) | The generator prompt, request building, JSON parsing |
| [filters.py](../../src/paperpilot/evaluation/filters.py) | Deictic check, lexical overlap, evidence-in-passage, near-duplicates |
| [judge.py](../../src/paperpilot/evaluation/judge.py) | The standalone judge: prompt and the parser that decides |
| [llm.py](../../src/paperpilot/evaluation/llm.py) | Request keys, the JSONL cache, the LiteLLM client, export/import of Colab batches |
| [align.py](../../src/paperpilot/evaluation/align.py) | Evidence text to chunk ids |
| [splits.py](../../src/paperpilot/evaluation/splits.py) | The hash split and the no-overlap check |
| [metrics.py](../../src/paperpilot/evaluation/metrics.py) | Hit/recall, MRR, nDCG, bootstrap and paired-bootstrap CIs |
| [pipeline.py](../../src/paperpilot/evaluation/pipeline.py) | The boss: stages, metrics files, MLflow runs, hand audit |
| [notebooks/colab_generate.ipynb](../../notebooks/colab_generate.ipynb) | Answers an exported batch with vLLM on a free Colab T4 |

## Concepts

The big-picture explanations are in the concept guide, section 10:
[building an evaluation set](../concepts.md#101-building-a-retrieval-evaluation-set),
[retrieval metrics](../concepts.md#102-retrieval-metrics-hit-rate-mrr-and-ndcg),
[bootstrap confidence intervals](../concepts.md#103-confidence-intervals-the-bootstrap-grouped-by-paper),
[LLM-generated test data and LLM-as-judge](../concepts.md#104-llm-generated-test-data-and-llm-as-judge)
and [data leakage](../concepts.md#105-data-leakage-split-by-document). This section covers what's
specific to how we built them.

### Two sources, because each is wrong in a different way
- **QASPER** is human-written and the realistic test, but small, and only about NLP papers. Its
  questions were written from the title and abstract alone, so they rarely reuse the body text's
  wording ("what are the pivot-based baselines?").
- **Synthetic** questions are cheap, plentiful (they are the training set for Part 5) and target
  any paper, but an LLM writes them *while reading the passage*, so they borrow its words.
  "What is the total number of tokens in the WebText dataset after tokenization?" shares
  "tokens" and "tokenization" with its evidence.

The baseline shows the effect: on synthetic questions BM25 is the best retriever (0.800), on QASPER
it is the worst (0.384). So we report the two sources **separately** and treat QASPER as the
headline. The `all` rows depend on the 82% / 18% mix of the two sources, so they would change if the mix changed, not only if retrieval improved.

### Taming the lexical bias
The generator was told "do not copy any 3-word phrase", and copied anyway: the median overlap of
a question with its passage was 0.77. A rule in a prompt is a request, not a guarantee, so the
rule is enforced in code (`lexical_overlap` <= `synth_max_overlap`). The threshold was set from a
pilot: at 0.5 only 3 of 108 questions survived, at 0.7 enough do. The kept questions still overlap
with their positives more than QASPER does (median 0.60-0.63 vs 0.50), so the bias is reduced, not
removed. 4,370 of the 6,921 generated questions were dropped for this, which is why the synthetic
set (2,053 queries) is much smaller than planned.

### Hit rate versus fraction of positives
A QASPER question often has several evidence sentences, in several chunks (QASPER val: 1.65 positives
per question on average; 44% have more than one). "Did we find *a* chunk that answers it?" (hit rate,
`recall@5`) and "what share of the answer chunks did we find?" (`recall_frac@5`) differ: dense on
QASPER has 0.514 and 0.410. We headline the hit rate because for RAG one good chunk in the top 5 is
what the LLM needs. We call it "Recall@5", as the README does; strictly it is the hit rate (or
"success@5"), and it equals recall only when a question has a single positive.

### Why bootstrap by paper
Questions about the same paper are not independent: they share a corpus, a vocabulary and a
difficulty (a paper parsed from a PDF with garbled text makes all its questions hard). Treating 868
QASPER questions as 868 independent coin flips gives a 95% interval of about +-0.033 around 0.514.
Resampling the 273 *papers* gives [0.474, 0.549], about +-0.038: wider, and honest.
`paired_bootstrap_diff` compares two systems on the same questions and papers (it is tested but not
yet wired into a command; Part 4 / Part 5 will use it).

### LLM calls are cached, keyed, and happen offline
Generation needs ~9,000 calls to a 14B model, which a laptop cannot do in reasonable time and a hosted
free tier would rate-limit. So: `eval synth-export` writes the requests not yet cached to a file,
the Colab notebook answers them with **vLLM** batching on a free T4 GPU, and `eval import-responses`
loads the answers into a JSONL cache. Each request has a stable key: `sha256(kind, model,
prompt version, item id)`. For the generator the item id is the passage id + a hash of the passage
text; for the judge it is the query_id + a hash of the question text (`<query_id>:<hash>:standalone`).
Change the prompt version or the model and the key changes, so old answers are never silently
reused; change a passage (or a question) and only that one is asked again.
The judge itself is not run on Colab any more: it is small enough to run locally with Ollama
(`eval synth --live` calls it for the questions not yet judged). `metrics/eval_import_judge.json`
is left over from the judge-v1 Colab import; the judge-v4 answers came from live calls.
`eval synth` reads **only** the cache (it fails if more than 0.5% of answers are missing), so
`dvc repro` is deterministic and needs no GPU or API key. The cache directory is a DVC *dependency*
of `eval_synth` (tracked with `dvc add data/eval/llm_cache`): LLM answers are treated as input
data, not as something the pipeline regenerates.

**Rebuild / rerun the judge.** After changing the judge prompt version (or on a new machine
without the cache):
```bash
ollama pull llama3.1:8b
uv run paperpilot eval synth --live   # calls the judge for every uncached val/test question
uv run dvc add data/eval/llm_cache    # the new answers are pipeline input: version them
uv run dvc repro                      # eval_synth, eval_label, eval_retrieval from the cache
```

### The test set is a model's input too
The index holds *every* paper's chunks, including val and test papers, because that is what a
deployed retriever sees. Leakage is about what the model *trains* on: Part 5 may use `train.jsonl`
only. Any tuning (a threshold, a prompt, a fusion weight) uses val; test is for the final
numbers (Part 4).

## Design decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| Labels stored as evidence text, mapped to chunks in a separate stage | Re-chunking only reruns `eval_label` (no new LLM calls) | The 5-gram match is approximate (2% of QASPER questions unmapped) |
| Word 5-gram coverage, not exact substring or embedding similarity | Survives `BIBREF` / LaTeX / punctuation differences; needs no model | Short evidence needs exact match; long split paragraphs fall back to 0.3 |
| QASPER dev to val, test to test; train left out | A clean story: train on synthetic, measure on human-written questions | Throws away ~2.6k human questions that could train (revisit in Part 5) |
| Title appended to QASPER questions | Many are meaningless without the paper ("do they use English?") | Easier than a real user's question; also a hint to a retriever that indexes titles |
| Synthetic questions from passages, not chunks | Questions don't depend on the chunker | Evidence must be re-aligned to chunks afterwards |
| LLM generates offline on Colab, cached in DVC | Free, 14B quality, reproducible; laptop and CI never need a GPU | A manual export/run/import loop; a notebook to maintain |
| Generator (Qwen) and judge (Llama) from different families | An LLM tends to prefer its own writing ("self-enhancement bias") | Two models to run |
| Judge sees the question only; code decides | A small model can't reliably make a multi-field judgment; it can extract facts | Rule is crude: a capitalized name counts even if it is generic (even the question's capitalized first word would pass if the model returned it) |
| Judge only on val/test | Test noise hurts most; train is just training signal | Train questions are probably ~20% flawed too (not measured) |
| Hit rate as the headline | One good chunk in the top 5 is what the LLM needs | More forgiving than the fraction of positives, which we also report |
| Bootstrap resampling papers | Questions about a paper are correlated | Wider intervals; needs the paper id with every score |
| Fail loudly on stale labels (`chunks_digest`, positives in index) | Positional chunk ids make mismatches silent | A few seconds of checks per run |
| Baseline on val; test untouched | Part 4 owns the official test run; no peeking | Val is also what we tune on, so val numbers will creep up |

## Results

From `metrics/eval_dataset.json`, `eval_synth.json`, `eval_retrieval.json`.

### The dataset

| Split | Queries | Papers | QASPER | Synthetic | Avg positives | Multi-positive |
|---|---|---|---|---|---|---|
| train | 1,637 | 981 | 0 | 1,637 | 1.07 | 7% |
| val | 1,053 | 424 | 868 | 185 | 1.56 | 39% |
| test | 1,515 | 568 | 1,284 | 231 | 1.80 | 48% |

Questions that disappear on the way (synthetic): 9,026 passages, 2,099 skipped by the generator,
6 unparseable, 4,759 rejected by the filters, 2,162 passed; the judge removed 103 of the 519
val/test candidates; 6 train questions had no chunk to map to.

### The baseline: val split, 95% paper-level bootstrap CI

QASPER (868 questions, 273 papers):

| Mode | Recall@5 (hit) | MRR@10 | nDCG@10 |
|---|---|---|---|
| dense (bge-small) | **0.514** [0.474, 0.549] | **0.325** [0.300, 0.351] | **0.372** |
| hybrid (RRF) | 0.472 [0.437, 0.511] | 0.267 [0.245, 0.290] | 0.333 |
| BM25 | 0.384 [0.348, 0.419] | 0.206 [0.187, 0.226] | 0.266 |

Synthetic (185 questions, 151 papers):

| Mode | Recall@5 (hit) | MRR@10 | nDCG@10 |
|---|---|---|---|
| BM25 | **0.800** [0.744, 0.853] | 0.583 | 0.638 |
| hybrid (RRF) | 0.762 [0.695, 0.827] | **0.585** | **0.643** |
| dense (bge-small) | 0.616 [0.542, 0.685] | 0.461 | 0.518 |

What this shows:
- **The two sources rank the retrievers in opposite orders.** That is the lexical bias made visible,
  and the reason QASPER is the headline.
- **Hybrid does not beat dense on QASPER.** RRF weights the two lists equally, and BM25 is much
  weaker here, so it probably drags the fusion down (we haven't tested that). The Recall@5 intervals overlap, so on this number alone the gap
  isn't proven; the MRR intervals barely separate. A paired bootstrap would settle it.
  Weighting the two lists, or a reranker (Part 4), are candidates.
- **There is room.** Even with the title in the query, dense finds a right chunk in the top 5 only
  51% of the time. Part 5's fine-tuning has something to improve.
- **Synthetic val is small** (185 questions): its intervals are about ±0.05 to ±0.07.

## How to explain it in an interview
> "I needed a test that could say whether fine-tuning the retriever helps. I combined two sources:
> QASPER, a human-written benchmark, as the headline, and about 2,000 synthetic questions that an
> LLM wrote from passages, which also give me training data. Labels are stored as evidence text and
> mapped to chunks by word 5-gram overlap, so re-chunking is one cheap stage. Papers are assigned
> to train, val or test by hashing their id, so nothing leaks. I report metrics per source with
> paper-level bootstrap intervals, because the two sources disagree about which retriever is best:
> synthetic questions copy their passage's wording and favour BM25. The baseline is dense
> Recall@5 of 0.51 on QASPER, which is what I'll try to beat."

Questions you might get:
- *Why not just use QASPER?* It's small (a few thousand questions), covers only NLP papers, and I
  need a training set. Synthetic data fills both gaps, but it has its own bias, so I keep it
  separate and measured against QASPER.
- *How do you know the synthetic questions are good?* I didn't assume. A judge that accepted 516 of
  519 looked fine until an audit of 50 questions showed ~80% precision. I redesigned it, tuned on one set and
  measured on a fresh one (tuning-set 95% vs fresh 81% showed I'd overfit), and finished with a
  blind holdout used once: 79.5% (CI 0.65-0.89) of the kept questions are good, vs 74% with no
  judge. The audit labels came from a second LLM, not a human, which is a limitation.
- *Why does BM25 win on synthetic and lose on QASPER?* The generating LLM sees the passage and
  borrows its words; QASPER's writers saw only the title and abstract. I measured overlap and
  filtered to reduce it, but it's still higher for synthetic.
- *Why bootstrap by paper?* Questions about one paper aren't independent. Treating them as
  independent understates uncertainty (868 questions: +-0.033 vs +-0.038 by paper).
- *Why is hit rate your Recall@5?* Several QASPER questions have multiple answer chunks. One in
  the top 5 is what the LLM needs; I also log the fraction found.
- *What stops the labels going stale?* Chunk ids are positions. The labels record the `chunks_digest`
  of the chunks file; the retrieval stage refuses to run if it differs from the index's.
- *What would you improve?* A human audit of the judge, a larger synthetic val set, using QASPER
  train for fine-tuning, and a paired test between systems.

## Go deeper: read, then try it

### Read

| Concept | Start here | Go further |
|---|---|---|
| QASPER | The [QASPER paper](https://arxiv.org/abs/2105.03011) (read the abstract and the data-collection section) | The [dataset card](https://huggingface.co/datasets/allenai/qasper) (license: CC BY 4.0) |
| Retrieval metrics | Pinecone, [Evaluation measures in information retrieval](https://www.pinecone.io/learn/offline-evaluation/) | Wikipedia, [Discounted cumulative gain](https://en.wikipedia.org/wiki/Discounted_cumulative_gain) |
| Zero-shot retrieval benchmarks | [BEIR](https://arxiv.org/abs/2104.08663) (BM25 is a strong baseline across domains, as here) | |
| Error bars on evals | Anthropic, [A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals) (clustered standard errors, paired differences) | Berg-Kirkpatrick et al., [An empirical investigation of statistical significance in NLP](https://aclanthology.org/D12-1091/) |
| Bootstrap | Wikipedia, [Bootstrapping (statistics)](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)) | Wikipedia, [Binomial proportion confidence interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval) (why a proportion measured on 44 questions has an interval as wide as the judge's 0.65-0.89) |
| Synthetic queries | Hugging Face cookbook, [Synthetic QA generation with LLM-based quality critique](https://huggingface.co/learn/cookbook/en/rag_evaluation) (the same generate-then-critique idea, with a "standalone" criterion) | [InPars](https://arxiv.org/abs/2202.05144) and [Promptagator](https://arxiv.org/abs/2209.11755) (LLM-written queries to train retrievers) |
| LLM-as-judge | Hamel Husain, [Using LLM-as-a-judge for evaluation](https://hamel.dev/blog/posts/llm-judge/) (validate the judge against human labels) | [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685); Eugene Yan, [Evaluating the effectiveness of LLM-evaluators](https://eugeneyan.com/writing/llm-evaluators/) |
| Leakage and grouped splits | scikit-learn, [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) (data leakage) | scikit-learn, [cross-validation iterators for grouped data](https://scikit-learn.org/stable/modules/cross_validation.html); Kapoor and Narayanan, [Leakage and the reproducibility crisis](https://arxiv.org/abs/2207.07048) |
| Offline batch inference | vLLM, [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart/) | LiteLLM, [Ollama provider](https://docs.litellm.ai/docs/providers/ollama) (the `ollama_chat/` prefix our judge uses) |
| Agreement between labelers | scikit-learn, [`cohen_kappa_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html) | |

### Books
- *Introduction to Information Retrieval* (Manning et al.), ch. 8: test collections, precision and
  recall, nDCG (section 8.4), and how to measure agreement between relevance judges (kappa, 8.5).
- *AI Engineering* (Chip Huyen), ch. 3-4: evaluation methodology and evaluating AI systems,
  including AI-as-a-judge and its limits.
- *Designing Machine Learning Systems* (Chip Huyen), ch. 4-5: labels and training-data problems,
  and data leakage (including splitting by group).

### Try it

Keep scripts in `playground/`. Run them after `uv run dvc repro` (or `dvc pull`). The scripts below
read the committed data and caches and write nothing.

1. **Metrics by hand.** Write `recall_at_k`, `mrr_at_k`, `ndcg_at_k` yourself first (concept guide,
   section 10.2), then compare with the project:
   ```python
   from paperpilot.evaluation.metrics import hit_at_k, mrr_at_k, ndcg_at_k, recall_at_k

   ranked = ["c7", "c42", "c3", "c9", "c1"]
   for positives in ({"c42"}, {"c42", "c9"}, {"c42", "c99"}):
       print(
           sorted(positives),
           hit_at_k(ranked, positives, 5),
           recall_at_k(ranked, positives, 5),
           mrr_at_k(ranked, positives, 10),
           round(ndcg_at_k(ranked, positives, 10), 3),
       )
   ```
   Predict each line first. The third has hit 1.0 but fraction 0.5: that is the gap between
   `recall@5` and `recall_frac@5` in our tables. Why is its nDCG (~0.387) lower than the second's
   (~0.651)?

2. **Read the dataset.** `uv run paperpilot eval show --split val --n 10` prints the first rows
   (all QASPER); to see synthetic ones, load `data/eval/val.jsonl` and filter on
   `source == "synthetic"`. For 10 of each, write down: would BM25 find it? Dense? Is the question
   clear without the paper? Compare your feeling with the baseline tables.

3. **See why we bootstrap by paper.** Simulate 100 papers with 5 questions each, where papers differ
   in difficulty, and compare the two intervals:
   ```python
   import numpy as np
   from paperpilot.evaluation.metrics import bootstrap_ci

   rng = np.random.default_rng(0)
   values, papers = [], []
   for p, skill in enumerate(rng.beta(0.6, 0.6, size=100)):  # each paper's chance of a hit
       for _ in range(5):
           values.append(float(rng.random() < skill))
           papers.append(f"paper{p}")
   print("by paper:    ", bootstrap_ci(values, papers))
   print("by question: ", bootstrap_ci(values, list(range(len(values)))))
   ```
   Which interval is wider, and by roughly how much? Now set `beta(50, 50)` (all papers equally
   hard). What happens to the gap, and why?

4. **Break the split.** Count how many papers land on both sides of a random *question* split:
   ```python
   import json, random
   from paperpilot.evaluation.splits import assign_split, check_disjoint

   rows = [json.loads(line) for line in open("data/eval/val.jsonl")]
   random.Random(0).shuffle(rows)
   half = len(rows) // 2
   a = {r["paper_id"] for r in rows[:half]}
   b = {r["paper_id"] for r in rows[half:]}
   print(len(a & b), "papers on both sides, out of", len(a | b))
   print(assign_split("2106.09685", 13, (0.7, 0.15, 0.15)))  # same answer on every run
   check_disjoint({"train": a, "test": b})  # raises ValueError
   ```
   Then explain, in one sentence, why a fine-tuned retriever would score higher on that leaky test.

5. **Threshold sweep for the overlap filter.** Reproduce the pilot's lesson on the whole cache
   (cache only, no network, nothing written; a minute or two per threshold):
   ```python
   from collections import Counter
   from paperpilot.config import Settings
   from paperpilot.evaluation import pipeline

   for threshold in (0.5, 0.6, 0.7, 0.8):
       settings = Settings(synth_max_overlap=threshold)
       stats: Counter[str] = Counter()
       candidates, _ = pipeline.build_candidates(
           settings, pipeline.plan_passages(settings, stats=stats), stats
       )
       print(threshold, "kept", len(candidates), "rejected for overlap", stats["rejected_overlap"])
   ```
   Don't run `paperpilot eval synth` with a changed threshold to test this: it overwrites the
   DVC outputs. Which threshold would you choose, and how would you decide? (Hint: compare with
   QASPER's median overlap in `metrics/eval_dataset.json`.)

6. **Be the judge's parser.** `parse_standalone(reply, question)` turns the model's JSON into a
   verdict. Predict, then run:
   ```python
   from paperpilot.evaluation.judge import parse_standalone

   print(
       parse_standalone(
           '{"name": "HyperGraphRec", "kind": "detail"}',
           "What accuracy does HyperGraphRec reach on MovieLens?",
       )
   )
   print(
       parse_standalone(
           '{"name": null, "kind": "detail"}',
           "What batch size is used for the warm-up stage of the curriculum?",
       )
   )
   print(
       parse_standalone(
           '{"name": "the encoder", "kind": "detail"}', "How many layers does the encoder have?"
       )
   )
   print(
       parse_standalone('{"name": "BERT", "kind": "detail"}', "What does this paper show about BERT?")
   )
   print(parse_standalone("looks fine to me", "How big is BERT?"))
   ```
   Which one is `None` and what does the pipeline do with it? Find a question you think is bad
   that this rule would still accept. That is the 20% the audit found.

7. **Audit the judge yourself.** Run `uv run paperpilot eval audit --n 20`. It shows the passage and
   the question and asks judge-v4's question: "Clear without the passage: would a researcher who sees
   only this question know what it is asking about?" (the passage is shown only for context). Your
   answers are saved in `data/eval/audit.jsonl` (rerun to resume; `--restart` deletes them). The
   agreement it prints compares your saved answers with the *current* judge, so after a judge
   change you keep your answers and get a fresh agreement number. Compute precision of
   the judge's accepted questions from your labels, and Cohen's kappa
   (`sklearn.metrics.cohen_kappa_score`) between your labels and the judge's verdicts. For any
   question you share with Claude's audit labels (`playground/*_labels.jsonl`, matched on
   `query_id`, if you still have them), do you agree with Claude? A human audit is the one thing
   Part 3 doesn't have yet.

8. **See the label alignment.** For the first QASPER row of `val.jsonl`, load that paper's chunks
   from `data/processed/chunks.jsonl` and print `align.coverage(evidence, chunk["text"])` for every
   chunk and evidence item. Which chunks are above 0.6? Is any labelled chunk below it (a fallback
   at 0.3)? Read one labelled chunk next to its evidence and decide if you would have labelled it.
