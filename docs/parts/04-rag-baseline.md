# Part 4: Baseline RAG pipeline and answer-quality evaluation

**Goal:** answer a question from the papers with citations, then measure how good those answers
are, how much of the loss is retrieval and how much the generator, and whether cheap prompt and `k`
changes help. It is the baseline that Part 5 (fine-tuning the retriever) has to beat.

**Output:**
- `src/paperpilot/rag/` (`prompt.py`, `pipeline.py`, `schema.py`): search, numbered passages, LLM
  answer, `[n]` citations mapped back to chunk ids. `src/paperpilot/evaluation/answers.py` (metrics,
  judge prompts), `answer_eval.py` (the run), `answer_compare.py` (paired comparison + guardrails).
- `metrics/eval_answers.json` (DVC metrics) and `data/rag/answers_val.jsonl` (one row per question:
  both answers, citations, scores). Other runs go to `data/rag/runs/<name>/`
  ([run isolation](#run-isolation-and-names)).
- Commands:
  ```bash
  uv run --extra ml paperpilot ask "How are the LoRA matrices initialized?" --show-context
  # the DVC stage (exactly the `eval_answers` command in dvc.yaml; the only run that writes the DVC outputs)
  uv run --extra ml paperpilot eval answers --split val --sample 200 --k 5 --mode dense \
      --prompt-version rag-v1 --judge-version correct-v2 --faithful-version faithful-v2
  # a tuning variant (retrieved context only) -> data/rag/runs/val-tune-rag-v2-k5-dense-retrieved/
  uv run --extra ml paperpilot eval answers --subset tune --contexts retrieved --prompt-version rag-v2 -k 5
  uv run paperpilot eval compare-answers val-tune-rag-v1-k5-dense-retrieved val-tune-rag-v2-k5-dense-retrieved
  ```

**The numbers** (200 seeded QASPER val questions from 147 papers; qwen2.5:7b answers, llama3.1:8b
judge, dense search, k=5, prompt `rag-v1`; source `metrics/eval_answers.json`). Judge: `correct-v2` +
`faithful-v2`:

| | retrieved context | oracle context (gold chunks) |
|---|---|---|
| correctness_strict (abstention = 0) | 0.445 [0.384, 0.505] | 0.625 [0.554, 0.691] |
| correctness (plain) | 0.455 | 0.638 |
| faithfulness (answers with a valid citation) | 0.800 (n=150) | 0.842 (n=158) |
| unsupported-answer rate | 0.151 (n=199) | 0.128 (n=195) |
| abstained ("I don't know.") | 24.5% | 18.5% |

Oracle minus retrieved on `correctness_strict`: **+0.180 [0.111, 0.246]**. Retrieval hit rate (a
gold chunk in the top 5): **0.47** (94 hits, 106 misses). Strict correctness with the retrieved
context is **0.697 on hits and 0.222 on misses**.

**The judge is the biggest source of uncertainty.** The same answers scored by the lenient
`correct-v1` (it failed its audit, 23/30 against a bar of 24/30) give strict 0.600 retrieved / 0.720
oracle, plain 0.650 / 0.758, and a gap of **+0.120 [0.055, 0.183]**. The level of the score moves by
0.155 (0.445 to 0.600) depending on the judge, more than the whole width of a confidence interval (about
+/-0.06, so 0.12 wide), and the gap by 0.06. What both judges agree on is the direction: the gap's
interval is above 0 either way, so retrieval is the lever, which is Part 5. Never quote an absolute
correctness without naming the judge.

## How it works

```mermaid
flowchart LR
    Q[question] --> S["dense search, k=5<br/>(Part 2 Retriever)"]
    S --> P["numbered passages<br/>prompt.py"]
    P --> L["qwen2.5:7b via LiteLLM<br/>local Ollama, num_ctx 8192"]
    L --> A["answer text with [n]"]
    A --> C["parse_citations<br/>[n] to chunk_id"]
    C --> R[RagAnswer]
    G[("gold chunks")] -. oracle context .-> P
```

1. **Retrieve** ([pipeline.py](../../src/paperpilot/rag/pipeline.py)): the Part 2 searcher returns
   `k` chunks (`settings.top_k` = 5, `settings.rag_search_mode` = dense).
2. **Prompt** ([prompt.py](../../src/paperpilot/rag/prompt.py)): `[1] <title> § <section>` plus text
   per chunk; the system prompt says use only the passages, cite each claim as `[n]`, be concise,
   and if the answer is missing reply exactly `I don't know.`
3. **Generate:** one LiteLLM call, temperature 0, `max_tokens` 300.
4. **Parse** (`parse_citations`, `is_abstention`): `[1]`, `[1, 2]`, `[2][3]`; numbers in `1..k`
   become `Citation`s with the real `chunk_id`, other numbers are `invalid_citations` (a passage that
   was not given), except numbers more than 5 above `k` (years, reference numbers), which are
   ignored. An abstention is a reply that *starts* with "I don't know" as its own sentence, so
   "I don't know the exact rank, but it is 8 [1]." is a partial answer.
5. **Evaluate** ([answer_eval.py](../../src/paperpilot/evaluation/answer_eval.py)): per question, one
   answer from the **retrieved** top 5 and one from the **oracle** context (the gold chunks, via
   `answer_from`). All generations run first and all judging after, so Ollama swaps models once.

`paperpilot ask` loads the same pipeline with `use_cache=False`: it never touches the DVC-tracked
`data/rag/llm_cache`. `RagPipeline` takes a searcher and an LLM client, so `tests/test_rag.py` uses
fakes (no network or GPU). Latency on this laptop: retrieval p50 0.70 s / p95 1.305 s; generation
p50 5.59 s / p95 8.30 s (retrieved), 2.72 s / 7.24 s (oracle, shorter contexts).

## Concepts

### Oracle-context ablation: how to split blame between retriever and generator
A RAG answer can be wrong because the right passage never reached the LLM (retrieval failure) or
because the LLM had it and still failed (generation failure). To separate them, run the same
generator twice: once on what the retriever found, once on the *gold* chunks. The difference is what
perfect retrieval would buy, and the oracle score is the ceiling for this generator and prompt.

Here (`correct-v2`, strict): 0.445 versus 0.625, a gap of +0.180. The oracle is nowhere near 1.0, so
the generator and judge also lose a lot: it abstains on 18.5% of questions even with the gold
passages in front of it. Splitting by retrieval outcome: on the 94 hits the retrieved context scores
0.697, the same as the oracle (0.692); on the 106 misses it scores 0.222 against 0.566 for the
oracle. Citation behaviour shows it too: on hits 90% of answers cite a gold chunk (`cites_positive`
0.901), on misses 0%.

A failure analysis sorted the 70 points lost on the baseline sample (plain correctness 0.65) into
causes. **It was computed under the old `correct-v1` judge** and not re-computed for `correct-v2`
(which loses 109 points: 200 x (1 - 0.455)), so read it as a rough picture (the git-ignored
`playground/rag_failure_buckets.py`). Points: retrieval missed the gold chunk 27; yes/no question,
model abstained 13.5; abstained though the answer was in context 11; partial answer 7.5; wrong
answer 8; odd QASPER reference 3. So 27 of 70 are retrieval and 24.5 more are abstentions, a prompt
behaviour that the tuning attempt below goes after.

### LLM-as-judge, and how it fails
Correctness needs a reference-versus-answer comparison that no regex can do, so an LLM grades it
([answers.py](../../src/paperpilot/evaluation/answers.py)). Two separate prompts, one decision each
(Part 3 showed llama3.1:8b contradicts itself when asked for several fields at once):
- `correct-*`: question + cleaned reference + answer (no passages) gives 1 / 0.5 / 0. `clean_reference`
  strips QASPER's `BIBREF19`-style placeholders first.
- `faithful-*`: answer + only the passages it cites, no reference: is every claim supported? The
  **unsupported-answer rate** is "answered and judged not supported", with abstentions counting as 0.
  An answered row with no valid citation gets no verdict and is excluded, which is why n is 199 and
  not 200 for the retrieved context (one such row).

Failure modes seen here: **leniency** (credit for wrong answers, so the primary metric is
`correctness_strict`, which forces abstentions to 0 because the judge sometimes credited "I don't
know."); **noise in the middle** (a 0.5 is a coin flip); **gains from the judge, not the model** (a
confident guess can outscore an honest "I don't know", so converting abstentions into guesses looks
like an improvement). Two more were designed against, not observed: **same-family bias**
(generator and judge are Qwen and Llama on purpose) and **unparseable replies** (counted as
`unparseable`, 0 here, never guessed).

**The audit.** Before trusting `correct-v1`, 30 non-abstained answers were labelled: 10 for each
judge score (1, 0.5, 0), blind to the judge's score, "is this answer correct given the reference?"
The agreement rule: judge 1.0 counts as "correct", 0.5 and 0 as "not correct", compared with the
binary human label. The pass bar, set in advance, was 24/30.

| Judge | Agreement | Verdict |
|---|---|---|
| correct-v1 | 23/30 (Wilson 95% [0.59, 0.88]) | **fails** the 24/30 bar |
| correct-v2 | 25/30 | passes, narrowly |

`correct-v1` was lenient at 1.0 (4 of the 10 answers it scored 1.0 were wrong), noisy at 0.5 and
reliable at 0. `correct-v2` was written from the *types* of failure seen in the audit (find the key
facts of the reference, score 1 only if all are stated, "information is not given" scores 0, three
generic examples not taken from the items), without iterating on single items. It was then scored on
the **same 30**, so 25/30 is optimistic and a fresh labelled set is needed. v1 stays in the code for
reproducibility. `correct-v2` leans strict: 4 of its 5 disagreements with the labels were it scoring below 1.0 where the label said correct, so 0.445 may slightly understate correctness.

**Limits to say out loud:** 29 of the 30 labels came from Claude acting as the human at the project
owner's request and 1 from the owner, so this measures agreement with *another LLM*, and 30 items
give a wide interval. The faithfulness judge behind the guardrail was **not audited**. The labels are
in `playground/judge_audit.jsonl` (git-ignored; no CLI command for this audit).

### A bug review caught: the faithfulness judge saw the wrong labels
`faithful-v1` was given only the passages the answer cites, and the code relabelled them `[1]..[m]`
in citation order while the answer kept its original numbers. An answer citing only `[3]` was shown
one passage labelled `[1]`; "[3]" pointed at nothing. Review checked the 308 baseline verdicts (150
retrieved + 158 oracle): in **157** the numbers did not match the labels, and the faithful rate was
**0.541 mismatched against 0.848 matched**. A judge told "[3] says X" with no passage [3] says "not
supported" far too often.

The fix is `faithful-v2`: each passage is labelled with the number the answer cites it by
(`build_faithful_request`). v1 is kept byte-identical for its cached verdicts, and the version is in
the cache key. **The unsupported-answer numbers reported before the fix were wrong** (0.31 on the
baseline); corrected: 0.151 retrieved, 0.128 oracle. The guardrail decision below was re-run with v2
and the outcome did not change. Interview point: a plausible-looking number was wrong, a review
caught it, and versioned prompts plus kept caches made the correction a rerun, not a rewrite.

### Paired bootstrap, again, and the Wilson interval
Part 3's paper-level bootstrap does two jobs here: `_paired` (oracle minus retrieved) and
`compare_runs` (B minus A). `paired_bootstrap_diff` resamples whole papers and the per-question
*difference*, so shared difficulty cancels. A change is real only if the whole interval is above 0.
For a proportion over very few items (the 30-item audit) the Wilson interval is used instead.

### Pre-registered tuning protocol (do not overfit the dev set)
If you try ten prompts on one 200-question set and keep the best, you partly select noise: the best
variant's score is optimistic. The protocol was written down (by the ml-analyst agent) *before*
running any variant, and the code enforces the question sets (`select_questions`):

| Set | Size | What it is | Used for |
|---|---|---|---|
| baseline | 200 questions, 147 papers | seeded sample of val QASPER | reported baseline, never tuned on |
| tune | 200 questions, 103 papers | other questions from the *baseline's papers* | trying variants |
| confirm | 339 questions, 126 papers | papers disjoint from both | one final check of a winner |
| test split | - | untouched | reserved for final numbers |

(The confirm-set numbers are computed by the subset code; the set was never run because no variant
earned it.) Rules: at most 4 variants; primary metric `correctness_strict`; a paired gain of at
least +0.03 to reach one confirmation run, and the guardrails below must hold. The 0.03 threshold and
the 4-variant limit are protocol rules, not enforced in code; the question sets and guardrails are.

### Run isolation and names
Only a run whose `RunConfig` equals `DEFAULT_RUN` writes `metrics/eval_answers.json` and
`answers_val.jsonl`: split val, baseline set, `--sample 200`, both contexts, `rag-v1`, k=5, dense,
`correct-v2`, `faithful-v2`, default generator and judge models. A test checks that the `dvc.yaml`
command is exactly that run. Everything else goes to `data/rag/runs/<name>/` (`metrics.json`,
`answers.jsonl`), so an experiment cannot overwrite the baseline. `run_name` gives
`<split>-<set>-<prompt>-k<k>-<mode>` plus a suffix per field that differs from the default (judge
versions, `n<sample>`, contexts such as `retrieved`, `gen_<model>`, `judge_<model>`).

`--sample N` takes the *first N of the baseline's seeded draw*, so a smaller sample is a subset of
the baseline and never leaks into tune or confirm. `compare-answers` pairs runs by `query_id`,
resolves older on-disk names via `legacy_run_name` (the tuning runs were written when `correct-v1`
was the default, e.g. `val-tune-rag-v2-k5-dense-correct-v2-retrieved`), and refuses runs judged with
different judge versions unless `--allow-judge-mismatch`.

### Guardrail metrics
A single metric can be gamed: abstain less and correctness goes up, even if the extra answers are
guesses. A **guardrail** is a metric that must *not* get worse for a change to count
(`compare_runs`, [answer_compare.py](../../src/paperpilot/evaluation/answer_compare.py)), for B minus A:
unsupported-answer rate upper CI below +0.05; median words of answered rows at most 1.25x A's; share
with a valid citation drops by at most 0.05; p95 of live calls at most 2x A's (n/a when a run was
cached). Yes/no accuracy is reported, not gated, since a prompt change usually targets it.

### The tuning attempt, and why nothing shipped
Run on the tune set (200 questions, retrieved context), each variant compared with `rag-v1`, k=5,
judged with `correct-v2` and `faithful-v2`. `rag-v2` (`SYSTEM_PROMPT_V2`) answers yes/no questions
starting with "Yes"/"No", gives partial answers, and abstains only if no passage is relevant. Paired
differences (B minus A; A is rag-v1 k5; the last two columns are A to B):

| Variant | Gain in `correctness_strict` | Faithfulness | Unsupported rate | Verdict |
|---|---|---|---|---|
| rag-v2, k=5 | +0.095 [0.053, 0.141] | 0.858 to 0.831, n.s. | 0.110 to 0.183 | **FAIL** guardrail (abstention 26% to 1%) |
| rag-v1, k=10 | +0.048 [-0.013, 0.109] | 0.857 to 0.750, significant drop | 0.101 to 0.196 | **FAIL**: CI includes 0 (no demonstrated gain) and the unsupported-answer guardrail fails; faithfulness also fell |
| rag-v2, k=10 | +0.107 [0.045, 0.170] | 0.857 to 0.796, n.s. | 0.108 to 0.226 | **FAIL** guardrail |

"Verdict" means the primary gain and the guardrails together. The paired A-to-B rates use only the
questions both runs scored, so they differ slightly from the per-run means in the metrics files
(rag-v1 k5 unsupported: 0.105 per run, 0.110 paired). The tune set's own baseline strict correctness
is 0.4825: never compare across sets.

No variant passed, so **no confirmation run was spent and rag-v1, k=5, dense stays the baseline.**
This is a finding, not a failure: `rag-v2` raised correctness mainly by trading "I don't know" for
confident answers that the faithfulness judge marks unsupported more often, though it did reach its
goal on yes/no (100% of yes/no questions open with yes or no, from 27% on the tune set). Raising k to
10 lifts the retrieval hit rate from 0.52 to 0.74, yet with `rag-v1` it gave no demonstrated gain
and lowered faithfulness: more context also means more to get wrong.

With the lenient `correct-v1` the same `rag-v2` k5 change looked like **+0.177**: judge leniency
inflated the benefit of turning abstentions into guesses. Caveat: the faithfulness judge that runs the
guardrail is **not hand-audited**, so "unsupported" is itself an LLM opinion.

### Prompt versioning and cache keys
`PROMPTS` in `prompt.py` maps `rag-v1`, `rag-v2` to prompt text; `CORRECT_PROMPTS` and
`FAITHFUL_PROMPTS` do the same for judges. The version string is part of every cache key, so a
prompt's text must never be edited after answers were cached with it: add a new version.

The RAG answer key is `request_key("rag", model, prompt_version, json.dumps([query, chunk_ids]))`:
**model + prompt version + query + chunk ids**. It does *not* include the chunk text, `max_tokens`,
temperature or `num_ctx`. The chunks digest (`check_chunks_digest`) is checked against the labels and
the index and recorded in the metrics, but it is not in the key, so if a chunk's text changed while
its id did not, a stale answer would be reused. Judge-only reruns reuse cached generations and only
call the judge; the judge keys hash the question, cleaned reference and answer (correctness) or the
answer and cited passages (faithfulness), plus model and version.

### Silent truncation and `num_ctx`
An over-long prompt is not rejected by Ollama: the model just never sees its start. `load_rag` passes
`options["num_ctx"] = 8192` (`settings.llm_num_ctx`), and `RagPipeline.request` estimates tokens
(about 4 characters each) and raises `ContextTooLongError` if prompt plus answer would not fit; the
evaluation records `context_too_long` instead of scoring a truncated prompt (0 occurred). The Ollama
[context length](https://docs.ollama.com/context-length) page covers the *default* window (by VRAM);
what we set is the API request's `options.num_ctx` ([chat API](https://docs.ollama.com/api/chat)).

### DVC dependency staleness
`eval_answers` in [dvc.yaml](../../dvc.yaml) depends on `src/paperpilot/config.py` as a whole file,
because the settings (models, `k`, prompt version) live there, so *any* edit to it marks the stage
stale. What that really costs:
- `dvc repro` would **not** re-run LLM calls: `data/rag/llm_cache` is `persist: true` and the keys
  still hit. But `chunk` and `index` also depend on `config.py`, so they go stale and would re-embed
  the whole corpus.
- A re-run served entirely from the cache has no live calls, so it overwrites the recorded generation latency. We
  restored it from an archived copy (`note_latency` in the metrics file): a known wart; latency is
  only trustworthy from a live run.
- `dvc commit` accepts the outputs as up to date. It overrides DVC's safety check on your judgement
  that nothing relevant changed; it was used here after checking by hand.

The fix is `params:` dependencies on specific keys. DVC can read Python params files, but it would see
only the defaults in `config.py`, not `PAPERPILOT_*` environment overrides, and pydantic's annotated
fields may not parse. The robust fix is a `params.yaml` that `Settings` reads (future work).

## Design decisions and rejected alternatives

| Decision | Why | Rejected |
|---|---|---|
| Dense search, k=5 | On QASPER val (868 questions, `metrics/eval_retrieval.json`): recall@5 dense 0.514 vs hybrid 0.472, a plain-mean gap of 0.041 (paired bootstrap 95% CI [0.013, 0.070]); MRR@10 0.325 vs 0.267; dense beat BM25 on recall@5 (0.514 vs 0.384) | Hybrid, the "safe default" from Part 2: it did not win on the human benchmark |
| Local qwen2.5:7b generator + llama3.1:8b judge (Ollama) | Groq's free-tier daily token limits make ~2k-token prompts x hundreds of questions x 2 contexts, plus judging, impractical; the Colab credits behind Part 3's vLLM route ran out; local is free, offline and cache-friendly; generator and judge are different families | A hosted free tier; Colab vLLM. (Local calls still pass the `llm_rpm` limiter, so it is not "no rate limit".) |
| Oracle context + `correctness_strict` primary | Splits retriever from generator blame; the judge credits abstentions | End-to-end scoring only; plain correctness (rewards guessing) |
| Audit the judge, bar fixed in advance | A bar set after seeing results is not a bar | Trusting `correct-v1` because the numbers looked sensible |
| Pre-registered protocol, separate tune/confirm sets; only the default run writes DVC outputs | Stops selection on noise; experiments cannot overwrite the baseline | Tuning on the baseline (inflated number) |
| Reranking deferred to Part 6 | The oracle gap is the headroom for a better retriever (Part 5) or a reranker (Part 6) | A reranker inside the baseline |
| `[n]` citations + `chunk_id` mapping | Machine-checkable: cited a gold chunk? cited a passage that was not given? | Free-text citations like `[LoRA, §4]` |

Other measured facts (retrieved context, 151 answered rows): valid citation 99.3%, invalid-citation
rate 0.4%, mean length 35 words; yes/no questions (21) open with yes or no only 19% under `rag-v1`.

## How to explain it in an interview

**30-second pitch.** "I built the baseline RAG pipeline for a paper-QA system and evaluated it
properly. Answers come from a local Qwen 7B with numbered passages and `[n]` citations. I ran it on
200 human-written QASPER questions with the retrieved context and with the gold context. Strict
correctness was 0.445 versus 0.625, and 0.70 on questions where retrieval hit versus 0.22 where it
missed, so retrieval is the lever, which is why Part 5 fine-tunes the retriever. I audited my LLM judge before
trusting it: the first one failed my pre-set bar (23/30 against 24/30), and the absolute numbers move
by 15 points between the two judges, so I report both and the gap's interval, which is above zero
either way. Then I tried prompt changes under a pre-registered protocol and none shipped, because
the guardrail showed the gain came from the model guessing instead of abstaining."

**Likely questions.**
- *Why separate oracle and retrieved context?* To attribute the loss. The gap (+0.180 [0.111, 0.246]
  with `correct-v2`) is the most perfect retrieval could add; the oracle's own 0.625 is the
  generator's ceiling.
- *How do you know your judge is good?* I measured it. 30 answers (10 per score), blind labels, bar
  decided up front. v1 got 23/30 and failed. Caveats: the labeller was mostly another LLM, 30 items
  is a wide interval, and the faithfulness judge was not audited.
- *Your fix for the judge scored 25/30. Is that tuning on the test?* Partly. I wrote v2 from the
  failure types, not by iterating on single items, but I then scored it on the same 30, so 25/30 is
  optimistic. The honest next step is a fresh labelled set.
- *Tell me about a bug you found.* The faithfulness judge relabelled cited passages [1]..[m] while the
  answer kept its original numbers; 157 of 308 verdicts mismatched and faithful rate was 0.541
  mismatched against 0.848 matched. Review caught it; I fixed it as `faithful-v2`, kept v1 for
  reproducibility, corrected the unsupported rate from 0.31 to about 0.15, and re-ran the guardrail
  decision. The outcome (do not ship) did not change.
- *Why did you not ship the prompt that improved correctness?* It improved the metric (+0.095 for
  rag-v2 k5) by trading abstentions (26% to 1%) for unsupported answers (0.110 to 0.183, guardrail
  FAIL). For a system that must be trustworthy about citations, an honest "I don't know" beats a
  confident guess. The null result is the finding.
- *What would you change?* A fresh, human-labelled audit set for both judges, a `params.yaml` for DVC
  instead of a whole-file `config.py` dependency, and a confirmation run only if a variant passes.

**Process lessons.** Audit your judge, then audit it again on data it has not seen. Never tune on the
set you report. Write decision rules down before you see the data. Have someone review the
evaluation code: the faithfulness bug produced plausible numbers. An honest "nothing beat the
baseline" with the reason beats a gain you cannot defend.

## Honest limits
Audit labels are 29/30 by Claude acting as the human (1 by the owner); `correct-v2`'s 25/30 was
measured on the items that shaped it; the faithfulness judge is not hand-audited and the guardrail
depends on it; 200 questions, one seed and one generator give wide intervals (about +-0.06 on a
level); the confirm set (339 questions, 126 papers) is computed by the subset code but was never run.

## Go deeper: read, then try it

### Read
- LLM judges: [MT-Bench / Chatbot Arena](https://arxiv.org/abs/2306.05685) (agreement with humans,
  biases); Hamel Husain, [Using LLM-as-a-Judge For Evaluation: A Complete Guide](https://hamel.dev/blog/posts/llm-judge/)
  (validate against expert labels); [LLM Evaluators Recognize and Favor Their Own Generations](https://arxiv.org/abs/2404.13076).
- Statistics: Anthropic, [A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals);
  [Do ImageNet Classifiers Generalize to ImageNet?](https://arxiv.org/abs/1902.10811) and
  [The Ladder](https://arxiv.org/abs/1502.04585) (reusing one held-out set);
  Wikipedia: [Preregistration](https://en.wikipedia.org/wiki/Preregistration_(science)),
  [Goodhart's law](https://en.wikipedia.org/wiki/Goodhart%27s_law),
  [Wilson interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval).
- RAG evaluation: [Survey](https://arxiv.org/abs/2405.07437);
  [Know What You Don't Know](https://arxiv.org/abs/1806.03822) (abstention as a target).
- DVC: [`dvc commit`](https://doc.dvc.org/command-reference/commit),
  [`params` in dvc.yaml](https://doc.dvc.org/user-guide/project-structure/dvcyaml-files) (YAML, JSON,
  TOML, Python params files), [`dvc params`](https://doc.dvc.org/command-reference/params).
- Ollama: [context length](https://docs.ollama.com/context-length) (default window),
  [Modelfile](https://docs.ollama.com/modelfile) (`num_ctx`), [chat API](https://docs.ollama.com/api/chat) (`options`).

### Book
Chip Huyen, *AI Engineering*, ch. 3 and 4 (evaluation methodology, AI as a judge, evaluating
systems) and ch. 6 (RAG).

### Try it
Exercises go in the git-ignored `playground/`.

1. **Audit a judge yourself (30 min).** In `data/rag/answers_val.jsonl` pick 10 non-abstained rows
   with `contexts.retrieved.scores.correctness == 1.0`. Write your own verdict from the question,
   reference and answer *before* looking at the score. How many does the judge get wrong? Wilson
   interval: `statsmodels.stats.proportion.proportion_confint(..., method="wilson")` (run with
   `uv run --with statsmodels python ...`). Repeat on `data/rag/archive/answers_val.pre-rescore.jsonl`
   (scored by `correct-v1`): is the leniency visible?
2. **Re-derive the oracle gap.** In `playground/oracle_gap.py` compute per row
   `contexts.oracle.scores.correctness_strict - contexts.retrieved.scores.correctness_strict`; mean
   overall and per `retrieval_hit`. Check against +0.180 (retrieved strict 0.697 on hits, 0.222 on
   misses). Bootstrap with `paperpilot.evaluation.metrics.paired_bootstrap_diff`, grouping by
   `paper_id` and then by `query_id`. Which interval is narrower, and why is it wrong?
3. **Watch the guardrail work.** Run `uv run paperpilot eval compare-answers
   val-tune-rag-v1-k5-dense-retrieved val-tune-rag-v2-k5-dense-retrieved`. Find the primary gain and
   the failing guardrail, then read five rows of the v2 answers that v1 abstained on. Ship v2?
4. **Reproduce the faithfulness bug.** From `paperpilot.evaluation.answers` call
   `build_faithful_request("q", "It is 8 [3].", [(3, "passage text")], "m", "faithful-v1")`, then with
   `"faithful-v2"`, and print `req.messages[1]["content"]`. Which label does the judge see for the
   passage the answer cites as [3]?
5. **Cache keys.** Build `answer_key(model, query, ["p#0001"], "rag-v1")` (`paperpilot.rag.pipeline`),
   then with `"rag-v2"` and a different chunk list. Which changes alter the key? What would break if
   a chunk's text changed but its id did not?
