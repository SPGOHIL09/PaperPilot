# Part 11: Showcase (the front page)

A recruiter or hiring engineer may give this repository two minutes. This part makes those two
minutes count: what the project does, proof that it runs, the numbers, and what did not work.

## What the part does and what it produces

There is no new CLI command, metric or model. The one code change is in the web page: recording the
demo showed LaTeX as raw text, so `serving/ui/math.js` now typesets common math with the browser's
built-in MathML. It adds no dependency and no external request, builds the DOM without `innerHTML`,
and leaves anything it does not know (environments such as `cases`, unknown commands) as the
original text.

| Output | What it is |
|---|---|
| [README.md](../../README.md) | Reordered front page: pitch, demo, results table, what was built, what was learned, misses, walkthrough, architecture, roadmap, quickstart |
| [docs/assets/demo.gif](../assets/demo.gif) | A question, the retrieved passages, then a streamed answer with citations (800 px wide) |
| [docs/assets/ui-light.png](../assets/ui-light.png), [ui-dark.png](../assets/ui-dark.png) | The answer view in both themes |
| This file | How to present the project, and why the page is laid out this way |

The demo was recorded against the same service you start with:

```bash
uv run --extra ml paperpilot serve api    # http://127.0.0.1:8000
```

Facts about the recording (all stated on the front page too):

- Local run, default production release `r1`: the `base` retriever, no reranker, `qwen2.5:7b` in Ollama.
- One question over all papers, no paper selected: "How does BERT choose and replace tokens for masked language model pre-training?" It
  was picked because the original paper (1810.04805) is in the index, and the answer matches it:
  15% of tokens, then 80% `[MASK]`, 10% random, 10% unchanged.
- Playback is sped up. The real run, soon after a server start, took 15.19 s to the first token and
  18.66 s in total.

## Concepts

### Baseline, candidate, production default

A number means little alone. The **baseline** is what you get with no clever work: the off-the-shelf
`bge-small` retriever, Recall@5 0.548 on 1,284 held-out QASPER questions. A **candidate** is a model
that scored better in an experiment. The **production default** is what runs unless someone explicitly overrides it. It is recorded in
the release file (`configs/release.json`), and only `paperpilot release promote` or `rollback` moves
it.

So the table has a status column. The best row (0.842) is not what runs by default. Saying so in the
table stops a reader from assuming it is.

### The comparison row that keeps you honest

The reranker's headline is 0.548 to 0.842, a gain of +0.294. The same kind of model **without any
training** already reaches 0.738 (+0.189). So 64% of the gain needed no training.

| Setup | Recall@5 | Added by this step |
|---|---|---|
| Retriever alone | 0.548 | |
| plus off-the-shelf reranker | 0.738 | +0.189 (a design choice) |
| plus fine-tuning that reranker | 0.842 | about +0.104 (a point difference; no interval computed on test) |

This is a small **ablation**: remove one piece and see what the number does. Without the middle row,
the table would overstate the fine-tuning.

### Different metrics, different sample sizes

Recall@5 asks: was a right passage among the five given to the model? Answer correctness asks: was
the written answer right? The first uses 1,284 questions and exact labels. The second uses 200
questions and an LLM judge, so its intervals are much wider: +0.033 [-0.021, 0.087] for the
fine-tuned retriever. An interval that includes 0 means the data cannot tell the gain from no gain.

That is why the table shows both. A page with only Recall@5 would suggest answers got 16 points
better. They did not.

### Reporting a failed check

The release candidate raised strict correctness by +0.180 and still failed. The rule said the upper
end of the interval for the change in unsupported answers must be below +0.05. The change was +0.015
and the upper end was +0.066. The interval is about 0.05 wide on each side at this sample size, so
even with no real change the rule would pass only about half the time (48%).

Both easy summaries are wrong. "The reranker makes up more" is not shown (p about 0.62). "The check
is broken, so ship it" changes the rule after seeing the result. The front page states the miss and
the limit. Details: [Part 8 analysis](08-promotion-ci.md#analysis-of-the-r2-miss-ml-analyst-analysis-not-a-rule-change).

### What a recorded demo proves

A recording shows that the system ran once, on one question. It does not show how good the answers
are. The results table does that. A demo is also easy to cherry-pick. This one is a single question
over all papers, chosen because its answer can be checked against the original paper. Saying that it
was chosen costs one line, and stops a reader from taking it for typical quality.

### Known limitation: faithful to a poor source

An earlier demo asked how focal loss down-weights easy examples. The answer gave the factor as
(1−p)^α and cited a Dice loss paper (1911.02855). It repeated that paper correctly. But the paper's
prose writes focal loss that way while its own table writes (1−p)^γ with a separate α weight, which
is the usual notation: γ is the focusing exponent, α balances the classes. No chunk of the original
focal loss paper was found in the index.

**A correct citation does not mean a correct answer.** The system checks neither whether a passage is
right nor whether it is the original source. Nothing here measures how often this happens. Options,
none tried: add foundational papers (then re-measure retrieval), prefer the paper that introduced a
term, or ask the model to flag second-hand descriptions. Collect several such questions first, so a
change can be measured.

### Built versus planned

The old architecture diagram had boxes for tracing, metrics, drift and a feedback loop into
training. The code has request and feedback logs (`serving/requestlog.py`) and nothing that reads
them back. The old tech stack listed Prefect and Langfuse, which are not dependencies in
`pyproject.toml`. Planned work is now drawn with a dotted line and labelled. An interviewer who asks
"show me the drift detection" should never find that there is none.

## Design decisions and rejected alternatives

| Decision | Why | Rejected |
|---|---|---|
| A recorded GIF as the demo | It cannot go offline or cost money, and it plays on the repository page | A hosted live demo (cloud deployment, Part 9, is paused) |
| Record with the production default | What you see is what runs by default | Turning on the fine-tuned reranker for a nicer recording (the release gate refused it) |
| Ask a question whose original paper is indexed, and say it was chosen | The answer can be checked against the source | A question whose only sources describe the method second-hand (see the limitation below) |
| Speed up playback and print the real timings | A 15-second wait loses a skimming reader; the timing miss is stated in numbers | Real-time playback; sped up without saying so |
| Four rows in the results table, with a status column | Includes the off-the-shelf comparison and shows what is live | One "best" number; the full metric grid (it is in Parts 5 and 6) |
| Misses on the front page | They show that limits were set before results | Leaving them in the part docs only |
| Roadmap rows of one short line | The page is for skimming; the detail is in `docs/parts/` | Paragraph-long table cells |
| Dotted "planned" box in the diagram | Nothing unbuilt looks built | Keeping the target architecture as if it existed |

## How to talk about it in an interview

### 30-second pitch

"PaperPilot answers questions about AI research papers and cites the passages it used. I built the
whole path: ingestion of about 2,700 arXiv papers, search, an evaluation set, two fine-tuned
retrieval models, an API with a web page, and a release gate in CI. On held-out questions the
fine-tuned reranker puts a right passage in the top five 84% of the time, up from 55%. About two
thirds of that gain comes from simply adding an off-the-shelf reranker. My own release gate refused
to ship the fine-tuned one, and I kept the old default."

### Two-minute walkthrough of the whole project

1. **Problem (10 s).** An LLM does not know recent papers and cannot show its source. So search
   first, then answer from what was found.
2. **Data and search (20 s).** 2,691 arXiv papers became 232,670 chunks. Each is indexed by meaning
   (bge-small vectors in Qdrant) and by keywords (BM25). Dense search is the default for answers.
3. **Measurement (25 s).** I built 4,205 questions, human-written and LLM-written, split by paper so
   the test is not leaked. The baseline finds a right passage in the top five for 55% of held-out
   human questions.
4. **Models (30 s).** A fine-tuned embedder reached 71%. A reranker on the baseline's top 50 reached
   84%, and the off-the-shelf version of it 74%. Both fine-tuned models partly learned the
   benchmark's question format, and I measured how much. Answer correctness moved much less than
   retrieval.
5. **Serving (20 s).** A FastAPI service streams cited answers, and runs in a non-root container next
   to Qdrant. I checked its rankings against my offline evaluation; one check failed until I built a
   larger index graph. First-token time missed its target: 6.3 s against 2.5 s, mostly the local model reading the prompt (measured with the reranker on).
6. **Release (15 s).** A file in git says what is in production. CI recomputes the promotion decision
   from committed evidence. The first decision was "no".

Then stop and ask which part they want to go into.

### Likely questions

- **Why is your best model not the default?** The release gate is the only way to change the default,
  and the candidate failed one pre-written safety rule. Relaxing it after seeing the number would
  make the gate meaningless.
- **So was the reranker useless?** No. Retrieval and strict correctness both rose clearly. What is
  unproven is that it does not add more than 5 points of unsupported answers. I would audit the
  faithfulness judge and rerun on more fresh questions.
- **Is 0.84 realistic for a real user?** It is in-distribution: test questions use the same format as
  the training questions, with the paper title attached. Without the title the
  questions are much harder: Recall@5 falls from 0.842 to 0.497 when the reranker reads the raw
  question (stage 1 still used the title), and from 0.548 to 0.155 for the baseline retriever. Many
  of those questions do not say which paper they mean.
- **What would you do next?** Monitoring, drift checks and a retraining loop (Part 10), using the
  request and feedback logs that already exist. Cloud deployment is paused.
- **What did you get wrong?** I started from a claim about ML jargon that no experiment tested. I
  also had a judging bug that doubled the reported unsupported-answer rate (0.31 instead of 0.151)
  until a review caught it.
- **Did you write all of this yourself?** Answer truthfully about how you used AI coding agents, then
  show you understand a part by explaining one decision and one miss in detail. The audit labels were
  mostly produced by Claude, and you should say so if asked about the judge.

## Go deeper: read, then try it

### Read

- Lipton and Steinhardt, [Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341):
  mixing speculation with evidence, and crediting gains to the wrong cause.
- Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993): a short,
  standard way to state intended use and measured limits.
- Pineau et al., [Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206):
  the NeurIPS reproducibility checklist and what came of it.
- [ML Code Completeness Checklist](https://github.com/paperswithcode/releasing-research-code): what a
  research repository's front page and code should contain.
- GitHub, [About READMEs](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes):
  what belongs there, and how relative links and images resolve.

### Book

Chip Huyen, *Designing Machine Learning Systems*, ch. 11 (the human side of machine learning), and
*AI Engineering*, ch. 10 (architecture and user feedback). Chapter numbers are from memory; check
them.

### Try it

1. **Rebuild the results table from the metrics files (10 min).** Never quote a number you cannot
   trace. Save as `playground/part11_table.py` and run `uv run python playground/part11_table.py`
   from the repository root. It only reads committed files.

   ```python
   import json
   from pathlib import Path


   def load(path: str) -> dict:
       return json.loads(Path(path).read_text())


   ret = load("metrics/final_test_retrieval.json")["comparisons"]["qtr-hn"]["dense"]["qasper"]
   ms = load("metrics/reranker/test/base/ms-minilm.json")["comparison"]["qasper"]
   ft = load("metrics/reranker/test/base/ft-minilm.json")["comparison"]["qasper"]
   qtr = load("metrics/final_test_answers.json")["primary"]["correctness_strict"]
   rr = load("metrics/reranker/final_test_answers.json")["primary"]["correctness_strict"]

   rows = [
       ("off-the-shelf retriever", ret["recall@5"]["base"], qtr["a"]),
       ("fine-tuned retriever", ret["recall@5"]["candidate"], qtr["b"]),
       ("+ off-the-shelf reranker", ms["recall@5"]["candidate"], None),
       ("+ fine-tuned reranker", ft["recall@5"]["candidate"], rr["b"]),
   ]
   for name, recall, correct in rows:
       print(f"{name:26} recall@5={recall:.3f}  correctness={correct}")

   gate = load("metrics/release/r2/gate.json")
   print("r2:", gate["verdict"], gate["failed"])
   print("production:", load("configs/release.json")["production"])
   ```

   Compare with the front page. A last-digit difference is rounding. Then answer: which of these
   numbers would change if you re-chunked the corpus?
2. **Compare one paper with all papers (10 min).** With the API and Ollama running, ask "How does LoRA reduce
   the number of trainable parameters?" twice: once limited to the LoRA paper, once over all papers.
   Open each cited passage. Which claims does the passage support? Write one sentence you would say
   in an interview about the difference. Your wording and run will differ between attempts.
3. **Rehearse (15 min).** Record yourself giving the two-minute walkthrough without notes. Count the
   numbers you said. For each, name the file it comes from. Drop any you cannot place.
