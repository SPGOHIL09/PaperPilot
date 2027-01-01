# PaperPilot

**Ask questions about AI research papers and get answers that cite the passages they came from. Two fine-tuned retrieval models measured on held-out questions, and a release gate that decides which models go live. Runs on your own machine.**

<img src="docs/assets/demo.gif" width="800" alt="Demo: a question about BERT's token masking is asked, passages are retrieved, and an answer with numbered citations streams in">

About this recording:

- Run locally with the default production release: the off-the-shelf retriever, no reranker, `qwen2.5:7b` in Ollama.
- One question over all papers, with no paper selected: "How does BERT choose and replace tokens for masked language model pre-training?"
- I picked this question because the original paper is in the index and the answer can be checked against it. It is one selected run, not a measure of answer quality.
- Playback is sped up. In the real run, soon after the server started, the first token took 15.19 s and the whole answer 18.66 s.
- The page typesets common LaTeX math. A formula with a command it does not know stays as raw text.

## Results

Held-out test questions from [QASPER](https://huggingface.co/datasets/allenai/qasper), written by people. Higher is better.

| Setup | Right passage in the top 5 (Recall@5) | Answer correctness | Status |
|---|---|---|---|
| Off-the-shelf retriever, no reranker | 0.548 | 0.463 | **Production default** |
| Fine-tuned retriever | 0.712 | 0.495 (gain not significant) | Candidate |
| Off-the-shelf retriever + off-the-shelf reranker | 0.738 | not measured | Comparison only |
| Off-the-shelf retriever + fine-tuned reranker | **0.842** | 0.588 | Candidate; the release gate refused it |

Recall@5 uses 1,284 questions on 404 papers. Answer correctness uses 200 questions, is graded by a local LLM judge, and counts "I don't know" as wrong.

Read the numbers with these limits:

- **Intervals (95%, resampled by paper).** Recall@5 gain: +0.164 [0.139, 0.189] for the retriever, +0.294 [0.262, 0.326] for the fine-tuned reranker. Correctness gain: +0.033 [-0.021, 0.087] and +0.125 [0.057, 0.191].
- **Much of the reranker gain needs no training.** The off-the-shelf reranker alone gives +0.189, 64% of the test gain. A larger one (`bge-reranker-base`) gained less (+0.103) and was too slow (1.37 s at p95, against 0.178 s for the fine-tuned one).
- **The reranker was not run on top of the fine-tuned retriever.** Whether the two gains add up is unknown.
- **The test questions look like the training questions.** Every QASPER query ends with the paper's title in a fixed format, and both fine-tuned models trained on it. On the validation set, only about a third of the retriever's gain, and about 40% of the extra that fine-tuning adds to the reranker, is shown to be better question-to-passage matching.
- **The answer judge is only partly checked.** The correctness judge agreed with 25 of 30 labels, on the same 30 items it had been fixed against. 29 of the 30 labels were written by Claude rather than a person. The faithfulness judge was never audited.

Full results and caveats: [fine-tuned retriever](docs/parts/05-finetune-embedder.md#results), [reranker](docs/parts/06-reranker.md#results).

## What I built

- A data pipeline: 2,691 arXiv papers (cs.CL / cs.LG / cs.AI) parsed and split into 232,670 chunks, versioned with DVC.
- Search by meaning (dense vectors in Qdrant) and by keywords (BM25), with a fused hybrid mode. Answers use dense search by default; the `paperpilot search` command defaults to hybrid.
- An evaluation set of 4,205 questions (2,152 human-written, 2,053 LLM-written), split by paper so no paper is in two splits.
- A fine-tuned embedding model and a fine-tuned cross-encoder reranker, each chosen by a rule written before the results.
- A FastAPI service with cited answers, streaming and feedback logging, a web page, and a non-root CPU container next to Qdrant under Docker Compose.
- A release process: the production models are recorded in a file in git, CI recomputes the promotion decision from committed evidence, and a private image is pushed by digest, tested end to end, and only then tagged.

## What I learned

- **Better search did not mean equally better answers.** The fine-tuned retriever found the right passage much more often (+0.164), but answer correctness barely moved (+0.033, not significant).
- **Keep an off-the-shelf row.** Without it, I would have credited fine-tuning with the whole reranker gain.
- **A model can learn the benchmark's format.** Taking the headline number apart showed how much of it was that.
- **Check approximate search against exact search.** Qdrant's default index returned the same top 5 on 96.43% of questions, under my 98% bar. A larger index graph fixed it. I changed it after the failed run, and say so.
- **Review the evaluation code too.** The faithfulness judge was shown the wrong passage numbers. The unsupported-answer rate I had reported as 0.31 was 0.151.

## What did not pass

These are reported as they came out. Each one had a limit written down before the run, except the last, which is an open question.

- **The first release decision was "no".** The candidate with the fine-tuned reranker raised strict correctness by +0.180 [0.129, 0.233] on 339 validation questions never used for answers before (the reranker had been selected on retrieval results that include them), but failed one safety check. The old release stays. Its container parity and latency checks were not run.
- **The unsupported-answer check failed on interval width.** The rate went from 0.127 to 0.142. The upper end of the interval was +0.066, and the limit was below +0.05. A paired test finds no difference (p about 0.62). The sample was too small for the rule, so this shows neither harm nor safety. The same check also missed in the earlier test-set runs of both fine-tuned models.
- **Slow first token.** p95 of 6.26 s against a 2.5 s limit. A diagnostic showed the local model spends 4.76 s of a 4.78 s median reading the prompt. Both were measured with the fine-tuned reranker on; retrieval and reranking took about 0.3 s.
- **The starting hypothesis was not tested.** I expected off-the-shelf embedding models to struggle with ML jargon. No experiment isolated that.

## Walkthrough

1. Type a question. Optionally pick one paper under "Ask about one paper".
2. Press Ask. The retrieved passages appear first, while the model is still reading.
3. The answer streams in. Each `[n]` is a button that jumps to the passage it cites.
4. Below the answer are the timings and a yes/no feedback button. Feedback is written to a local log.

The page has a light and a dark theme:

| Light | Dark |
|---|---|
| <img src="docs/assets/ui-light.png" width="400" alt="Light theme: an answer about BERT's token masking with numbered citation chips and timings"> | <img src="docs/assets/ui-dark.png" width="400" alt="Dark theme: the same answer with numbered citation chips and timings"> |

## Architecture

```mermaid
flowchart LR
    subgraph Build["Build the index"]
        A[arXiv] --> B[Parse HTML or PDF] --> C[Chunk]
        C --> D[(Qdrant vectors)]
        C --> K[(BM25 keyword index)]
    end
    subgraph Train["Evaluate, train, release"]
        T[QASPER-train questions] --> F[Fine-tune retriever and reranker]
        F --> V[Evaluate on held-out questions]
        E[Evaluation questions] --> V
        V --> R[Release gate and release.json]
    end
    subgraph Serve["Answer a question"]
        U[Web page] --> G[FastAPI /v1]
        G --> D
        G -. hybrid or keyword mode .-> K
        D --> H[Rerank: off by default]
        H --> I[LLM via LiteLLM and Ollama]
        I --> U
        G --> L[Request and feedback logs]
    end
    C --> E
    R -->|chooses the models| G
    L -. planned .-> M[Part 10: monitoring, drift, retraining]
```

Everything drawn with a solid line is in the code. Monitoring, tracing, drift detection and retraining are not built.

## Roadmap

| # | Part | Status |
|---|------|--------|
| 0 | Project setup: uv, config, CLI, lint, tests, CI | ✅ |
| 1 | [Data ingestion](docs/parts/01-ingest.md) | ✅ |
| 2 | [Chunking and hybrid search](docs/parts/02-chunk-index.md) | ✅ |
| 3 | [Evaluation dataset](docs/parts/03-eval-dataset.md) | ✅ |
| 4 | [Baseline RAG with citations and judged answers](docs/parts/04-rag-baseline.md) | ✅ |
| 5 | [Fine-tuned embedding model](docs/parts/05-finetune-embedder.md) | ✅ |
| 6 | [Cross-encoder reranker](docs/parts/06-reranker.md) | ✅ |
| 7 | [Serving: API, web page, container](docs/parts/07-serving.md) | ✅ |
| 8 | [CI/CD, evaluation gate, model promotion](docs/parts/08-promotion-ci.md) | ✅ |
| 9 | Cloud deployment | ⬜ |
| 10 | Monitoring, drift detection, retraining loop | ⬜ |
| 11 | [Showcase: this page, results table, demo](docs/parts/11-showcase.md) | ✅ |

Each part has a write-up in [docs/parts/](docs/parts/): what it does, the concepts behind it, and the design trade-offs. New to RAG or MLOps? Start with the [concept guide](docs/concepts.md).

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). There is no shared data remote, so a fresh clone rebuilds the corpus from arXiv. The first build is slow, and the numbers above were measured on my build.

```bash
make install                 # Python 3.12 environment, ML extra, pre-commit hooks
cp .env.example .env         # defaults use local Ollama; a hosted LLM is optional
ollama pull qwen2.5:7b       # answer model (the evaluations also use llama3.1:8b)
make check                   # lint, types, tests

uv run dvc repro index       # download papers, chunk them, build the index
uv run paperpilot search "How are the LoRA matrices initialized?"

uv run --extra ml paperpilot serve api    # web page at http://127.0.0.1:8000, API docs at /docs
```

To run it in containers, or to try a fine-tuned candidate model, see the [serving write-up](docs/parts/07-serving.md). Candidate models are not in git; you have to train them first (Parts [5](docs/parts/05-finetune-embedder.md) and [6](docs/parts/06-reranker.md)).

## Tech stack

Python 3.12 · uv · PyTorch and sentence-transformers · Qdrant · bm25s · LiteLLM and Ollama · MLflow · DVC · FastAPI · plain JavaScript · Docker Compose · GitHub Actions and GHCR

## Data credits

- **QASPER** (Dasigi et al., 2021, [*A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers*](https://arxiv.org/abs/2105.03011), Allen Institute for AI) provides the human-written evaluation questions and evidence. It is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). PaperPilot's `data/eval/{val,test}.jsonl` contain questions and evidence text derived from it (queries are extended with the paper title; evidence is mapped to our chunks).

## Cloud deployment (paused)

PaperPilot runs on your own machine today. Cloud deployment is paused; the work lives on the `part-9-cloud-deploy` branch (draft PR) and is not part of `main`.
