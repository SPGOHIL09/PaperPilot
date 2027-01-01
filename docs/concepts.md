# PaperPilot concept guide

The big ideas behind the project, in the order the data flows through the system. Each section
says **what** the concept is, **why** it exists, and **where** PaperPilot uses it. The per-part
write-ups in [docs/parts/](parts/) go deeper and show the code.

| # | Concept | Built in |
|---|---------|----------|
| 1 | [The problem: why an LLM alone isn't enough](#1-the-problem-why-an-llm-alone-isnt-enough) | – |
| 2 | [RAG: Retrieval-Augmented Generation](#2-rag-retrieval-augmented-generation) | Parts 2–4 ✅ |
| 3 | [The corpus and why text quality matters](#3-the-corpus-and-why-text-quality-matters) | Part 1 ✅ |
| 4 | [Embeddings](#4-embeddings) | Part 2 ✅ |
| 5 | [Chunking](#5-chunking) | Part 2 ✅ |
| 6 | [Vector databases and nearest-neighbour search](#6-vector-databases-and-nearest-neighbour-search) | Part 2 ✅ |
| 7 | [Keyword search (BM25) and hybrid search](#7-keyword-search-bm25-and-hybrid-search) | Part 2 ✅ |
| 8 | [Reranking](#8-reranking) (bi-encoder vs cross-encoder, the recall ceiling, pointwise BCE, matching negatives to inference, latency budget, early stopping on a dev slice, template and label artifacts) | Part 6 ✅ |
| 9 | [Generation: grounded answers with citations](#9-generation-grounded-answers-with-citations) | Part 4 ✅ |
| 10 | [Evaluation: how you know it works](#10-evaluation-how-you-know-it-works) (eval sets, metrics, confidence intervals, LLM-as-judge, leakage, oracle ablation, tuning protocol, guardrails, bugs in the measurement code) | Part 3 ✅ (retrieval), Part 4 ✅ (answers) |
| 11 | [Fine-tuning the retriever](#11-fine-tuning-the-retriever) (contrastive loss and temperature, hard and false negatives, GradCache, training-data leakage, query-format shortcuts, pre-registered ship rule) | Part 5 ✅ |
| 12 | [MLOps: from notebook to production](#12-mlops-from-notebook-to-production) (incl. prompt versioning and cache keys, DVC staleness, run isolation, index manifest guard, model registry aliases and pyfunc models) | Parts 0, 1, 4 ✅, 5 ✅, 6 ✅, 7 ✅, 8 ✅; 9–10 planned |
| 13 | [Serving: from a model to a service](#13-serving-from-a-model-to-a-service) (API contracts and OpenAPI, SSE streaming and time to first token, liveness vs readiness, bounded concurrency and 429, exact vs HNSW search as measured, training-serving skew and parity tests, startup guards, container images, Compose, config-selected models and the private bundle) | Part 7 ✅ |
| 14 | [CI/CD and model promotion](#14-cicd-and-model-promotion) (the release manifest as source of truth, the pre-registered gate and blind rules, evidence integrity, fail closed, null results, publishing images by digest, rollback, thread tuning in the container) | Part 8 ✅ |
| 15 | [Showing results honestly](#15-showing-results-honestly) (baseline and status columns, comparison rows, what a demo proves, built versus planned) | Part 11 ✅ |

## How to use this guide

For each concept, before or while we build the part that uses it:

1. **Read the section here** (5 minutes) for the intuition.
2. **Go deeper** with one of the listed resources: a short article for the idea, a paper for
   where it came from, a book chapter for the full picture. You don't need all of them.
3. **Try it**: a small hands-on exercise (10–30 min) you run yourself. Doing it once makes the
   concept stick far better than reading, and gives you a concrete story for interviews
   ("I tested this myself and saw ...").

Put your experiment scripts in `playground/` (git-ignored, so they don't clutter the repo). To
use a library the project doesn't depend on yet, run with `--with`, e.g.
`uv run --with sentence-transformers python playground/embeddings.py`. The first run downloads
the model (~130 MB for bge-small).

### Bookshelf

Five books cover almost everything in this project. The first two are free online.

| Book | Best for | Free? |
|---|---|---|
| Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (2008), nlp.stanford.edu/IR-book | Search fundamentals: BM25, evaluation metrics | Yes |
| Jurafsky & Martin, *[Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)*, 3rd ed. draft | Embeddings, transformers, the IR / question-answering / RAG chapter | Yes |
| Alammar & Grootendorst, *Hands-On Large Language Models* (O'Reilly, 2024), [code](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models) | Embeddings, semantic search, RAG, training embedding models: closest to this project | No |
| Chip Huyen, *AI Engineering* (O'Reilly, 2025), [resources](https://github.com/chiphuyen/aie-book) | RAG, evaluating LLM systems, fine-tuning, production architecture | No |
| Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022), [resources](https://github.com/chiphuyen/dmls-book) | MLOps: data pipelines, deployment, monitoring, drift | No |

---

## 1. The problem: why an LLM alone isn't enough

Ask a plain LLM *"What rank does the LoRA paper use for GPT-3?"* and three things can go wrong:

- **It doesn't know.** An LLM only knows what was in its training data, up to a cutoff date.
  Papers from last month aren't in there.
- **It makes something up.** LLMs produce *plausible* text, not *verified* text. When it doesn't
  know, it often answers confidently anyway ("hallucination").
- **It can't show its source.** Even when it's right, you can't check where the claim came from.

Why not just paste all the papers into the prompt? 2,000 papers × ~10,000 tokens each is about
20 million tokens. The generator we use (local qwen2.5:7b, run with `num_ctx` 8192; the model's native window is larger, but Ollama's `num_ctx` is what limits it) accepts about 8,192. Even if it fit, you
would pay for 20M tokens on every question, and models get worse at finding a detail in very
long inputs.

So we need a way to hand the LLM **only the few paragraphs that matter** for each question.

#### Go deeper
- **Read:** [Lost in the Middle](https://arxiv.org/abs/2307.03172) (Liu et al., 2023): LLMs use
  information at the start and end of a long prompt much better than in the middle. This is why
  "just paste everything in" fails even when it fits.
- **Book:** *AI Engineering*, ch. 2 (how foundation models work, why they hallucinate).
- **Try it:**
  1. Pick one of the most recent papers in your corpus (look in `data/raw/metadata.jsonl`).
     Ask an LLM (e.g. the [Groq playground](https://console.groq.com/playground)) a specific
     question about it *without* giving it the paper. Write down: does it admit it doesn't know,
     invent an answer, or refuse?
  2. After Part 1 has run, estimate the size of your corpus in tokens (≈ characters / 4):
     ```bash
     uv run python -c "import json; n=sum(len(l) for l in open('data/processed/papers.jsonl')); print(f'{n/4/1e6:.1f}M tokens')"
     ```
     Compare it with the model's 128k context window.

## 2. RAG: Retrieval-Augmented Generation

RAG = **search first, then answer**. Instead of asking the LLM to remember, you look up the
relevant passages and give them to it with the question. Think of it as an open-book exam: the
LLM is the student, the retriever is the person who finds the right pages.

It has two phases:

```mermaid
flowchart LR
    subgraph Offline["Offline: build the index once (Parts 1-2)"]
        P[Papers] --> C[Split into chunks] --> E[Embed each chunk] --> DB[(Vector DB)]
    end
    subgraph Online["Online: every question (Part 4)"]
        Q[Question] --> QE[Embed question] --> S[Search DB<br/>top-k chunks]
        S --> R[Rerank] --> L[LLM writes answer<br/>from those chunks] --> A[Answer + citations]
    end
    DB -.-> S
```

- **Offline (indexing):** turn every paper into small pieces (chunks), convert each to a vector
  (embedding), store the vectors in a database. Done once, and again when papers are added.
- **Online (query):** convert the question to a vector, find the chunks whose vectors are
  closest, optionally reorder them more carefully (rerank), and put the best 5 in the prompt.

The key insight: **the quality of a RAG system is mostly decided by retrieval.** If the right
paragraph isn't in the top 5, even the best LLM can't answer. That's why PaperPilot spends most
of its effort on retrieval: clean text (Part 1), good chunks and hybrid search (Part 2),
measuring retrieval (Part 3) and fine-tuning the retriever (Part 5).

*Measured in Part 4 ✅* ([04-rag-baseline.md](parts/04-rag-baseline.md)): on 200 QASPER val
questions (qwen2.5:7b, dense, k=5) the retrieval hit rate is 0.47, and strict answer correctness
(judge `correct-v2`) is 0.697 when retrieval hit but 0.222 when it missed. Giving the generator the
gold chunks instead ("oracle context") raises strict correctness from 0.445 to 0.625 (gap +0.180
[0.111, 0.246]; under the lenient `correct-v1` judge, 0.600 to 0.720, gap +0.120 [0.055, 0.183]: the
judge moves the level, both agree on the direction). That is the evidence behind the sentence above.
Part 4's baseline has no reranker (dense search, k=5). The "Rerank" box in the diagram was built in
Part 6 (section 8): reranking the dense top 50 with a fine-tuned cross-encoder raised held-out
QASPER Recall@5 from 0.548 to 0.842, but the default stays "no reranker": Part 8's release gate
refused it (14.5).

**Where it lives in the architecture** ([README](../README.md#architecture)): the "Build the index"
box is the offline phase; the "Answer a question" box (FastAPI → Qdrant → optional rerank → LLM) is
the online phase. *Built in Part 7
✅* ([07-serving.md](parts/07-serving.md), section 13): the online phase is now an HTTP service
(`POST /v1/ask` and a streamed `POST /v1/ask/stream`) that calls the same retriever, reranker and
RAG code as the CLI and the evals, and returns cited passages with timings. The default is still
"no reranker" (Part 8).

#### Go deeper
- **Read:** the original [RAG paper](https://arxiv.org/abs/2005.11401) (Lewis et al., 2020).
  Read the abstract, Figure 1 and the introduction; skip the training math. Then Anthropic's
  [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) post, a very
  readable tour of a modern RAG stack (embeddings + BM25 + reranking, the same design as ours).
- **Book:** *AI Engineering*, ch. 6 ("RAG and Agents"); *Hands-On LLMs*, ch. 8 (semantic search
  and RAG); *Speech and Language Processing*, the IR / question answering / RAG chapter.
- **Try it, "RAG by hand":** this is the whole system done manually, in 15 minutes.
  1. Ask an LLM: *"In LoRA, how are the matrices A and B initialized, and why?"* Save the answer.
  2. Open the LoRA paper on [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.09685), find the
     paragraph that answers it (Ctrl-F "initialization"). You just did **retrieval**.
  3. Paste: *"Answer only from this passage and quote it: <paragraph>. Question: ..."*. You just
     did **augmented generation**. Compare the two answers: which one could you verify?
  4. Repeat with a recent paper from your corpus that the LLM can't know.

  Steps 2–3 are exactly what Parts 2 and 4 automate.

## 3. The corpus and why text quality matters

*Built in Part 1 ✅. Deep dive: [01-ingest.md](parts/01-ingest.md).*

The **corpus** is the set of documents the system can answer from: here, 2,691 arXiv papers in
cs.CL / cs.LG / cs.AI (`metrics/ingest.json`). A RAG system can't retrieve what isn't in the index, and it retrieves
badly if the text is broken (garbled math, references mixed into the body, two columns
interleaved). So Part 1 parses arXiv's HTML (structured, from the LaTeX source) instead of PDFs
where possible, keeps section structure, and validates every record against a schema.

#### Go deeper
Resources and exercises for this part (HTML vs PDF, rate limits, idempotency, schemas, DVC)
are in [01-ingest.md → Go deeper](parts/01-ingest.md#go-deeper-read-then-try-it).

## 4. Embeddings

*Built in Part 2 ✅. Deep dive: [02-chunk-index.md](parts/02-chunk-index.md).*

An **embedding** is a list of numbers (a vector) that represents the *meaning* of a piece of
text. An embedding model is trained so that texts with similar meaning get vectors that point in
similar directions.

```
"How does LoRA reduce trainable parameters?"   → [0.12, -0.40, 0.88, ...]  (384 numbers)
"LoRA freezes W and learns a low-rank BA ..."  → [0.10, -0.35, 0.91, ...]  close → similar
"We collected 10k tweets about elections ..."  → [-0.70, 0.22, 0.05, ...]  far → unrelated
```

**Cosine similarity** measures closeness: 1 means same direction (same meaning), 0 means
unrelated. Search becomes geometry: "find the chunk vectors closest to the question vector."

Notice the question and the answer share few exact words ("reduce trainable parameters" vs
"freezes W ... low-rank"), yet they end up close. That's the advantage over keyword search:
embeddings match **meaning**, not spelling.

PaperPilot uses `BAAI/bge-small-en-v1.5` (`settings.embedding_model`): small (33M parameters,
384-dim vectors, up to 512 tokens of input), fast on a laptop, and good for its size. Because
the question and the chunks are embedded *separately* by the same model, it's called a
**bi-encoder**. That's what makes it fast: chunk vectors are computed once, offline.

The weakness, and the reason for Part 5: a general model has seen little ML jargon. It may not
know that "PEFT", "adapters" and "LoRA" are closely related, or that "RLHF" and "PPO from human
preferences" mean the same thing.

*Measured in Part 5 ✅* ([05-finetune-embedder.md](parts/05-finetune-embedder.md)): fine-tuning
this model on question/passage pairs raised QASPER test Recall@5 from 0.548 to 0.712, but a larger
off-the-shelf model (`bge-base`) gained nothing measurable (+0.011 [-0.016, 0.037]) and much of the
fine-tuning gain is the model learning the query format (see 11.5). Part 5 did **not** test the
jargon hypothesis above (no experiment isolates domain vocabulary); what it measured were
question-to-passage matching and the query format.

#### Go deeper
- **Read:** Simon Willison, [Embeddings: what they are and why they matter](https://simonwillison.net/2023/Oct/23/embeddings/)
  (best plain-English intro); Jay Alammar, [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/)
  (where the idea came from, with pictures). Papers: [Sentence-BERT](https://arxiv.org/abs/1908.10084)
  (how bi-encoders are built) and [C-Pack / BGE](https://arxiv.org/abs/2309.07597) (the model we
  use). Browse the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) to see how
  embedding models are compared.
- **Book:** *Speech and Language Processing*, "Vector Semantics and Embeddings" chapter;
  *Hands-On LLMs*, ch. 2 (tokens and embeddings).
- **Try it:** save as `playground/embeddings.py`, and **write down the order you expect before
  running it**:
  ```python
  from sentence_transformers import SentenceTransformer

  model = SentenceTransformer("BAAI/bge-small-en-v1.5")
  query = "How does LoRA reduce the number of trainable parameters?"
  docs = [
      "We freeze the pretrained weights and inject trainable low-rank matrices B and A into each layer.",
      "Adapters insert small bottleneck layers between the frozen layers of a transformer.",
      "QLoRA backpropagates through a frozen 4-bit NF4-quantized model into LoRA adapters.",
      "We collected 10,000 tweets about the 2020 election and annotated their sentiment.",
  ]
  vecs = model.encode([query, *docs], normalize_embeddings=True)
  print(vecs.shape)  # (5, 384): one 384-number vector per text
  for doc, score in zip(docs, vecs[1:] @ vecs[0]):  # dot product of unit vectors = cosine
      print(f"{score:.3f}  {doc}")
  ```
  Run `uv run --with sentence-transformers python playground/embeddings.py`. Then experiment:
  - Rewrite the first doc with no shared words ("the original network stays fixed; only two small
    matrices are learned"). Does it still rank first?
  - BGE recommends prefixing short queries with
    `"Represent this sentence for searching relevant passages: "`. Add it: do the scores change?
  - Jargon test: compare `"PEFT"` with `"parameter-efficient fine-tuning"`, and `"RLHF"` with
    `"learning from human preference comparisons"`. Low scores here are what Part 5 fixes.

## 5. Chunking

*Built in Part 2 ✅. Deep dive: [02-chunk-index.md](parts/02-chunk-index.md).*

**Chunking** splits each paper into passages of a few hundred tokens before embedding. Why not
embed whole papers?

- The model reads at most 512 tokens; the rest would be cut off.
- One vector for a whole paper averages everything together, so the one paragraph that answers
  the question gets diluted.
- The LLM should receive the *relevant paragraph*, not 10,000 tokens.

The trade-off:

| Chunks too small | Chunks too large |
|---|---|
| Lose context ("it improves by 3%": what does?) | Mix several topics, vector gets blurry |
| More chunks to search | Fewer, but each is less precise |

Common tricks, used in Part 2: **overlap** between neighbouring chunks so a sentence cut at a
boundary appears in both; **structure-aware** splitting on the section boundaries Part 1 kept;
and **prefixing the paper title and section heading** to each chunk so "it" has context.

*Consequence for evaluation (Part 3 ✅):* chunk ids are positions, so a new chunker renumbers
them. Part 3 therefore stores each question's evidence as *text* and maps it to chunk ids in one
rerunnable stage ([03-eval-dataset.md](parts/03-eval-dataset.md)).

#### Go deeper
- **Read:** Pinecone, [Chunking strategies for LLM applications](https://www.pinecone.io/learn/chunking-strategies/);
  the "contextual chunk" idea in Anthropic's [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
  (why adding context to each chunk helps).
- **Book:** *Hands-On LLMs*, ch. 8 (the chunking part of semantic search); *AI Engineering*,
  ch. 6 (chunking strategies).
- **Try it, before Part 2:** look at the sections Part 1 produced for LoRA and their sizes:
  ```bash
  uv run python -c "
  import json
  p = next(json.loads(l) for l in open('data/processed/papers.jsonl') if '\"2106.09685\"' in l)
  for s in p['sections']: print(len(s['text'].split()), 'words |', s['heading'])"
  ```
  Which sections are longer than ~380 words (about 512 tokens, bge's limit)? Open the longest one
  and mark by hand where you'd split it. Then take one sentence that only makes sense with its
  heading (e.g. one with "this", "it", "our method"), and decide what context a chunk needs.
  When we build the chunker in Part 2, compare its splits with yours.

## 6. Vector databases and nearest-neighbour search

*Built in Part 2 ✅. Deep dive: [02-chunk-index.md](parts/02-chunk-index.md).*

A **vector database** (we use **Qdrant**) stores vectors plus their metadata (paper id, section,
text) and answers "give me the k vectors closest to this one".

Comparing the query with every vector works for 50,000 chunks but not for 100 million. Vector
DBs use **approximate nearest neighbour (ANN)** indexes, most commonly **HNSW**: a layered graph
where each vector links to its neighbours, so a search hops through the graph toward the query
instead of scanning everything. "Approximate" means it can occasionally miss the true closest
vector, in exchange for being orders of magnitude faster.

Qdrant also supports **filters** (e.g. only papers after 2023, only cs.CL) and **sparse vectors**
for keyword search. We keep keyword search in a separate BM25 library instead: in Qdrant's
embedded mode (no server; Parts 2 to 6 use it) sparse search was ~20× slower than dense
search. Embedded mode also searches by brute force; HNSW is what the Qdrant *server* builds.
Details in [02-chunk-index.md](parts/02-chunk-index.md#why-two-engines-qdrant--bm25s-instead-of-one).

*Measured in Part 7 ✅* ([07-serving.md](parts/07-serving.md#parity-a-miss-here-blocks-the-pr), 13.5):
"approximate" is not a footnote. Searching the same 868 QASPER val questions through a Qdrant
server with its default HNSW settings returned a different top-5 set for 31 of them (96.43% the
same, under the 98% bar) and lost 0.0069 Recall@5; exact (embedded) search reproduced the offline
ranking for 868 of 868. A bigger graph (`m=32`, `ef_construct=512`) closed the gap, at about 3
minutes of build time. The server answers in a p95 of 25.1 ms and the embedded index in 279 ms
(first run: 16.0 and 148 ms; latency varied between runs, 13.11), but that is not a clean
exact-versus-HNSW timing (see 13.5).

#### Go deeper
- **Read:** Qdrant, [What is a vector database?](https://qdrant.tech/articles/what-is-a-vector-database/);
  Pinecone, [HNSW explained](https://www.pinecone.io/learn/series/faiss/hnsw/) (with diagrams);
  the [HNSW paper](https://arxiv.org/abs/1603.09320) (Malkov & Yashunin) if you want the details.
- **Book:** *Hands-On LLMs*, ch. 8 (nearest-neighbour search and vector databases).
- **Try it:**
  1. Brute force first. Time an exact search over 100k random 384-dim vectors:
     ```bash
     uv run --with numpy python -c "
     import numpy as np, time
     X = np.random.randn(100_000, 384).astype('f4'); X /= np.linalg.norm(X, axis=1, keepdims=True)
     t = time.time(); top = np.argsort(-(X @ X[0]))[:5]; print(top, f'{(time.time()-t)*1000:.0f} ms')"
     ```
     Multiply by 1,000 for 100M vectors, then by your queries per second. That's why ANN exists.
  2. Run Qdrant locally (`docker run -p 6333:6333 qdrant/qdrant`), follow the
     [Qdrant quickstart](https://qdrant.tech/documentation/quickstart/), and open the dashboard at
     http://localhost:6333/dashboard. You'll use the same API in Part 2.

## 7. Keyword search (BM25) and hybrid search

*Built in Part 2 ✅. Deep dive: [02-chunk-index.md](parts/02-chunk-index.md).*

**BM25** is the classic search-engine ranking: a document scores high if it contains the query's
words, especially **rare** words (appearing in few documents), and it doesn't reward repetition
endlessly. No neural network involved.

Embeddings and BM25 fail in opposite ways:

| Query | Embeddings | BM25 |
|---|---|---|
| "ways to adapt a big model cheaply" | ✅ finds LoRA, adapters | ❌ few exact words match |
| "QLoRA NF4 quantization" | ❌ rare tokens are blurry in the vector | ✅ exact rare terms match |

Research papers are full of exact names (model names, datasets, acronyms), so we use **hybrid
search**: run both, then merge the two ranked lists. A simple, robust merge is **Reciprocal Rank
Fusion (RRF)**: each chunk scores `1/(60 + rank)` in each list, and the scores are summed. A chunk
ranked well by both rises to the top. RRF uses only ranks, so you never have to compare a cosine
score with a BM25 score, which are on different scales.

In PaperPilot: each retriever passes its top 50 to `rrf()` in
[search.py](../src/paperpilot/indexing/search.py), and `paperpilot search --mode dense|bm25|hybrid`
lets you compare the three.

*Measured in Part 3 ✅* (val split, Recall@5, [details](parts/03-eval-dataset.md#results)): on
human-written QASPER questions dense 0.514, hybrid 0.472, BM25 0.384; on LLM-written synthetic
questions BM25 0.800, hybrid 0.762, dense 0.616. The order flips because synthetic questions
share words with their passages. So "hybrid is the safe default" holds on single examples but has
not (yet) beaten dense alone on the human benchmark: weighting the lists is still untested. Part 6
tried the other idea, reranking (section 8), but only on the dense top 50; reranking the hybrid
top 50 was not measured.

#### Go deeper
- **Read:** the [RRF paper](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) (Cormack et
  al., 2009, 2 pages); [BEIR](https://arxiv.org/abs/2104.08663) (Thakur et al., 2021), the
  benchmark that showed BM25 still beats many neural retrievers on new domains. That is the
  motivation for hybrid search and for fine-tuning.
- **Book:** *Introduction to Information Retrieval*, ch. 6 (tf-idf scoring) and section 11.4.3
  (Okapi BM25).
- **Try it:** save as `playground/bm25.py`, reusing `docs` from the embeddings exercise:
  ```python
  import re
  from rank_bm25 import BM25Okapi

  docs = [...]  # same four docs as in playground/embeddings.py
  tokenize = lambda text: re.findall(r"\w+", text.lower())
  bm25 = BM25Okapi([tokenize(d) for d in docs])
  for q in ["qlora nf4", "ways to adapt a big model cheaply"]:
      print(q, bm25.get_scores(tokenize(q)).round(2))
  ```
  Run with `uv run --with rank-bm25 python playground/bm25.py`, and compare the rankings with
  the embedding scores for the same queries. Then **write RRF yourself**:
  `def rrf(rankings: list[list[int]], k: int = 60) -> list[int]`, which takes several ranked
  lists of doc indices and returns the fused order. Combine the BM25 and embedding rankings.
  It's about 6 lines, and you'll see it again in Part 2.

## 8. Reranking

*Built in Part 6 ✅ (`src/paperpilot/reranking/`). Deep dive: [06-reranker.md](parts/06-reranker.md).
Part 4's baseline has no reranker (dense search, k=5, [04-rag-baseline.md](parts/04-rag-baseline.md));
the default stays `none` until Part 8.*

Retrieval is a **recall** step: cast a wide net quickly (top 50). **Reranking** is a **precision**
step: look carefully at those 50 and pick the best 5.

*Measured in Part 6 ✅:* a cross-encoder fine-tuned on QASPER-train (`ft-minilm`, 22.7M parameters)
reranking the `base` dense top 50 raises Recall@5 on the 1,284 held-out QASPER test questions from
0.548 to 0.842 (+0.294 [0.262, 0.326]) at a p95 of 0.178 s per query; MRR@10 0.356 to 0.662. The
off-the-shelf `ms-minilm` alone gives +0.189 on test; the larger `bge-rr-base` is slower than the
1.0 s limit and gains less. *Part 7 ✅ serves it* (`PAPERPILOT_RERANKER=ft-minilm`, labelled
`candidate` in every response; the default stays `none`): the API's top-5 set equals the offline
`ft-minilm` rows for 867 of 868 QASPER val questions (13.6), at a search p95 of 209.0 ms on MPS and
1,019 ms on CPU in the rerun (976 ms in the first run; above Part 6's 1.0 s flag, report-only; 13.4 and [07-serving.md](parts/07-serving.md#latency-and-footprint-a-miss-is-reported-not-hidden)).
The number needs the qualifiers of 8.7: the off-the-shelf model alone
is 53% of the val gain and 64% of the test gain (two thirds only when it reads the raw question
within the stage-1 paper), and of fine-tuning's extra +0.144 on val only about 40% is shown to be
question-to-passage matching. End to end on 200 val questions strict correctness rose from 0.445
to 0.613 (+0.168 [0.103, 0.231]) but the unsupported-answer guardrail failed on interval width, so
"no harm" is not established. Subsections: 8.1 bi-encoder versus cross-encoder, 8.2 the recall
ceiling, 8.3 the loss, 8.4 training negatives, 8.5 the latency budget, 8.6 early stopping on a dev
slice, 8.7 template and label artifacts.

### 8.1 Bi-encoder versus cross-encoder

A reranker is a **cross-encoder**: it reads the question and a chunk *together*, in one pass, and
outputs a relevance score. Seeing both at once lets it notice that "the rank used for GPT-3"
matches "we set r = 4 for GPT-3 175B" specifically.

| | Bi-encoder (retriever) | Cross-encoder (reranker) |
|---|---|---|
| Input | question and chunk separately | question + chunk together |
| Output | one vector each; the score is a cosine | one number (a logit) per pair |
| Precompute chunks? | Yes, offline | No, must run per question-chunk pair |
| Speed | Searches millions in ms | ~50 pairs per question is practical |
| Accuracy | Good | Better |

How it works in PaperPilot: the input is `[CLS] query [SEP] title / heading / chunk text [SEP]`
(`Chunk.embedding_text()`, the same text that is indexed), truncated at 512 tokens (0 of 52,650 val
pairs were truncated for the MiniLM models, 17 for `bge-rr-base`), one transformer pass, and the raw
logit is the score (`CrossEncoderReranker`, Identity activation, no sigmoid: only the order
matters). `RerankingSearcher` takes the retriever's top 50, scores all 50 and orders by that score
alone (ties by stage-1 rank, no fusion with the dense score).

The cost is the whole reason for two stages. MiniLM (22.7M parameters) scores 50 pairs in a p50 of
0.168 s on MPS, about 3.4 ms per pair; over the 232,670-chunk index that would be about 13 minutes
per query (an extrapolation, not a measurement). `bge-reranker-base` (278M parameters) takes 1.18 s
for the same 50 pairs.

#### Go deeper (8.1)
- **Read:** sentence-transformers, [Retrieve & Re-Rank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
  (this exact two-stage design, with code); Pinecone, [Rerankers and Two-Stage Retrieval](https://www.pinecone.io/learn/series/rag/rerankers/);
  [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085) (Nogueira & Cho, 2019), the
  paper that started it; [Multi-Stage Document Ranking with BERT](https://arxiv.org/abs/1910.14424);
  the [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) model card.
- **Book:** *Hands-On LLMs*, ch. 8 (the reranking section); *AI Engineering*, ch. 6 (RAG: retrieval
  optimization and reranking).
- **Try it:** `uv run --extra ml python playground/part6_try_it.py pairs` scores five passages with
  `ms-minilm` and with the bge-small bi-encoder and prints both orders. Does the order differ? Then
  read the timing: the bi-encoder embeds the documents once, the cross-encoder must process every
  pair for every new query. That cost difference is the whole reason for the two-stage design.
  (Without the project: `CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2").predict([(query, d)
  for d in docs])`.)

### 8.2 Retrieve-then-rerank and the recall ceiling

*Measured in Part 6 ✅ ([06-reranker.md](parts/06-reranker.md#stage-1-candidate-recall-the-ceiling)).*

A reranker only reorders what stage 1 hands it, so **the recall of stage 1 is a hard ceiling**.
PaperPilot's `base` dense candidates on QASPER val hit the gold chunk within the top 5 / 10 / 20 / 50 for
0.514 / 0.719 / 0.859 / 0.952 of the questions. No reranker of the top 50 can exceed 0.952 Recall@5;
42 of the 868 questions are unreachable. `ft-minilm` reaches 0.818, which is 0.860 on the 826
reachable ones. The depth is a trade-off against latency (cost grows with the number of pairs) and
distractors: depth 20 loses 0.047 on val and 0.035 on test, because half of `ft-minilm`'s
recoveries started at stage-1 ranks 6 to 10, 30% at ranks 11 to 20 and 19% at ranks 21 to 50. Depth
100 (more reach, more distractors, about twice the latency) was not tried.

A second consequence is where the headroom is. About 90% of the top-10 chunks come from the gold
paper, and of the 422 val misses 333 had a top 5 made entirely of the gold paper's chunks. So most
of the job is ordering passages **within one paper**, not finding the paper, which is why the
gain is large even though stage 1 is already good at finding papers.

#### Go deeper (8.2)
- **Read:** [BEIR](https://arxiv.org/abs/2104.08663) (re-ranking models do best zero-shot on
  average, at a high computational cost); Anthropic,
  [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (contextual
  embeddings + contextual BM25 + reranking cut the top-20 failure rate from 5.7% to 1.9%; the
  reranking step alone took it from 2.9% to 1.9%).
- **Book:** *AI Engineering*, ch. 6; *Introduction to Information Retrieval*, ch. 8 (evaluation:
  recall and precision at k).
- **Try it:** `uv run python playground/part6_try_it.py transitions` prints the candidate hit rate at
  5, 10, 20 and 50 and `ft-minilm`'s hit rate on the reachable questions. Then change the question:
  if you doubled the depth to 100, what would you need to measure before believing it helps? (The
  gain from recall and the loss from distractors both need a number.)

### 8.3 Pointwise binary cross-entropy versus contrastive and listwise losses

*Built in Part 6 ✅ ([trainer.py](../src/paperpilot/reranking/trainer.py)). Contrast with 11.1.*

Part 5's embedder used a **contrastive** loss: a softmax over the chunks in a batch, so the loss
depends only on how far the positive's score is above each of the others' (adding the same
constant to every score changes nothing). That is cheap for a bi-encoder, because each text is
encoded once and reused as a negative for every other query. A cross-encoder cannot do that: every
(query, passage) pair needs its own forward pass, so a batch of B queries against B passages would
cost B² passes. A cross-encoder is therefore trained on **explicit pairs or lists**.

Part 6 uses the simplest form, **pointwise binary cross-entropy (BCE)**: each (query, passage) pair is
an independent yes/no with label `y` (1 for a gold chunk, 0 for a sampled negative), and with the
sigmoid `s(z)` of the logit `z` the loss is `-[w y log s(z) + (1 - y) log(1 - s(z))]`. The training
set has 15,728 pairs: 2,554 positive and 13,174 negative (1.36 gold chunks per query on average, 7
negatives per query), so `pos_weight` `w` = 13,174 / 2,554 = 5.158 makes the positives weigh as
much as the negatives (2,554 x 5.158 = 13,174). The effect on a model that knows nothing: it would
best predict 0.162 (the share of positives) without the weight and 0.5 with it. The gradient on a
logit is `s(z) - y` (times `w` for a positive), so a negative is pushed down in proportion to how
high it scores in absolute terms.

Alternatives: **pairwise** losses (RankNet: for a positive and a negative, `-log s(z_pos - z_neg)`)
and **listwise** losses (a softmax over all candidates of a query, as in ListNet; the contrastive
loss of Part 5 is the same idea). They look at the order inside one query, so adding 3 to every
score of a query changes nothing, whereas BCE also trains the absolute scale of the scores. For a
ranker the scale does not matter, so a listwise loss is a natural thing to try. Part 6 did **not**:
BCE is the sentence-transformers default for labelled pairs, and neither the loss nor `pos_weight`
was ablated, so the grid says nothing about whether another loss would do better (listed as future
work).

#### Go deeper (8.3)
- **Read:** Hugging Face, [Training and Finetuning Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-reranker)
  (BCE with `pos_weight` and hard negatives, the setup used here); sentence-transformers
  [cross-encoder losses](https://www.sbert.net/docs/package_reference/cross_encoder/losses.html)
  (BCE next to the listwise losses); Burges,
  [From RankNet to LambdaRank to LambdaMART](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/)
  (pairwise and listwise ranking).
- **Book:** *Introduction to Information Retrieval*, section 15.4 (machine learning for ranking).
- **Try it:** `uv run python playground/part6_try_it.py bce`. Predict the best constant probability
  with and without the weight before you run it. Then compare BCE and a softmax cross-entropy on a
  clear win, a near-tie, and the clear win shifted by +3: which loss notices the shift, and why does
  that matter (or not) for a ranker?

### 8.4 Matching the training negatives to the inference candidates

*Built in Part 6 ✅ ([data.py](../src/paperpilot/reranking/data.py)). Builds on 11.2.*

A model learns to separate what it is shown. At inference the reranker sees the retriever's top 50:
about half from the gold paper (48.6% on QASPER val) and the rest near misses from other papers.
If it is trained on random chunks it learns topic matching, which the retriever already does, and
never learns to order passages inside a paper. (That last point is the usual argument; Part 6 did
not run a random-negatives ablation.) So Part 6 trains on negatives that come from the same place:
for each QASPER-train query, the `base` model's top 50 over the training pool, filtered by Part 5's
rules 1 to 4 (not a positive; not within one chunk of a positive; evidence coverage under 0.3; no
verbatim short answer), then **7 sampled uniformly**, not the hardest 7. Result: 41% of the 13,174
training negatives are from the query's own paper (papers have about 87 chunks on average, `metrics/chunk.json`), close to what the
retriever hands over. Differences from Part 5: depth 50 (the inference depth) instead of 100, and
the 0.95 x positive-score margin (rule 5) is **off**, because that rule would remove the closest
candidates, which are exactly the ones the reranker must learn to rank (my reading of the
protocol). The price is a higher false-negative risk, so the blind audit mattered: 0 clear false
negatives and 3 borderline out of 40 (at most 7.5%, against a 15% bar; labelled by Claude, with
passages truncated to about 650 characters). Rule 2 still excludes neighbours of a positive, which
leaves a weakness: 53 of `ft-minilm`'s 158 val misses have a chunk adjacent to a gold chunk in the
top 5 (an upper bound for chunk-boundary errors).

The same principle applies to the dev slice and to the query: the example keeps the query as
received, with its ` (paper: "<title>")` suffix, because that is what the reranker sees at search
time.

#### Go deeper (8.4)
- **Read:** the 11.2 list ([RocketQA](https://arxiv.org/abs/2010.08191), [ANCE](https://arxiv.org/abs/2007.00808),
  [NV-Retriever](https://arxiv.org/abs/2407.15831)); Hugging Face,
  [Training and Finetuning Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-reranker)
  (hard-negative mining for rerankers).
- **Book:** *Hands-On LLMs*, ch. 10 (hard negatives).
- **Try it:** open `playground/reranker_audit_labelled.jsonl` (the 40 audited triples, with the
  labeller's notes) and label ten yourself before reading the labels: does the passage answer the
  question? Then load `data/train/reranker/examples.jsonl` and plot a histogram of
  `negative_ranks` (the stage-1 ranks of the sampled negatives): are they spread over 1 to 50 or
  clustered at the top, and what would training on only the top 10 do?

### 8.5 A latency budget as a ship-rule condition

*Built in Part 6 ✅ ([select.py](../src/paperpilot/reranking/select.py)). Extends 11.6.*

An accurate reranker that makes the answer slow is not shippable, so Part 6 added a fifth condition
to Part 5's ship rule: **p95 latency at most 1.0 s per query at N=50 candidates**, measured on this
Mac (in code the rule is only satisfied by a measurement made on MPS; a run on another device fails
it with a reason). The latency is the time inside `reranker.score` for one query's 50 pairs (it
includes a tokenizer pass that counts truncated pairs), after one untimed warm-up query, with
retrieval and chunk loading excluded. **p95** (the value 95% of queries stay
under; nearest rank) is used instead of the mean because users notice the slow tail. Measured on
val: `ms-minilm` 0.177 s, `ft-minilm` 0.200 s, `bge-rr-base` **1.380 s**, so `bge-rr-base` was
ineligible. Honest reading: it also gained less (+0.105 against +0.304), so the rule did not
change the winner; it documented why the 278M model was out. On test the p95s were 0.182, 0.178
and 1.368 s. Not measured: CPU latency, concurrency, batching across queries. In the val answer
run the p95 of the whole answer rose 1.2x (8.3 s to 10.0 s) and passed Part 4's 2.0x guardrail;
the reranker's own 0.2 s is a small part of that and the remainder was not decomposed.

The general idea: put **cost** into the ship rule before looking at results (a model can be better
and still lose), and measure the tail, not the average. As with the other thresholds, the 1.0 s
lives as a constant in code, so a config change cannot move the goalposts.

#### Go deeper (8.5)
- **Read:** Jeff Dean and Luiz Barroso, [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/)
  (why p95/p99 matter more than the mean); sentence-transformers
  [pretrained cross-encoders](https://www.sbert.net/docs/cross_encoder/pretrained_models.html) (the
  speed/accuracy trade-off across models).
- **Book:** *Designing Machine Learning Systems*, ch. 7 (deployment, latency); *AI Engineering*,
  ch. 9 (inference optimization).
- **Try it:** read `metrics/reranker/val/base/ft-minilm.json`: compare `p50`, `p95` and `max`. Then
  open `metrics/reranker_selection.json` and set the latency limit to 2.0 s by hand: which
  rerankers are eligible, and does the winner change? (Rerun `uv run --extra ml python
  playground/part6_try_it.py pairs` to see the per-pair cost on your machine.)

### 8.6 Early stopping on a train-side dev slice

*Built in Part 6 ✅ ([trainer.py](../src/paperpilot/reranking/trainer.py)). Builds on 10.9.*

**Early stopping** (or checkpoint selection) means evaluating during training and keeping the best
checkpoint instead of the last one, so a model that starts to overfit is not shipped. The evaluation
needs data the model did not train on, and it must not be the data that **selects** between models
(val), or the selection is contaminated. Part 6 holds out a **dev slice**: about 10% of the QASPER-train
papers (a hash threshold of 0.1 on the paper id, stable, no seed, so adding papers does not
reshuffle it; 81 of 887 papers, 9.1%), 210 dev queries on 75 papers. Chunks of dev papers are never training negatives and the data
stage raises if a training example touches a dev paper. Every quarter epoch (246 steps) the
reranker is scored with nDCG@10 on each dev query's negatives (7 for 209 of the 210 queries, 4 for
one) plus its positives, and
`load_best_model_at_end` keeps the best step. It picks a checkpoint, never a configuration.

What it showed: dev nDCG@10 went 0.843 (the off-the-shelf model at step 0) to 0.898; 94% of that was
reached after epoch 1; the last four evaluations differ by 0.004; the kept step (1966) beats step
1722 by 0.0001, a tie, and the learning rate decays linearly to zero at the last step so late
checkpoints are nearly identical by construction. So here the mechanism did not matter (the two
seed retrains kept steps 1476 and 1722, and all three runs landed within 0.006 of each other on val). Limits: the
dev task is easy (8 documents per query, 62% of negatives from other papers; step 0 already scores 0.843, whereas on val's 50
candidates the off-the-shelf `ms-minilm` scores 0.488 nDCG@10), and with 210 queries its standard error is about 0.015, so it cannot rule out that a
third epoch helps val (at most about +0.01 expected). A flat dev curve says "no overfitting
visible here", not "optimal".

#### Go deeper (8.6)
- **Read:** Transformers [Trainer](https://huggingface.co/docs/transformers/main_classes/trainer)
  (`eval_strategy`, `load_best_model_at_end`, `metric_for_best_model`); Hugging Face,
  [Training and Finetuning Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-reranker)
  (the `CrossEncoderRerankingEvaluator`).
- **Book:** Goodfellow, Bengio and Courville, *Deep Learning*, section 7.8 (early stopping);
  *Designing Machine Learning Systems*, ch. 6.
- **Try it:** open `metrics/reranker/train-ft-minilm.json` and plot `dev_curve` and `loss_curve`
  (nine and seven points). At which step would you have stopped? Then look at the two seed files
  (`train-ft-minilm-seed14.json`, `-seed15.json`) and their `best_step`: does the choice of
  checkpoint matter for the val result (`metrics/reranker/val/base/ft-minilm-seed14.json`)?

### 8.7 Lessons: the query template and the label artifact

*Found in Part 6 ✅ (post hoc, val; [06-reranker.md](parts/06-reranker.md#post-hoc-analysis-val-only)). Extends 11.5.*

A fine-tuned reranker, like Part 5's embedder, learns the benchmark's habits as well as the task. Two
of them showed up:

1. **The query template.** Every QASPER query ends in ` (paper: "<title>")`. Within one paper every
   chunk carries the same title, so the suffix tells chunks of that paper apart not at all, yet it
   changes the question the model reads. Measured within the stage-1 top paper (CPU re-scored): the
   suffix **hurts** the off-the-shelf `ms-minilm` (0.713 with the raw question, 0.664 with the full
   query, -0.050 [-0.074, -0.026]) and slightly **helps** the fine-tuned `ft-minilm` (0.782 to 0.804,
   +0.022 [0.001, 0.043]). The global "raw question" view (reranker reads the question without the
   title over all 50 candidates) is a poor test: every reranker falls against its own full-query
   score (`ft-minilm` -0.370 on val) and all three end up below no reranking, because without the
   title the question does not say which paper it is about. That measures paper-finding, a floor like
   Part 5's raw view, and is not evidence of format learning.
2. **The abstract artifact.** QASPER marks evidence in the full text, which excludes the abstract, so
   an Abstract chunk is gold for 0.21% of QASPER positives (4.3% on synthetic). There is a deeper
   reason as well: QASPER's question writers saw only the title and abstract, so they asked about
   things the abstract does not say. `ft-minilm` learned
   not to rank abstracts first (6.6% of its top-5 slots against about 13% for the others), a habit
   that earns points on QASPER and costs a little on synthetic questions. A section prior estimated
   on QASPER-train alone, with no model, gets +0.018 to +0.083 on QASPER across four values of its one
   parameter alpha (best +0.083 at alpha 0.5; picking the best alpha would be a val choice) and loses
   0.02 to 0.06 on synthetic. So up to about a quarter of the size of `ft-minilm`'s gain is available
   from "where QASPER answers usually are", a prior that does not transfer.

Decomposition (val, post hoc, approximate): of the headline +0.304, about +0.007 is keeping only the
stage-1 paper, **+0.192 an off-the-shelf cross-encoder reading the raw question**, +0.069
fine-tuning, +0.036 the full templated query. Fine-tuning's +0.144 over the same model off the
shelf splits roughly into 40% matching, 30% avoiding abstracts, 30% template coping, and on
synthetic questions it adds +0.016, not significant. The lesson of 11.5 repeats: **take the headline
apart before you quote it, and keep an off-the-shelf row of the same model so "fine-tuning helps"
has something to be measured against.** The honest sentence is "+29 points of Recall@5 on held-out
QASPER test; the off-the-shelf cross-encoder alone gives +19; on val, fine-tuning's extra +14 points
is about 40% shown to be question-to-passage matching (about +0.06), the rest avoiding abstracts and
coping with the query template". (The +19 and the val split are different measurements; do not add
them.)

#### Go deeper (8.7)
- **Read:** [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780);
  [QASPER](https://arxiv.org/abs/2105.03011) (how the evidence was annotated, which explains why the
  abstract is almost never gold); the 11.5 list.
- **Book:** *Designing Machine Learning Systems*, ch. 8 (distribution shift).
- **Try it:** `uv run --extra ml python playground/part6_try_it.py suffix --n 100` ranks the chunks
  of the stage-1 top paper with and without the title suffix for `ms-minilm` and `ft-minilm` (CPU, a
  few minutes). Expect `ms-minilm` to prefer the raw question and `ft-minilm` the full query. Then
  count how often each model puts an Abstract chunk first (the section is in `chunks.jsonl`):
  does the fine-tuned model avoid it?

## 9. Generation: grounded answers with citations

*Built in Part 4 ✅. Deep dive: [04-rag-baseline.md](parts/04-rag-baseline.md).*

The final step builds a **prompt**: instructions + the top chunks (each numbered, with its paper
title and section) + the question. The instructions tell the LLM to answer **only from the given
passages**, cite them as `[n]` (the passage number), and reply exactly `I don't know.` if the
passages don't contain the answer. This is called **grounding**: the answer is tied to retrieved
evidence, which reduces hallucination and lets the user check every claim. Numbered citations are
machine-checkable: `parse_citations` maps each `[n]` to a chunk id, so code can ask "did it cite a
gold chunk?" and "did it cite a passage that was never given?" (`invalid_citations`).

All LLM calls go through **LiteLLM**, a library that gives one interface to many providers. The
model is a config string (`settings.llm_model`). Part 4 runs `ollama_chat/qwen2.5:7b` locally
(temperature 0, 300 max tokens, `num_ctx` 8192 so Ollama does not silently cut the prompt); a
hosted model needs only a different string. Why local: a Groq free tier's daily token limits make
~2k-token prompts x hundreds of questions x 2 contexts, plus judging, impractical, and the Colab
credits for the Part 3 vLLM route ran out; local is free, offline and cache-friendly (calls still go
through the `llm_rpm` limiter). The generator (Qwen) and the judge (Llama) are different families.

What the baseline showed: prompt version `rag-v1` abstains on 24.5% of questions (18.5% even with the
gold chunks), and only 19% of yes/no questions open with yes or no. A second prompt (`rag-v2`)
fixed both but pushed the unsupported-answer rate up, so it did not ship: the trade-off between
abstaining and guessing is the central design tension of grounded generation (see 10.9 and 10.10).

*Streamed in Part 7 ✅* (13.2): the API sends the retrieved passages first and then the answer
token by token (server-sent events). On this Mac the first token of a `qwen2.5:7b` answer arrives
at a p50 of 5.1 s and a p95 of 6.26 s (limit 2.5 s: missed), because the model reads the whole
prompt before it writes (measured: Ollama's prompt evaluation was 4.76 s of a 4.78 s median first
token, for a prompt of about 1,518 tokens; 13.2); the page shows the cited passages meanwhile. Citations `[n]` in the
streamed answer are checked against the streamed passages (`invalid_citations`).

#### Go deeper
- **Read:** [Lost in the Middle](https://arxiv.org/abs/2307.03172) (where in the prompt to put
  the best chunk); [LiteLLM docs](https://docs.litellm.ai/) (the "getting started" page shows the
  one-function interface).
- **Book:** *AI Engineering*, ch. 5 (prompt engineering) and ch. 6 (RAG).
- **Try it, in the [Groq playground](https://console.groq.com/playground):** write a grounded
  prompt with three numbered passages: two from the LoRA paper and one unrelated. Then:
  1. Ask a question the passages answer. Does it cite the right passage number?
  2. Ask a question they *don't* answer. Does it say "I don't know", or answer from memory?
     Tighten the instructions until it reliably refuses. That instruction ends up in Part 4.
  3. Put the answering passage first, then in the middle of 10 passages. Any difference?

## 10. Evaluation: how you know it works

*Dataset and retrieval metrics built in Part 3 ✅ (deep dive: [03-eval-dataset.md](parts/03-eval-dataset.md)).
The RAG baseline and answer metrics were built in Part 4 ✅ ([04-rag-baseline.md](parts/04-rag-baseline.md)).*

*Presented in Part 11 ✅* ([11-showcase.md](parts/11-showcase.md), section 15): how these numbers are
put on the front page with their baseline, sample size and limits.

Without numbers, "it seems better" means nothing. RAG is evaluated in two layers: **retrieval**
(did the right chunk come back?) and **answers** (is what the LLM wrote correct and grounded?).
Part 3 builds the first layer and Part 4 the second. It breaks down into these ideas, each with its
own section:

| Section | The question it answers |
|---|---|
| [10.1 Building an evaluation set](#101-building-a-retrieval-evaluation-set) | Where do questions with known answers come from? |
| [10.2 Retrieval metrics](#102-retrieval-metrics-hit-rate-mrr-and-ndcg) | How do you turn a ranked list into a number? |
| [10.3 Confidence intervals](#103-confidence-intervals-the-bootstrap-grouped-by-paper) | Is a difference of 4 points real or noise? |
| [10.4 LLM-generated test data and LLM-as-judge](#104-llm-generated-test-data-and-llm-as-judge) | Can an LLM write the test, and who checks the LLM? |
| [10.5 Data leakage](#105-data-leakage-split-by-document) | How do you stop the model from seeing the test? |
| [10.6 Answer metrics](#106-answer-metrics) | Is the generated answer right, grounded and cited? |
| [10.7 Oracle-context ablation](#107-oracle-context-ablation) | Is the retriever or the generator to blame? |
| [10.8 Auditing an LLM judge](#108-auditing-an-llm-judge-and-its-failure-modes) | Can the judge be trusted, and how does it fail? |
| [10.9 Pre-registered tuning protocol](#109-pre-registered-tuning-protocol-dont-overfit-the-dev-set) | How do you tune without fooling yourself? |
| [10.10 Guardrail metrics](#1010-guardrail-metrics) | How do you stop a metric from being gamed? |
| [10.11 Bugs in the measurement code](#1011-bugs-in-the-measurement-code) | What if the evaluation itself is wrong? |

#### Go deeper
- **Read:** Hamel Husain, [Your AI product needs evals](https://hamel.dev/blog/posts/evals/)
  (why evaluation drives everything). Each subsection below has its own reading list.
- **Book:** *AI Engineering*, ch. 3-4 (evaluation methodology; evaluating AI systems).
- **Try it:** before reading on, write down how *you* would decide whether a new embedding model
  is better than bge-small for this project. What data would you need? How many questions? How
  would you know the difference isn't luck? Compare your answer with 10.1-10.3.

### 10.1 Building a retrieval evaluation set

*Built in Part 3 ✅. Deep dive: [03-eval-dataset.md](parts/03-eval-dataset.md).*

An **evaluation set** for retrieval is a list of questions, each with its **positives**: the
chunk(s) that contain the answer. Everything else is a negative. Then any retriever can be scored
the same way, and any change (new chunk size, new model, fine-tuning) becomes a number.

Two sources, because each is wrong in a different way:

| | QASPER (human) | Synthetic (an LLM) |
|---|---|---|
| Who writes the question | NLP researchers who read only a paper's **title and abstract** | An LLM that reads the passage |
| Who marks the evidence | Other annotators who read the full text | The LLM quotes a sentence |
| Realistic? | Yes, like a user who hasn't read the paper | Less: the wording follows the passage |
| Quantity | ~5,000 questions, NLP papers only | As many as you can generate, any paper |
| In PaperPilot | val 868 + test 1,284 questions (the headline) | train 1,637, val 185, test 231 |

Two practical lessons from Part 3:
- **Store labels as evidence text, not chunk ids.** PaperPilot's chunk ids are positions
  (`paper#0024`), so changing the chunker renumbers them. The evidence text survives, and one cheap
  stage (`eval_label`) maps it to the current chunks, by comparing word 5-grams after removing
  citation markers and LaTeX (a chunk is positive when it holds ≥60% of the evidence's 5-grams).
- **Sources can be biased against each other.** Synthetic questions copy their passage's wording,
  which favours keyword search. Measured on the val split (Recall@5): BM25 0.800 and dense 0.616
  on synthetic, but BM25 0.384 and dense 0.514 on QASPER. The retrievers swap places. So each source
  is reported separately, and the human one is the headline.

#### Go deeper
- **Read:** the [QASPER paper](https://arxiv.org/abs/2105.03011) and
  [dataset card](https://huggingface.co/datasets/allenai/qasper) (CC BY 4.0; read how the questions
  were written); [BEIR](https://arxiv.org/abs/2104.08663) (a benchmark of 18 retrieval datasets,
  showing how much a retriever's ranking depends on the dataset). Hugging Face cookbook,
  [Synthetic QA generation with LLM-based quality critique](https://huggingface.co/learn/cookbook/en/rag_evaluation)
  (generate questions from chunks, then critique them).
- **Book:** *Introduction to Information Retrieval*, ch. 8 (test collections and relevance
  judgments); *Designing Machine Learning Systems*, ch. 4 (labels and training data).
- **Try it:** read the first 10 QASPER and 10 synthetic questions of `data/eval/val.jsonl`
  (`uv run paperpilot eval show --split val --n 10` prints QASPER ones; filter `source` in Python
  for synthetic). For each, guess whether BM25 or embeddings finds it, and note whether the question
  makes sense without its paper. QASPER's raw data is in `data/external/qasper/qasper-dev-v0.3.json`
  (the Hugging Face dataset viewer is currently unavailable for this dataset).

### 10.2 Retrieval metrics: hit rate, MRR and nDCG

*Built in Part 3 ✅ ([metrics.py](../src/paperpilot/evaluation/metrics.py)). Deep dive:
[03-eval-dataset.md](parts/03-eval-dataset.md).*

Each metric scores **one question**: the ranked list the retriever returned and the set of
positives. Then you average over questions. Example: the retriever returned
`[c7, c42, c3, c9, c1]`.

- **Hit rate / Recall@k**: 1 if a positive is in the top k, else 0. With positives `{c42}` and
  k = 5: 1.0. *"How often does the LLM get to see the answer?"* Strictly, **recall@k** is the
  *fraction* of the positives in the top k (positives `{c42, c99}`: 0.5), and "any positive in the
  top k" is the **hit rate**. They are equal when there is one positive. PaperPilot headlines the
  hit rate and calls it Recall@5; the fraction is logged as `recall_frac@5`. On QASPER (1.65
  positives per question on average), dense scores 0.514 and 0.410.
- **MRR@10** (Mean Reciprocal Rank): `1 / rank` of the *first* positive in the top 10, 0 if it
  isn't there, averaged over questions. Here 1/2 = 0.5. Rewards putting an answer *first*.
- **nDCG@10** (normalized Discounted Cumulative Gain): each positive found earns credit
  `1 / log2(rank + 1)` (rank 1: 1.0, rank 2: 0.63, rank 4: 0.43, rank 10: 0.29: *discounted* by
  rank). Add them up (DCG), then divide by the best possible total for that question (the
  *ideal* DCG: all positives at ranks 1, 2, ...), so 1.0 means a perfect ranking and questions with
  few and many positives are comparable. With `{c42}`: 0.631. With `{c42, c9}` (found at ranks 2
  and 4): `(0.631 + 0.431) / (1 + 0.631)` = 0.651.

Which to read? Hit rate says whether the answer *reached* the LLM; MRR and nDCG say how *high* it
was ranked (matters for rerankers and for LLMs that read the first chunks most carefully). PaperPilot
baseline on QASPER (val): dense Recall@5 0.514, MRR@10 0.325, nDCG@10 0.372.

#### Go deeper
- **Read:** Pinecone, [Evaluation measures in information retrieval](https://www.pinecone.io/learn/offline-evaluation/)
  (Recall@K, MRR, MAP, NDCG with worked examples); Wikipedia,
  [Discounted cumulative gain](https://en.wikipedia.org/wiki/Discounted_cumulative_gain).
- **Book:** *Introduction to Information Retrieval*, ch. 8 (section 8.4, evaluation of ranked
  retrieval results).
- **Try it:**
  1. Implement `recall_at_k`, `mrr_at_k` and `ndcg_at_k(retrieved, positives, k)` in
     `playground/metrics.py`. Check them against these answers:
     - retrieved `[c7, c42, c3, c9, c1]`, positives `{c42}` → Recall@5 = 1.0, MRR = 0.5,
       nDCG@10 ≈ 0.631
     - same list, positives `{c42, c9}` → Recall@5 = 1.0, MRR = 0.5, nDCG@10 ≈ 0.651
     - same list, positives `{c42, c99}` → hit 1.0 but fraction found 0.5, nDCG@10 ≈ 0.387
  2. Compare yours with the project's `hit_at_k`, `recall_at_k`, `mrr_at_k` and `ndcg_at_k` from
     `paperpilot.evaluation.metrics`. Where do you differ (empty positives? duplicates in the
     ranked list? `k` larger than the list)?
  3. Construct two rankings with the same Recall@5 but different MRR, and two with the same MRR
     but different nDCG. What does that tell you about when each metric matters?

### 10.3 Confidence intervals: the bootstrap, grouped by paper

*Built in Part 3 ✅. Deep dive: [03-eval-dataset.md](parts/03-eval-dataset.md).*

A score from a finite test set is an *estimate*. Hybrid search got Recall@5 0.472 on QASPER and
dense 0.514: is dense really better, or did it get lucky with these 868 questions? A **confidence
interval** gives the range of plausible true values.

The **bootstrap** gets one without formulas: pretend the test set is the whole world, draw a new
test set of the same size *with replacement* (some items twice, some not at all), recompute the
metric, and repeat 1,000 times. The middle 95% of the 1,000 results (2.5th to 97.5th percentile)
is the interval. PaperPilot's is `bootstrap_ci` in `metrics.py`.

The catch is **what you resample**. Questions about the same paper aren't independent: they share
vocabulary, text quality and difficulty. If 3 of a paper's questions fail because its text parsed
badly, that is one piece of evidence, not three. So the bootstrap resamples **whole papers** (a
"cluster" or "grouped" bootstrap). On the QASPER val split, treating the 868 questions as
independent would give about ±0.033 around 0.514; resampling the 273 papers gives
[0.474, 0.549], about ±0.038. The naive interval is too confident.

To compare two systems, score both on the *same* questions and bootstrap the per-question
*difference* (`paired_bootstrap_diff`): the difficulty shared by both systems cancels out, so
smaller real gains become visible. If the interval of the difference excludes 0, the systems differ.
(Part 3's retrieval tables compare separate intervals, which is cautious: overlapping intervals do not
prove two systems are equal. Part 4 ✅ uses the paired form throughout: oracle minus retrieved
context, +0.180 [0.111, 0.246] on strict correctness with `correct-v2` (+0.120 [0.055, 0.183] under the lenient `correct-v1`) over 200 questions from 147 papers, and every
prompt-versus-prompt comparison; see [04-rag-baseline.md](parts/04-rag-baseline.md). The same
method chose dense over hybrid: on 868 QASPER questions dense beat hybrid by +0.041 [0.013, 0.070]
recall@5.) For a proportion measured on very few items, like the 44 judge-accepted
questions of the blind holdout (35 good, 0.795, Wilson interval 0.65-0.89), the interval is wide however you compute it:
the lesson is sample size.

#### Go deeper
- **Read:** Anthropic, [A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals)
  (clustered standard errors and paired differences, for LLM evals specifically); Wikipedia,
  [Bootstrapping (statistics)](https://en.wikipedia.org/wiki/Bootstrapping_(statistics));
  Berg-Kirkpatrick et al., [An empirical investigation of statistical significance in NLP](https://aclanthology.org/D12-1091/);
  Wikipedia, [Binomial proportion confidence interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval).
- **Book:** *AI Engineering*, ch. 3 (evaluation methodology, including why results are noisy).
- **Try it:** simulate 100 papers × 5 questions where each paper has its own chance of success
  (`rng.beta(0.6, 0.6, size=100)`), and compare
  `bootstrap_ci(values, papers)` with `bootstrap_ci(values, list(range(len(values))))` from
  `paperpilot.evaluation.metrics`. Which interval is wider? Then make all papers equally hard
  (`beta(50, 50)`): what happens to the gap, and why? (Script in
  [03-eval-dataset.md](parts/03-eval-dataset.md#try-it), exercise 3.)

### 10.4 LLM-generated test data and LLM-as-judge

*Built in Part 3 ✅. Deep dive: [03-eval-dataset.md](parts/03-eval-dataset.md).*

Writing thousands of test questions by hand is slow, so an LLM can do it: give it a passage, ask
for a question the passage answers. The passage is then the positive, automatically. This is how
PaperPilot gets its **training** set (Part 5) and part of its test sets. The risks are specific:

- **Copying.** The LLM sees the passage and reuses its words, which flatters keyword search. The
  prompt said "don't copy 3-word phrases"; the median question still shared 77% of its content
  words with the passage. Prompt rules are requests, not guarantees: PaperPilot enforces a limit
  in code (overlap ≤ 0.7), which dropped 4,370 of 6,921 questions.
- **Pointing at the passage.** "What does the concrete artifact contain?" only makes sense next to
  the passage. A searcher never has that, so no retriever can answer it, and the question only adds
  noise. Detected with a regex for "this paper" / "the authors" and an LLM judge.
- **Made-up quotes.** The LLM must quote its evidence sentence; code checks the quote really is in
  the passage.

An **LLM-as-judge** is an LLM call that grades something: here "is this question clear without the
passage?". It is cheap and consistent but can be wrong, so you must **measure the judge**, like any
model, against human (or trusted) labels. Part 3's story:
1. The first judge accepted 516 of 519 questions. An audit of 50 found only ~80% were good: it
   was far too lenient on questions that refer to unnamed things.
2. Tuning the prompt on those 50 made it look excellent (95%), but a **fresh** set gave 81% (the final v4 judge reaches 0.84 on it): the
   prompt had been fitted to the examples. *Tune on one set, measure on another.*
3. The final judge makes the small model do one easy thing, extract the name and kind of the
   question, and lets **code** decide. A bigger model (Gemma 3 12B) did not do better (0.78 vs
   0.84 on a ~50-question fresh set, within noise), which suggested the task design mattered more
   than model size.
4. A blind 50-question sample, used once: 79.5% (interval 0.65-0.89) of kept questions were good
   vs 74% with no judge. Useful but modest.

Also: use a *different* model family as judge than as generator (LLMs favour their own style),
report the precision and a confidence interval rather than "it works", and say who the labeller
was: our audit labels came from a second LLM, not a human (`paperpilot eval audit` is the
human version).

*Part 4 ✅ judges answers the same way and audits that judge too: see 10.8.*

#### Go deeper
- **Read:** Hamel Husain, [Using LLM-as-a-judge for evaluation](https://hamel.dev/blog/posts/llm-judge/)
  (build a judge and validate it against human labels); [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685)
  (agreement with humans, and position, verbosity and self-enhancement biases); Eugene Yan,
  [Evaluating the effectiveness of LLM-evaluators](https://eugeneyan.com/writing/llm-evaluators/);
  [InPars](https://arxiv.org/abs/2202.05144) and [Promptagator](https://arxiv.org/abs/2209.11755)
  (LLM-written queries used to train retrievers); [RAGAS](https://arxiv.org/abs/2309.15217)
  (metrics for RAG that use an LLM as judge).
- **Book:** *AI Engineering*, ch. 3 (AI as a judge: how it works and its limitations);
  *Introduction to Information Retrieval*, ch. 8 (section 8.5, agreement between relevance judges,
  the kappa statistic).
- **Try it:** run `uv run paperpilot eval audit --n 20` and label 20 judged synthetic questions
  yourself. Compute the judge's precision on your labels and
  [Cohen's kappa](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html)
  between you and the judge. Then run the judge's parser on made-up replies (exercise 6 in
  [03-eval-dataset.md](parts/03-eval-dataset.md#try-it)) and find a bad question it still accepts.

### 10.5 Data leakage: split by document

*Built in Part 3 ✅. Deep dive: [03-eval-dataset.md](parts/03-eval-dataset.md).*

**Data leakage** is information from the test set reaching the model during training, so the test
score overstates how it will do on new data. The classic case is a duplicated row; the sneaky case
is *related* rows. Questions about the same paper share vocabulary, entities and evidence. If some
are in train and others in test, a fine-tuned retriever can score well by recognising that paper,
not by learning to retrieve. So PaperPilot splits **by paper** (`splits.py`):

```
split = bucket(sha256("13:" + paper_id))     # train 70% / val 15% / test 15%
```

- No paper appears in two splits; `eval label` calls `check_disjoint` and the metrics record
  `papers_in_two_splits: 0`.
- Hashing the id (not shuffling) means a paper's split never changes when papers are added.
- QASPER's own dev/test papers become val/test, get no synthetic questions, and QASPER train
  papers are left out entirely, so train is purely synthetic and the headline test is purely human.
- The index contains *all* chunks, even those of test papers. That's fine and realistic: leakage is
  about what the model **trains** on (only `train.jsonl`), not what it can search.
- Tuning counts too: thresholds and prompts are tuned on val; test is for final numbers. Same
  with the judge: tuned on one set, measured on another.
- *Part 5 ✅ uses the other side too:* QASPER-train papers, which this part leaves out of the eval
  splits, are the training data of the fine-tuned embedder, and `check_leakage` verifies that
  nothing a training example touches (including mined negatives) is a val or test paper
  (11.4). The test split was opened once.

#### Go deeper
- **Read:** scikit-learn, [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
  (data leakage); scikit-learn, [cross-validation iterators for grouped data](https://scikit-learn.org/stable/modules/cross_validation.html)
  (the same idea as `GroupKFold`); Kapoor and Narayanan,
  [Leakage and the reproducibility crisis in ML-based science](https://arxiv.org/abs/2207.07048).
- **Book:** *Designing Machine Learning Systems*, ch. 5 (the data leakage section).
- **Try it:** the thought experiment first: if you split *questions* randomly instead of papers,
  what would a model that memorised paper titles score on the test set? Then measure it: the
  script in [03-eval-dataset.md](parts/03-eval-dataset.md#try-it) (exercise 4) counts the papers
  that land on both sides of a random question split of `val.jsonl`.

### 10.6 Answer metrics

*Built in Part 4 ✅ ([answers.py](../src/paperpilot/evaluation/answers.py),
[answer_eval.py](../src/paperpilot/evaluation/answer_eval.py)). Deep dive:
[04-rag-baseline.md](parts/04-rag-baseline.md).*

Retrieval metrics don't say whether the final answer is right. Part 4 scores each answer with:
- **Correctness** (LLM judge: 1 / 0.5 / 0 against QASPER's reference answer). The judge sees the
  question, the reference with its `BIBREF19`-style placeholders removed, and the answer, not the
  passages.
- **`correctness_strict`**, the primary metric: correctness with abstentions forced to 0, because
  the judge sometimes credited "I don't know.".
- **Faithfulness** (LLM judge: is every claim supported by the passages the answer cites?) and the
  derived **unsupported-answer rate**: answered and judged not faithful. Abstentions count as 0;
  answered rows with no valid citation get no verdict and are excluded (n=199, not 200).
- **Deterministic checks, no LLM:** token recall and F1 against the reference, whether yes/no
  questions open with the right yes/no, citation presence and validity, whether a cited chunk is a
  gold chunk, answer length, hedging words, abstention.

Baseline (200 questions, `correct-v2` + `faithful-v2`): strict correctness 0.445 (0.600 under the
failed `correct-v1`), abstention 24.5%, unsupported rate 0.151, valid citation on 99.3% of answers,
35 words per answer. Judge-based numbers are only as good as the judge's measured agreement with
labels (10.8): always name the judge next to an absolute number.

#### Go deeper
- **Read:** [RAGAS](https://arxiv.org/abs/2309.15217) (faithfulness and answer metrics for RAG);
  [Evaluation of Retrieval-Augmented Generation: A Survey](https://arxiv.org/abs/2405.07437).
- **Book:** *AI Engineering*, ch. 3-4.
- **Try it:** open `data/rag/answers_val.jsonl`, take 5 rows and write your own 1 / 0.5 / 0 from the
  reference and the answer. Compare with `contexts.retrieved.scores.correctness`. Which rows were
  easy to grade and which ambiguous? Then print `contexts.retrieved.scores.token_f1` for the same
  rows: how often does a correct answer have a low F1, and why?

### 10.7 Oracle-context ablation

*Built in Part 4 ✅. Deep dive: [04-rag-baseline.md](parts/04-rag-baseline.md#oracle-context-ablation-how-to-split-blame-between-retriever-and-generator).*

A RAG answer can fail because the right passage never reached the LLM (a retrieval failure) or
because it did and the LLM still got it wrong (a generation failure). An **oracle-context
ablation** separates the two: run the same generator once on the retrieved passages and once on
the **gold** passages, then compare. The difference is the most that perfect retrieval could add;
the oracle score itself is the generator's ceiling. "Ablation" means removing or replacing one
component (here, replacing the retriever with the answer key) to see what it contributes.

PaperPilot, 200 questions, `correct-v2`: strict correctness 0.445 retrieved vs 0.625 oracle, gap
**+0.180 [0.111, 0.246]** (with the lenient `correct-v1`: 0.600 vs 0.720, +0.120 [0.055, 0.183]).
Splitting by whether retrieval hit (0.47 of questions), strict correctness with the retrieved
context is 0.697 on hits and 0.222 on misses. The oracle is not 1.0, so the generator and judge lose
a lot too: it still abstains on 18.5%. Part 5 targets the retrieval part of the gap; a prompt change
targets the rest.

*Part 5 ✅ result:* a retriever that gained +0.164 Recall@5 moved strict correctness by only
+0.033 [-0.021, 0.087] on 200 test questions (+0.065 [0.008, 0.123] on val). The hit/miss split
above predicts roughly +0.08 (a hit-rate gain of about 0.16 times the 0.697 versus 0.222 difference);
val matched it and test came in under it but within its interval. Either way the answer gain is far
smaller than the retrieval gain: a better top 5 only helps the questions where retrieval was the
problem, and the generator and its abstention behaviour are the rest; that is the remaining work (the
answer-side future work in [05-finetune-embedder.md](parts/05-finetune-embedder.md#future-work)).

#### Go deeper
- **Read:** [Lost in the Middle](https://arxiv.org/abs/2307.03172) (what happens even when the gold
  passage is in the context); Anthropic, [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
  (retrieval-failure rates as the target metric).
- **Book:** *AI Engineering*, ch. 6 (RAG evaluation).
- **Try it:** in `playground/oracle_gap.py` read `data/rag/answers_val.jsonl` and, for the rows with
  `retrieval_hit` false, print the question, the retrieved and the gold chunk ids, and both answers
  for 5 rows. Where the oracle answer is also wrong, what is the cause? That is the generator ceiling.

### 10.8 Auditing an LLM judge and its failure modes

*Built in Part 4 ✅. Deep dive: [04-rag-baseline.md](parts/04-rag-baseline.md#llm-as-judge-and-how-it-fails).
Builds on 10.4.*

A judge is a model, so it needs a test set of its own: **audit** it against labels before relying
on its scores. Typical failure modes (the first four seen in Part 4; the last two designed against):
- **Leniency:** it gives full marks to wrong answers. `correct-v1` scored 1.0 for answers a labeller
  marked wrong in 4 of 10 cases.
- **Noise in the middle scores:** a 0.5 is close to a coin flip.
- **Metric gaming through the judge:** a guess can outscore an honest "I don't know.", so a prompt
  that turns abstentions into guesses looks better than it is (with `correct-v1` the `rag-v2` gain
  looked like +0.177; with `correct-v2` it was +0.095).
- **The judge is the biggest source of uncertainty:** the baseline's strict correctness is 0.445
  under `correct-v2` and 0.600 under `correct-v1`, a 0.155 swing against a confidence interval of
  about +-0.06.
- **Same-family bias:** judges favour text like their own, so generator and judge are different
  families (Qwen and Llama here).
- **Unparseable replies:** counted (`unparseable`), never guessed.

The audit, in order: choose the sample (30 non-abstained answers, 10 per judge score) so every score
is checked; label **blind** to the judge's score; fix the pass bar **before** looking (24/30);
define agreement (judge 1.0 = "correct", 0.5 and 0 = "not correct", against binary human labels);
report the interval (23/30 has Wilson 95% [0.59, 0.88], so the bar was missed and the interval is
wide). `correct-v2` was then written from the *types* of failure seen, not by iterating on single
items, and agreed on 25/30, passing narrowly. But it was scored on the same 30 items, so 25/30 is
optimistic and a fresh labelled set is needed. State the limits: 29 of 30 labels were produced by
Claude acting as the human, so this is agreement with another LLM, and the faithfulness judge
(which runs the unsupported-answer guardrail) was not audited.

#### Go deeper
- **Read:** [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685); Hamel Husain,
  [Using LLM-as-a-Judge For Evaluation: A Complete Guide](https://hamel.dev/blog/posts/llm-judge/);
  [LLM Evaluators Recognize and Favor Their Own Generations](https://arxiv.org/abs/2404.13076);
  [Wilson interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval).
- **Book:** *AI Engineering*, ch. 3 ("AI as a judge" and its limitations).
- **Try it:** label 10 answers the judge scored 1.0 (see the exercise in
  [04-rag-baseline.md](parts/04-rag-baseline.md#try-it)) without looking at the score, and count how
  many you would mark wrong. Then compute the Wilson interval for "agrees with me" on your 10 and
  see how wide it is: what sample size would you need to tell 70% from 85%?

### 10.9 Pre-registered tuning protocol: don't overfit the dev set

*Built in Part 4 ✅. Deep dive: [04-rag-baseline.md](parts/04-rag-baseline.md#pre-registered-tuning-protocol-do-not-overfit-the-dev-set).*

Try enough variants on one question set and the best one will look good partly by luck (it was
selected for being lucky on those questions), so its score overstates what it will do on new
questions. This is **overfitting the dev set**, and it needs no training at all: your own choice of
prompt is the "fitting". The defences are structural:
- **Keep a reported baseline you never tune on** (here 200 questions, 147 papers).
- **A separate tuning set** (200 other questions from the baseline's papers) for trying variants.
- **A confirmation set** disjoint from both (339 questions, 126 papers), used once, only for a
  winner.
- **A test split nobody touches** until the end.
- **Write the decision rules before running anything** (**pre-registration**, borrowed from
  science): at most 4 variants, primary metric `correctness_strict`, a gain of at least +0.03 to earn
  a confirmation run, guardrails (10.10).

Result: three variants tried on the tuning set (rag-v2 k5 +0.095 [0.053, 0.141], rag-v1 k10 +0.048
[-0.013, 0.109], rag-v2 k10 +0.107 [0.045, 0.170]; paired vs rag-v1 k5, judged with `correct-v2` and
`faithful-v2`). Every one failed: the rag-v2 variants on the unsupported-answer guardrail, rag-v1 k10
because its interval includes 0 and it also failed the unsupported-answer guardrail (faithfulness also fell). So no confirmation run was
spent (the confirm-set sizes, 339 questions and 126 papers, come from the subset code and were
never run) and the baseline stays. The protocol's value is that "no" was a legitimate, pre-agreed
outcome. *Part 5 ✅ reused the method for model selection (11.6): rule, guardrails and the
"base stays" fallback were committed before any model was trained, and the test split was opened once.* `select_questions` in `answer_eval.py` builds the sets deterministically from the seed;
`--sample N` is a prefix of the baseline's draw, so it can never leak into tune or confirm.

*Part 8 (built) spent the confirmation set for the first time, as the evidence of a release decision
(`r1` against `r2`, 339 questions, 126 papers): strict correctness +0.180 [0.129, 0.233], but the
unsupported-answer guardrail failed (upper bound 0.0657 against 0.05). The protocol was extended to
whole-release decisions and is discussed in [14.2](#142-the-pre-registered-gate-and-why-blind-rules).*

#### Go deeper
- **Read:** Recht et al., [Do ImageNet Classifiers Generalize to ImageNet?](https://arxiv.org/abs/1902.10811);
  Blum and Hardt, [The Ladder](https://arxiv.org/abs/1502.04585) (a reliable leaderboard when people
  reuse a holdout set); Wikipedia, [Preregistration (science)](https://en.wikipedia.org/wiki/Preregistration_(science)).
- **Book:** *Designing Machine Learning Systems*, ch. 6 (offline evaluation) and ch. 5 (the leakage
  section, applied to tuning).
- **Try it:** simulate it. Draw 200 "questions" each answered correctly with probability 0.6, score 20
  "variants" that are pure noise, and keep the best score. Repeat 1,000 times and plot the average
  best score. How far above 0.6 is it? Now re-score the winner on 200 fresh questions: where does it
  land? That drop is what the confirmation set exists to expose.

### 10.10 Guardrail metrics

*Built in Part 4 ✅ ([answer_compare.py](../src/paperpilot/evaluation/answer_compare.py)). Deep dive:
[04-rag-baseline.md](parts/04-rag-baseline.md#guardrail-metrics).*

When you optimise one metric, something else can quietly get worse (Goodhart's law: a measure that
becomes a target stops being a good measure). A **guardrail** is a second metric that must *not*
worsen for a change to count. Part 4's, for B (candidate) minus A (reference): unsupported-answer
rate upper CI below +0.05; median answer length at most 1.25x; citation rate drop at most 0.05;
latency p95 at most 2x. Yes/no accuracy is reported only.

The guardrail earned its keep: `rag-v2` raised strict correctness by +0.095 [0.053, 0.141] while
abstentions fell from 26% to 1%, but the unsupported-answer rate rose from 0.110 to 0.183 and the
guardrail failed. The model had traded honest "I don't know."s for confident answers the
faithfulness judge could not support. `rag-v1` at k=10 and `rag-v2` at k=10 also failed (unsupported
0.101 to 0.196 and 0.108 to 0.226). Caveat: that faithfulness judge is not hand-audited, so the
guardrail is itself only as reliable as an unvalidated LLM. (These rates are from `faithful-v2`; the
first numbers, 0.345 to 0.450, came from the buggy `faithful-v1`, see 10.11. The decision did not
change.)

*Part 8 (built) made this guardrail the deciding rule of a release (rule R2, using the same function
`guardrail_status`). It failed again on interval width: 0.1272 to 0.142, upper bound 0.0657. The
metric counts an abstention as 0, so a system that abstains less (here 30.7% to 15.6%) has more
chances to be unsupported, and the faithfulness judge is unaudited: the guardrail is only as good as
that ruler. See [14.5](#145-null-results-are-results) and
[08-promotion-ci.md](parts/08-promotion-ci.md#analysis-of-the-r2-miss-ml-analyst-analysis-not-a-rule-change).*

#### Go deeper
- **Read:** Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
  (rule on monitoring several metrics); Wikipedia, [Goodhart's law](https://en.wikipedia.org/wiki/Goodhart%27s_law).
- **Book:** *AI Engineering*, ch. 4 (evaluating AI systems on several criteria).
- **Try it:** run `uv run paperpilot eval compare-answers val-tune-rag-v1-k5-dense-retrieved
  val-tune-rag-v2-k5-dense-retrieved`. Which guardrail fails? Pick a rule you would add (for example a
  cap on the abstention rate falling too far) and say what failure it would catch.

### 10.11 Bugs in the measurement code

*Hit in Part 4 ✅. Deep dive: [04-rag-baseline.md](parts/04-rag-baseline.md#a-bug-review-caught-the-faithfulness-judge-saw-the-wrong-labels).*

Evaluation code is code, and its bugs are the worst kind: they produce plausible numbers. In Part 4
the faithfulness judge was shown the cited passages relabelled `[1]..[m]` while the answer kept its
original `[n]`, so an answer citing `[3]` was judged against a passage labelled `[1]`. In 157 of the
308 baseline verdicts the numbers mismatched, and the faithful rate was 0.541 mismatched against
0.848 matched. The unsupported-answer rate reported earlier (0.31) was wrong; corrected it is 0.151
(retrieved) and 0.128 (oracle). The fix, `faithful-v2`, labels passages with the answer's own numbers;
v1 stays in the code and the version is in the cache key, so the correction was a re-judge from cached
answers. The guardrail decision was re-run and did not change. Habits that make this survivable:
review the evaluation code, not only the model; look at a few raw judge inputs; slice a metric by a
suspicious variable (here, matched versus mismatched labels); version judge prompts.

#### Go deeper
- **Read:** Hamel Husain, [Your AI product needs evals](https://hamel.dev/blog/posts/evals/) (look at
  your data); Sculley et al., [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html);
  Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml).
- **Book:** *AI Engineering*, ch. 4 (evaluating AI systems); *Designing Machine Learning Systems*, ch. 6.
- **Try it:** with `build_faithful_request` from `paperpilot.evaluation.answers`, build a request for
  the answer `"It is 8 [3]."` and passage `(3, "text")` with `"faithful-v1"` and with `"faithful-v2"`;
  print the user message of each. Then open `data/rag/answers_val.jsonl`, find five answers that cite
  only `[2]` or higher, and decide what v1's judge saw.

## 11. Fine-tuning the retriever

*Built in Part 5 ✅. Deep dive: [05-finetune-embedder.md](parts/05-finetune-embedder.md).*

**Fine-tuning** means taking a pre-trained model and continuing its training on your own data,
so it adapts to your domain. Here we fine-tune the *embedding model*, not the LLM: retrieval is
the bottleneck (section 2), and a 33M-parameter model trains in about 20 minutes on a Mac (MPS).

*Measured in Part 5 ✅:* the fine-tuned model `qtr-hn` (2,858 human-written QASPER-train question
rows, one mined hard negative each) raises dense Recall@5 on the 1,284 held-out QASPER test
questions from 0.548 to 0.712 (+0.164 [0.139, 0.189]); MRR@10 0.356 to 0.503; nDCG@10 0.383 to 0.532.
Caveats that belong to the number: on val only about a third of the gain is a within-paper
question-to-passage improvement that survives without the title suffix (the rest is the model
learning the query format; the test two-stage view, +0.075, is an upper bound for that part), the
whole-index view without the suffix sits at a floor (11.5), and end-to-end answer correctness moved only
+0.033 [-0.021, 0.087] on 200 test questions (not significant). The default retriever stays `base`
until Part 8. Subsections: 11.1 contrastive loss, 11.2 hard and false negatives, 11.3 GradCache,
11.4 leakage control, 11.5 query-format shortcuts, 11.6 pre-registration and the ship rule.

### 11.1 Contrastive loss, InfoNCE and temperature
The model is trained on **(question, positive chunk)** pairs with a **contrastive** objective:
pull each question's vector toward its positive chunk, and push it away from other chunks.

The efficient trick is **in-batch negatives**. In a batch of 32 pairs, each question's positive
is the matching chunk, and the other 31 chunks serve as negatives for free. The loss
(`MultipleNegativesRankingLoss` in sentence-transformers) treats it as a 32-way classification:
"which of these chunks is mine?"

```
             chunk1  chunk2  chunk3   ...
question1  [  0.9    0.2     0.1  ]  → should pick chunk1
question2  [  0.3    0.8     0.4  ]  → should pick chunk2
question3  [  0.1    0.5     0.7  ]  → should pick chunk3
```

**The math (InfoNCE).** For one question `q`, positive chunk `p` and negatives `n1..nm`, the
model computes `s_i = scale x cosine(q, chunk_i)` and the loss is `-log( exp(s_p) / sum_i exp(s_i) )`:
a softmax over the candidates, then the negative log-probability of the right one. This is the
InfoNCE loss, and `MultipleNegativesRankingLoss` is its sentence-transformers name. The gradient
with respect to each candidate's cosine is `scale x (p - y)` (`p` the softmax probability, `y` 1 for
the positive and 0 for a negative), so every wrong candidate is pushed away in proportion to how
much probability the model gives it, and a query whose positive already has probability near 1
contributes almost no gradient.

**Temperature and scale.** `scale = 1 / temperature`. Cosines of a bge model sit in a narrow
band (most chunk scores are 0.6 to 0.85), so without scaling the softmax would be almost flat and
the loss would barely react to a real ranking error. A worked example with made-up cosines
(positive 0.80, negatives 0.74, 0.72, 0.70): the loss is 0.49 at scale 20 (the sentence-transformers
default) and 0.07 at scale 50, the value Part 5 uses (temperature 0.02). A higher scale sharpens
the softmax, concentrates the gradient on the hardest negatives, and makes false negatives more
damaging (11.2). Part 5 fixed the scale and did not tune it, so it is a setting, not a finding.

In Part 5 the data is **(question, positive chunk, one mined hard negative)** rows
(`Chunk.embedding_text()` is the positive text, so training matches what is indexed; the question
carries the same BGE query prefix as at search time). In-batch negatives are the other rows'
positives and negatives: with batch 32, each question sees 31 other positives plus 32 hard
negatives, 63 negatives in all. Code: `training/trainer.py`.

*Measured in Part 5 ✅:* see [05-finetune-embedder.md](parts/05-finetune-embedder.md#results) for
the four-config grid (data and negatives varied, everything else fixed).

#### Go deeper (11.1)
- **Also read:** [Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) (where InfoNCE
  comes from), [Understanding the Behaviour of Contrastive Loss](https://arxiv.org/abs/2012.09740)
  (what temperature does to hard negatives) and Part 5's script
  `playground/part5_try_it.py infonce` (the scale-20 versus scale-50 example above).
- **Read:** Lilian Weng, [Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/)
  (the theory, thorough); [DPR](https://arxiv.org/abs/2004.04906) (Karpukhin et al., 2020), which
  introduced in-batch negatives for retrieval (read sections 1–3); Phil Schmid,
  [Fine-tune embedding models for RAG](https://www.philschmid.de/fine-tune-embedding-model-for-rag)
  (a practical walkthrough close to Part 5); sentence-transformers
  [training overview](https://sbert.net/docs/sentence_transformer/training_overview.html) and
  [losses](https://sbert.net/docs/package_reference/sentence_transformer/losses.html).
- **Book:** *Hands-On LLMs*, ch. 10 (creating text embedding models: contrastive learning,
  MNRL) and ch. 11 (fine-tuning representation models); *AI Engineering*, ch. 7 (fine-tuning).
- **Try it:** compute the in-batch loss for the 3×3 matrix above by hand:
  ```bash
  uv run --with numpy python -c "
  import numpy as np
  S = np.array([[0.9, 0.2, 0.1], [0.3, 0.8, 0.4], [0.1, 0.5, 0.7]]) * 20  # MNRL scales cosines by 20
  P = np.exp(S) / np.exp(S).sum(axis=1, keepdims=True)                      # softmax per question
  print(P.round(3)); print('loss =', -np.log(np.diag(P)).mean().round(4))"
  ```
  The loss is cross-entropy where the "correct class" is the diagonal. Now make question 3 confused
  (change its row to `[0.1, 0.72, 0.7]`) and watch the loss jump: that gradient is what pulls
  question 3 toward chunk 3. A hard negative is exactly a row like this one.

### 11.2 In-batch negatives, hard negatives and false negatives

*Built in Part 5 ✅ ([negatives.py](../src/paperpilot/training/negatives.py),
[data.py](../src/paperpilot/training/data.py)). Deep dive: [05-finetune-embedder.md](parts/05-finetune-embedder.md).*

Where negatives come from decides what the model learns:
- **In-batch negatives** (random chunks from other rows) are free but mostly easy: a LoRA question
  versus a chunk about image datasets is already far apart. The gradient on them is small.
- **Hard negatives** are chunks the *current* model finds close to the question but that do not
  answer it (another section of the same paper, a similar method). They carry the training signal
  that teaches fine distinctions. Part 5 mines them once, with the base model, from the top 100 of
  a train-only pool of 167,135 chunks.
- A **false negative** is a "negative" that is actually a correct answer the labels missed. It is
  the main risk of hard-negative mining, because the most similar chunk to a question is often a
  second place that also answers it (QASPER questions have about 1.4 to 1.9 gold chunks on average
  depending on the split, and neighbouring chunks overlap by construction). Training pushes the model away from a right answer, and the higher the
  scale the harder it pushes.

Part 5's defence is five ordered rules; the first one that fires rejects the candidate: it is a
positive; it is within +-1 chunk position of a positive; it covers 30% or more of the question's
evidence; it contains the short gold answer verbatim; its score exceeds 0.95 x the positive's
score. The last is the "positive-aware" margin (the idea of NV-Retriever): a candidate nearly as
close as the positive is probably also relevant. Result: `too_similar` is by far the most common
rejection (189,632 of 204,691 counted rejections), 74% of rows got a clean hard negative, 26% needed a deeper-rank fallback, and a
blind audit of 40 triples found 3 (7.5%) negatives that also answered the query (the bar set in
advance was 15%; the labeller was Claude, not a person). Honest limit: with one negative per row
and no re-mining, late-training negatives may be too easy, and the effect of hard negatives itself
is **not established** by the grid (`syn-inb` versus `syn-hn` is the only pair, both lose on QASPER).

#### Go deeper
- **Read:** [RocketQA](https://arxiv.org/abs/2010.08191) (false negatives in dense retrieval
  training), [ANCE](https://arxiv.org/abs/2007.00808) (hard negatives from the model itself),
  [NV-Retriever](https://arxiv.org/abs/2407.15831) (positive-aware mining), and the sentence-transformers
  [`mine_hard_negatives`](https://www.sbert.net/docs/sentence_transformer/dataset_overview.html) overview.
- **Book:** *Hands-On LLMs*, ch. 10 (hard negatives in contrastive training).
- **Try it:** open `playground/negatives_audit.jsonl` (the 40 triples) and label the first 15 yourself
  (does the negative also answer the question?) and compare your rate with the audit's 3 of 40. Then in
  `training/negatives.py` change `margin` to 1.0 in a scratch copy and think about what it would
  let through, and what `too_similar` being the most common rejection says about the top 100 of a
  pool of ML paper chunks.

### 11.3 GradCache: a big batch without the memory

*Built in Part 5 ✅ ([trainer.py](../src/paperpilot/training/trainer.py)). Deep dive:
[05-finetune-embedder.md](parts/05-finetune-embedder.md).*

Contrastive learning works better with more in-batch negatives, but a big batch needs memory for
every activation of every example. **GradCache** (Gao et al., 2021) splits the work: first encode
the whole batch without keeping the autograd graph and compute the loss and its gradient with
respect to the embeddings (cheap: the embeddings are 384 numbers each); then re-run the encoder
on small **mini-batches** with the graph on and push the cached embedding gradients through. The
final gradients equal those of one big batch. `CachedMultipleNegativesRankingLoss` does this:
Part 5 uses batch 32 (the number of negatives) and mini-batch 16 (what fits in memory), "a memory
trick, same gradients". Cost: one extra forward pass. One catch measured here: dropout draws differ
with the mini-batch size, so runs with mini-batch 8 and 16 are not bit-comparable even though the
maths is identical (the post-hoc seed runs used 8 after 16 swapped and ran out of memory).

#### Go deeper
- **Read:** [Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup](https://arxiv.org/abs/2101.06983);
  sentence-transformers [losses](https://sbert.net/docs/package_reference/sentence_transformer/losses.html)
  (`CachedMultipleNegativesRankingLoss`).
- **Book:** *Hands-On LLMs*, ch. 11.
- **Try it:** with a tiny linear "encoder" in PyTorch (`uv run --with torch`), compute the InfoNCE
  loss gradient for a batch of 64 in one pass, then again by encoding in 4 chunks without a graph,
  taking the gradient with respect to the embeddings, and calling `backward` per chunk. Compare the
  two parameter gradients with `torch.allclose`.

### 11.4 Leakage control when you train on your own data

*Built in Part 5 ✅ (`check_leakage` in [data.py](../src/paperpilot/training/data.py)). Builds on 10.5.*

Part 3 split the eval data by paper. Part 5 adds the training side. The rules: the training
examples come from `data/eval/train.jsonl` and from QASPER-train only; the stage never reads
`val.jsonl` or `test.jsonl`; the negative pool holds only train-split papers (QASPER dev/test
papers in our corpus are val/test whatever their hash split) plus the QASPER-train chunks; and
`check_leakage` raises if **any paper an example touches**, including the paper of a hard negative,
is outside that set. A negative from a test paper is leakage too: the model would learn about test
chunks. Recorded result: 0 val/test papers, 0 non-train papers. QASPER-train papers are kept in a
training-only mini corpus (24,377 chunks) and never enter the served index; one that was also in
our corpus was excluded. Selection leakage is handled by the protocol (11.6): the monitor curves
that read val queries never select anything. Part 6 reuses the same rules for the reranker's
examples (`reranking.data.check_leakage`: 0 val/test papers, 0 non-train papers) and adds a
**dev slice** for checkpoint selection (8.6), with a second check, `check_dev_separation`: no
training example may touch a dev paper, whether as query, positive or negative.

#### Go deeper
- **Read:** the references in 10.5 (scikit-learn's pitfalls guide, Kapoor and Narayanan).
- **Book:** *Designing Machine Learning Systems*, ch. 5.
- **Try it:** in a scratch script, load `data/train/embedder/examples.jsonl` and
  `data/eval/val.jsonl` and count the papers in common (expect 0). Then add one val paper's chunk
  as a fake negative and confirm `training.data.check_leakage` raises.

### 11.5 Query-format shortcut learning

*Found in Part 5 ✅ (report-only views in [views.py](../src/paperpilot/training/views.py)). Deep dive:
[05-finetune-embedder.md](parts/05-finetune-embedder.md#the-test-split-opened-once-embedder-final).*

A **shortcut** is a pattern that predicts the label in the benchmark but is not what you wanted the
model to learn. Every QASPER query PaperPilot builds is `question (paper: "<title>")`: the title is
appended so the question identifies its paper (many human questions, like "Which datasets did they
use?", do not). That makes the benchmark mostly a within-paper ranking test (base finds the right
paper for 96% of val queries) and hands the model a format to exploit. Measured:
- On val, on the proxy index within the paper, `base` scores 0.532 with the suffix and 0.696 without
  it; the suffix confuses it (on the full index `base` ranks an Abstract, Introduction or
  Conclusion chunk first for 48% of queries, against 14% without the suffix).
- `qtr-hn` trained on the same format learned to cope with it. Test-split report-only views
  (QASPER, dense): normal query +0.164 [0.139, 0.189]; **raw question over the whole index
  +0.006 [-0.009, 0.020]** (0.155 to 0.160; a floor, so it shows little either way, because most
  untitled questions do not identify a paper); **two-stage** (paper from the full query, passages from
  the raw question) +0.075 [0.053, 0.097] (0.713 to 0.788), an upper bound for the
  question-to-passage part because it also includes the better paper pick (`paper_top1` 0.949 to
  0.997). `base` with the two-stage trick and no training (0.713) matches `qtr-hn` single-stage
  (0.712).
- The synthetic-only models lost on QASPER because they never saw the suffix, not because LLM
  questions are worse: on raw questions inside the paper all four configs gain (+0.037 to +0.059).

*Found again in Part 6 ✅ (8.7):* the same title suffix hurts an off-the-shelf cross-encoder within the
paper (-0.050) and slightly helps the fine-tuned one (+0.022), and the fine-tuned reranker also learned
QASPER's habit of never marking the abstract. Of its +0.144 over the same model off the shelf, only
about 40% is shown to be question-to-passage matching.

The lesson is to **decompose a headline number** before quoting it. The honest sentence is "+15
points on our QASPER eval on val (+16 on held-out test); on val about a third is better
question-to-passage matching; the model also partly learned our query format, and the rest is not
shown to be anything else". The decomposition
is a val measurement (within-paper raw question, +0.047 of +0.152). Views were registered as report-only before the test split was
opened, so they cannot be accused of being picked after seeing the result.

#### Go deeper
- **Read:** [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780) (Geirhos et
  al.); [BEIR](https://arxiv.org/abs/2104.08663) (how far retrieval results depend on the benchmark).
- **Book:** *Designing Machine Learning Systems*, ch. 8 (distribution shift).
- **Try it:** `uv run --extra ml python playground/part5_try_it.py format --n 150` ranks each
  question's paper with and without the title suffix for `base` and `qtr-hn`. Then add a third
  variant of your own (for example the title as a prefix instead) and see which models care.

### 11.6 Pre-registered ship rule, guardrails and the paired paper-level bootstrap

*Built in Part 5 ✅ ([select.py](../src/paperpilot/training/select.py)). Extends 10.3, 10.9 and 10.10.*

Part 4 pre-registered a prompt-tuning protocol; Part 5 does it for model selection. Before any config
was trained the repo committed: the primary metric (QASPER dense Recall@5 on val); a **ship rule**
(gain at least +0.03, bootstrap interval lower bound above 0, synthetic Recall@5 not worse than -0.02,
QASPER MRR@10 and `recall_frac@5` not worse than 0); a **winner rule** (highest gain, ties within 0.01
go to the simplest config); and the fallback "if nothing is eligible, `base` stays". The protocol
commit hash is stored in `metrics/embedder_selection.json`. Every comparison is **paired**: both
models are scored on the same queries and the per-query difference is bootstrapped with **whole
papers** resampled (10,000 resamples), so questions about one paper count as one piece of evidence.

How it played out: 2 of 4 configs were eligible (`qtr-hn` +0.152 [0.121, 0.183], `mix-hn` +0.143
[0.113, 0.174]); the two synthetic-only configs lost and failed the guardrails; `bge-base` was a
reference that could never win. The test split was then opened exactly once, giving +0.164 [0.139,
0.189]. "Once" is enforced in code: any existing test output counts as an opening (so a crashed
run also needs `--reopen`), and both `embedder final` and `eval retrieval --final` refuse to rerun
unless `--reopen` is passed (the previous file is kept under a timestamped `.prev` name, and any
reopening is recorded). New `embedder select` runs record each config's `model_digest`, so the
tested model can be matched to the selected one; for the committed run the match was checked by hand. An
end-to-end answer comparison on 200 test questions was **not** in the protocol: it was added after
selection, is reported only, and no decision uses it. It came out at +0.033 [-0.021, 0.087], with
the unsupported-answer guardrail failing on interval width (upper bound 0.069, point difference
+0.005). That changes no decision only because `base` stays the default regardless (until Part 8);
it does mean "no harm" is not established on test.

*Reused in Part 6 ✅ ([select.py](../src/paperpilot/reranking/select.py)):* the same four conditions
(the code has a test that checks they agree with Part 5's), the same winner and tie rules (cheapest
first: `ms-minilm` < `ft-minilm` < `bge-rr-base`), plus a fifth condition, p95 latency at most 1.0 s
at 50 candidates (8.5). Result: 2 of 3 eligible, winner `ft-minilm` (+0.304 [0.267, 0.342]); `bge-rr-base`
failed on latency only. `reranker final` opened the test split once (+0.294 [0.262, 0.326]) and
records any reopening; the val end-to-end check again failed the unsupported-answer guardrail on
interval width, so it is reported as a no-harm check that did not establish no harm. Hardening
that Part 6 added: `reranker final` is the only way into the test split (`reranker candidates` and
`reranker eval` are val-only and exit with status 2 on `--split test`), it snapshots the opened
outputs once, so a second run needs `--reopen`; `reranker select` takes the protocol commit from
the commit that added the protocol doc (not the latest one that touched it) and refuses to
overwrite a selection recorded with a different protocol commit.

*Reused in Part 8 (built):* the "base stays" fallback became "`r1` stays". M1 and M2 of the release
gate check that the candidate is the eligible winner of this selection and that its final test run has
the same digest and a CI lower bound above 0 (`ft-minilm`: 0.2619); both files are frozen from the Part 8
protocol commit on. See [14.2](#142-the-pre-registered-gate-and-why-blind-rules).

#### Go deeper
- **Read:** the 10.3 and 10.9 lists; [Berg-Kirkpatrick et al.](https://aclanthology.org/D12-1091/)
  (significance testing in NLP); Anthropic, [A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals).
- **Book:** *AI Engineering*, ch. 3; *Designing Machine Learning Systems*, ch. 6.
- **Try it:** `uv run python playground/part5_try_it.py transitions` reproduces val +0.152 with the
  paper-level interval and prints the per-query interval that ignores papers. Then apply
  the ship rule by hand to `metrics/embedder_selection.json` and change one threshold: does the
  winner change?

## 12. MLOps: from notebook to production

MLOps applies software-engineering discipline to ML: make results **reproducible**, changes
**measurable**, deployments **safe**, and problems **visible**. In PaperPilot:

| Need | Tool | Part | What it does |
|---|---|---|---|
| Reproducible environment | **uv** + `uv.lock` | 0 ✅ | Pins every dependency version |
| Consistent config | **pydantic-settings** | 0 ✅ | One `Settings` class, overridable by `PAPERPILOT_*` env vars |
| Code quality gate | **ruff, mypy, pytest, GitHub Actions** | 0 ✅ | Every push is linted, type-checked and tested |
| Reproducible data | **DVC** | 1, 3, 4, 5, 6 ✅ | Versions data next to the code; reruns only changed stages. Parts 3 and 4 also track the caches of LLM answers, so a rebuild needs no GPU or API; Part 5 adds the training data, one model per config (`train_embedder@<name>`) and per-model indexes; Part 6 adds fetched rerankers (`fetch_reranker@<name>`), the reranker data and training stages, and a matrix of `eval_reranker@<stage1>-<reranker>` evaluation stages |
| Experiment tracking | **MLflow** | 3 ✅, 4 ✅, 5 ✅, 6 ✅ | Records params, metrics and artifacts of every run, to compare them (Part 3 logs the dataset build and the retrieval baseline; Part 4 logs each answer-eval run with its prompt versions, `k`, models and digests; Part 5 logs data builds, training runs with per-epoch curves and digests, selection and the test run; Part 6 does the same in an experiment called `reranker`, including per-step dev and loss curves, latency and the report-only views) |
| Model registry | **MLflow registry** | 5 ✅ (candidate alias), 6 ✅ (pyfunc), 8 (`sync-registry` built, mirrors the manifest; no model promoted yet) | Versions models; marks which one is "production" (see 12.5; the authority is the release manifest, 14.1) |
| Evaluation gate | **CI + eval set** | 8 (built; first decision: `r2` not promoted) | A new model is promoted only if pre-registered rules pass on committed evidence (section 14) |
| Serving | **FastAPI + Docker Compose** | 7 ✅ | Versioned `/v1` HTTP API (search, cited answers, SSE streaming, feedback), a static UI, and a CPU-only non-root container next to a Qdrant server under Compose, with a verified private bundle (section 13) |
| Image publishing | **GitHub Actions + GHCR** | 8 (built; first publish at merge) | A private image pushed by digest, tested, then tagged (14.6) |
| Deployment | **Cloud** | 9 | Runs where others can use it |
| Observability | not chosen (Langfuse was a candidate) | 10, **planned** | Would trace each query: what was retrieved, what the LLM said, latency. Today there are only JSONL request and feedback logs (Part 7) |
| Drift + retraining | not chosen (Prefect was a candidate) | 10, **planned** | Would detect when new queries or papers differ from the training data, and retrain |

Two ideas worth being able to explain:

- **Reproducibility = code + data + config + environment.** Git pins code, DVC pins data,
  `Settings` + MLflow record config, `uv.lock` pins the environment. Any result in the Results
  table can be traced to exactly what produced it.
- **Drift.** A model is trained on a snapshot of the world, and the world moves on: new topics
  appear in arXiv, users ask different kinds of questions. Monitoring compares live data with
  the training data (e.g. how far new query embeddings are from the training ones, how often the
  system answers "I don't know") and triggers retraining when they diverge. None of this is built
  yet: it is the dotted "planned" box in the architecture diagram (Part 10).

### 12.1 Prompt versioning and cache keys

*Built in Part 4 ✅. Deep dive: [04-rag-baseline.md](parts/04-rag-baseline.md#prompt-versioning-and-cache-keys).*

A prompt is code that changes behaviour, so it gets a version string (`rag-v1`, `rag-v2`,
`correct-v1`, `correct-v2`, `faithful-v1`, `faithful-v2`). The version is part of the **cache key**
of every LLM call: `request_key(kind, model, prompt_version, item)` hashes them together. The RAG
answer key is exactly model + prompt version + query + chunk ids. Consequences: a rerun with the same
inputs costs no LLM call; changing model, prompt version or retrieved chunk ids automatically misses
the cache; and a prompt's text must never be edited in place (cached answers would no longer match
it), so you add a new version (that is how `faithful-v2` fixed a bug while v1's verdicts stayed
valid). The key does **not** cover the chunk text, `max_tokens`, temperature or `num_ctx`; the chunks
digest is checked against the labels and index and recorded in the metrics, but it is not in the key.
Know what your key leaves out: a chunk whose text changed but whose id did not would reuse a stale
answer.

#### Go deeper
- **Read:** Hamel Husain, [Your AI product needs evals](https://hamel.dev/blog/posts/evals/);
  LiteLLM, [Ollama provider](https://docs.litellm.ai/docs/providers/ollama); Ollama,
  [context length](https://docs.ollama.com/context-length).
- **Book:** *AI Engineering*, ch. 5 (prompt engineering, including prompt versioning).
- **Try it:** in a Python shell import `answer_key` from `paperpilot.rag.pipeline` and print the key
  for the same question with `rag-v1`, `rag-v2`, and two different context id lists. Which edits
  change the key? Then think of one change that *should* invalidate a cached answer but does not
  (hint: what is not in the key?).

### 12.2 DVC dependency staleness

*Hit in Part 4 ✅. Deep dive: [04-rag-baseline.md](parts/04-rag-baseline.md#dvc-dependency-staleness).*

DVC decides whether a stage is stale by hashing its `deps`. If a stage depends on a whole file such
as `src/paperpilot/config.py`, any edit to that file (even adding an unrelated setting) marks every
dependent stage stale. The real costs here: `dvc repro` would *not* re-run LLM calls (the answer
cache is a persisted output, so keys still hit), but the upstream `chunk` and `index` stages also
depend on `config.py` and would re-embed the corpus; and a cache-only re-run overwrites the recorded
generation latency (we restored it from an archive: a known wart). `dvc commit` records the current
outputs as up to date; it is an override, so use it only after checking that nothing relevant changed.

The proper fix is `params:` dependencies on just the keys a stage reads. DVC can read Python params
files, but it would only see the defaults written in `config.py`, not `PAPERPILOT_*` environment
overrides, and pydantic's annotated fields may not parse. The robust fix is a `params.yaml` that
`Settings` reads (future work).

#### Go deeper
- **Read:** DVC, [`dvc commit`](https://doc.dvc.org/command-reference/commit) and
  [`params` in dvc.yaml](https://doc.dvc.org/user-guide/project-structure/dvcyaml-files).
- **Book:** *Designing Machine Learning Systems*, ch. 6 (experiment tracking and versioning).
- **Try it:** in a scratch git repo (`playground/dvc_demo`), create a stage that depends on a whole
  `config.yaml` and a second one that depends on `config.yaml` via `params: [a]`. Change only key `b`
  and run `uv run --with dvc dvc status`: which stage is stale? Then use `dvc commit` on the first and
  read the diff of `dvc.lock`.

### 12.3 Run isolation: only one run writes the tracked outputs

*Built in Part 4 ✅. Deep dive: [04-rag-baseline.md](parts/04-rag-baseline.md#run-isolation-and-names).*

A DVC stage owns its outputs and metrics files, so an experiment that writes to the same paths would
silently replace the reported baseline. Part 4 makes this structural: `RunConfig` describes a run
(split, question set, sample, contexts, prompt, `k`, mode, both judge versions, both models), and
only a run equal to `DEFAULT_RUN` writes `metrics/eval_answers.json` and `answers_val.jsonl`. The
`dvc.yaml` command pins every flag, and a test fails if that command ever stops being the default run.
Everything else goes to `data/rag/runs/<name>/`, where `run_name` builds the name from the fields that
differ. Related guards: `--sample N` is a prefix of the baseline's seeded draw, and `compare-answers`
refuses to compare runs judged with different judge versions (`--allow-judge-mismatch` overrides).
`ask` never uses the DVC-tracked cache.

*Extended in Part 6 ✅:* `--reranker` is part of the run, and the default run's `dvc.yaml` command
pins `--reranker none`, so trying a reranker never overwrites the baseline; a reranked run gets its
own directory (for example `val-baseline-rag-v1-k5-dense-retrieved-rr_ft-minilm`). Part 6 writes no
Part 4 or Part 5 metrics or run outputs (its test files live under `metrics/reranker/` and
`data/rerank/test/`), with one exception: reranked answer runs append to the shared LLM cache
`data/rag/llm_cache`, a Part 4 DVC output. Keys differ (they include the chunk ids), so it is
append-only and harmless to the baseline's entries, but it is still a write to a Part 4 output.

*Extended in Part 7 ✅:* the service never writes Part 4 to 6 outputs. Its answer cache is in
process (256 entries) instead of `data/rag/llm_cache`, its metrics go only to `metrics/serving/`,
and the eval commands must never be pointed at the Qdrant server because they write DVC-tracked
outputs. A lesson in the other direction: the benchmark's merge rule keeps an earlier run in a
profile's file only when the served models are identical, and in an earlier draft it silently
dropped a run (the Ollama digest differed), so that result survived only in the MLflow log. A
final rerun on the last commit put the search and stream runs of that profile in one committed file
(`metrics/serving/bench-native-mps-server-rerank.json`). A tool that merges results must say what
it discards, in the file.

#### Go deeper
- **Read:** DVC, [`dvc metrics`](https://doc.dvc.org/command-reference/metrics) and
  [`dvc.yaml` files](https://doc.dvc.org/user-guide/project-structure/dvcyaml-files).
- **Book:** *Designing Machine Learning Systems*, ch. 6 (experiment tracking and versioning).
- **Try it:** run `uv run --extra ml paperpilot eval answers --sample 5 --contexts retrieved --cache-only`
  (no LLM calls; missing answers are just counted). Check `git status` and `ls data/rag/runs`:
  `metrics/eval_answers.json` is untouched and a new run directory appears. Which flags would you
  change to make it the default run?

### 12.4 The index manifest guard

*Built in Part 5 ✅ ([retrievers.py](../src/paperpilot/indexing/retrievers.py)). Deep dive:
[05-finetune-embedder.md](parts/05-finetune-embedder.md#what-the-part-produces).*

Vectors from two different embedding models live in different spaces: comparing a query vector
from model A with chunk vectors from model B returns plausible-looking garbage, with no error. Part 5
has several models, so each index built by the Part 5 code gets a `manifest.json` next to its Qdrant
folder recording the retriever name, the **model digest** (sha256 of `model.safetensors` for a local
model; for a hub model only the hub name with `@unpinned`, since the revision is not pinned, so the
guard cannot catch changed hub weights), the chunks digest, the vector dimension and the collection
name. Plainly: the base index predates the manifest (there is no `manifest.json` for `data/index`),
so the guard covers the non-base indexes; the base index is covered only by the chunks digest check.
Loading a retriever calls `check_manifest`, which raises if the model digest, collection or dimension
differs, before any search; the eval also refuses to run when the chunks differ from the ones the
labels were made against (chunk ids are positions, 10.1). A named config is also immutable once trained
(its name is the model path, the collection and the retriever name; a config digest is logged with
each run). The pattern is general: **make the identity of an artifact part of the artifact**, and check
it at load time.

*Extended in Part 6 ✅:* every reranker, fetched or trained, lives in `models/reranker/<name>` and
is identified by the sha256 of its `model.safetensors` (`local_digest`); hub rerankers are fetched
at **pinned commit revisions** (`HUB_RERANKERS`), which closes the "unpinned hub weights" gap noted
above for these models (the bge-small model used to mine negatives is still `@unpinned`). Every
Part 6 metrics file records the digest it scored with, `reranker select` refuses scores made with
weights that are not the ones on disk, records each digest, and `reranker final` refuses a model
whose digest differs from the selected one. Each eval also records the candidates file's digest, so
a reranker compared with another on different candidates is an error, not a silent mix, and
`run_eval` also checks the split and `none.jsonl` digests against the candidates metrics. Limits of
the guard: the digest covers `model.safetensors` only (not `config.json` or the tokenizer files);
MPS training is not bit-exact, so a full retrain of `ft-minilm` produces a new digest and `reranker
final` then refuses the old selection until `reranker select` is rerun; and the trained model is a
cached DVC output that lives only on this machine until `dvc push` (a local DVC remote).

*Extended in Part 7 ✅:* the guard now runs at **startup** (13.7) and covers a Qdrant *server*:
`serve push-index` writes the manifest into the collection's metadata, only after the point count
and 32 sampled points were verified, so a collection without a manifest is an unfinished push and
the service refuses it. Startup also re-embeds 16 stored points and compares them with the stored
vectors (minimum cosine at least 0.999), which catches what a name cannot: the base embedder's
recorded digest is still `BAAI/bge-small-en-v1.5@unpinned`. `/v1/models` reports every digest and
each response says whether a `candidate` model served it (13.10).

#### Go deeper
- **Read:** Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
  (rules on versioning and on skew); Sculley et al.,
  [Hidden Technical Debt in ML Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html).
- **Book:** *Designing Machine Learning Systems*, ch. 6 and ch. 7.
- **Try it:** in `playground/`, load `retrievers.read_manifest` for `qtr-hn`, then edit the manifest's
  `model_digest` in a copy and call `check_manifest` with the real digest: read the error. Which
  mismatches would a plain "file exists" check miss?

### 12.5 Model registry aliases

*Built in Part 5 ✅ (`register_embedder` in [pipeline.py](../src/paperpilot/training/pipeline.py)) and
Part 6 ✅ (`register_reranker` in [pipeline.py](../src/paperpilot/reranking/pipeline.py)). Part 8
adds `release sync-registry`, which sets the `production` alias from the release
manifest; see the last paragraph and [14.1](#141-the-release-manifest-as-the-source-of-truth).*

An experiment tracker records runs; a **model registry** records which model *versions* exist and
which one plays which role. An **alias** is a mutable, named pointer to one version
(`models:/paperpilot-embedder@candidate`), unlike a version number, which never changes. When
`paperpilot embedder select` finds a winner it logs the model in MLflow, registers it as
`paperpilot-embedder`, sets the alias `candidate` and tags the version with config name, model digest,
data digest, val gain and the protocol commit. In this project `qtr-hn` was registered that way
(versions 1 and 2 exist because `select` was run twice); the registry lives in the local MLflow
store and is not recorded in the committed metrics. It is only a **candidate**: the serving default stays
`base` until Part 8's evaluation gate promotes a model (the alias that serving will read would be
a second one, for example `production`). If sentence-transformers or the model directory is missing, the
registration is skipped with a warning, not failed. The value of the alias: serving and CI refer to a
*role*, and promotion or rollback is repointing the alias, with no code change.

**A pyfunc model (Part 6).** The embedder is logged with MLflow's sentence-transformers flavour. That
flavour does not support a `CrossEncoder`, so the reranker is logged as an **`mlflow.pyfunc`** model:
a small class (`CrossEncoderPyfunc`) with `load_context` (loads the model directory that was saved
as an artifact, Identity activation) and `predict` (a DataFrame with `query` and `text` columns in,
one raw logit per row out). The logged model carries a **signature** (two string columns in, a
double out) and explicit pip requirements (mlflow, sentence-transformers, torch, transformers, at
the installed versions; inferring them would load the model in a subprocess), so a consumer can load
`models:/paperpilot-reranker@candidate` without the repo. `ft-minilm` was registered as version 1
with alias `candidate` and tags for the reranker name, model digest, candidates digest, val gain,
p95 latency, protocol commit, config digest and examples digest. If a version with the same
`model_digest` is already behind the alias, `select` skips the re-registration (so rerunning
selection does not create duplicate versions; Part 5's `select` created two). As in Part 5, this
lives in the local MLflow store, not in the committed metrics, and the serving default stays `none`.

*Part 7 ✅ and the aliases:* the API does **not** read the registry yet. A non-default retriever or
reranker is chosen through `PAPERPILOT_RETRIEVER` / `PAPERPILOT_RERANKER` and labelled `candidate`
in `/v1/models` and in every response; moving the default by repointing an alias is Part 8's job.

*Part 8 (built; deep dive: [08-promotion-ci.md](parts/08-promotion-ci.md#how-promote-rollback-and-sync-registry-work)):*
the answer to "who decides what is production" is **not** the registry. `configs/release.json`, in
git, is the authority; `paperpilot release sync-registry` copies the committed production release
onto the registry (alias `production` on `paperpilot-embedder` and `paperpilot-reranker`, tags
`release_id` and `released_at`, one MLflow run in experiment `release`; the alias is set only for
non-baseline components, and for a baseline component, such as today's `r1`, it is removed) and refuses if the manifest is
uncommitted, the gate file is not the recomputed one, or a version's `model_digest` tag differs from
the release's digest. The registry is a view, rebuilt from the manifest, never read back into it.
Serving reads the manifest, not the registry. Honest status: no model has been promoted, so the
`production` alias has never pointed at a version, and `sync-registry` is unit-tested (with a fake
client and an MLflow adapter test) but I saw no run against the real registry.

#### Go deeper
- **Read:** MLflow, [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/) (the "Model
  Alias" section); MLflow [pyfunc API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.pyfunc.html)
  (`PythonModel`, `load_context`, `predict`, `log_model(artifacts=...)`).
- **Book:** *Designing Machine Learning Systems*, ch. 10 (MLOps infrastructure).
- **Try it:** with `uv run --with mlflow`, start a local sqlite-backed tracking store
  (`sqlite:///playground/mlflow.db`), register two dummy models as one name with
  `mlflow.register_model`, set the alias `candidate` to version 1 then to version 2 with
  `MlflowClient().set_registered_model_alias`, and load `models:/<name>@candidate` each time. What
  does a consumer see change?

#### Go deeper (MLOps as a whole)
- **Read:** Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
  (practical, short rules); [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html)
  (Sculley et al., 2015), the classic paper on why ML code rots, and the reason MLOps exists;
  [Made With ML](https://madewithml.com/) (free course: an ML project from experiment to
  production); Evidently, [What is data drift?](https://www.evidentlyai.com/ml-in-production/data-drift).
  Tool docs: [uv](https://docs.astral.sh/uv/), [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/),
  [DVC](https://dvc.org/doc/start), [MLflow tracking quickstart](https://mlflow.org/docs/latest/ml/tracking/quickstart/).
- **Book:** *Designing Machine Learning Systems*: ch. 3 (data engineering), ch. 6 (model
  development and experiment tracking), ch. 7 (deployment), ch. 8 (data distribution shifts and
  monitoring), ch. 9 (continual learning), ch. 10 (MLOps infrastructure).
- **Try it:**
  1. **Config (Part 0):** run `uv run paperpilot info`, then
     `PAPERPILOT_EMBEDDING_MODEL=foo uv run paperpilot info`. Find the line in
     [config.py](../src/paperpilot/config.py) that makes this work. Why is this better than a
     constant in the code?
  2. **Experiment tracking, before Part 4:** log a fake experiment and look at it in the UI:
     ```python
     # playground/mlflow_demo.py
     import random, mlflow

     mlflow.set_tracking_uri("sqlite:///playground/mlflow.db")
     mlflow.set_experiment("demo")
     for lr in [1e-5, 3e-5, 1e-4]:
         with mlflow.start_run():
             mlflow.log_param("learning_rate", lr)
             mlflow.log_metric("recall_at_5", random.uniform(0.6, 0.8))
     ```
     Run `uv run --with mlflow python playground/mlflow_demo.py`, then
     `uv run --with mlflow mlflow ui --backend-store-uri sqlite:///playground/mlflow.db` and
     compare the three runs side by side. Part 4 does the same with real metrics.
  3. **Drift, before Part 10:** embed the abstracts of the 46 seed papers (older classics) and of 200 recent papers from `papers.jsonl`. Compute each group's mean vector and
     the cosine similarity between the two means. That number is a crude drift signal: what
     would it mean if next month's papers moved even further away?

## 13. Serving: from a model to a service

*Built in Part 7 ✅ (`src/paperpilot/serving/`, `docker/api.Dockerfile`, `compose.yaml`). Deep dive:
[07-serving.md](parts/07-serving.md).*

A model that scores well in an evaluation is not yet something a person can use. **Serving** wraps
it in a program that other programs (and a browser) can call, keeps it correct, answers fast
enough, protects itself when busy, and runs on another computer. Part 7 turns the retrieval,
reranking and generation code that the CLI and the evals use into one HTTP service, and the rest of
this section is the vocabulary of that step, each idea with PaperPilot's measured numbers
(val split, this Mac; details and caveats in the part doc).

*Measured in Part 7 ✅:* parity with the offline rankings (13.6): same top-10 order for 868 of 868
QASPER val questions with embedded Qdrant, 867 of 868 same top-5 set with the `ft-minilm` reranker,
and a **failed** first check for the Qdrant server with default HNSW settings (96.43% against 98%,
13.5), fixed after the fact and disclosed. Latency (current rerun on commit `d241726`): search p95
25.1 ms (server), 209.0 ms with the reranker on MPS, 1,019 ms on CPU (above the 1.0 s flag,
report-only); streamed time to first token p95 **6.26 s against a 2.5 s limit (missed)**, now
measured as Ollama's prompt evaluation (13.2); the container's search p95 missed on the first run
(158 ms) and passed on the rerun (46.5 ms), so that miss did not reproduce and is unexplained
(13.11). Container image 1.58 GB (arm64) and 1.68 GB (amd64, emulated); a clean-clone run on the
same Mac with a verified bundle reached a streamed, cited answer (a deviation: the vectors came from
this Mac's embedded index, not the bundle). Commit stamps: parity and the base and CPU benchmarks
are on `d241726`, the reranked MPS file is on `528287a`, and the Docker file says
`app_git_commit: "unknown"` (image not rebuilt for the rerun); the hand-renamed first failing P2
file is also `"unknown"`. Latency moved a lot between two runs on a busy laptop (3.4x for the
container L1 p95, 6x at its c=4 p95), so single p95 values are indicative.

*Shown in Part 11 ✅* ([11-showcase.md](parts/11-showcase.md)): the front page has a recorded demo of
this service with the default models. The real run took 15.19 s to the first token and 18.66 s in
total; playback is sped up.

### 13.1 API contracts, OpenAPI and a versioned `/v1`

An **API contract** is everything a caller depends on: paths, field names and types, status codes,
error shapes. Break it and callers break, so it is written down and tested. **OpenAPI** is a
machine-readable description of an HTTP API (paths, bodies, responses); FastAPI generates it from
the pydantic models, so the code is the source of truth. PaperPilot prints it (`paperpilot serve
openapi`) and a **snapshot test** compares it with a committed copy (`tests/fixtures/openapi_v1.json`):
changing a field or a status code fails the test until the snapshot is regenerated, which makes the
contract change a visible diff in a pull request. The `/v1` prefix says a breaking change would ship
as `/v2` next to it.

Errors are part of the contract. Every error body is `{"error": {"code", "message", "request_id"}}`
with a **stable code** that callers branch on (`unauthorized` 401, `unknown_paper` 404,
`validation_error`, `mode_unavailable` and `context_too_long` 422, `busy` and `llm_rate_limited`
429, `internal_error` 500, `llm_bad_reply` 502, `llm_unavailable` and `not_ready` 503,
`llm_timeout` 504); the message is for humans and can change. Every response carries an
`X-Request-ID` (the caller's if it matches `[A-Za-z0-9_-]{8,64}`, else a fresh one, so a hostile
header cannot reach the log) that is also in the log line, so one request can be followed from the
browser to the log. If `serve_api_key` is set, every `/v1` endpoint except `/v1/models` needs it
(`/v1/papers` included); `/health` and `/ready` stay open. Request bodies are
strict (`extra="forbid"`: an unknown field is a 422, not silently ignored), queries are 1 to 1000
characters and `k` at most 50. The one subtlety for streaming: a failure *after* the first byte
cannot change the HTTP status any more, so the stream ends with an `error` event instead (13.2).

#### Go deeper (13.1)
- **Read:** the [OpenAPI Specification 3.1](https://spec.openapis.org/oas/v3.1.0); FastAPI
  [Testing](https://fastapi.tiangolo.com/tutorial/testing/); [RFC 9457: Problem Details for HTTP
  APIs](https://www.rfc-editor.org/rfc/rfc9457.html) (the standard version of machine-readable
  errors); [AIP-185: API Versioning](https://google.aip.dev/185); Stripe,
  [APIs as infrastructure: future-proofing Stripe with versioning](https://stripe.com/blog/api-versioning).
- **Book:** *Designing Machine Learning Systems*, ch. 7 (deployment and the prediction service).
- **Try it:** `uv run --extra ml paperpilot serve api`, then
  `uv run python playground/part7_try_it.py errors`. For each case, which status and code do you
  get, and why? Then, in a scratch copy, rename one field in `serving/schemas.py` and run
  `uv run pytest tests/test_serving_contract.py`: read the failure and say what a client of `/v1`
  would have seen.

### 13.2 Server-sent events and time to first token

An LLM writes an answer token by token, so waiting for the whole reply wastes the first seconds.
**Server-sent events (SSE)** is plain HTTP in which the server keeps the response open and sends
text events (`event: name`, `data: ...`, a blank line); a line starting with `:` is a comment used
as a keep-alive. It is one-way (server to browser), simpler than WebSockets, and enough here. The
browser's `EventSource` only supports GET, and the question needs a POST body, so `POST
/v1/ask/stream` is served with FastAPI's `EventSourceResponse` and the page reads the response
stream with `fetch` and a small parser (`ui/sse.js`). The events: `meta`, `passages` (the context,
sent **before** generation), `token`*, then `answer` (the full response with citations and timings)
or `error`. The request is validated in a dependency first, so a bad paper or mode still gets a real
404/422; the response also sets `Cache-Control: no-cache` and `X-Accel-Buffering: no` and sends a
keep-alive every 15 s so proxies do not buffer or time it out. If the client disconnects, cleanup is
explicit: the event source is an async generator that pulls the synchronous one in a threadpool and
closes it in a shielded scope, and a request-scoped dependency (`stream_guard`) also closes it, which
frees the generation slot (13.4).

**Time to first token (TTFT)** is the wait until the first token appears; **total time** includes
the writing. For a user watching a stream, TTFT is the felt latency. It is dominated by
**prefill**: the model must read the whole prompt before it produces any output (here five passages
plus instructions; measured at about 1,518 tokens, median). Measured in Part 7 (50 QASPER questions,
`qwen2.5:7b` in Ollama on the same Mac, `ft-minilm` on): TTFT p50 5.15 s, p95 **6.26 s** against a
2.5 s limit (**missed**); total p50 6.73 s, p95 8.62 s. Retrieval and reranking take a few tenths of
a second, and a diagnostic now shows where the rest goes (`metrics/serving/diag-ttft.json`: 20 val
questions, Ollama called directly with the API's prompt, Ollama's own timings): median first token
4,777 ms, of which **prompt evaluation 4,760 ms** (about 318 tokens/s); model load about 1 ms once
warm (5.8 s in the first row); decoding about 29 tokens/s (a median of 53.5 tokens in 1.8 s);
retrieval in the same script about 286 ms median. So "prefill dominates" is measured, not
inferred, and the L3 miss stands. The design answer is to send the passages first so the sources
are on screen during the wait. Levers, **not applied**: a shorter prompt or fewer passages (prefill
time follows prompt length), a faster model or a GPU, and prompt caching (Ollama's
`prompt_eval_duration` is documented as the time spent evaluating uncached prompt tokens). Ollama
already reuses a matching KV prefix on its own, but that helps little here because only the
instruction header is shared between questions; the passages differ.

#### Go deeper (13.2)
- **Read:** FastAPI [Server-Sent Events](https://fastapi.tiangolo.com/tutorial/server-sent-events/);
  MDN [Using server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events);
  the [HTML Standard, Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html);
  LiteLLM [Streaming + Async](https://docs.litellm.ai/docs/completion/stream); Ollama
  [Streaming](https://docs.ollama.com/api/streaming) and the
  [generate API](https://docs.ollama.com/api/generate) (the `prompt_eval_duration`, `eval_duration`
  and `load_duration` fields the diagnostic reads); NVIDIA,
  [Mastering LLM techniques: inference optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
  (prefill and decode).
- **Book:** *AI Engineering*, ch. 9 (inference optimization: time to first token, prefill and decode).
- **Try it:** `uv run python playground/part7_try_it.py stream` prints a clock next to each kind of
  event. How long until the passages and until the first token? Ask the same question twice: what
  changes and why? Then compare your first-token time with the 5.15 s median measured here, and
  read `metrics/serving/diag-ttft.json`: which of its fields adds up to the first-token time?

### 13.3 Liveness versus readiness

A **liveness** check asks "is the process running and answering?"; failing it means restart. A
**readiness** check asks "can it serve a request now?"; failing it means keep traffic away, do not
restart. Mixing them is a classic outage: if a slow model load fails liveness, the orchestrator
kills the process in a loop and it never finishes loading. PaperPilot has `GET /health` (always 200
once the service answers; the handler never touches the index, models or LLM) and `GET /ready` (200 when the models are loaded and the
startup guards passed, else 503 with the list of problems). The image's `HEALTHCHECK` uses
`/health`; Compose uses `/ready` for the API (with a 120 s start period for CPU model loading), so
the stack reports healthy only when it can answer. Honest limit: `/ready` reports the **startup**
state. It does not probe Qdrant or the LLM on each call, so a dependency that dies later does not
turn it red (a live probe would add a Qdrant round trip to every check). A second limit: `/health`
itself answers only after loading finishes, so during a slow load nothing answers at all, which is
weaker than a true early liveness probe.

#### Go deeper (13.3)
- **Read:** Kubernetes,
  [Liveness, Readiness and Startup Probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)
  (the vocabulary everyone uses); Docker
  [`HEALTHCHECK`](https://docs.docker.com/reference/dockerfile/#healthcheck).
- **Book:** *Release It!* (2nd ed.), ch. 5 (stability patterns, including fail fast).
- **Try it:** start the API and `curl -i localhost:8000/health` and `/ready`. Then break a guard
  without strict mode (`PAPERPILOT_SERVE_STRICT=false PAPERPILOT_SERVE_EXPECTED_EMBEDDER_DIGEST=x
  uv run --extra ml paperpilot serve api`): `/health` stays 200 and `/ready` returns 503 with the
  problem. Where in `loader.py` does the problem list come from?

### 13.4 Bounded concurrency and 429 backpressure

A service has a limited amount of something (here: one embedding model, one cross-encoder and a
slow local LLM). When requests arrive faster than it can serve them, either work queues up without
limit (latency grows until everything times out) or the service says "not now". **Backpressure** is
the second choice: refuse early and cheaply, with a status the caller can act on. PaperPilot's
model (one uvicorn worker, because the models and locks live in one process; the endpoints are
sync functions that FastAPI runs in a threadpool):
- **One lock around retrieval** (query encoding, search and reranking share one model each), so
  those run one at a time.
- **A bounded semaphore around generation** (default 2 slots, `serve_max_concurrent_answers`) with
  a **non-blocking** acquire: if every slot is taken the request fails at once with `429 busy`
  instead of waiting. A cached answer skips the slot.
- Provider rate limits come back as `429 llm_rate_limited`; the LLM client retries only **before**
  the first token (afterwards a retry would repeat text the user already saw) with jittered
  backoff. One shared rate limiter (`serve_llm_rpm`) covers both `/v1/ask` and the streaming client,
  so the two paths cannot together exceed the provider budget.

Measured (`/v1/search`, 200 questions): four clients do not do four times the work.
Throughput is flat (44.2 requests/s at c=1, 47.8 at c=4 against a Qdrant server on MPS, rerun; the
first run had 66.4 and 71.7) and each request waits about four times as long (p50 22.4 ms becomes
83.9 ms), which is what serialised work looks like. The retrieval lock is the designed
serialisation point; one MPS device would serialise too, and a run without the lock was not made,
so the lock is not proven to be the cause.
**Little's law** says requests in the system = throughput x latency: 47.75 per second x 83.1 ms mean
= about 4 in flight. With 4 closed-loop client threads the count is 4 by construction, so this only
confirms the numbers are consistent; it does not explain them. With the reranker on MPS it is 5.01
requests/s at c=1 and 5.01 at c=4 (p50 200 ms becomes 796 ms, p95 830 ms; mean 0.792 s, and
5.01 x 0.792 s = about 4); on CPU 1.06 and 1.05, p95 4.0 s. The CPU container went from 10.1 to 8.0
requests/s in the first run and from 24.0 to 27.2 in the rerun, so the drop at c=4 did not
reproduce.
Use percentiles, not means, to judge latency (8.5).

#### Go deeper (13.4)
- **Read:** Google SRE, [Handling Overload](https://sre.google/sre-book/handling-overload/) and
  [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/);
  MDN [429 Too Many Requests](https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/429);
  Python [semaphore objects](https://docs.python.org/3/library/threading.html#semaphore-objects);
  [Little's law](https://en.wikipedia.org/wiki/Little%27s_law); FastAPI
  [Concurrency and async / await](https://fastapi.tiangolo.com/async/); Dean and Barroso,
  [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/).
- **Book:** *Release It!* (2nd ed.), ch. 5 (timeouts, bulkheads, fail fast); *Designing
  Data-Intensive Applications*, ch. 1 (response-time percentiles).
- **Try it:** `uv run python playground/part7_try_it.py lock` prints throughput and p50 at c=1 and
  c=4 for every benchmarked profile. Predict the p50 ratio for fully serialised work (4), then find
  the outlier. Then, with the API and Ollama running, restart with
  `PAPERPILOT_SERVE_MAX_CONCURRENT_ANSWERS=1` and run `playground/part7_try_it.py busy -n 6`: how
  many answers ran, and how quickly did the 429s come back?

### 13.5 Exact versus approximate search, as measured

Finding the nearest vectors exactly means comparing the query with every stored vector (the
**exact**, or brute-force, scan); fine for tens of thousands, slow for millions (section 6).
**HNSW** (Hierarchical Navigable Small World) builds a layered graph in which each vector links to
neighbours and a search hops toward the query. It is fast and **approximate**: it can miss a true
neighbour. The knobs: `m` (links per vector), `ef_construct` (how hard the builder looks for
neighbours) and `ef` (how hard a search looks); more of each raises recall and costs build time,
memory and latency.

Part 7 measured the effect instead of assuming it. The offline rankings came from embedded Qdrant,
which scans exactly. Serving from a Qdrant **server** uses HNSW, so the same 868 QASPER val
questions were compared by top-5 **set** (the protocol's threshold: at least 98% the same, and
Recall@5 within 0.005):
- Qdrant's defaults (`m=16`, `ef_construct=100`): **96.43%** the same (837 of 868), Recall@5 0.5069
  against 0.5138 (-0.0069, about 6 questions); synthetic questions 80.0% and -0.0324. **Failed.**
- `m=32`, `ef_construct=512` (search effort follows `ef_construct`), rebuilt in about 3 minutes:
  **100%**, Recall@5 identical. Passed, but as a **post-hoc fix** on the same questions, with two
  knobs changed at once.
- Speed: p95 25.1 ms on the server against 279 ms embedded in the rerun (16.0 against 148 ms in the
  first run; 232,670 chunks). This is **not** a
  clean exact-versus-HNSW comparison: embedded is Python local-mode brute force in the same process,
  the server is Rust over HTTP, both are measured end to end including query encoding, and
  server-side `exact=true` was not measured.

The lessons: approximate search must be checked against exact search on your own data; the default
parameters are not guaranteed to be good for your data (near-duplicate neighbours, such as the
chunks of one paper, make the boundary of a top-5 set fragile; my reading, not tested); and a fix
made after a pre-registered failure is a deviation to be disclosed, not a clean pass.

#### Go deeper (13.5)
- **Read:** the [HNSW paper](https://arxiv.org/abs/1603.09320) (Malkov and Yashunin); Qdrant
  [Indexing](https://qdrant.tech/documentation/concepts/indexing/) and
  [Search](https://qdrant.tech/documentation/concepts/search/) (`hnsw_ef`, and `exact` to force a
  brute-force scan, which is how you measure recall); [ANN-Benchmarks](https://ann-benchmarks.com/).
- **Book:** *Hands-On LLMs*, ch. 8 (nearest-neighbour search and vector databases).
- **Try it:** `uv run python playground/part7_try_it.py parity` shows the failed and the passing
  P2 files side by side. Then `uv run python playground/part7_try_it.py ann` builds a toy clustered
  index in numpy and prints "same top-5 set" against the share of data scanned: at how many probes
  does it reach 98%, and what changes if the clusters overlap more?

### 13.6 Training-serving skew and parity tests

**Training-serving skew** is a difference between how a model is used when it was measured and how
it is used in production, so the measured number no longer describes the service. It is silent: no
error, just worse answers. Where it could enter PaperPilot: the query text (the ` (paper:
"<title>")` suffix and the BGE query prefix); the chunk text (`Chunk.embedding_text()` is title,
heading and text); the index (exact against HNSW); the device (MPS against CPU numerics); the model
version (an unpinned hub name); the reranker input (512 tokens, raw logit, ties by stage-1 rank).

The defence in Part 7 is a **parity test**: send the evaluation's own inputs through the service and
compare with the evaluation's own outputs. P1: embedded Qdrant, same top-10 **order** on at least
99% of the 868 questions and equal Recall@5: result 868 of 868. P3: `ft-minilm` over the `base`
candidates, same top-5 **set** on at least 97%: 867 of 868 (99.88%), Recall@5 0.818 on both sides;
the one different question is unexplained (a score tie or a float difference would fit, not
checked). P2 (13.5) is the same test finding approximation. The thresholds were committed before
the runs (11.6), so a miss is a result and not an argument. The reference limits the claim: parity
only shows the service equals the offline pipeline. If a bug is shared by both (a wrong label, a
leaked chunk) parity will not see it, and these val questions also served model selection in
Parts 5 and 6, so it is a parity check and **not a held-out claim**.

#### Go deeper (13.6)
- **Read:** Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
  (the training-serving skew rules, #29 to #37); Breck et al.,
  [The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/);
  Google Cloud,
  [MLOps: continuous delivery and automation pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning).
- **Book:** *Designing Machine Learning Systems*, ch. 8 (distribution shifts and monitoring) and
  ch. 7.
- **Try it:** `uv run --extra ml python playground/part7_try_it.py skew` re-embeds 16 chunks after
  five small changes to the text (no heading, a query prefix on a document, lower-casing, ...) plus
  an unchanged control, and prints the lowest cosine to the stored vector. Which changes does a 0.999 threshold catch, and
  which would 0.9 let through? What would you add to a parity test to catch a skew that both sides
  share?

### 13.7 Startup guards

A **guard** is a check that refuses to run in a wrong state instead of producing plausible garbage.
At startup the loader (`serving/loader.py`) checks: the retriever and reranker **names** are
valid; the index **manifest** matches the configured model digest, collection and dimension (for a
Qdrant server the manifest is read from the collection's metadata, and a collection without one is
an unfinished push); the **expected digests** from the environment
(`PAPERPILOT_SERVE_EXPECTED_EMBEDDER_DIGEST`, and the reranker's) equal the loaded models; a
**vector-space self-check** re-embeds 16 stored points with the configured model and requires a
minimum cosine of at least **0.999** against the stored vectors; the reranker loads from the local
bundle only; the Ollama probe is best-effort and never fails startup; and a **warm-up** search runs
so the first user does not pay for lazy initialisation. With
`serve_strict` (on by default; the Compose file passes it through) a failed guard stops the service;
without it the service starts, lists the failures in `/ready` (503) and logs them. `paperpilot
serve check` runs every guard without strict mode and prints what failed. Fail fast is a design
choice: a service that refuses to start is noticed in seconds, a wrong index is noticed in weeks.
The self-check exists because names lie: the base embedder's digest is `...@unpinned`, so only
re-embedding proves the model still reproduces the index.

*Part 8 (built) feeds a guard:* when the served reranker is the one the release names and the release
digest is a sha256, that digest becomes the expected digest, so `serve_strict` refuses weights that are
not the released ones (the `base` retriever has a hub id, not a sha256, so it adds no check). A bundle
whose `release.json` differs from the image's baked release file also makes strict startup refuse. The
CI e2e proves the refusal by starting the API with a wrong reranker digest ([14.3](#143-evidence-integrity-digests-hashes-and-append-only-history)).

#### Go deeper (13.7)
- **Read:** the 12.4 list (Rules of Machine Learning, Hidden Technical Debt in ML Systems);
  Breck et al., [The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)
  (tests for data, model and infrastructure before serving).
- **Book:** *Release It!* (2nd ed.), ch. 5 (fail fast); *Designing Machine Learning Systems*, ch. 7.
- **Try it:** with the API's environment set, run `uv run --extra ml paperpilot serve check` and read
  `retriever.selfcheck.min_cos` in the JSON. Then set
  `PAPERPILOT_SERVE_EXPECTED_EMBEDDER_DIGEST=wrong` and run it again: which guard fails, what is the
  exit code, and what would `serve_strict` have done to the API?

### 13.8 Container images: layers, multi-stage builds, non-root, CPU-only torch

A **container image** is a stack of read-only **layers** (one per Dockerfile instruction that
changes files) plus metadata; a container is a running process from an image. Image size matters
for pulls and for attack surface, and it is dominated by what you install. Part 7's
`docker/api.Dockerfile`:
- **Multi-stage build.** A `builder` stage exports the locked requirements from `uv.lock`
  (`uv export --locked`), prunes packages the API never imports (mlflow, datasets, accelerate and
  the ingest parsers), and installs into `/opt/venv`; the `runtime` stage copies only that
  virtualenv, so build tools and caches never reach the final image.
- **CPU-only PyTorch.** The default torch wheel drags in several GB of CUDA libraries (`nvidia-*`,
  `triton`) that a CPU container cannot use. The build installs the CPU wheel of the **same locked
  version** from PyTorch's CPU index and deletes `torch/test` and `torch/include` (about 180 MB).
- **Pinned and checked.** The base image and uv are version-pinned; build-time assertions fail the
  build if `torch.version.cuda` is not `None` or if a `site-packages` entry name starts with
  `nvidia`, `triton`, `mlflow` or `cuda` (the other pruned packages are not asserted).
- **Non-root.** The process runs as uid 10001 (`app`, no login shell). Compose adds a read-only
  root filesystem, `cap_drop: ALL` and `no-new-privileges`.
- **No data, models or secrets inside.** Models, BM25 and the catalog come from a bundle mounted
  read-only at `/bundle` (13.10); keys are passed as environment variables at run time.

Measured: 1.58 GB on arm64 and 1.68 GB on amd64 (emulated), uncompressed filesystem, against a
2.0 GB target; `/health` answered 200 in about 1 s with an empty bundle. The CI amd64 image is
1.71 GB; the CI job fails above 2.0 GB and asserts that `/health` answers within 15 s
of the API container start. Honest limit: the base image and uv are pinned by **tag**
(`python:3.12.16-slim-bookworm`, uv 0.13.10), not by digest, so a re-tagged upstream image could
change a rebuild.

#### Go deeper (13.8)
- **Read:** Docker [multi-stage builds](https://docs.docker.com/build/building/multi-stage/) and
  [building best practices](https://docs.docker.com/build/building/best-practices/);
  [Using uv in Docker](https://docs.astral.sh/uv/guides/integration/docker/); PyTorch
  [Get Started](https://pytorch.org/get-started/locally/) (the CPU wheel index); OWASP
  [Docker Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Docker_Security_Cheat_Sheet.html)
  (non-root, read-only, capabilities).
- **Book:** *Designing Machine Learning Systems*, ch. 7 (deployment).
- **Try it:** build it (`docker build -f docker/api.Dockerfile -t paperpilot-api:dev .`), then
  `docker run --rm paperpilot-api:dev id -u` (10001) and `docker history paperpilot-api:dev`: which
  layer is the biggest? In a scratch copy change the `grep -v` pattern to `'^torch'` so the CUDA
  requirements stay, and rebuild: how much bigger is it, and which assertion fires?

### 13.9 Compose: networking, volumes, health checks and start order

**Docker Compose** describes several containers as one stack. In `compose.yaml`:
- **Networking.** Services join one default network and reach each other by service name: the API
  uses `PAPERPILOT_QDRANT_LOCATION=http://qdrant:6333`. Ports are published to `127.0.0.1` only, so
  nothing is exposed on the LAN. A container that must reach a program on the Mac (Ollama) uses
  `host.docker.internal`, which Compose maps with `extra_hosts: host-gateway`, because Docker cannot
  use Metal and so a containerised LLM on a Mac would run on CPU.
- **Volumes.** `qdrant-storage` (named volume) keeps the vectors across restarts; the bundle is a
  **bind mount**, read-only; `api-logs` keeps the JSONL logs. Named volumes are managed by Docker,
  bind mounts point at a host folder.
- **Health checks and start order.** `depends_on` with `condition: service_healthy` makes the API
  wait until Qdrant's check passes (it fetches `/readyz` with bash, because the image has no
  `curl`), and the API's own check is `/ready` (13.3). Start order alone is not readiness: a
  container that has started is not a service that is ready.
- **Config.** Secrets and model choices are passed through from the shell (`PAPERPILOT_LLM_API_KEY`,
  `PAPERPILOT_RERANKER`, ...) with no default in the file. The one default is the LLM base,
  `${PAPERPILOT_LLM_API_BASE-http://host.docker.internal:11434}`: the `-` form applies it only when
  the variable is **unset**, so an explicitly empty value is not silently replaced. (`Settings`
  treats an empty `PAPERPILOT_X=` as unset only for its optional fields: `qdrant_api_key`,
  `llm_api_base`, `llm_api_key`, `judge_api_key`, `llm_mock_response`, `serve_api_key`,
  `serve_bundle_url` and the `serve_expected_*` digests; an empty `serve_log_dir` keeps its default.) The header of `compose.yaml` documents how to seed
  Qdrant (13.10).

#### Go deeper (13.9)
- **Read:** Compose [startup order](https://docs.docker.com/compose/how-tos/startup-order/),
  [networking](https://docs.docker.com/compose/how-tos/networking/) and the
  [services reference](https://docs.docker.com/reference/compose-file/services/); OrbStack
  [container networking](https://docs.orbstack.dev/docker/network) (`host.docker.internal`); Qdrant
  [Snapshots](https://qdrant.tech/documentation/concepts/snapshots/) (how vectors could travel
  instead of `push-index`).
- **Book:** *Designing Machine Learning Systems*, ch. 7 and ch. 10 (infrastructure).
- **Try it:** `docker compose up -d`, then `docker compose ps` and `docker inspect --format
  '{{json .State.Health}}' paperpilot-api-1` (the container name may differ). Stop Qdrant
  (`docker compose stop qdrant`) and watch `/health`, `/ready` and a search: which still answer?
  What would a live readiness probe have to do to notice?

### 13.10 Config-selected models, digests and the private bundle

In Part 7 **which model runs is configuration, not code**: `PAPERPILOT_RETRIEVER` (`base` or a
fine-tuned embedder), `PAPERPILOT_RERANKER` (`none` or `ft-minilm`), `PAPERPILOT_LLM_MODEL` and
`PAPERPILOT_DEVICE` go through `Settings` (the Twelve-Factor idea: config in the environment).
The service reports what it loaded: `GET /v1/models` lists the retriever, reranker and LLM with
their digests (sha256 of `model.safetensors`, the Ollama model digest), the index's chunk digest,
the self-check result and a `default` or `candidate` label; every response repeats the models used
with `candidate: true` when a non-default retriever or reranker served it; the request log records
the digests. That is 12.4 (the identity of an artifact is part of the artifact) carried into the
running service. (Part 8, built: what moves the default is not an alias but the release manifest,
`configs/release.json`; precedence is an explicit environment variable, then the manifest's production
release, then the `Settings` defaults, see [14.1](#141-the-release-manifest-as-the-source-of-truth).
`/v1/models` also reports the release id, the release file's sha256 and any overrides, and the request
log records the release id.)

**The private bundle** is how the models travel. `serve bundle` copies the base embedder's pinned
Hugging Face snapshot, the chosen rerankers, the BM25 index and the paper catalog into one folder
with a `bundle.json` holding a sha256 and size for every file (`--archive` adds a `.tar` and a
sidecar `.sha256`). `serve fetch` downloads or copies it, extracts it **safely** (no absolute paths,
no `..`, no links), checks every file against `bundle.json`, refuses extra files, re-checks the
model-weights digests and only then installs it; a redirect to another host drops the
`Authorization` header, and non-https redirects are refused (http only for localhost). It is
**private** because it contains arXiv paper text and models trained on it.

By default it holds **no vectors** (354 MB). A Qdrant server needs them seeded, in one of two
ways. From this machine's embedded index: `serve push-index` (a verified copy, no re-embedding);
that is what the fresh-machine test (F1) did, on the same Mac, so its limit is that the vectors
came from the same machine. From the bundle itself: `serve bundle --with-index` (opt-in, about
1.1 GB) also ships the embedded index folder `data/index/qdrant` and `data/index/manifest.json`,
and `serve push-index --from <bundle>/data/index/qdrant` copies it into a Qdrant server (the
`compose.yaml` header gives the `docker compose run ... paperpilot serve push-index --from /seed/qdrant`
recipe, then `docker compose restart api`). The `--with-index` path is unit-tested but was not run
against Docker. Qdrant snapshots (restore from a snapshot file) are not built. Two limits remain:
the sha256 values are **self-attested** (they come from the same source as the files, so they catch
corruption, not a malicious source), and there is no signature.

#### Go deeper (13.10)
- **Read:** The Twelve-Factor App, [Config](https://12factor.net/config); Hugging Face
  [cache layout](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) (`refs`,
  `snapshots`, why the bundle dereferences symlinks); Qdrant
  [Snapshots](https://qdrant.tech/documentation/concepts/snapshots/); MLflow
  [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/) (aliases, the 12.5 list).
- **Book:** *Designing Machine Learning Systems*, ch. 7 and ch. 10; *AI Engineering*, ch. 10
  (architecture and user feedback).
- **Try it:** `uv run --extra ml paperpilot serve bundle --out /tmp/bundle-demo --reranker ft-minilm`
  (it needs the models on your machine), flip one byte of a weights file inside `/tmp/bundle-demo`, and run
  `uv run paperpilot serve fetch /tmp/bundle-demo --dest /tmp/bundle-installed`: which check refuses
  it, and what is in the message? Then `GET /v1/models` on the running API and find the three
  digests that identify what is being served.

### 13.11 Benchmarking honestly: run-to-run variance, diagnosing a miss, the thread count

A latency number is a measurement of one run on one machine in one state, not a property of the
code. Part 7 ran most benchmarks twice (not the L3 stream) on an interactive laptop (a load average
of about 3 to 4 was seen during the session, not recorded per run; other programs running) and the
results differ: embedded search p95 148 -> 279 ms (1.9x); server L1 16.0 -> 25.1 ms (1.6x); CPU
rerank L2 976 -> 1,018.9 ms (crossing Part 6's 1.0 s flag); the CPU container's L1 p95 158.5 ->
46.5 ms (3.4x) and its c=4 p95 971 -> 161.7 ms (6x; 8.0 -> 27.2 requests/s, 3.4x). The 158 ms
**miss did not reproduce**. The honest handling is to report both runs, say which file is current,
not call the miss fixed (nothing was changed), and not invent a cause: machine load is the
likeliest, and it was not measured. What follows: on a shared machine a single p95 can be off by
several times (3.4x for the container L1 here, 6x at c=4). Repeat the run, report the spread, keep
the threshold fixed (the verdicts that flipped or newly flagged are listed, not renegotiated).

**Diagnosing a miss means measuring the suspected part directly.** Two guesses in the first draft
of Part 7 were turned into measurements:
- *Where does the first token's 5 s go?* Calling Ollama directly and reading its own timings
  gave prompt evaluation 4,760 ms of a 4,777 ms median (13.2). A guess ("prefill dominates")
  became a number, and the levers (shorter prompt, faster model, prompt caching) are now aimed at
  the right thing.
- *Why is the container's query embedding slow?* The guess "a slower CPU in the Linux VM" was
  tested by timing one-query embedding on CPU in three settings (`diag-container-embed.json`):
  host with 5 threads (torch's default there) **10.2 ms**; container with torch's default of 11
  threads **48.8 ms**; container with `OMP_NUM_THREADS=5` **10.3 ms** (2 threads: 15.4 ms). The same
  code and weights on the same CPU are 4.7 times slower with 11 threads, so the guess was wrong.

**The thread count (too many threads for the work).** PyTorch parallelises a CPU operation across a
pool of threads (sized from the CPU count it sees, which inside a container or VM can be all of
the VM's cores). A query is a few tokens through a small model, so there is very little work per
operation. With 11 threads each small operation is split into tiny pieces and all of them must
finish before the next operation starts, so the slowest thread sets the pace; on a busy host some
cores are not really free, so threads wait on each other. Capping the pool (`OMP_NUM_THREADS`, or
`torch.set_num_threads`) removes the stragglers and fixed it in the measurement. This is the
mechanism as I understand it; I did not test it. The effect is bounded: the difference
(48.8 - 10.3) is about 38 ms of per-request time, so it cannot explain the 158 ms p95 by itself (the
diagnostic's own conclusion says so). The rerun's whole-request p50 (41.5 ms) is below the
diagnostic's embedding-only p50 (48.8 ms), so the two do not line up. The likeliest reading is that
the cost of 11 threads depends on how busy the host is, and the diagnostic (no timestamp recorded)
and the rerun ran at different times; "about 40 ms" is a bound under the diagnostic's conditions,
not a constant. The diagnostic loaded the served base embedder
(`bge-small-en-v1.5`; its first note wrongly said `qtr-hn` and was corrected). **Nothing was changed in Part 7**: a thread cap in the image or in `Settings` was a candidate follow-up. A
caution that applies to every such fix: change one thing, re-measure on a quiet machine, and keep
the before and after.

**Part 8 followed it up (built; [14.8](#148-thread-tuning-and-container-latency)).** `Settings` now has
`serve_torch_threads` (optional, at least 1; it caps torch's threads before any model loads, and
`/v1/models` reports the effective count and, additively, `torch_threads_set`: true when the setting
set it, false when torch's default is in force). A pre-registered sweep, T0, ran reranked `/v1/search` in
the container with torch's default (11 threads here), 2, 4 and 8: p50 **1,913, 2,282, 1,250 and 1,155
ms**. 8 threads had the lowest p50, so the compose default is 8 when the variable is unset (the line is
`${PAPERPILOT_SERVE_TORCH_THREADS-8}`, no colon: set but empty gives torch's own default). The
cap is not clamped to the container's CPUs, so a 2 to 4 core host would oversubscribe. It agrees in direction with the finding above (11 is slow), and
shows too few is slow as well for the heavier reranker. The caveats are the same as for every run in
this section: the host was busy during the first two runs (load average 11.9 and 9.9 at their start,
against 6.6 to 7.0 for the last two), the settings ran in a fixed order while the load fell, and each
was one run, so the 4 against 8 gap (8%) is not separated from machine state.

#### Go deeper (13.11)
- **Read:** PyTorch,
  [Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
  (the "Utilize OpenMP" section: `OMP_NUM_THREADS`, CPU affinity); a PyTorch forum thread on
  [performance collapse under concurrent CPU inference (thread oversubscription)](https://discuss.pytorch.org/t/performance-collapse-under-high-concurrency-cpu-inference-thread-oversubscription/224189);
  Brendan Gregg, [The USE Method](https://www.brendangregg.com/usemethod.html) (check utilisation,
  saturation and errors of each resource before guessing); Dean and Barroso,
  [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/).
- **Book:** *Designing Data-Intensive Applications*, ch. 1 (response-time percentiles and why a
  single run is not a distribution); *AI Engineering*, ch. 9 (inference optimization).
- **Try it:** write `playground/part7_threads.py` that loads `BAAI/bge-small-en-v1.5` with
  sentence-transformers on CPU (`device="cpu"`), embeds the same 60 short questions one at a time
  and prints the median ms per query for `torch.set_num_threads(n)` with n in 1, 2, 4, 8 and the
  value of `torch.get_num_threads()` by default. Where is the minimum on your machine? Run it twice,
  once with the laptop idle and once with a busy loop running in another terminal
  (`yes > /dev/null`), and compare the two curves: which thread count suffers most under load, and
  what does that say about trusting one benchmark run?

## 14. CI/CD and model promotion

*Built in Part 8 ✅: `src/paperpilot/release/`,
`configs/release.json`, `.github/workflows/ci.yml`, `docker/ci-e2e.sh`. Deep dive:
[08-promotion-ci.md](parts/08-promotion-ci.md).*

**Continuous integration** (CI) runs checks on every change; **continuous delivery** (CD) keeps what
passes always releasable. For software the "change" is code. For an ML system it is also a **model**,
and "is it better?" is a statistical question, not a test that is green or red. Part 8 adds the
missing step: a **promotion decision**, made by written rules on committed evidence, recorded in git,
and enforced before an image is published.

| Piece | What it is in PaperPilot |
|---|---|
| The record of production | `configs/release.json`: release `r1` (`base` retriever, no reranker), `production: r1`, no events |
| The decision | `paperpilot release gate`: rules M1, M2, R0-R2, T0, D1, D2, E1-E6 (`release/rules.py`) |
| The act | `release promote` / `release rollback`, which move the pointer and append an event |
| The enforcement | CI jobs `check`, `gate`, `docker`, `publish` (private image on GHCR) |
| The first decision | **`r2` (base + `ft-minilm`) not promoted**: R1 passed (+0.180), R2 failed (guardrail upper bound 0.0657 against 0.05) |

Honest status: the mechanism works on the one real decision it has made (it refused). The container
checks D1 and D2 were not run, and no promotion or rollback has happened for real. After the merge,
the first push to `main` published an image; the package, its tags and its attestations have not
been inspected.

### 14.1 The release manifest as the source of truth

*Built in Part 8. Deep dive: [08-promotion-ci.md](parts/08-promotion-ci.md#how-promote-rollback-and-sync-registry-work).*

"What is in production?" needs one authoritative answer. In PaperPilot it is a JSON file in git:
`releases` (append-only; each names a retriever and reranker with their model digests and the hashes
of the evidence files behind it), a `production` pointer to one release, and `events` (promotions and
rollbacks). Today it holds `r1`: schema `release-v1`, retriever `base` with digest
`BAAI/bge-small-en-v1.5` (a hub id, not a sha256), reranker `null`, gate verdict `baseline`. A
validator (`ReleaseFile._history`) ties the pointer to the events: the first event must start at the
lowest-numbered release, each event must start where the last one ended, and `production` must be
where the last one ended, so a hand-edited pointer that the history does not explain does not load.

Why a file in git rather than a registry alias or a setting on the server: a promotion becomes a
**reviewable diff** with history (`git log`, `git blame`); CI can **recompute** the decision from it;
a rollback is a commit; and there is no hidden state. This is the same idea as GitOps (desired
state declared, versioned, immutable history) and as the Twelve-Factor "config is separate from
code". The MLflow alias `production` is a **view** of the manifest (rebuilt by `release sync-registry`,
never read back, see 12.5).

**Serving reads it.** Precedence, highest first: an explicit `PAPERPILOT_RETRIEVER` /
`PAPERPILOT_RERANKER` (labelled `candidate` and listed under `release.overrides` in `/v1/models`
only when it differs from the release's model; equal to the release's it is `default`), then
the manifest's production release, then the `Settings` defaults (`base` / `none`), which stay as the
offline baseline that works with no manifest. Env above the release is deliberate: you can try a candidate without
touching production, which is how `r2` was served in the thread sweep (`release.id` `r1`,
`overrides: ["reranker"]`). Release above env would make that impossible.

#### Go deeper (14.1)
- **Read:** [OpenGitOps principles](https://opengitops.dev/); The Twelve-Factor App,
  [Config](https://12factor.net/config); MLflow [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)
  (aliases: mutable pointers, and why this project does not make them the authority).
- **Book:** *Designing Machine Learning Systems*, ch. 10 (MLOps infrastructure: registries and
  versioning); Humble and Farley, *Continuous Delivery*, ch. 5 (the deployment pipeline).
- **Try it:** run `uv run paperpilot release show`, then read `ReleaseFile._history` in
  `src/paperpilot/release/schema.py`. In a copy of the manifest under `playground/`, add an `events`
  entry that moves production to `r2` without adding release `r2` and load it with `load_release_file`:
  which validation message do you get? Then explain why the pointer and the events are both stored.

### 14.2 The pre-registered gate and why blind rules

*Built in Part 8. Extends 10.9 and 11.6.*

A **gate** is a rule that must pass before a change moves on. A gate you write **after** seeing the
numbers measures nothing: with enough freedom (which metric, which threshold, which subset) some
reading of any result passes (Gelman and Loken's "garden of forking paths"). So Part 8 wrote the
rules, thresholds and the outcome of a failure in `docs/parts/08-promotion-ci.md` **before any
measurement**, as the **protocol commit** (`bf66913`). Later changes are **amendments that only
add**; the gate finds the protocol commit as the commit that first *added* the file, so editing the
file does not move it. The thresholds are **constants in `rules.py`**, not settings or flags.

Two labels on every rule (shown in the gate file as `blind` and `blocking`):
- **Blind:** the outcome was unknown when the rule was written. M1 and M2 (the reranker was already
  the selected winner with a final test CI above 0) were **not** blind and are labelled
  `known_before_protocol`; R0, R1, R2, T0, D1, D2 were.
- **Blocking:** a miss stops promotion. T0 (the thread sweep) is report-only: it sets a default.

The answer rules for `r2` against `r1`, on the 339 confirm questions (126 papers, never run before):
R0 the comparison is the claimed one (same questions, same judges, the protocol's prompt, k, mode
and generator); R1 strict correctness up by at least **+0.03** with a paired paper-level bootstrap
CI lower bound above 0 (10,000 resamples, seed 13); R2 every Part 4 guardrail passes. Outcome rule:
if a blocking rule fails, the baseline stays, the failure is recorded, and **a fix is a new release
id with fresh evidence**, never a rewrite of the miss. Result for `r2`: R0 pass, R1 pass (+0.1799,
[0.1286, 0.2331]), **R2 fail**, so verdict `fail`.

#### Go deeper (14.2)
- **Read:** Center for Open Science, [Preregistration](https://www.cos.io/initiatives/prereg); Gelman
  and Loken, [The garden of forking paths](https://sites.stat.columbia.edu/gelman/research/unpublished/forking.pdf)
  (PDF); Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
  (rule 9, detect problems before exporting models); the 10.9 and 11.6 lists.
- **Book:** Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments*, ch. 7 (metrics and
  guardrails; chapter number from memory); *Designing Machine Learning Systems*, ch. 6.
- **Try it:** open `metrics/release/r2/gate.json` and for each check write down: blind or not,
  blocking or not, status. Which rules could the owner have failed when they were written? Then
  invent a new rule you would pre-register for the next release, with its threshold and what a
  miss would mean, before looking at any number.

### 14.3 Evidence integrity: digests, hashes and append-only history

*Built in Part 8.*

A rule set is only as good as the evidence it reads. The gate checks that the evidence is what it
claims to be, not that it is true (it cannot):
- **E4, a hash per file:** the release records the sha256 of every evidence file; a changed byte fails.
- **E3, committed after the protocol:** each evidence file was first committed **after** the protocol
  commit, which must be an **ancestor** of the commit being checked (`git merge-base --is-ancestor`).
  Part 6's selection and final-test files must be **unchanged** since it.
- **E5, append-only:** against the base (`main`, or the push's `before`), no release was changed or
  removed, they are still first and in order, and the base's events are a **prefix** of the current
  ones. Amendment 1 found the first version compared the manifest with itself on a push to `main`, so
  it always passed; now an explicit base that resolves to HEAD is `missing`, and the default base on
  `main` falls back to `HEAD^1` (the push's previous commit) rather than HEAD.
- **E6, the test split stays closed:** no test-split file changed since the protocol commit.
- **E2, a digest chain:** the reranker digest must be the same in the release, the Part 6 selection,
  the final test, the confirm run and the digest the service reported in the container runs; the
  chunks digest the same across the runs. For `r2` E2 is `missing`, because the container runs were
  not made. The `base` retriever's weights are not pinned (its "digest" is the hub id), so E2 shows the
  same retriever **name**, not the same weights.

The git requirements have a consequence: **merge the PR with a merge commit.** A squash or rebase
merge creates new SHAs, so the protocol commit and the evidence commits stop being the ones the
manifest and E3 refer to. Said plainly, a squash or rebase merge **permanently breaks the gate on `main`**
(E3 and all three committed gate files; the reviewer reproduced it in a throwaway clone, I did not run it),
so choose "Create a merge commit". And CI recomputes everything: the `gate` job runs `release gate --all` and
fails if any committed gate file differs from the recomputation.

#### Go deeper (14.3)
- **Read:** Git, [`git merge-base --is-ancestor`](https://git-scm.com/docs/git-merge-base); GitHub,
  [about merge methods](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/about-merge-methods-on-github);
  the OCI [digest definition](https://github.com/opencontainers/image-spec/blob/main/descriptor.md)
  (the same content-addressing idea).
- **Book:** *Designing Machine Learning Systems*, ch. 6 (experiment tracking and versioning); Chacon
  and Straub, *Pro Git*, ch. 3 (branching and merging).
- **Try it:** run exercise 5 of the Part 8 doc (the merge-commit demo), then read `check_e3` and
  `check_e5` in `src/paperpilot/release/evidence.py`. Which sentence of `check_e3` fails after a squash?
  What would E5 say if a later commit changed the `reason` text of `r1`?

### 14.4 Fail closed

*Built in Part 8.*

A check that cannot decide has two safe-looking choices: **fail open** (let it through) or **fail
closed** (stop it). A gate must fail closed: "I couldn't tell" is not "it is fine" (OWASP calls the
principle "fail securely"). The code does this in specific places:
- A missing evidence file is `missing`; an unreadable one, a wrong type or **NaN** or infinity is
  `fail`. Amendment 1's review found the first gate **failed open on NaN**; fixed before any measurement.
- No comparison tolerance: a recorded number is compared with the limit exactly, differences of
  4-decimal values are taken in `Decimal`, and the D1 match rate is integer arithmetic
  (`100 * matches >= 97 * queries`).
- The verdict has a middle state: any blocking `missing` gives `incomplete`, which also does not promote.
- `promote` refuses before writing anything if there is no T0 file, no base for E5, or the release id
  exists already; on any non-pass it writes only the null-result record.
- `rollback` has **no force flag**, and refuses a target that does not recompute to `baseline` or `pass`.
- The R2 rule decides each guardrail with the same function as `compare-answers` and also requires its
  answer to **equal** the status the tool recorded.

The cost is false refusals and friction, which is the right trade for a production gate. It is the
same idea as `serve_strict` (13.7): a service that refuses to start with the wrong weights is
noticed in seconds.

#### Go deeper (14.4)
- **Read:** OWASP, [Fail securely](https://community.owasp.org/Fail_securely); Google SRE book,
  [Release Engineering](https://sre.google/sre-book/release-engineering/); the 13.7 list.
- **Book:** Nygard, *Release It!* (2nd ed.), ch. 5 (stability patterns: fail fast).
- **Try it:** run exercise 2 of the Part 8 doc (it builds a doctored copy of the confirm file in
  memory): which edit makes R2 flip, which one is refused, and what does NaN do? Then say in one
  sentence what in the real pipeline stops you doing this to the committed file.

### 14.5 Null results are results

*Hit in Part 8.*

*Presented in Part 11 ✅* ([11-showcase.md](parts/11-showcase.md)): this miss is on the front page,
with what it does and does not show.

Pre-registering a gate means it can say no. Part 8's first decision was a no, and it was planned for
(the protocol said a null result "is a successful outcome of the part"). What the data did and did not say:
- **The primary metric moved clearly:** strict correctness 0.4469 to 0.6268, +0.180 [0.129, 0.233].
- **The guardrail could not be cleared with this sample:** unsupported-answer rate 0.1272 to 0.142
  (+0.015), upper CI bound **0.0657** against a limit of **below 0.05**. The paired counts are 30
  unsupported only in A, 35 only in B, 13 in both, 260 in neither. **McNemar's test** on 30 against 35
  gives p about 0.62 (no evidence of a difference either way).
- **Power.** The standard error of the difference is about 0.026, so the upper end of a 95% interval
  sits about 0.051 above the estimate. If the true difference were 0, the rule would pass about **48%** of
  the time: with 339 questions it is a coin flip. At the observed +0.015, the expected upper bound
  reaches 0.05 at about **710 questions** (and is still a coin flip there; more are needed to pass
  reliably). **Statistical power** is the chance a test detects what is really there; it grows with
  sample size, and a limit this close to the noise needs a big sample.
- **Structure of the metric.** The unsupported-answer rate counts an abstention as 0 and averages
  over all questions, so a system that answers more is penalised: `r2` abstained 30.7% to 15.6%;
  per answered question the unsupported share **fell** (0.184 to 0.168). And the ruler is an
  unaudited LLM judge: the mean correctness score (judge 1 / 0.5 / 0) of `r2`'s answered "unsupported"
  rows is 0.72 and 77% of them cited a labelled-positive chunk, which suggests the judge mislabels
  some good answers (a hypothesis).
- **A pattern, not a surprise:** in four of the five end-to-end comparisons of a fine-tuned model the
  same guardrail missed on interval width (upper bounds 0.069 Part 5 test, 0.0725 and 0.055 Part 6 val
  and test, and now 0.0657; Part 5's val run passed, and those questions had selected the winner).

What to do with a null: keep it, explain it, **do not tune the rule on the same data**. Follow-ups
that are legitimate: audit the judge by hand; run a **new** pre-registered comparison, as a new
release id on 700 or more fresh questions, with the rule unchanged and a power calculation in the
protocol. Reading the result as "the reranker is harmful" is as wrong as "the guardrail is wrong,
promote it": the data supports neither.

#### Go deeper (14.5)
- **Read:** Ioannidis, [Why Most Published Research Findings Are False](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.0020124)
  (underpowered studies and selective reporting); Wikipedia,
  [Power of a test](https://en.wikipedia.org/wiki/Power_of_a_test) and
  [McNemar's test](https://en.wikipedia.org/wiki/McNemar%27s_test); the 10.3 and 10.10 lists.
- **Book:** Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments*, ch. 17 (the statistics,
  including power; chapter number from memory); *AI Engineering*, ch. 3 and 4 (evaluation).
- **Try it:** run exercise 3 of the Part 8 doc (`playground/part8_power.py`, a numpy simulation). Find
  how many questions give a 90% chance of passing at a true difference of +0.015, and at 0. Then write the
  sentence you would add to a protocol so that the sample size is justified before the run.

### 14.6 Publishing images by digest and immutable tags

*Built in Part 8 ✅; the first push to `main` published an image, which has not been inspected.*

A **tag** (`:main`, `:sha-1a2b3c4`) is a **mutable name**: someone can push a different image under it.
A **digest** (`sha256:...`) is the hash of the image's manifest (here an index, because provenance and
SBOM attestations are attached), so it names exact bytes: if the bytes change the digest changes. Safe publishing therefore tests and promotes a **digest**:
1. build and push the image **by digest only** (`push-by-digest=true`, no tag; provenance and SBOM
   attestations attached);
2. pull `repo@sha256:...` and run the end-to-end script on it;
3. only if that passed, add the tag `sha-<short>` (`docker buildx imagetools create`, which adds a name to
   the same manifest: no rebuild);
4. on a push to `main`, add `:main` last, and only if `git ls-remote origin refs/heads/main` still equals
   the commit being published (a newer push owns it).

A failed e2e therefore leaves **no tag at all** (the untagged digest just sits in the registry),
and a tag never points at an untested image. Around it: the repository is private and the GHCR
package defaults to private; workflow permissions are `contents: read`, and only `publish` has
`packages: write`; the only credential is the built-in `GITHUB_TOKEN`; third-party actions in
`publish` are pinned to commit SHAs, because a version tag of an action is mutable too. Enforcement
sits inside `publish` (it `needs` `check`, `gate` and `docker`) because branch protection on a
private repository depends on the GitHub plan, which is unconfirmed. Limits, still unverified: the
pushed package's privacy and linking, and attestations surviving the retag. The Part 7 note still applies in spirit: build inputs pinned by tag (the
base image) can drift under you (13.8); Part 8 did not change that: the base images are still pinned by
tag only (`python:3.12.16-slim-bookworm` and `ghcr.io/astral-sh/uv:0.13.10` in `docker/api.Dockerfile`).

#### Go deeper (14.6)
- **Read:** Docker, [pin base image versions](https://docs.docker.com/build/building/best-practices/#pin-base-image-versions),
  the [image exporter](https://docs.docker.com/build/exporters/image-registry/) (`push-by-digest`),
  [`imagetools create`](https://docs.docker.com/reference/cli/docker/buildx/imagetools/create/),
  [`imagetools inspect`](https://docs.docker.com/reference/cli/docker/buildx/imagetools/inspect/) and
  [build attestations](https://docs.docker.com/build/metadata/attestations/); GitHub,
  [security hardening for Actions](https://docs.github.com/en/actions/security-guides/security-hardening-for-github-actions),
  [`GITHUB_TOKEN`](https://docs.github.com/en/actions/security-for-github-actions/security-guides/automatic-token-authentication),
  [workflow `permissions`](https://docs.github.com/en/actions/writing-workflows/workflow-syntax-for-github-actions#permissions)
  and the [Container registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry).
- **Book:** Humble and Farley, *Continuous Delivery*, ch. 5 and ch. 10; *Designing Machine Learning
  Systems*, ch. 7.
- **Try it:** run exercise 6 of the Part 8 doc: inspect a public tag's digest, pull by digest, and (optional)
  push by digest to a local registry then add a tag. Then read `.github/workflows/ci.yml` `publish` and
  list, in order, which step could be reordered without changing the guarantee and which could not.

### 14.7 Rollback

*Built in Part 8 (`release rollback`); only exercised in unit tests.*

**Rollback** is returning production to a known-good state fast. The design rules here:
- The way out is always the **baseline**, `r1`, which carries no evidence, so rollback does not depend on
  the evidence of the release you are leaving. It still needs a valid manifest (E1) and a base to check
  append-only against (E5). Without `--base-ref` the base falls back to `origin/main`, then `main`, and
  when that is HEAD itself (`main` after a merge) to `HEAD^1`, as CI does on a push; it refuses only
  when no base resolves or an explicit `--base-ref` resolves to HEAD.
- It is **gated like a promotion** (the target must still recompute to `baseline` or `pass` as production
  of the new manifest) and has **no force flag**: an emergency path that skips the rules becomes the way
  round the rules.
- It appends a `rollback` event, so production's history is complete, and writes the gate files before the manifest.
- **A refused promotion writes no event**, so "what we tried and what the gate said" lives in the
  `r2` gate file and the Part 8 doc, not in the manifest.

What rollback is **not**: the service reads the release file at **startup** (and the image bakes
`configs/release.json`), so a rollback commit reaches a running service only through a rebuilt image
or a restart with the new file. My reading of the code (an explicit environment variable beats the
release) is that the fastest lever is a restart with `PAPERPILOT_RERANKER=none`: no rebuild, and it
reverts only the reranker; the rollback commit records it afterwards. This is a reading, not
exercised. Not built: canary or percentage rollouts, automatic
rollback on a metric, and rollback of the vector index (a different artifact).

#### Go deeper (14.7)
- **Read:** Google SRE workbook, [Canarying Releases](https://sre.google/workbook/canarying-releases/)
  (what a progressive rollout adds, and what Part 8 does not do); Google SRE book,
  [Release Engineering](https://sre.google/sre-book/release-engineering/).
- **Book:** Nygard, *Release It!* (2nd ed.), ch. 5 (stability patterns); *Designing Machine Learning
  Systems*, ch. 9 (test in production: canary releases, shadow deployment, A/B).
- **Try it:** read `rollback` in `src/paperpilot/release/promote.py` and the test
  `test_round_trip_promote_rollback_gate_all` in `tests/test_release_promote.py`. Write down the
  order in which files are written and say what state is left if the process is killed after the
  gate files but before the manifest.

### 14.8 Thread tuning and container latency

*Measured in Part 8 (T0). Extends 13.11.*

Torch spreads one CPU operation over a thread pool sized from the cores it sees (11 inside this Docker
VM). Too many threads per small operation waste time on coordination; too few leave cores idle. The
right number is empirical, so Part 8 pre-registered a **sweep** (rule T0): run reranked `/v1/search`
(50 candidates) at concurrency 1 on val QASPER questions 221-320 for `serve_torch_threads` in default,
2, 4, 8, and take the **lowest p50**; within 5% of it, take the **fewer threads**. Result (p50, ms):
default (11) **1,913**, 2 **2,282**, 4 **1,250**, 8 **1,155**, so the compose default is 8
(`PAPERPILOT_SERVE_TORCH_THREADS: ${...-8}`: unset gives 8, set but empty gives torch's own default;
the sweep tool now requires the `default` setting to report `torch_threads_set` false, but the committed
`r2` sweep predates that field, so for `r2` "the default run had the variable unset" is a by-hand
check). Both extremes are slower than the
middle for this workload; the p95 shows it more strongly (default 4,783 ms against 1,233 ms at 8).

Why to distrust the exact choice (it is in the doc, restated): the host's **load average** was 11.9
and 9.9 at the start of the first two runs against about 6.6 to 7 for the last two (it is the host
Mac's, not the container's), the settings ran in a fixed order while the machine got quieter, and each
is one run. A better design shuffles the order and repeats. **Load average** is the average number of
runnable processes over 1, 5 and 15 minutes; a value above your core count means work is queueing.
Also: T0 is **not** D2. D2 (container search p95, median of three runs at most 1,500 ms) was not run;
the 1,500 ms bar is itself looser than Part 6's 1.0 s limit, which the owner set because 1.0 s
looked likely to fail in a container. The default is also specific to this VM: set it to your core
count on another machine.

#### Go deeper (14.8)
- **Read:** PyTorch, [Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
  ("Utilize OpenMP"); Brendan Gregg, [The USE Method](https://www.brendangregg.com/usemethod.html);
  Dean and Barroso, [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/); the 13.11 list.
- **Book:** *Designing Data-Intensive Applications*, ch. 1 (percentiles and why one run is not a
  distribution); *AI Engineering*, ch. 9 (inference optimization).
- **Try it:** run exercise 4 of the Part 8 doc (print the sweep with each run's starting load
  average) and the 13.11 exercise on your own machine. Design the sweep you would run to separate the
  thread effect from the machine's load, and state what result would change the compose default.

#### Go deeper (CI/CD and promotion as a whole)
- **Read:** Martin Fowler, [Continuous Delivery](https://martinfowler.com/bliki/ContinuousDelivery.html) and
  [Deployment Pipeline](https://martinfowler.com/bliki/DeploymentPipeline.html); Google SRE book,
  [Release Engineering](https://sre.google/sre-book/release-engineering/); Google, [Rules of Machine
  Learning](https://developers.google.com/machine-learning/guides/rules-of-ml); Breck et al.,
  [The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)
  (a rubric for production readiness, including model checks before release).
- **Book:** Humble and Farley, *Continuous Delivery*, ch. 5 (the deployment pipeline) and ch. 10
  (deploying and releasing); Chip Huyen, *Designing Machine Learning Systems*, ch. 9 and 10; Chip
  Huyen, *AI Engineering*, ch. 10 (architecture and user feedback). (Chapter numbers for *Continuous
  Delivery* are from memory; check them.)
- **Try it:** run the six exercises at the end of
  [08-promotion-ci.md](parts/08-promotion-ci.md#try-it) in order, then explain in two minutes, without
  notes, what happens between `git push` and a `:main` image, and which three things the pipeline
  cannot tell you.

## 15. Showing results honestly

*Built in Part 11 ✅ (docs, plus math rendering in the web page). Deep dive: [11-showcase.md](parts/11-showcase.md).*

A result is only useful if a reader can tell how much to trust it. Six habits, each with this
project's numbers:

- **Give a baseline and a status.** 0.842 Recall@5 means little until you know the baseline is 0.548,
  and that the 0.842 setup is a candidate, not what runs by default.
- **Keep the comparison that shrinks your headline.** The off-the-shelf reranker alone reaches 0.738,
  so 64% of the reranker gain needed no training (8.7).
- **Show the metric the user cares about next to the one you improved.** Recall@5 rose by 0.164 with
  the fine-tuned retriever. Answer correctness rose by 0.033, and its interval includes 0 (10.7).
- **Report the miss with its limit.** The release gate's unsupported-answer check failed at an upper
  bound of 0.066 against 0.05. That shows neither harm nor safety (14.5).
- **Say what a demo is.** A recording shows one run of one question. This one was picked because its answer can be checked against the original paper, and playback is sped up. The front page says so.
- **A citation is not a check.** An answer can repeat a muddled source faithfully ([11-showcase.md](parts/11-showcase.md#known-limitation-faithful-to-a-poor-source)).

A seventh habit applies to diagrams and tool lists: mark what is **planned**. Drift monitoring,
tracing and retraining (Part 10) and cloud deployment (Part 9) are not built.

#### Go deeper
- **Read:** Lipton and Steinhardt, [Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341);
  Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993); Pineau et al.,
  [Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206); the
  [ML Code Completeness Checklist](https://github.com/paperswithcode/releasing-research-code); GitHub,
  [About READMEs](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes).
- **Book:** *Designing Machine Learning Systems*, ch. 11 (the human side of machine learning); *AI
  Engineering*, ch. 10 (architecture and user feedback). Chapter numbers are from memory.
- **Try it:** rebuild the front page's results table from the committed metrics files (exercise 1 in
  [11-showcase.md](parts/11-showcase.md#try-it)). Any number you cannot trace to a file should not be
  on the page.

---

## The whole project in 30 seconds

> "PaperPilot answers questions about AI research papers with citations. It's a RAG system: I
> ingested about 2,700 arXiv papers, chunked them by section, and indexed them with dense embeddings
> in Qdrant and a BM25 keyword index. An LLM answers only from the retrieved passages. I fine-tuned
> an embedding model and a cross-encoder reranker on human-written QASPER questions, split by paper
> to avoid leakage. On held-out questions the reranker lifts Recall@5 from 0.55 to 0.84, and about
> two thirds of that comes from the off-the-shelf model. DVC and MLflow track data and experiments.
> A release gate in CI decides what becomes the default, and it refused my first candidate. It runs
> locally; cloud deployment and drift monitoring are planned."
