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
| 8 | [Reranking](#8-reranking) | Part 6 (deferred from Part 4) |
| 9 | [Generation: grounded answers with citations](#9-generation-grounded-answers-with-citations) | Part 4 ✅ |
| 10 | [Evaluation: how you know it works](#10-evaluation-how-you-know-it-works) (eval sets, metrics, confidence intervals, LLM-as-judge, leakage, oracle ablation, tuning protocol, guardrails, bugs in the measurement code) | Part 3 ✅ (retrieval), Part 4 ✅ (answers) |
| 11 | [Fine-tuning the retriever](#11-fine-tuning-the-retriever) (contrastive loss and temperature, hard and false negatives, GradCache, training-data leakage, query-format shortcuts, pre-registered ship rule) | Part 5 ✅ |
| 12 | [MLOps: from notebook to production](#12-mlops-from-notebook-to-production) (incl. prompt versioning and cache keys, DVC staleness, run isolation, index manifest guard, model registry aliases) | Parts 0, 1, 4 ✅, 5 ✅, 7–10 |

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
The pipeline as built has no reranker: the "Rerank" box in the diagram is deferred to Part 6, and the
Part 4 default is dense search, k=5.

**Where it lives in the architecture** ([README](../README.md#architecture)): everything left of
Qdrant is the offline phase; FastAPI → Qdrant → Rerank → LLM is the online phase.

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

The **corpus** is the set of documents the system can answer from: here, ~2,000 arXiv papers in
cs.CL / cs.LG / cs.AI. A RAG system can't retrieve what isn't in the index, and it retrieves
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
embedded mode (no server, what we use until Part 7) sparse search was ~20× slower than dense
search. Embedded mode also searches by brute force; HNSW is what the Qdrant *server* builds.
Details in [02-chunk-index.md](parts/02-chunk-index.md#why-two-engines-qdrant--bm25s-instead-of-one).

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
not (yet) beaten dense alone on the human benchmark: weighting the lists or reranking is the next
thing to test.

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

*Not built yet: deferred to Part 6 (stretch). Part 4 considered an off-the-shelf reranker and
decided against it for the baseline; the baseline pipeline is dense search, k=5, no rerank
([04-rag-baseline.md](parts/04-rag-baseline.md)).*

Retrieval is a **recall** step: cast a wide net quickly (top 50). **Reranking** is a **precision**
step: look carefully at those 50 and pick the best 5.

A reranker is a **cross-encoder**: it reads the question and a chunk *together*, in one pass, and
outputs a relevance score. Seeing both at once lets it notice that "the rank used for GPT-3"
matches "we set r = 4 for GPT-3 175B" specifically.

| | Bi-encoder (retriever) | Cross-encoder (reranker) |
|---|---|---|
| Input | question and chunk separately | question + chunk together |
| Precompute chunks? | Yes, offline | No, must run per question-chunk pair |
| Speed | Searches millions in ms | ~50 pairs per question is practical |
| Accuracy | Good | Better |

That's why real systems use both: cheap and wide first, expensive and precise second.

#### Go deeper
- **Read:** sentence-transformers, [Retrieve & Re-Rank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
  (this exact two-stage design, with code); Pinecone, [Rerankers](https://www.pinecone.io/learn/series/rag/rerankers/);
  [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085) (Nogueira & Cho, 2019), the
  paper that started it.
- **Book:** *Hands-On LLMs*, ch. 8 (the reranking section).
- **Try it:** add a reranker to your embeddings script:
  ```python
  from sentence_transformers import CrossEncoder

  ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
  print(ce.predict([(query, d) for d in docs]))
  ```
  Does the order differ from the bi-encoder's? Now time both for 1,000 docs (copy `docs` 250
  times): the bi-encoder embeds the docs once, the cross-encoder must process every pair for every
  new query. That cost difference is the whole reason for the two-stage design.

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
that read val queries never select anything.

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
| Reproducible data | **DVC** | 1, 3, 4, 5 ✅ | Versions data next to the code; reruns only changed stages. Parts 3 and 4 also track the caches of LLM answers, so a rebuild needs no GPU or API; Part 5 adds the training data, one model per config (`train_embedder@<name>`) and per-model indexes |
| Experiment tracking | **MLflow** | 3 ✅, 4 ✅, 5 ✅ | Records params, metrics and artifacts of every run, to compare them (Part 3 logs the dataset build and the retrieval baseline; Part 4 logs each answer-eval run with its prompt versions, `k`, models and digests; Part 5 logs data builds, training runs with per-epoch curves and digests, selection and the test run) |
| Model registry | **MLflow registry** | 5 ✅ (candidate alias), 8 | Versions models; marks which one is "production" (see 12.5) |
| Evaluation gate | **CI + eval set** | 8 | A new model is promoted only if its metrics beat the current one |
| Serving | **FastAPI + Docker Compose** | 7 | HTTP `/query` API, packaged with Qdrant so it runs anywhere |
| Deployment | **Cloud** | 9 | Runs where others can use it |
| Observability | **Langfuse**, metrics | 10 | Traces each query: what was retrieved, what the LLM said, latency |
| Drift + retraining | **Prefect** | 10 | Detects when new queries/papers differ from training data; retrains |

Two ideas worth being able to explain:

- **Reproducibility = code + data + config + environment.** Git pins code, DVC pins data,
  `Settings` + MLflow record config, `uv.lock` pins the environment. Any result in the Results
  table can be traced to exactly what produced it.
- **Drift.** A model is trained on a snapshot of the world, and the world moves on: new topics
  appear in arXiv, users ask different kinds of questions. Monitoring compares live data with
  the training data (e.g. how far new query embeddings are from the training ones, how often the
  system answers "I don't know") and triggers retraining when they diverge. That's the
  "feedback" arrow in the architecture diagram.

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

#### Go deeper
- **Read:** Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
  (rules on versioning and on skew); Sculley et al.,
  [Hidden Technical Debt in ML Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html).
- **Book:** *Designing Machine Learning Systems*, ch. 6 and ch. 7.
- **Try it:** in `playground/`, load `retrievers.read_manifest` for `qtr-hn`, then edit the manifest's
  `model_digest` in a copy and call `check_manifest` with the real digest: read the error. Which
  mismatches would a plain "file exists" check miss?

### 12.5 Model registry aliases

*Built in Part 5 ✅ (`register_embedder` in [pipeline.py](../src/paperpilot/training/pipeline.py)). Used
for real in Part 8.*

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

#### Go deeper
- **Read:** MLflow, [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/) (the "Model
  Alias" section).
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

---

## The whole project in 30 seconds

> "PaperPilot answers questions about AI research papers with citations. It's a RAG system: I
> ingest ~2,000 arXiv papers, chunk them by section, and index them in Qdrant with both dense
> embeddings and BM25 for hybrid search, followed by a cross-encoder reranker and an LLM that
> answers only from the retrieved passages. Retrieval is the bottleneck, so I fine-tuned the
> embedding model contrastively on synthetic and QASPER question-chunk pairs, split by paper to
> avoid leakage, and measured the gain in Recall@5 and nDCG. Everything is reproducible with DVC
> and MLflow, CI blocks any model that doesn't beat the current one on the eval set, and the
> deployed service is traced and monitored for drift."
