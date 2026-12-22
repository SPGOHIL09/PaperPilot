# PaperPilot concept guide

The big ideas behind the project, in the order the data flows through the system. Each section
says **what** the concept is, **why** it exists, and **where** PaperPilot uses it. The per-part
write-ups in [docs/parts/](parts/) go deeper and show the code.

| # | Concept | Built in |
|---|---------|----------|
| 1 | [The problem: why an LLM alone isn't enough](#1-the-problem-why-an-llm-alone-isnt-enough) | – |
| 2 | [RAG: Retrieval-Augmented Generation](#2-rag-retrieval-augmented-generation) | Parts 2–4 |
| 3 | [The corpus and why text quality matters](#3-the-corpus-and-why-text-quality-matters) | Part 1 ✅ |
| 4 | [Embeddings](#4-embeddings) | Part 2 ✅ |
| 5 | [Chunking](#5-chunking) | Part 2 ✅ |
| 6 | [Vector databases and nearest-neighbour search](#6-vector-databases-and-nearest-neighbour-search) | Part 2 ✅ |
| 7 | [Keyword search (BM25) and hybrid search](#7-keyword-search-bm25-and-hybrid-search) | Part 2 ✅ |
| 8 | [Reranking](#8-reranking) | Parts 4, 6 |
| 9 | [Generation: grounded answers with citations](#9-generation-grounded-answers-with-citations) | Part 4 |
| 10 | [Evaluation: how you know it works](#10-evaluation-how-you-know-it-works) (eval sets, metrics, confidence intervals, LLM-as-judge, leakage) | Part 3 ✅ (retrieval), Part 4 (answers) |
| 11 | [Fine-tuning the retriever](#11-fine-tuning-the-retriever) | Part 5 |
| 12 | [MLOps: from notebook to production](#12-mlops-from-notebook-to-production) | Parts 0, 1, 4, 7–10 |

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
20 million tokens. The model we use (Llama 3.3 70B) accepts about 128,000. Even if it fit, you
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

*Built in Part 4 (off-the-shelf), fine-tuned in Part 6 (stretch).*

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

*Built in Part 4.*

The final step builds a **prompt**: instructions + the top chunks (each tagged with its paper
and section) + the question. The instructions tell the LLM to answer **only from the given
passages**, cite them like `[LoRA, §4]`, and say "I don't know" if the passages don't contain
the answer. This is called **grounding**: the answer is tied to retrieved evidence, which
reduces hallucination and lets the user check every claim.

All LLM calls go through **LiteLLM**, a library that gives one interface to many providers. The
model is a config string (`settings.llm_model`): Groq's free tier by default, or a local model
through Ollama, with no code changes.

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
The full RAG baseline and answer metrics come in Part 4.*

Without numbers, "it seems better" means nothing. RAG is evaluated in two layers: **retrieval**
(did the right chunk come back?) and **answers** (is what the LLM wrote correct and grounded?).
Part 3 builds the first layer. It breaks down into five ideas, each with its own section:

| Section | The question it answers |
|---|---|
| [10.1 Building an evaluation set](#101-building-a-retrieval-evaluation-set) | Where do questions with known answers come from? |
| [10.2 Retrieval metrics](#102-retrieval-metrics-hit-rate-mrr-and-ndcg) | How do you turn a ranked list into a number? |
| [10.3 Confidence intervals](#103-confidence-intervals-the-bootstrap-grouped-by-paper) | Is a difference of 4 points real or noise? |
| [10.4 LLM-generated test data and LLM-as-judge](#104-llm-generated-test-data-and-llm-as-judge) | Can an LLM write the test, and who checks the LLM? |
| [10.5 Data leakage](#105-data-leakage-split-by-document) | How do you stop the model from seeing the test? |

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
(Today's tables compare separate intervals, which is cautious: overlapping intervals do not prove
two systems are equal.) For a proportion measured on very few items, like the 44 judge-accepted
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

*Part 4.*

Retrieval metrics don't say whether the final answer is right. Two answer-level checks:
- **Correctness**: does the answer match a reference answer?
- **Faithfulness**: is every claim supported by the retrieved chunks (no hallucination)?

These are judged by an LLM-as-judge (10.4): cheaper than human grading, but only as good as its
measured agreement with a hand-labelled sample. Part 3 stores a reference `answer` with every
question, but they need care before Part 4 uses them: QASPER's extractive answers still contain
citation placeholders (e.g. `BIBREF19; BIBREF20`), and a synthetic answer is just the generator's
answer to its own question.

#### Go deeper
- **Read:** [RAGAS](https://arxiv.org/abs/2309.15217) (faithfulness and answer metrics for RAG).
- **Book:** *AI Engineering*, ch. 3-4.
- **Try it:** before Part 4, take 5 QASPER questions and write the answer you'd expect from the
  evidence. Which would a judge find easy to grade, and which would be ambiguous?

## 11. Fine-tuning the retriever

*Built in Part 5. This is the project's headline result.*

**Fine-tuning** means taking a pre-trained model and continuing its training on your own data,
so it adapts to your domain. Here we fine-tune the *embedding model*, not the LLM: retrieval is
the bottleneck (section 2), and a 33M-parameter model trains in minutes on a free Colab GPU.

### Contrastive learning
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

**Hard negatives** make it harder and more useful: chunks that *look* relevant but aren't (e.g.
another PEFT paper's chunk for a LoRA question). They teach fine distinctions that random
negatives can't.

### The data already exists (Part 3 ✅)
Part 3 produced `data/eval/train.jsonl`: 1,637 synthetic questions (about 1,750 question-positive pairs) from 981
papers that appear in no val or test question ([03-eval-dataset.md](parts/03-eval-dataset.md)).
The baseline to beat is dense Recall@5 0.514 on QASPER val. Known caveat: synthetic questions
share more words with their chunks than human ones, so a model trained on them may learn
word-matching; that's why the headline is measured on QASPER.

### Why this should work, and how we prove it
The general model has never been taught that "rank-r update" and "LoRA" belong together.
Training on thousands of questions about ML papers teaches that vocabulary. We prove it by
running the **same test set** (QASPER + held-out synthetic) through the baseline and the
fine-tuned model and filling in the [Results table](../README.md#results). The fine-tuned model
only replaces the baseline if it's measurably better.

#### Go deeper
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

## 12. MLOps: from notebook to production

MLOps applies software-engineering discipline to ML: make results **reproducible**, changes
**measurable**, deployments **safe**, and problems **visible**. In PaperPilot:

| Need | Tool | Part | What it does |
|---|---|---|---|
| Reproducible environment | **uv** + `uv.lock` | 0 ✅ | Pins every dependency version |
| Consistent config | **pydantic-settings** | 0 ✅ | One `Settings` class, overridable by `PAPERPILOT_*` env vars |
| Code quality gate | **ruff, mypy, pytest, GitHub Actions** | 0 ✅ | Every push is linted, type-checked and tested |
| Reproducible data | **DVC** | 1, 3 ✅ | Versions data next to the code; reruns only changed stages. Part 3 also tracks the cache of LLM answers, so a rebuild needs no GPU or API |
| Experiment tracking | **MLflow** | 3 ✅, 4–5 | Records params, metrics and artifacts of every run, to compare them (Part 3 logs the dataset build and the retrieval baseline) |
| Model registry | **MLflow registry** | 5, 8 | Versions models; marks which one is "production" |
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

#### Go deeper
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
