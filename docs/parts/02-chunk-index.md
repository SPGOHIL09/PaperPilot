# Part 2: Chunking and hybrid search

**Goal:** turn the corpus into something searchable: split every paper into chunks, index them
two ways (by meaning and by keywords), and search both at once.

**Output:**
- `data/processed/chunks.jsonl`, one chunk per line:
  ```json
  {"chunk_id": "2106.09685#0015", "paper_id": "2106.09685",
   "title": "LoRA: Low-Rank Adaptation of Large Language Models",
   "section": "Our Method > Low-Rank-Parametrized Update Matrices", "text": "..."}
  ```
- `data/index/qdrant/`: one 384-number vector per chunk (dense search)
- `data/index/bm25/`: a keyword index over the same chunks
- `metrics/chunk.json`, `metrics/index.json`: statistics
- `paperpilot search "..."`, a command that searches the index

## How it works

```mermaid
flowchart LR
    P[(papers.jsonl)] --> C[1. chunker.py<br/>split into chunks]
    C --> J[(chunks.jsonl)]
    J --> E[2a. embed.py<br/>bge-small vectors]
    E --> Q[(Qdrant<br/>store.py)]
    J --> B[2b. bm25.py<br/>keyword index]
    B --> K[(BM25 index)]
    U[question] --> S[3. search.py]
    Q --> S
    K --> S
    S -->|RRF fusion| R[top-k chunks]
```

1. **Chunk** ([chunker.py](../../src/paperpilot/indexing/chunker.py)). Split each section into
   passages of at most 300 tokens, with 50 tokens of overlap between neighbours. DVC stage `chunk`.
2. **Index** ([embed.py](../../src/paperpilot/indexing/embed.py),
   [store.py](../../src/paperpilot/indexing/store.py), [bm25.py](../../src/paperpilot/indexing/bm25.py)).
   Embed every chunk and store the vectors in Qdrant, then build a BM25 keyword index of the same
   chunks. DVC stage `index`.
3. **Search** ([search.py](../../src/paperpilot/indexing/search.py)). Run a question through both
   indexes and merge the two ranked lists with Reciprocal Rank Fusion.

Run it with `uv run dvc repro` (it reruns only `chunk` and `index` if Part 1 is up to date), then:

```bash
uv run paperpilot search "How are the LoRA matrices initialized?"
uv run paperpilot search "NF4 quantization" --mode bm25 -k 3
```

## Code walkthrough: follow one paper and one question

### Who calls whom

```
paperpilot chunk                         (cli.py)
└── indexing/pipeline.py  run_chunk(settings)
    ├── embed.py  load_token_counter()    the model's tokenizer, to count tokens
    └── build_chunks(papers, count, ...)
        └── for each paper: chunker.py  chunk_paper()
            └── for the abstract and each section: chunk_text()
                ├── split_pieces()        text -> sentences (remembering paragraph breaks)
                ├── _split_long()         a sentence over 300 tokens -> word/char windows
                └── pack sentences into even chunks, with overlap (_tail, _join)
        write chunks.jsonl (atomically) + metrics/chunk.json

paperpilot index                         (cli.py)
└── indexing/pipeline.py  run_index(settings)
    └── build_index(chunks, encoder, ...)
        ├── embed.py  SentenceEncoder.encode_documents()   every chunk -> 384 numbers
        ├── store.py  recreate_collection(), upsert_chunks()  vectors + text into Qdrant
        └── bm25.py   BM25Index.build().save()          keyword index into data/index/bm25

paperpilot search "question"             (cli.py)
└── indexing/pipeline.py  load_retriever(settings)
    └── search.py  Retriever.search(query, k, mode)
        ├── dense:  encode_query() -> store.search_vectors()   closest vectors
        ├── bm25:   BM25Index.search()                          best keyword matches
        └── hybrid: both (50 candidates each) -> rrf() -> top k
```

### Step 1: one paper becomes chunks
`chunk_paper()` treats the abstract as one more section, then calls `chunk_text()` on each section:

1. **Split into sentences.** `split_pieces()` cuts the text at sentence ends (`.`, `!` or `?`
   followed by a capital letter). Each sentence remembers what came before it: a paragraph
   break, a line break (table rows) or a space. That way, joining sentences back together
   restores the original layout.
2. **Count tokens.** Each sentence is measured with bge-small's own tokenizer: "tokens" here are
   exactly what the model will read.
3. **Short section?** If the whole section fits in 300 tokens, it becomes one chunk.
4. **Long section?** Work out how many chunks are needed and make them **even**: a 700-token
   section becomes 3 chunks of ~250 (each repeating 50 tokens of overlap), not 300 + 300 + 100.
5. **Pack.** Add sentences to the current chunk until it reaches the target size. Then start a new
   chunk that begins with the last ~50 tokens' worth of sentences from the previous one (the
   **overlap**).
6. **A sentence too long on its own** (a huge table row or a formula without spaces) is cut into
   word windows, or character windows as a last resort, so no chunk ever exceeds the limit.

Each chunk gets an id `<paper_id>#<position>` (e.g. `2106.09685#0015`) and keeps the paper title
and section heading.

### Step 2: chunks become two indexes
- **Dense.** `Chunk.embedding_text()` puts the title and heading in front of the text:
  ```
  LoRA: Low-Rank Adaptation of Large Language Models
  Our Method > Low-Rank-Parametrized Update Matrices

  For h=W_{0}x , our modified forward pass yields ...
  ```
  bge-small turns that into 384 numbers, normalized to length 1. `upsert_chunks()` stores each
  vector in Qdrant with the chunk itself as the *payload*, so a search returns the text directly.
- **Keyword.** The same texts are lower-cased, stopwords ("the", "of") removed, and words
  stemmed ("adapters" → "adapt"). `bm25s` builds an inverted index (for each word, the chunks
  containing it) and saves it with the list of chunk ids.

### Step 3: a question becomes results
`Retriever.search("How are the LoRA matrices initialized?", k=5, mode="hybrid")`:
1. **Dense:** the question gets BGE's instruction prefix ("Represent this sentence for searching
   relevant passages: "), is embedded, and Qdrant returns the 50 nearest chunks.
2. **Keyword:** BM25 returns the 50 chunks with the best keyword scores.
3. **Fuse:** `rrf()` gives every chunk `1/(60 + rank)` from each list and adds them up. Chunks
   found by both rise to the top. The best 5 are returned, with their text.

### Each file's one job

| File | Its one job |
|---|---|
| [schema.py](../../src/paperpilot/indexing/schema.py) | Defines a chunk, and the exact text that gets embedded |
| [chunker.py](../../src/paperpilot/indexing/chunker.py) | Splits papers into even, overlapping chunks within the token limit |
| [embed.py](../../src/paperpilot/indexing/embed.py) | Wraps the embedding model (and its tokenizer) |
| [store.py](../../src/paperpilot/indexing/store.py) | Talks to Qdrant: create, insert, nearest-vector search |
| [bm25.py](../../src/paperpilot/indexing/bm25.py) | Builds, saves, loads and searches the keyword index |
| [search.py](../../src/paperpilot/indexing/search.py) | Runs dense / BM25 / hybrid search; `rrf()` |
| [pipeline.py](../../src/paperpilot/indexing/pipeline.py) | The boss: wires everything to the settings, writes files and stats |

## Concepts

The big-picture explanations are in the concept guide: [embeddings](../concepts.md#4-embeddings),
[chunking](../concepts.md#5-chunking), [vector databases](../concepts.md#6-vector-databases-and-nearest-neighbour-search)
and [BM25 + hybrid search](../concepts.md#7-keyword-search-bm25-and-hybrid-search). This section
covers what's specific to how we built them.

### Counting in tokens, not words
Models don't read words, they read **tokens**: pieces of words from a fixed vocabulary.
"initialization" is 1 token, but `\mathbb{R}^{d\times k}` is about 15. bge-small reads at most
512 tokens and silently **cuts off** the rest. So we measure every chunk with the model's own
tokenizer. A rule like "about 380 words" would fail on math-heavy papers: our corpus came out at
~2× the tokens a characters ÷ 4 estimate predicted.

### Even chunks with overlap
A greedy splitter fills chunks to the limit and leaves a small leftover at the end. Small chunks
are bad for retrieval: little context, and the vector is dominated by a few words. So we first
compute the number of chunks a section needs, then aim for equal sizes. Overlap (50 tokens, about
two sentences) means a sentence cut at a boundary appears whole in at least one chunk.

### Contextual chunks: title + heading
"We set r = 8 for all experiments" is useless on its own: which paper, which experiment? Putting
the paper title and section heading in front of each chunk before embedding (and keyword indexing)
gives every chunk that context for a few dozen tokens. It's a cheap version of Anthropic's
"contextual retrieval", which uses an LLM to write a context sentence for each chunk instead.

### Query instructions (asymmetric search)
Questions are short ("how is A initialized?"), passages are long statements. BGE was trained with
an instruction in front of *queries only* so it can embed the two kinds of text appropriately.
We add it in `encode_query()` and never to documents. Forgetting such details is a common, silent
cause of bad retrieval.

### BM25 in practice: stemming and stopwords
BM25 matches words exactly, so we normalize them first. **Stopwords** ("the", "is") are dropped
because they match everything. **Stemming** cuts words to a root ("quantization", "quantizes" →
"quantiz") so variants match. Then BM25 scores each chunk higher when it contains the query's
**rare** words, with diminishing returns for repeats and a penalty for very long chunks.

### Why two engines (Qdrant + bm25s) instead of one
Qdrant can store keyword (sparse) vectors too. We measured it in embedded mode with 110k
synthetic chunks: dense queries took 0.17 s, **sparse queries 3.5 s**, because embedded mode
scores them in a pure-Python loop. A dedicated keyword engine (`bm25s`, built on NumPy/SciPy)
answers in milliseconds. Running a vector database next to a keyword engine (e.g. Qdrant +
Elasticsearch) is a common production setup anyway.

### Reciprocal Rank Fusion, in detail
Each retriever returns a ranked list; RRF gives an item `1/(k + rank)` per list and sums. With
k = 60 the differences between ranks are small: being 1st in one list and 3rd in the other
(1/61 + 1/63 = 0.03227) only just beats being 2nd in both (2/62 = 0.03226). What really counts is
**appearing in both lists**. That's the point: two independent signals agreeing is strong evidence.
(Qdrant has RRF built in, but with k = 2. We wrote our own to use the standard k = 60, and so it
can be tested without a database.)

### Embedded vs server databases
Qdrant normally runs as a server (a separate program; we'll run it with Docker in Part 7). In
**embedded mode** the same API runs inside our Python process and saves to a folder: nothing to
install, so it's good for development. One setting (`PAPERPILOT_QDRANT_LOCATION`) switches
between them. Note that embedded mode searches by **brute force** (it compares the query with
every vector). The server builds an **HNSW** graph index to avoid that, which is what makes it
fast at millions of vectors.

### Optional dependencies
PyTorch is ~3 GB with CUDA. The unit tests never load a real model (they use a fake encoder), so
the model libraries are an **optional extra**: `uv sync --extra ml` installs them, and CI skips
them. `embed.py` imports `sentence_transformers` only when a model is actually loaded.

### A three-stage DVC pipeline
`dvc.yaml` now has `ingest → chunk → index`, and `uv run dvc dag` draws the graph. Change the
chunk size in `config.py` and `dvc repro` reruns `chunk` and `index` but not `ingest`. Each stage
reruns only when its own inputs change.

## Design decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| 300 tokens max, 50 overlap | Well under bge's 512 even with title + heading (max seen: 391); one idea per chunk | ~209k chunks to embed and store |
| Never cross a section boundary | A chunk stays on one topic; the heading stays true | Some short chunks (5% are under 96 tokens) |
| Even chunk sizes | No tiny leftover chunks | Chunks are a bit smaller than the limit (median 257) |
| Title + heading in the embedded text | Every chunk carries its context | ~30 extra tokens per chunk |
| Abstract as its own chunk(s) | Often the best answer to "what does paper X do?" | None |
| Positional chunk ids (`paper#0015`) | Simple, readable, stable for a given chunker | Changing chunk size or overlap renumbers chunks, which invalidates Part 3's labels |
| BM25 in `bm25s`, not Qdrant | 3.5 s vs milliseconds per query in embedded mode | Two indexes to keep in sync (one DVC stage builds both) |
| Our own RRF (k = 60) | The standard constant; testable without a database | Two queries instead of one fused query |
| Embedded Qdrant for now | No Docker needed during development | Brute-force search, slow to open (~seconds); move to the server in Part 7 |
| Model libraries as an optional extra | CI stays fast and GPU-free | One more flag to remember (`--extra ml`) |

## Results

From `metrics/chunk.json` and `metrics/index.json` (run of 2026-12-08, MacBook, MPS):

| Metric | Value |
|---|---|
| Papers → chunks | 1,998 → **208,970** (104.6 per paper) |
| Chunk size (tokens): median / mean / 5th–95th percentile / max | 257 / 234 / 96–296 / 300 |
| Largest embedded text (with title + heading) | 391 tokens (limit 512); **0** chunks over the limit |
| Chunking time | ~1 minute |
| Embedding speed | 170 chunks/s on MPS; 20 min for the corpus (22 min for the whole stage) |
| Index size on disk | Qdrant 1.0 GB, BM25 122 MB |
| Query latency | BM25 ~2 ms; dense and hybrid ~150 ms; opening the index ~11 s |

**Bug found by the metrics:** the first run had `tokens_max: 704`. Some "words" were 700-token
LaTeX formulas or PDF debris with no spaces, which the word-window fallback couldn't split.
Character windows fixed it. Writing the maximum into the metrics is what exposed it.

### Three queries, three modes
Top 5 for each (full output: run `paperpilot search` yourself, Try it 1):

| Query | Dense | BM25 | Hybrid |
|---|---|---|---|
| "NF4 quantization" (exact term) | ❌ Top 5 are LaTeX pseudocode from an unrelated paper | ✅ 4 of 5 from QLoRA | ✅ QLoRA's NF4 appendix at **#1** |
| "ways to fine-tune a huge model cheaply" (paraphrase) | ✅ Fine-tuning methods; LoRA's introduction at #5 | ❌ Loose word matches (a ViT table for "huge") | ✅ PEFT passages (LoRA, Llama 2, Prefix-Tuning) |
| "How are the LoRA matrices A and B initialized?" | ~ Other LoRA papers discussing initialization | ~ Same, plus some noise | ~ Same; the original LoRA passage isn't in the top 5 |

What this shows:
- **Hybrid is the safe default.** Each single mode failed badly on one query; hybrid never did.
- **Dense search has a "LaTeX magnet" problem.** Formula-heavy chunks have high similarity to
  many short queries, because the model can't make sense of them and embeds them all close
  together. Filtering or down-weighting such chunks is a candidate improvement (Try it 6),
  to be judged with Part 3's metrics.
- **Ambiguity is real.** The corpus holds dozens of LoRA follow-ups, so "the LoRA matrices"
  matches many papers. A good answer would still come from these chunks. Whether retrieval
  is *good enough* needs measurement (Part 3), not eyeballing 3 queries.

## How to explain it in an interview
> "I split 2,000 papers into about 209,000 chunks of at most 300 tokens, measured with the
> embedding model's own tokenizer. Chunks never cross section boundaries, are evenly sized with a
> small overlap, and carry the paper title and section heading as context. I index them twice:
> dense vectors from bge-small in Qdrant for meaning, and BM25 for exact terms like model names
> and acronyms, which embeddings handle poorly. At query time I merge both with Reciprocal Rank
> Fusion. Chunking and indexing are DVC stages, so changing a chunk size rebuilds exactly what
> depends on it."

Questions you might get:
- *How did you choose the chunk size?* bge reads 512 tokens; 300 leaves room for the title and
  heading prefix (max observed 391) and keeps one idea per chunk. Part 3's evaluation set lets me
  test other sizes properly instead of guessing.
- *Why hybrid and not just embeddings?* Embeddings blur rare exact terms (QLoRA, NF4, a dataset
  name); BM25 nails them but misses paraphrases. Papers are full of both. RRF needs no score
  calibration because it only uses ranks.
- *Why didn't you use Qdrant's sparse vectors?* I measured it: 3.5 s per query in embedded mode,
  versus milliseconds with a dedicated BM25 library. With the Qdrant server that may change, and
  the retriever interface would let me switch.
- *What breaks if you change the chunker?* Chunk ids are positional, so the evaluation labels
  (which chunk answers which question) must be regenerated. DVC's pipeline makes that explicit.

## Go deeper: read, then try it

### Read

| Concept | Start here | Go further |
|---|---|---|
| Chunking | Pinecone, [Chunking strategies](https://www.pinecone.io/learn/chunking-strategies/) | Anthropic, [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (context per chunk, the idea behind our title + heading prefix) |
| Tokenizers | Hugging Face LLM course, [ch. 6: tokenizers](https://huggingface.co/learn/llm-course/chapter6/1) | [Summary of the tokenizers](https://huggingface.co/docs/transformers/tokenizer_summary) (BPE, WordPiece: bge uses WordPiece) |
| Embedding model | [bge-small-en-v1.5 model card](https://huggingface.co/BAAI/bge-small-en-v1.5) (read the part about the query instruction) | [Sentence Transformers docs](https://sbert.net/) |
| BM25 | Elastic, [Practical BM25, part 2: the algorithm](https://www.elastic.co/blog/practical-bm25-part-2-the-bm25-algorithm-and-its-variables) | [bm25s](https://github.com/xhluca/bm25s) and its [paper](https://arxiv.org/abs/2407.03618); [Snowball](https://snowballstem.org/) (the stemmer) |
| Hybrid search | The [RRF paper](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) (2 pages) | Qdrant, [Hybrid queries](https://qdrant.tech/documentation/concepts/hybrid-queries/) (the server-side version) |
| Vector DB | [qdrant-client](https://github.com/qdrant/qdrant-client) README, "Local mode" | Qdrant, [Indexing](https://qdrant.tech/documentation/concepts/indexing/) (HNSW, payload indexes) |
| Optional dependencies, pipelines | uv, [Dependencies](https://docs.astral.sh/uv/concepts/projects/dependencies/) ("Optional dependencies") | DVC, [Pipelines](https://dvc.org/doc/user-guide/pipelines) |

### Books
- *Hands-On Large Language Models* (Alammar & Grootendorst), ch. 8: semantic search, chunking,
  dense retrieval and reranking. Closest to this part.
- *Introduction to Information Retrieval* (Manning et al.), ch. 2 (tokenization, stopwords,
  stemming) and section 11.4.3 (Okapi BM25).
- *AI Engineering* (Chip Huyen), ch. 6: retrieval for RAG, chunking strategies, hybrid search.

### Try it

Run these after `uv run dvc repro`. Keep scripts in `playground/`.

1. **Three searches, three modes.** Run each query with `--mode dense`, `--mode bm25` and
   `--mode hybrid`, and note where the most useful chunk appears:
   - a paraphrase: `"ways to fine-tune a huge model cheaply"`
   - an exact term: `"NF4 quantization"`
   - a mix: `"How are the LoRA matrices A and B initialized?"`

   Which mode wins each one, and why? (Concept guide, section 7, predicts the answer.)

2. **Write RRF yourself**, as the concept guide suggests: `rrf(rankings, k=60)`. Compare it with
   `paperpilot.indexing.search.rrf` on `[["a","b","c"], ["c","b","d"]]`. Is `b` (2nd in both) or
   `c` (3rd and 1st) on top? Now try k = 1. What does k control?

3. **Compare your splits with the chunker's.** In the concept guide's chunking exercise you marked
   where you'd split LoRA's longest section. Now print the chunker's version:
   ```bash
   grep '"paper_id":"2106.09685"' data/processed/chunks.jsonl | uv run python -c "
   import json, sys
   for line in sys.stdin:
       c = json.loads(line)
       print(c['chunk_id'], c['section'], '|', c['text'][:80].replace(chr(10), ' '))"
   ```
   Where do your boundaries differ? Find one overlap: the sentences that end one chunk and start
   the next.

4. **Change the chunk size and watch DVC.** Run `PAPERPILOT_CHUNK_MAX_TOKENS=150 uv run paperpilot chunk`,
   then `git diff metrics/chunk.json`: how many chunks now, and how did the median change? Run
   `uv run dvc status`: what does it say, and why? Put everything back with
   `git checkout metrics/chunk.json && uv run dvc checkout`.
   (Changing the setting in `config.py` and running `dvc repro` would rebuild the index too,
   because `config.py` is a dependency of both stages.)

5. **The query instruction matters.** Search for `"how is A initialized in LoRA"` in dense mode,
   then again with the prefix switched off:
   `PAPERPILOT_EMBEDDING_QUERY_PREFIX="" uv run paperpilot search "..." --mode dense`.
   Do the top results or their scores change?

6. **Find bad chunks.** Print the 20 shortest chunks and 20 random chunks from PDF-sourced papers
   (`text_source` is in `papers.jsonl`). Look for chunks that are mostly LaTeX, table debris or
   captions. Would you filter them out? Write down a rule, and how you'd measure whether it helps
   (hint: Part 3).

7. **Why chunk ids matter.** Chunk `2106.09685#0015` is a specific passage. Change the overlap to
   0 and rechunk (as in exercise 4): is `#0015` still the same text? Part 3 will label questions
   with chunk ids, so what must happen to those labels whenever the chunker changes?
