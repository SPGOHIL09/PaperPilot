# Part 1: Data ingestion

**Goal:** build the corpus, the set of papers PaperPilot answers questions from, as clean,
structured text, reproducibly.

**Output:** `data/processed/papers.jsonl`, one paper per line, split into sections:

```json
{"paper_id": "2106.09685", "title": "LoRA: Low-Rank Adaptation of Large Language Models",
 "authors": ["Edward J. Hu", "..."], "abstract": "...", "categories": ["cs.CL", "cs.AI", "cs.LG"],
 "published": "2021-06-17", "text_source": "ar5iv",
 "sections": [{"heading": "Our Method > Low-Rank-Parametrized Update Matrices", "text": "..."}]}
```

## How it works

```mermaid
flowchart LR
    S[configs/seed_papers.txt] --> M
    A[arXiv API] --> M[1. metadata.py<br/>which papers?]
    M --> F[2. fulltext.py<br/>get the body]
    F -->|first try| H[ar5iv HTML<br/>parse_html.py]
    F -->|fallback| P[PDF<br/>parse_pdf.py]
    H --> B[3. pipeline.py<br/>validate + write]
    P --> B
    B --> O[(papers.jsonl)]
    B --> X[(metrics/ingest.json)]
```

1. **Choose papers** ([metadata.py](../../src/paperpilot/ingest/metadata.py)). First the 46
   landmark papers in [seed_papers.txt](../../configs/seed_papers.txt) (LoRA, RAG, DPR, ...), so
   demo questions have answers. Then the most recent cs.CL/cs.LG/cs.AI papers, up to 2,000.
2. **Get the full text** ([fulltext.py](../../src/paperpilot/ingest/fulltext.py)). Try ar5iv's
   HTML first and fall back to the PDF. Every download is cached in `data/raw/`.
3. **Validate and write** ([pipeline.py](../../src/paperpilot/ingest/pipeline.py)). Every record
   goes through a Pydantic model; papers with too little text are dropped and counted.

Run it with `uv run dvc repro` (or `uv run paperpilot ingest --max-papers 50` to try it quickly).

## Code walkthrough: follow one paper

This doc is organized by concept, but the code is organized by step. This section connects the two.
It follows one paper (LoRA, `2106.09685`) through the code. Read it with the files open.

### Who calls whom

`pipeline.py` is the boss: every other file is a helper it calls.

```
cli.py  ingest()
└── pipeline.py  run_ingest(settings)
    ├── load_or_fetch_metadata()         STEP 1: which papers?
    │   └── metadata.py  fetch_metadata()
    │       ├── load_seed_ids()           reads configs/seed_papers.txt
    │       └── arxiv library             asks the arXiv API for titles, authors, abstracts
    │
    ├── PoliteClient(HOST_DELAYS)         the polite downloader (http.py)
    ├── FullTextFetcher(raw_dir, http)    STEP 2: knows how to get a paper's body
    │
    ├── build_corpus(metas, fetcher.get)  STEP 3: loop over every paper
    │   └── for each paper:
    │       fetcher.get(paper_id)         fulltext.py
    │       ├── _download("ar5iv")        cache check, otherwise http.get()
    │       ├── _parse -> parse_html()    parse_html.py
    │       └── (if HTML failed) _download("pdf") -> parse_pdf()
    │       Paper(...)                    schema.py validates the record
    │       write one line to papers.jsonl.tmp
    │
    └── write metrics/ingest.json         the stats
```

### Step 0: entry point
`ingest()` in [cli.py](../../src/paperpilot/cli.py) loads the settings (2,000 papers, the
categories, and so on), applies `--max-papers` if you passed it, and calls `run_ingest`.

### Step 1: decide which papers ([metadata.py](../../src/paperpilot/ingest/metadata.py))
- `load_or_fetch_metadata()` in pipeline.py reuses `data/raw/metadata.jsonl` if it already
  holds enough papers, so arXiv isn't asked again. `--refresh-metadata` forces a new query.
- Otherwise `fetch_metadata()` runs:
  1. It reads the IDs in `configs/seed_papers.txt` (LoRA is one of them) and asks arXiv for
     their metadata.
  2. It fills the remaining slots with the **newest** cs.CL/LG/AI papers submitted before the
     1st of last month (`Settings.submitted_before()`).
  3. `papers.setdefault(...)` prevents duplicates: a seed paper that is also recent isn't added twice.
- Result: a list of `PaperMeta` objects (title, authors, abstract, categories, date). There is
  **no paper body yet**.

### Step 2: get the paper's body ([fulltext.py](../../src/paperpilot/ingest/fulltext.py))
`build_corpus` calls `fetcher.get("2106.09685")`:

1. **Try ar5iv HTML.** `_download()` checks the cache first:
   - If `data/raw/ar5iv/2106.09685.html.gz` exists, it reads the page from disk (no network).
   - If `data/raw/ar5iv/2106.09685.missing` exists, it knows ar5iv has no copy (no network).
   - Otherwise it downloads the page through `PoliteClient`. It saves the page if it is a real
     paper; if ar5iv has no copy, it creates the `.missing` marker instead.
2. **Parse it** with `parse_html()`. If the result has at least `min_paper_chars` (2,000)
   characters, `get()` returns `("ar5iv", sections)` and is done.
3. **Fall back to the PDF** if there's no HTML or it was too short. The same download and cache
   logic runs, then `parse_pdf()`, and `get()` keeps whichever version has more text.
4. If neither works, it returns `None`.

A paper that fails to parse logs a warning and counts as empty (`_parse()`), so one bad paper
can't stop a 2,000-paper run.

### Step 2a: how a download happens ([http.py](../../src/paperpilot/ingest/http.py))
Every `PoliteClient.get(url)`:
- **Waits its turn** (`_wait_turn()`). It remembers when it last called each host and sleeps
  until that host's delay has passed: 1 s for ar5iv, 15 s for arxiv.org (`HOST_DELAYS` in
  fulltext.py).
- **Retries** on a 429/5xx response or a network error, sleeping 5 s, then 10 s, then 20 s
  (`5.0 * 2**attempt`). If the server sends a `Retry-After` header, it waits that long instead.

### Step 2b: how HTML becomes sections ([parse_html.py](../../src/paperpilot/ingest/parse_html.py))
1. `parse_html()` finds `<article class="ltx_document">`. If it isn't there, the page isn't a
   converted paper and the result is `[]`.
2. `_prepare()` cleans the HTML tree:
   - It deletes the references, footnotes, abstract and author list (`_DROP_SELECTORS`).
   - It replaces each `<math>` element with its original LaTeX from `alttext`, e.g. `W_{0}+BA`.
   - It turns each table into rows of `cell | cell`.
3. `_walk()` goes through the sections recursively and builds headings like
   `Our Method > Low-Rank-Parametrized Update Matrices`. It splits only at section and
   subsection level; anything deeper stays inside its parent's text. It skips sections titled
   Acknowledgements or References.
4. If a paper has no `\section`s at all, all its paragraphs become one section called `Body`.

[parse_pdf.py](../../src/paperpilot/ingest/parse_pdf.py) does the same job for PDFs:
`pymupdf4llm` turns the PDF into Markdown, and `split_markdown()` cuts it at each `#` heading. It
drops everything before "Abstract" (title, authors) and stops at "References".

### Step 3: check and write ([pipeline.py](../../src/paperpilot/ingest/pipeline.py))
`build_corpus()` loops over every paper:
- If there's no text, the paper goes into `no_text`.
- If there are fewer than 2,000 characters, it goes into `too_short`.
- Otherwise `Paper(**meta.model_dump(), sections=..., text_source=...)` runs. That is Pydantic
  checking the record against [schema.py](../../src/paperpilot/ingest/schema.py), and the record is
  written as one JSON line.

Everything is written to `papers.jsonl.tmp`, which is renamed to `papers.jsonl` only after the
last paper. ("Try it" exercise 1 asks you to find the lines that do this.)

### Step 4: stats
`run_ingest()` writes the returned stats to `metrics/ingest.json`: papers requested and written,
the ar5iv vs PDF split, the number skipped, averages, and the date cutoff.

### Where DVC fits
DVC **wraps** the whole pipeline. It doesn't live inside the Python code. [dvc.yaml](../../dvc.yaml)
declares:
- **Command:** `uv run paperpilot ingest`
- **Inputs (deps):** the `src/paperpilot/ingest/` code and `configs/seed_papers.txt`
- **Outputs (outs):** `data/raw/` (the download cache) and `data/processed/papers.jsonl`
- **Metrics:** `metrics/ingest.json`

```
dvc repro  --runs-->  paperpilot ingest  -->  (Steps 0-4 above)
    |                                             |
    +------ records hashes in dvc.lock <----------+
```

`dvc repro` runs the command only if an input changed since the last run. It then records the
output hashes in `dvc.lock`, which you commit, so each git commit points to the exact data it
goes with.

### Each file's one job

| File | Its one job |
|---|---|
| [schema.py](../../src/paperpilot/ingest/schema.py) | Defines what a paper record must look like |
| [metadata.py](../../src/paperpilot/ingest/metadata.py) | Decides **which** papers to include (seeds + recent) |
| [http.py](../../src/paperpilot/ingest/http.py) | Downloads politely (waits between requests, retries) |
| [fulltext.py](../../src/paperpilot/ingest/fulltext.py) | Gets a paper's body: cache, then HTML, then the PDF fallback |
| [parse_html.py](../../src/paperpilot/ingest/parse_html.py) | Turns ar5iv HTML into clean sections |
| [parse_pdf.py](../../src/paperpilot/ingest/parse_pdf.py) | Turns a PDF into sections (fallback) |
| [pipeline.py](../../src/paperpilot/ingest/pipeline.py) | The boss: loops over papers, checks them, writes the file and the stats |

### Where each concept below lives in the code

| Concept | Where it happens |
|---|---|
| Parsing quality | `parse_html.py` and `parse_pdf.py` |
| HTML vs PDF | The order of attempts in `FullTextFetcher.get()` |
| Section-aware output | `_walk()` in parse_html.py, `split_markdown()` in parse_pdf.py |
| Rate limiting | `HOST_DELAYS` (fulltext.py) and `PoliteClient._wait_turn()` |
| Retries with backoff | The loop in `PoliteClient.get()` |
| Caching and idempotency | The `path.exists()` and `.missing` checks in `FullTextFetcher._download()` |
| Data contracts | `schema.py`, and the `Paper(...)` call in `build_corpus()` |
| Atomic write | `build_corpus()` ("Try it" exercise 1) |
| DVC | [dvc.yaml](../../dvc.yaml), outside the Python code |

To make it stick, open [pipeline.py](../../src/paperpilot/ingest/pipeline.py), start at
`run_ingest()`, and jump into each function as it is called, using the call tree above. The
whole package is about 560 lines.

## Concepts

### Why parsing quality matters in RAG
A RAG system can only retrieve what's in its index. If the text is broken (words split across
lines, references mixed into the body, two-column layouts interleaved), the embeddings are
noisy and retrieval suffers. That is true no matter how good the model is. "Garbage in,
garbage out" is the most common reason real RAG systems disappoint, so this part puts the
effort into getting clean text.

### HTML vs PDF
- **A PDF** stores characters at positions on a page. It has no notion of "paragraph" or
  "section heading", so a parser has to *guess* the structure from font sizes and layout. Math
  turns into garbled symbols and tables lose their structure.
- **arXiv HTML** comes from the paper's LaTeX source (converted by a tool called LaTeXML). The
  structure is explicit (`<section>`, `<h2>`), math keeps its original LaTeX (`W_{0}+BA`), and
  the reference list is clearly marked, so it is easy to drop.

So we use HTML (from **ar5iv**, arXiv's HTML mirror) and PDF only as a fallback, parsed with
`pymupdf4llm`, which turns a PDF into Markdown with `#` headings.

### Section-aware output
We keep the paper's structure: each section or subsection is its own entry, with headings
like `Our Method > Low-Rank-Parametrized Update Matrices`. In Part 2 the chunker uses these
boundaries so a chunk never spans two unrelated sections, and the heading can be stored with
each chunk as extra context.

### Being a polite client: rate limits, retries, caching
- **Rate limiting:** arXiv's API terms ask for at most one request every 3 s, and arxiv.org's
  `robots.txt` says `Crawl-delay: 15`. [http.py](../../src/paperpilot/ingest/http.py) keeps
  per-host timers and waits between requests. Ignoring the limits gets your IP blocked.
- **Retries with exponential backoff:** on a 429/5xx or a network error, wait 5 s, then 10 s,
  then 20 s. This handles temporary errors without hammering the server.
- **Caching and idempotency:** downloads are saved to `data/raw/`, and a `.missing` marker
  records "this source has no copy". Running the pipeline again re-fetches nothing it already has,
  so you can improve the parser and rebuild the corpus in minutes, offline.

### Data contracts
Each part reads the previous part's output, so the format is a *contract* (written down in
CLAUDE.md and enforced by [schema.py](../../src/paperpilot/ingest/schema.py)). Pydantic validates
each record when it's written, so a bad record fails here instead of breaking training later.
The file is written to a temporary path and then renamed, so a crash never leaves a half-written
`papers.jsonl`.

### DVC (Data Version Control)
Git is built for code, not for gigabytes of data. DVC adds three things:
1. **Versioned data.** DVC stores data files in its cache (and on a *remote*: a folder, S3,
   GCS...). Git commits only a small file of content hashes (`dvc.lock`). So each git commit
   pins the exact data that goes with the code, without the data being in git.
2. **Pipelines.** [dvc.yaml](../../dvc.yaml) declares each stage's command, inputs and outputs.
   `dvc repro` reruns a stage only when its inputs changed, like `make` for ML.
3. **Metrics.** `metrics/ingest.json` is tracked, so `dvc metrics diff` shows how corpus stats
   changed between commits.

Why this matters here: arXiv changes every day, so running ingest next month gives
*different* papers. Without versioning, you couldn't reproduce your own evaluation numbers.

Useful commands: `uv run dvc repro`, `uv run dvc status`, `uv run dvc metrics show`,
`uv run dvc push` / `pull` (sync data with the remote).

## Design decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| ar5iv HTML first, PDF fallback | Much cleaner text and real structure | Two parsers to maintain |
| Seed papers + recent papers | Demo questions about famous papers have answers; recent papers make the corpus realistic | Seed list is hand-picked |
| Only papers submitted before the 1st of last month | ar5iv converts papers about a month late; newer ones would all fall back to slow PDF parsing | Corpus is ~1 month behind |
| Split on sections + subsections, not deeper | Sub-subsections are often a few sentences, too small to be useful on their own | Some sections are long (Part 2 chunks them) |
| Drop references, footnotes, acknowledgements | They match many queries without answering them | Lose a little information |
| Keep tables as `cell \| cell` rows | Numbers stay next to their labels ("LoRA \| 87.5") | Wide tables are hard to read |

## Results

From `metrics/ingest.json` (run of 2026-12-08, papers submitted before 2026-10-01):

| Metric | Value |
|---|---|
| Papers requested / written | 2,000 / **1,998** |
| Body from ar5iv HTML / PDF fallback | 1,958 (98%) / 40 (2%) |
| Skipped (no usable text from either source) | 2 |
| Sections per paper (average) | 26.7 |
| Characters per paper (average) | 75,619 (~19k tokens) |
| Whole corpus | ~151M characters, ~38M tokens |

What the numbers say:
- **HTML-first was the right call.** Only 2% of papers needed the noisier PDF parser.
- **The corpus is too big for any prompt.** 38M tokens is ~300× a 128k context window, which is
  why we need retrieval (concept guide, section 1).
- **Sections need splitting.** Of 53,374 sections, 18,952 are longer than ~380 words (bge's
  512-token limit), and 493 are shorter than 20 words. That is the input to Part 2's chunker.
- The full run took ~20 minutes, mostly waiting between requests. A rerun from the cache
  re-parses everything with no downloads.

## How to explain it in an interview
> "I built the ingestion pipeline for 2,000 arXiv papers. I parse the LaTeX-derived HTML
> instead of PDFs, because PDF extraction loses structure and garbles math, and fall back to
> layout-aware PDF parsing when there's no HTML. The output is section-aware and validated
> against a schema. The pipeline respects arXiv's rate limits, caches everything so reruns are
> idempotent, and runs as a DVC stage, so every version of the corpus is pinned to a git commit
> and reproducible."

Questions you might get:
- *Why not just use PDFs?* Structure and math are lost; references and two-column layouts mix
  into the text, so retrieval gets noisy embeddings.
- *How do you make the pipeline reproducible when arXiv keeps changing?* DVC versions the
  output and the raw downloads; `dvc.lock` ties them to the commit. The date cutoff is
  recorded in the metrics.
- *What happens if a download fails halfway?* Retries with backoff; cached files mean a rerun
  only fetches what's missing; the output is written atomically.

## Go deeper: read, then try it

### Read

| Concept | Start here | Go further |
|---|---|---|
| Why HTML beats PDF | [ar5iv](https://ar5iv.labs.arxiv.org/) (read its front page), then compare [LoRA on ar5iv](https://ar5iv.labs.arxiv.org/html/2106.09685) with the [PDF](https://arxiv.org/pdf/2106.09685) | [LaTeXML](https://math.nist.gov/~bmiller/LaTeXML/) (the converter), [pymupdf4llm](https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/) (our PDF fallback) |
| HTML parsing | [Beautiful Soup docs](https://www.crummy.com/software/BeautifulSoup/bs4/doc/): "Quick start" and "CSS selectors" | [parse_html.py](../../src/paperpilot/ingest/parse_html.py), read top to bottom |
| arXiv API and polite crawling | [arXiv API user manual](https://info.arxiv.org/help/api/user-manual.html), [API terms of use](https://info.arxiv.org/help/api/tou.html), [arxiv.org/robots.txt](https://arxiv.org/robots.txt) | Google's [intro to robots.txt](https://developers.google.com/search/docs/crawling-indexing/robots/intro); [arXiv bulk data](https://info.arxiv.org/help/bulk_data.html) (what you'd use for millions of papers) |
| Retries and backoff | AWS, [Exponential Backoff and Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/) | [http.py](../../src/paperpilot/ingest/http.py) |
| Schemas and data contracts | [Pydantic docs](https://docs.pydantic.dev/latest/): "Models" and "Validators" | [JSON Lines](https://jsonlines.org/) (why one record per line) |
| Atomic writes | [`os.replace`](https://docs.python.org/3/library/os.html#os.replace) (what `Path.replace` calls: an atomic rename) | |
| DVC | [DVC get started](https://dvc.org/doc/start) (data versioning, then pipelines) | [Pipelines guide](https://dvc.org/doc/user-guide/pipelines), [`dvc metrics diff`](https://dvc.org/doc/command-reference/metrics/diff) |

### Books
- Martin Kleppmann, *Designing Data-Intensive Applications* ([dataintensive.net](https://dataintensive.net/)):
  ch. 4 (encoding, schemas and how they evolve: the theory behind data contracts) and the
  discussion of idempotence and fault tolerance in ch. 11.
- Chip Huyen, *Designing Machine Learning Systems*, ch. 3 (data engineering fundamentals: data
  sources, formats such as JSON, batch pipelines).

### Try it

Run these after the full ingest has finished (`uv run dvc repro`). Keep your scripts in
`playground/` (git-ignored).

1. **See the atomic write in action.** If a run is interrupted, `data/processed/` holds only
   `papers.jsonl.tmp`, never a half-written `papers.jsonl`. Find the two lines in
   [pipeline.py](../../src/paperpilot/ingest/pipeline.py) that make this true. What would Part 2
   do with a half-written file if we wrote to `papers.jsonl` directly?

2. **Read the output and the stats.** Run `cat metrics/ingest.json`. How many papers came from
   ar5iv vs PDF? How many were skipped, and why? Then sample a few papers to see what the
   chunker will receive in Part 2:
   ```python
   # playground/sample_papers.py
   import json, random

   papers = [json.loads(line) for line in open("data/processed/papers.jsonl")]
   for p in random.sample(papers, 3):
       print(f"\n# {p['paper_id']} ({p['text_source']}) {p['title']}")
       for s in p["sections"]:
           print(f"  [{s['heading']}] {s['text'][:120]!r}")
   ```
   Run it with `uv run python playground/sample_papers.py`.

3. **HTML vs PDF, side by side.** Download the LoRA PDF once
   (`curl -L -o playground/lora.pdf https://arxiv.org/pdf/2106.09685`) and parse both versions
   with our own parsers:
   ```python
   # playground/html_vs_pdf.py
   import gzip
   from pathlib import Path

   from paperpilot.ingest.parse_html import parse_html
   from paperpilot.ingest.parse_pdf import parse_pdf

   html = parse_html(gzip.decompress(Path("data/raw/ar5iv/2106.09685.html.gz").read_bytes()))
   pdf = parse_pdf(Path("playground/lora.pdf").read_bytes())
   for name, sections in [("HTML", html), ("PDF", pdf)]:
       print(f"\n=== {name}: {len(sections)} sections")
       for s in sections:
           print(f"{len(s.text):6d} chars  {s.heading}")
   ```
   Compare the headings, then print the "Low-Rank-Parametrized Update Matrices" section from
   both and look at the formula `h = W0x + ΔWx = W0x + BAx`. Which version would you rather embed?

4. **Read the HTML like the parser does.** Open the [LoRA ar5iv page](https://ar5iv.labs.arxiv.org/html/2106.09685),
   right-click a section heading → *Inspect*. Find a `<section class="ltx_section">`, a
   `<math alttext="...">`, and the `ltx_bibliography` at the bottom. Match each with
   `_DROP_SELECTORS` and `_prepare()` in [parse_html.py](../../src/paperpilot/ingest/parse_html.py).
   Why keep `alttext` instead of the visible MathML text?

5. **Hunt for a parser bug.** With `sample_papers.py`, look through 10 papers, especially
   `text_source: pdf` ones. Look for empty or odd headings, figure captions mixed into the text,
   garbled math, or tiny sections. Found one? Write a failing test in
   [tests/test_ingest_parsers.py](../../tests/test_ingest_parsers.py) with a small HTML or
   Markdown snippet that reproduces it, then fix the parser. This is the real workflow for
   improving data quality, and a good interview story.

6. **Do the politeness math.** [fulltext.py](../../src/paperpilot/ingest/fulltext.py) waits
   1 s between ar5iv requests and 15 s between arxiv.org (PDF) requests. Estimate the minimum time
   for 2,000 papers if 10% need the PDF fallback, then check it against your `by_source` numbers.
   (Answer for 10%: 2,000 × 1 s + 200 × 15 s ≈ 83 minutes.) Then read the AWS backoff article: our
   retries wait 5, 10, 20 s with no random *jitter*. Why is that fine for one client but bad for
   1,000 clients that fail at the same moment?

7. **Prove the cache makes reruns idempotent.** Time `uv run dvc repro --force` (`--force` reruns
   the stage even though nothing changed): it re-parses everything from `data/raw/` in a few
   minutes, with no downloads. Delete one
   cached file (`rm data/raw/ar5iv/1706.03762.html.gz`) and rerun: only that paper is fetched
   again. What is the `.missing` marker for, and what would happen on every rerun without it?

8. **Break the schema on purpose.** In `uv run python`:
   ```python
   from paperpilot.ingest.schema import Paper

   Paper(
       paper_id="x",
       title="t",
       authors=[],
       abstract="a",
       categories=[],
       published="2024-13-01",
       sections=[],
       text_source="docx",
   )
   ```
   Read the two validation errors. Without the schema, where would this record have caused
   trouble, and how much later?

9. **Version the data with DVC.** Do this after Part 1 is committed, so you have a clean state
   to return to.
   - `uv run dvc dag` (the pipeline graph) and `uv run dvc status` ("up to date").
   - Add the arXiv id of a paper you like to [seed_papers.txt](../../configs/seed_papers.txt).
     `uv run dvc status` now says the stage changed. Why, when you didn't touch any code?
   - `uv run dvc repro`, then `uv run dvc metrics diff` and `git diff dvc.lock`: the corpus is now
     a new version, with new hashes.
   - Go back: `git checkout configs/seed_papers.txt dvc.lock metrics/ && uv run dvc checkout`.
     You just restored the exact previous corpus with no downloads. This is how you'd reproduce
     last month's evaluation numbers.
