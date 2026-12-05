# Metacog — RAG module

The retrieval-augmented generation module of Metacog: PDF/DOCX ingestion,
sentence-transformer embeddings, BM25 hybrid retrieval, cross-encoder reranking,
grounded answer generation, benchmarks and retrieval tuning, over Postgres +
pgvector.

The main project overview lives in [`../README.md`](../README.md). This module is
self-contained: run its tests, benchmarks, tuning experiments and migrations from
this `rag/` directory. The virtual environment (`../.venv/`) and the environment
file (`../.env`, from `../.env.example`) stay at the repository root and are
shared with the rest of Metacog.

Everything here runs **CPU-only**. No CUDA or GPU-specific PyTorch build is
installed; GPU wheels should only be added after CUDA compatibility is verified
on the target machine.

## Requirements

- Python **3.11** (venv created with CPython 3.11.15)
- [uv](https://docs.astral.sh/uv/) for fast installs (`pip` works too)
- Optional: PostgreSQL 15+ with the `vector` extension for the DB layer
  (SQLite works for local experiments)

## Setup

The virtual environment and the settings stay at the repository root, shared
with the rest of Metacog: `../.venv/` (git-ignored) and `../.env` (created from
the documented `../.env.example`, git-ignored too). The commands below run from
this `rag/` directory.

```bash
# 1. Get Python 3.11 and create the venv (skip if ../.venv already exists)
uv python install 3.11
uv venv --python 3.11 ../.venv

# 2. Install the pinned, CPU-only dependencies
uv pip install -r requirements.txt

# 3. Create your local environment file at the repository root
cp ../.env.example ../.env      # then edit ../.env
```

Using the venv's own pip instead of uv also works:

```bash
../.venv/Scripts/python -m pip install --upgrade pip
../.venv/Scripts/python -m pip install -r requirements.txt
```

## Activate the environment

| Shell | Command |
| --- | --- |
| Git Bash / macOS / Linux | `source ../.venv/Scripts/activate` (macOS/Linux: `source ../.venv/bin/activate`) |
| cmd.exe | `..\.venv\Scripts\activate.bat` |
| PowerShell | `..\.venv\Scripts\Activate.ps1` |

Leave it with `deactivate`.

You do not have to activate anything — calling the interpreter directly is fine:

```bash
../.venv/Scripts/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

## Verify the install

```bash
../.venv/Scripts/python scripts/verify_env.py
uv pip check          # reports broken/incompatible dependency pins
```

`scripts/verify_env.py` imports all 17 packages and runs offline smoke tests
(PDF/DOCX round-trip, BM25 ranking, torch tensor math, cosine similarity,
pgvector type, SQLAlchemy DDL compile, FastAPI request, dotenv parsing). It
never downloads a model — the first real embedding call fetches
`EMBEDDING_MODEL` from the Hugging Face Hub into `HF_HOME`.

## PDF text extraction

`src/pdf_extractor.py` is stage 1 of the pipeline: it turns a PDF into
structured, page-numbered text and stops there (no chunking, embeddings, DB or
LLM work).

```python
from src.pdf_extractor import extract_pdf, PdfExtractionError

try:
    doc = extract_pdf("data/handbook.pdf")
except PdfExtractionError as exc:      # missing, corrupt, empty or encrypted
    print("cannot ingest:", exc)
else:
    for page in doc.pages:
        print(page.page_number, page.char_count)   # page numbers are 1-based
    if doc.pages_needing_ocr:
        print("OCR may be required for pages:", doc.pages_needing_ocr)
```

Errors: `PdfNotFoundError`, `InvalidPdfError`, `EmptyPdfError`,
`EncryptedPdfError`, all subclasses of `PdfExtractionError`.

```bash
../.venv/Scripts/python -m unittest discover -s tests -t . -v
```

## Text chunking

`src/chunking.py` is stage 2: it turns a `PdfDocument` into ordered `Chunk`
objects. No embeddings, database or LLM work happens here.

```python
from src.chunking import ChunkingConfig, TextChunker
from src.pdf_extractor import extract_pdf

doc = extract_pdf("data/handbook.pdf")
chunker = TextChunker(ChunkingConfig(chunk_size=800, overlap=150))
chunks = chunker.chunk_document(doc)          # document_id defaults to the file stem

print(chunks[0].chunk_id, chunks[0].page_number)   # handbook:1:1 1
print(chunks[0].text[:80])
```

Chunk geometry has one source of truth: `ChunkingConfig`'s defaults, exposed
as `DEFAULT_CHUNK_SIZE` (1000) and `DEFAULT_CHUNK_OVERLAP` (150). The
`CHUNK_SIZE` / `CHUNK_OVERLAP` lines in `.env.example` mirror those values,
and `tests/test_config_consistency.py` fails if the two ever drift apart.

How it splits:

- **One page at a time**, so a chunk never spans a page break and its
  `page_number` is unambiguous for citations.
- **Strongest boundary first**: paragraph break, sentence end, word boundary,
  and only then a hard cut (for a token longer than the window). A weaker
  boundary is used only when no stronger one fits in the window.
- **Minimum fill** of half the chunk size keeps paragraphs from being emitted
  as fragments.
- **Overlap** repeats at most `overlap` characters of the previous chunk, then
  snaps forward to the next whole word. Every chunk still ends past the
  previous one, so no chunk is only repeated overlap.
- **Provenance**: `chunk.text` is exactly
  `doc.pages[chunk.page_number - 1].text[chunk.char_start:chunk.char_end]`
  after stripping, so a citation can be verified character for character;
  `chunk_index` is 1-based across the document and `chunk_id` is
  `document_id:page_number:chunk_index`.
- Blank or scanned pages contribute no chunks; they are already reported by
  `document.pages_needing_ocr`.

## Embeddings

`src/embedding_service.py` is stage 3: it turns `Chunk` objects into
384-dimensional vectors with `sentence-transformers/all-MiniLM-L6-v2`, and embeds
queries in the same space. No storage, retrieval or LLM work happens here.

```python
from src.embedding_service import cosine_similarity, embed_chunks, embed_query

embedded = embed_chunks(chunks)       # first call downloads the model (~90 MB)
print(embedded[0].chunk_id, embedded[0].page_number)   # handbook:1:1 1
print(len(embedded[0].embedding))                      # 384

query = embed_query("what is a corpus")
best = max(embedded, key=lambda item: cosine_similarity(query, item.embedding))
print(best.chunk_id, best.chunk.text[:60])
```

How it works:

- **One model per `(model_name, device)`**, cached behind a lock and loaded
  lazily, so a second service object (or a second request) reuses the same
  ~90 MB of weights instead of loading its own.
- **Metadata is carried, not rebuilt**: `EmbeddedChunk` holds the source `Chunk`,
  so `document_id`, `page_number`, `chunk_index`, `char_start`/`char_end` and
  `chunk_id` travel with the vector unchanged.
- **Vectors are unit length** (`normalize=True`), so cosine similarity is the dot
  product — which is also what a pgvector cosine index expects later.
- **Blank or wrongly typed input raises** (`ValueError` / `TypeError`) instead of
  producing 384 meaningless numbers; `embed_chunks([])` returns `[]`.
- **Token limits are enforced, not truncated**: every chunk and query is
  measured with the model's own tokenizer before it is encoded; one over
  `max_seq_length` raises `TokenLimitExceeded` (a `ValueError`) naming the
  `chunk_id` (or `"query"`), its token count and the 256-token limit.
  `service.token_length(text)` and `service.check_token_limit(text, label=...)`
  expose the same measurement.
- **Queries are embedded independently**, with no document state involved, so
  they land in the same vector space as the chunks.

### Token limit (rejected, not truncated)

`all-MiniLM-L6-v2` reads at most **256 tokens** per input. Each chunk and
query is measured with the model's own tokenizer first; one over the limit
raises `TokenLimitExceeded` naming the `chunk_id` (or the query), the token
count and the 256-token limit, and nothing in that batch is embedded. Text is
never shortened silently, so no vector or citation can point at text the model
did not read. On `data/sample.pdf` the corpus averages ~0.26 tokens per
character, but dense maths/prose sections reach ~0.59:

| `chunk_size` / `overlap` | chunks | avg tokens | max tokens | rejected |
| --- | --- | --- | --- | --- |
| 1000 / 150 (default, `.env.example`) | 132 | 213 | 534 | 25 (18.9%) |
| 800 / 120 | 171 | 168 | 430 | 12 (7.0%) |
| 500 / 100 | 287 | 109 | 254 | 0 (0%) |

Character sizes above roughly 500 therefore exceed the limit on this corpus;
at the default 1000/150 that is 25 of 132 chunks, so those documents need a
smaller `ChunkingConfig` (500/100 stays under, with only a 2-token margin).
Character-based sizing is still the main limitation of this stage — the
pipeline reports the problem instead of hiding it.

```bash
../.venv/Scripts/python -m unittest discover -s tests -t . -v
```

## Vector storage (stage 4)

`src/vector_store.py` persists `EmbeddedChunk` objects in PostgreSQL through
pgvector. It stores vectors and returns them; semantic search, hybrid
retrieval, reranking and generation are still out of scope.

### Schema

One row per chunk in `chunks`:

| Column | Type | Notes |
| --- | --- | --- |
| `id` | `bigserial` | surrogate primary key |
| `chunk_id` | `varchar(255)` | natural key, `UNIQUE`; `document_id:page:index` |
| `document_id` | `varchar(255)` | source document |
| `page_number` | `integer` | check `>= 1` |
| `chunk_index` | `integer` | check `>= 1`, 1-based across the document |
| `chunk_text` | `text` | the chunk itself |
| `search_vector` | `tsvector` | generated `to_tsvector('english', chunk_text)` (stage 6) |
| `char_start`, `char_end` | `integer` | offsets into the page text; check `char_end > char_start` |
| `embedding` | `vector(384)` | MiniLM vector; the width is enforced by PostgreSQL |
| `created_at` | `timestamptz` | defaults to `now()` |

Indexes: the unique `chunk_id` constraint, `document_id`, the composite
`(document_id, page_number, chunk_index)` for ordered reads, an HNSW index
on `embedding` with `vector_cosine_ops` for the cosine search of stage 5, and a
GIN index on `search_vector` for the keyword search of stage 6. Check
constraints reject blank text and impossible page/index/offset values, so every
stored row can be rebuilt as a valid `Chunk`.

`search_vector` is a *stored generated column*: PostgreSQL derives it from
`chunk_text`, so it cannot disagree with the text, and migration `0002` filled
it for rows ingested before the column existed. Nothing in the application
writes it.

### Setup and migrations

```bash
# 1. A database with pgvector. The image below bundles the extension:
docker run -d --name metacog-pg \
  -e POSTGRES_USER=metacog -e POSTGRES_PASSWORD=metacog -e POSTGRES_DB=metacog \
  -p 5432:5432 pgvector/pgvector:pg18

# 2. Point DATABASE_URL at it (see .env.example; nothing is hardcoded):
#    DATABASE_URL=postgresql+psycopg://metacog:metacog@localhost:5432/metacog

# 3. Create the extension, table and indexes
../.venv/Scripts/python -m alembic upgrade head
```

`alembic/env.py` takes the URL from `DATABASE_URL` (loading `.env` if present),
so `alembic.ini` holds no credentials. `alembic downgrade base` removes the
table but keeps the `vector` extension, since dropping an extension is a
database-wide change.

### Usage

```python
from src.database import create_db_engine
from src.vector_store import VectorStore

store = VectorStore(create_db_engine())
written = store.insert_chunks(embedded, batch_size=100)   # duplicates skipped
print(store.count_chunks(document_id="sample"))

chunk = store.get_chunk("sample:12:7")
rows = store.get_chunks(document_id="sample", limit=50, offset=0)
```

Re-inserting an existing chunk is a no-op (`ON CONFLICT (chunk_id) DO NOTHING`)
and returns the number of rows actually written, so ingestion is idempotent.
Pass `on_conflict="error"` to get `DuplicateChunkError` instead, with the whole
batch rolled back.

### Storage tests

The storage tests use a real pgvector database from `TEST_DATABASE_URL` and are
skipped without one; they never touch the database named by `DATABASE_URL`.
They drop and recreate the `chunks` table, so point them at a throwaway
database:

```bash
TEST_DATABASE_URL=postgresql+psycopg://metacog:metacog@localhost:5432/metacog_test \
  ../.venv/Scripts/python -m unittest discover -s tests -t . -v
```

## Semantic retrieval (stage 5)

`src/retriever.py` answers a natural-language question with the stored chunks
whose vectors are closest to it. It reuses the stage-3 embedding model and the
stage-4 `chunks` table; keyword search, hybrid fusion, reranking and answer
generation are still out of scope.

```python
from src.database import create_db_engine
from src.retriever import Retriever
from src.vector_store import VectorStore

retriever = Retriever(VectorStore(create_db_engine()))

for hit in retriever.retrieve("what is a corpus?"):        # default top_k=5
    print(f"{hit.similarity:.3f}", hit.chunk_id, hit.text[:60])

# Restrict to one document (filtered in SQL, before LIMIT)
retriever.retrieve("what is a corpus?", top_k=3, document_id="handbook")
```

Each hit is a frozen `RetrievedChunk` with `chunk_id`, `document_id`,
`page_number`, `text` and `similarity` (cosine, `-1` to `1`, higher is closer).
Results come back nearest first; no rows is `[]`, not an error.

### How the query works

```sql
SELECT chunk_id, document_id, page_number, chunk_text,
       embedding <=> $1 AS cosine_distance
FROM chunks
WHERE document_id = $2          -- only when a document_id is given
ORDER BY embedding <=> $1        -- served by ix_chunks_embedding_hnsw
LIMIT $3;
```

- **`<=>` is cosine distance, not similarity.** pgvector returns
  `1 - cosine_similarity`, in `[0, 2]`: `0` identical, `1` unrelated, `2`
  opposite. The query sorts by distance ascending and reports
  `similarity = 1 - distance`, clamped to `[-1, 1]` for float32 rounding.
  Since embeddings are unit length, this ranks exactly like a dot product.
- **Top-K is `ORDER BY … LIMIT k`.** The database returns only `k` rows, so
  nothing is ranked or sliced in Python. `top_k` defaults to 5 and is capped
  at `MAX_TOP_K` (100); `0`, negatives, non-integers (including `True`/`False`)
  and larger values raise.
- **The HNSW cosine index serves the query.** `ORDER BY embedding <=> $1
  LIMIT k` is the form `ix_chunks_embedding_hnsw` (`vector_cosine_ops`) walks
  directly, so PostgreSQL does not scan or sort the table. A test runs
  `EXPLAIN` on the retriever's own statement and asserts the index is used.
- **The query vector, `LIMIT` and document id are bind parameters**, so query
  text cannot alter the SQL and the statement is a single round trip. The
  vector is embedded by the existing `EmbeddingService.embed_query`, which is
  the same cached model and normalisation used at ingestion and rejects a
  query longer than the model's 256-token limit instead of truncating it.
- **`document_id` filtering happens in SQL, before `LIMIT`**, so asking for 5
  hits from one document returns 5 hits from that document (pgvector
  post-filters HNSW candidates; raise `hnsw.ef_search` or enable
  `hnsw.iterative_scan` on a large corpus where one document is a tiny
  fraction of the rows).

### Retrieval tests

The retrieval tests reuse the same `TEST_DATABASE_URL` and are skipped without
it; the pure argument-validation and SQL-shape tests always run. They cover
relevant retrieval with the real MiniLM model, similarity ordering, the
`similarity` value matching `cosine_similarity` of the stored vector,
`document_id` filtering, empty results, `top_k` limits, invalid input and
`EXPLAIN` of the HNSW index.

## Hybrid retrieval (stage 6)

`src/hybrid_retriever.py` runs two searches for one question — the stage-5
pgvector semantic search and PostgreSQL full-text keyword search — and merges
their ranked lists with **reciprocal rank fusion**. Reranking and answer
generation are still out of scope.

```python
from src.database import create_db_engine
from src.hybrid_retriever import HybridRetriever, KeywordRetriever
from src.vector_store import VectorStore

store = VectorStore(create_db_engine())
hybrid = HybridRetriever(store)

for hit in hybrid.retrieve("how do neural networks learn?", top_k=5):
    print(f"{hit.similarity:.5f}", hit.semantic_rank, hit.keyword_rank,
          hit.chunk_id, hit.text[:60])

# Keyword search on its own (ranked by ts_rank_cd, no embedding needed)
KeywordRetriever(store).search("backpropagation", top_k=3)

# Wider candidate pool, different fusion constant
hybrid.retrieve("error code 0x1F", candidate_k=50, rrf_k=60)
```

Results are the same frozen `RetrievedChunk` as stage 5. For hybrid results
`similarity` is the fused score; `semantic_similarity` and `semantic_rank` are
filled in when the semantic branch found the chunk, `keyword_rank` when the
keyword branch did (and are `None` otherwise). Plain `Retriever.retrieve()`
still returns cosine similarity exactly as before.

### Keyword side: `tsvector` + GIN

```sql
SELECT chunk_id, document_id, page_number, chunk_text,
       ts_rank_cd(search_vector, q, 32) AS text_rank
FROM chunks, websearch_to_tsquery(CAST('english' AS regconfig), $1) AS q
WHERE search_vector @@ q
ORDER BY text_rank DESC
LIMIT $2;
```

- `search_vector` is `GENERATED ALWAYS AS (to_tsvector('english',
  chunk_text)) STORED`, with a GIN index (`ix_chunks_search_vector_gin`), so a
  match never scans the table and the column can never go stale.
- `websearch_to_tsquery` parses questions safely (quoted phrases, `or`,
  `-word`) and never raises on malformed input, unlike `to_tsquery`. The
  `english` dictionary stems words, so "networks" matches "network". Plain
  words are **ANDed** as in web search: "backpropagation gradients" needs both
  terms in the chunk, while "backpropagation or gradients" matches either.
  An empty keyword list is not an error — the semantic branch still answers,
  and fusion simply has one list to rank.
- `ts_rank_cd` scores cover density (matched terms close together rank
  higher); normalization flag `32` maps it to `rank / (rank + 1)`, in
  `[0, 1)`, which is what the returned `similarity` reports. It is **not**
  comparable to a cosine similarity.
- A query made only of stop words parses to an empty `tsquery` and returns
  `[]`, rather than failing.

### Fusion by rank

`reciprocal_rank_fusion` takes the two lists in their own order and scores each
chunk as `Σ 1 / (k + rank)`, with `k = 60` by default (configurable per call).
Ranks, not scores, are used: cosine similarity and `ts_rank_cd` have unrelated
scales, and averaging them would let one method dominate. A chunk found by both
methods therefore outranks a chunk found by only one, and each list still
contributes its own top hits. Ties fall back to the better rank, then
`chunk_id`, so the order is deterministic.

### Parameters and validation

| Argument | Default | Bounds |
| --- | --- | --- |
| `top_k` | 5 | `1..100` (`MAX_TOP_K`) |
| `candidate_k` | 20 | `1..100`, fetched from **each** branch before fusion |
| `rrf_k` | 60 | `1..1000` (`MAX_RRF_K`) |
| `document_id` | `None` | non-blank string; filters both branches in SQL |

`candidate_k` is deliberately wider than `top_k`: a chunk that is 8th in both
lists can still win the fusion. Both branches push `LIMIT` and the document
filter into SQL, so a narrow scope does not pull the whole table into Python.
Blank queries, wrong types (including `True`/`False` for counts), out-of-range
counts and an out-of-range `rrf_k` raise before any embedding or query runs.

### Hybrid tests

`tests/test_hybrid_retriever.py` mixes pure tests (RRF arithmetic, tie-breaking,
validation, SQL shape, the generated column and its GIN index) with database
tests behind the same `TEST_DATABASE_URL` gate: keyword matching and stemming,
stop-word queries, rank ordering, document filtering, GIN index use via
`EXPLAIN`, fusion of disjoint and overlapping result lists, metadata
preservation, `candidate_k`/`top_k`/`rrf_k` behaviour and one real-MiniLM run.

## Cross-encoder reranking (stage 7)

`src/reranker.py` takes the candidates that stage 6 hybrid retrieval returns
(20 by default) and re-orders them with a cross-encoder, which reads the
question and one chunk **in the same input sequence** instead of comparing two
independently encoded vectors. Answer generation remains out of scope.

```python
from src.database import create_db_engine
from src.hybrid_retriever import HybridRetriever
from src.reranker import CrossEncoderReranker
from src.vector_store import VectorStore

store = VectorStore(create_db_engine())
hybrid = HybridRetriever(store)                  # stage 6, unchanged
reranker = CrossEncoderReranker(hybrid)           # first call loads the model

for hit in reranker.retrieve("how is layer norm computed?", top_k=5):
    print(f"{hit.rerank_score:+.3f}", hit.candidate_rank, "->", hit.rerank_rank,
          hit.chunk_id, hit.page_number, hit.text[:50])

# Wider shortlist, or a different cross-encoder
reranker.retrieve("how is layer norm computed?", candidate_k=50)
CrossEncoderReranker(hybrid, model_name="cross-encoder/ms-marco-MiniLM-L12-v2")

# Rerank hits you already have; no database involved
reranker.rerank("how is layer norm computed?", stage_6_hits)
```

Each result is a frozen `RerankedChunk`: `rerank_score` (the cross-encoder
logit — higher is more relevant), `rerank_rank`, `candidate_rank`, and `chunk`,
the whole stage-6 hit, so `chunk_id`, `document_id`, `page_number`, `text` and
`hybrid_score` are unchanged.

### Why a second model

The stage-3 bi-encoder encodes the question and each chunk *separately*, which
is what makes the HNSW index and a whole-corpus search possible, but its 384
numbers per text never let the question attend to the chunk. A cross-encoder
puts both in one sequence, so every query token attends to every chunk token —
much better at ordering, and far too slow to run over a corpus: one forward
pass per pair, so it only ever sees the shortlist. Stage 5 and stage 6 are
consumed, not re-implemented: the reranker calls the same
`HybridRetriever.retrieve` and never touches fusion, SQL or the embedding
model. The two models also have separate classes and separate caches
(`CrossEncoderScorer` vs `EmbeddingService`); `sentence-transformers` ships
both, so no package is added — only the weights (~90 MB) are downloaded on
first use.

### Model and parameters

| Name | Value |
| --- | --- |
| `RERANK_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L6-v2` (MS MARCO passage reranker, 6 layers, ~23M parameters, one relevance label, 512-token window) |
| `DEFAULT_RERANK_DEVICE` | `cpu` |
| `DEFAULT_RERANK_BATCH_SIZE` | 32 pairs per forward pass |
| `default_candidate_k` | 20 (stage 6's `DEFAULT_CANDIDATE_K`; `1..100`) |
| `default_top_k` | 5 (`1..100`) |

`model_name`, `device`, `batch_size` and both counts are constructor
arguments; the model is cached per `(model_name, device)` behind a lock, so a
process loads it once and a second `CrossEncoderReranker` reuses it. Scores are
logits (`-11`…`11` for the pinned model), so they are reported as
`rerank_score`, never as `RetrievedChunk.similarity`, which is bounded to
`[-1, 1]`; a score is only comparable to other scores of the same question.
Ordering is by descending score, ties kept in the stage-6 order, so it is total
and reproducible. `candidate_k` matters: a reranker can only reorder the
shortlist it is given, so `top_k > candidate_k` is not an error but can never
be filled.

### Errors

| Situation | Result |
| --- | --- |
| stage 6 returns nothing | `[]`, without touching the model |
| blank/wrongly typed query, out-of-range `top_k`/`candidate_k`, blank `document_id` | `ValueError`/`TypeError` before the database or the model runs |
| a pair longer than the model reads (512 tokens) | `RerankTokenLimit` naming the `chunk_id`, its token count and the limit, before anything is scored |
| the model raises | `RerankModelError` (a `RuntimeError`) with the original error as `__cause__` |
| the model returns the wrong number of scores | `RerankModelError`, never a silent `zip` |

Pairs are measured with the model's own tokenizer and rejected rather than
truncated, the same policy as stage 3: an ordering is never produced from text
the model did not read. On this corpus (`500/100` chunks, ~109 tokens each)
nothing comes close to 512.

### Reranker tests

`tests/test_reranker.py` mixes pure tests (reordering by score, `top_k`, ties
keeping the hybrid order, metadata and citation preservation, validation, the
token limit, model failures and missing scores) with a database test behind the
same `TEST_DATABASE_URL` gate that reranks real stage-6 candidates with the
real cross-encoder twice and checks it is deterministic.

### Latency

Measured on CPU with `candidate_k=20` and a warm model, over five questions:

| Step | Time |
| --- | --- |
| load `ms-marco-MiniLM-L6-v2` from the local cache | 0.59 s (33 s including the one-time download) |
| stage 6 hybrid retrieval, `candidate_k=20` | 0.09 s/question |
| cross-encoder over 20 pairs | 1.39 s/question (69.5 ms/pair) |
| stage 7 total | 1.48 s/question |

Reranking is therefore ~17× the cost of hybrid retrieval here, which is the
trade the evaluation below measures: ranking quality bought with latency.
Halving `--candidate-k` roughly halves the reranking time.

## Retrieval evaluation (stages 5, 6 and 7)

`eval/retrieval_queries.json` holds 20 hand-labelled questions about
transformers and pretraining, all answerable from `data/sample.pdf`, and
`scripts/evaluate_retrieval.py` scores the stage-5 semantic retriever, the
stage-6 hybrid retriever and the stage-7 reranker on exactly the same
questions. No retriever changes: stage 5 and stage 6 are built with their own
defaults, stage 7 wraps that same stage-6 object, and all three are called with
the same `top_k` and the same `document_id`.

| File | Purpose |
| --- | --- |
| `eval/retrieval_queries.json` | questions, relevant chunk ids, evidence, corpus fingerprint |
| `src/retrieval_eval.py` | metric functions, dataset validation, report formatting |
| `scripts/evaluate_retrieval.py` | verifies the corpus, ingests it if needed, runs every system, prints the report |
| `src/reranker.py` | the stage-7 cross-encoder and the reranked result type |
| `tests/test_retrieval_eval.py` | pure metric/dataset tests plus a database end-to-end test |

### How the labels were made

The corpus is chunked at **500/100** characters — the geometry where
`all-MiniLM-L6-v2` reads every chunk of this PDF (287 of them) inside its
256-token limit — and every label was chosen by reading the chunk text.

- A chunk is relevant only when it contains the passage that answers the
  question. Sharing the topic, a figure caption, or an overlapping copy of a
  passage already labelled at another chunk does not make a chunk relevant.
- `evidence` in the dataset quotes what answers the question, so a reviewer can
  check a label without opening the PDF.
- The corpus block pins the PDF's SHA-256, the chunk geometry and the chunk
  count. `scripts/evaluate_retrieval.py` re-chunks the corpus, refuses a file
  with a different hash, and fails if any labelled chunk id does not exist in
  that chunking — a stale label is an error, not a silent miss.

Labels are a curated set of best-answer passages, not an exhaustive judgement of
every chunk that touches the topic, so Recall@5 is conservative: retrieving a
different-but-correct passage still counts as a miss. Both retrievers are judged
against the same labels, so the comparison stays fair.

### Metrics

All three metrics read **ranks only**, never the retrievers' scores, so they are
valid for cosine similarity, `ts_rank_cd` and an RRF score alike.

| Metric | Definition |
| --- | --- |
| Recall@5 | fraction of the question's labelled chunks present in the top 5 |
| MRR@5 | `1 / rank` of the first labelled chunk; `0` if none is in the top 5 |
| nDCG@5 | binary-gain DCG over the observed order divided by the ideal order's DCG |

### Running it

Prerequisites: the `chunks` table (`alembic upgrade head`) and the corpus.
`data/` is git-ignored, so a fresh clone has no `data/sample.pdf`; put the PDF
with the dataset's SHA-256 back at that path (or pass `--corpus`).

```bash
DATABASE_URL=postgresql+psycopg://metacog:metacog@localhost:5432/metacog \
  ../.venv/Scripts/python scripts/evaluate_retrieval.py

# corpus already ingested, different cut-off, machine-readable output
../.venv/Scripts/python scripts/evaluate_retrieval.py --skip-ingest --k 10 --json results.json
```

| Option | Meaning |
| --- | --- |
| `--dataset PATH` | labelled set (default `eval/retrieval_queries.json`) |
| `--corpus PATH` | PDF to ingest instead of the dataset's recorded path |
| `--database-url URL` | database to use (default `DATABASE_URL`) |
| `--k N` | cut-off for every metric (default 5, max 100) |
| `--json PATH` | also write per-question results and aggregates as JSON |
| `--skip-ingest` | require the corpus to be stored already; never embed |
| `--reset-document` | delete this document's chunks before ingesting |
| `--rerank-model NAME` | cross-encoder for stage 7 (default `cross-encoder/ms-marco-MiniLM-L6-v2`) |
| `--candidate-k N` | candidates stage 7 reranks per question (default 20, max 100) |
| `--no-rerank` | run stages 5 and 6 only, exactly as the previous benchmark |

The first run embeds the 287 chunks (about half a minute on CPU); later runs
reuse them, and `--skip-ingest` makes that explicit. Ingestion is idempotent and
refuses to mix the document's chunks with rows from a different chunking, so a
rerun on the same database reproduces the same numbers.

### Results

Measured on a fresh database with the 287-chunk corpus, `k = 5`:

| System | Recall@5 | MRR@5 | nDCG@5 |
| --- | --- | --- | --- |
| Semantic (stage 5) | 0.575 | 0.564 | 0.484 |
| Hybrid (stage 6) | 0.575 | 0.614 | 0.506 |
| Hybrid + reranker (stage 7) | 0.700 | 0.777 | 0.652 |
| Difference, stage 6 → 5 | 0.000 | +0.050 | +0.022 |
| Difference, stage 7 → 6 | +0.125 | +0.163 | +0.146 |

| # | Question | Recall@5 | MRR@5 S | MRR@5 H | nDCG@5 S | nDCG@5 H |
| --- | --- | --- | --- | --- | --- | --- |
| q01 | Why are static word embeddings a problem for representing what a word means in context? | 0.50 | 0.200 | 0.200 | 0.237 | 0.237 |
| q02 | In the chicken and road sentences, how does the model know what the pronoun 'it' refers to? | 0.50 | 0.333 | 0.333 | 0.307 | 0.307 |
| q03 | What three roles do the query, key and value vectors play in an attention head? | 0.50 | 1.000 | 1.000 | 0.613 | 0.613 |
| q04 | Why is the query-key dot product divided by the square root of dk? | 0.50 | 1.000 | 1.000 | 0.613 | 0.613 |
| q05 | What shapes do the WQ, WK and WV matrices have, and what were d, dk and dv in the original transformer? | 0.50 | 1.000 | 1.000 | 0.613 | 0.613 |
| q06 | Why use multiple attention heads instead of a single head? | 0.50 | 0.333 | 0.333 | 0.307 | 0.307 |
| q07 | What are the components of a transformer block besides the self-attention layer? | 0.50 | 1.000 | 1.000 | 0.613 | 0.613 |
| q08 | How does the feedforward layer differ from attention, and how large is its hidden dimension? | 0.50 | 0.500 | 0.500 | 0.387 | 0.387 |
| q09 | How is layer norm computed on a hidden vector? | 0.50 | 0.250 | 0.250 | 0.264 | 0.264 |
| q10 | What is RMSNorm and how does it differ from layer norm? | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 |
| q11 | How does the causal mask prevent attention from looking at future tokens? | 0.00 | 0.000 | 0.000 | 0.000 | 0.000 |
| q12 | Why is attention quadratic in the length of the input? | 0.50 | 0.500 | 1.000 | 0.387 | 0.613 |
| q13 | How are positional embeddings combined with token embeddings to form the input? | 1.00 | 0.333 | 0.333 | 0.544 | 0.544 |
| q14 | What is weight tying in the language modeling head? | 0.50 | 0.500 | 1.000 | 0.387 | 0.613 |
| q15 | What is greedy decoding and what is its main problem? | 1.00 | 0.500 | 0.500 | 0.693 | 0.693 |
| q16 | How does temperature sampling change the next-token probability distribution? | 0.33 | 0.333 | 0.333 | 0.235 | 0.235 |
| q17 | How does top-p (nucleus) sampling differ from top-k sampling? | 0.67 | 0.500 | 0.500 | 0.478 | 0.478 |
| q18 | What loss function is used to pretrain a transformer language model? | 0.00 | 0.000 | 0.000 | 0.000 | 0.000 |
| q19 | How is perplexity related to cross-entropy loss? | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 |
| q20 | What is the KV cache and why is it needed at inference time? | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 |

The same 20 questions after reranking, with the 20 hybrid candidates of
`candidate_k`:

| # | Recall@5 | MRR@5 | nDCG@5 | first relevant rank |
| --- | --- | --- | --- | --- |
| q01 | 1.00 | 0.500 | 0.693 | 2 |
| q02 | 0.50 | 0.333 | 0.307 | 3 |
| q03 | 0.50 | 1.000 | 0.613 | 1 |
| q04 | 0.50 | 1.000 | 0.613 | 1 |
| q05 | 1.00 | 1.000 | 0.877 | 1 |
| q06 | 1.00 | 1.000 | 0.920 | 1 |
| q07 | 0.50 | 1.000 | 0.613 | 1 |
| q08 | 1.00 | 1.000 | 1.000 | 1 |
| q09 | 0.50 | 0.200 | 0.237 | 5 |
| q10 | 1.00 | 1.000 | 1.000 | 1 |
| q11 | 0.00 | 0.000 | 0.000 | - |
| q12 | 1.00 | 1.000 | 0.920 | 1 |
| q13 | 1.00 | 0.500 | 0.624 | 2 |
| q14 | 1.00 | 1.000 | 0.877 | 1 |
| q15 | 0.50 | 1.000 | 0.613 | 1 |
| q16 | 0.33 | 1.000 | 0.469 | 1 |
| q17 | 0.67 | 1.000 | 0.671 | 1 |
| q18 | 0.00 | 0.000 | 0.000 | - |
| q19 | 1.00 | 1.000 | 1.000 | 1 |
| q20 | 1.00 | 1.000 | 1.000 | 1 |

What the numbers show:

- Hybrid kept every relevant chunk the semantic run found (per-question
  Recall@5 is identical) and moved q12 and q14 from rank 2 to rank 1, where the
  question repeats a rare exact term ("quadratic", "weight tying"). The gain is
  therefore in ranking (MRR, nDCG), not in coverage.
- Reranking improved every aggregate metric — Recall@5 0.575 → 0.700, MRR@5
  0.614 → 0.777, nDCG@5 0.506 → 0.652 — but it cannot add a chunk that stage
  6 never returned: q11 and q18 stay at 0, because no labelled chunk is among
  the 20 candidates the reranker was given.
- Six questions gain the labelled chunk they had missed (q01, q05, q06, q08,
  q12, q14) — paraphrase and exact-term cases where reading the question and
  the chunk together beats two independent vectors — and q05 and q08 reach a
  perfect nDCG@5.
- Reranking is **not monotone**. q15 loses one of its two labelled chunks from
  the top 5 (Recall@5 1.00 → 0.50) even though its first hit moves to rank 1,
  and q09's first hit slips from rank 4 to 5; a reranker reorders a shortlist,
  so it can demote as well as promote. The aggregate gain is real, but it is
  not a guarantee on any single question.
- Much of the MRR gain is pure reordering: q13, q16 and q17 keep their
  Recall@5 and move their first hit from rank 3/3/2 to rank 2/1/1.

Limitations: one 34-page document, 20 questions, one candidate count (20) and
one cross-encoder, so these are observations on this corpus, not a general
claim that reranking improves retrieval. Recall@5 also depends on
`--candidate-k`: a wider shortlist can only give the reranker more to promote,
while a narrow one can remove a chunk before it is ever scored. The labels are a
curated best-answer set rather than exhaustive qrels, and adjacent overlapping
chunks that restate a labelled passage are not relabelled, which makes Recall@5
conservative. Answer generation remains out of scope.

## Grounded answer generation (stage 8)

`src/answer_generator.py` answers a question from the chunks the earlier
stages find for it: stage 6 hybrid retrieval, stage 7 cross-encoder reranking,
then the reranked chunks as the only context for the language model. The model
itself is `src/llm_service.py` and the prompt text is `src/prompts.py`.
Quizzes, flashcards, interview generation and the API/frontend are still out of
scope.

```python
from src.answer_generator import RAGAnswerGenerator

generator = RAGAnswerGenerator()      # stage 6 + stage 7 + the configured API
result = generator.answer("how is layer norm computed?")

print(result.answer)
print(result.retrieval_score, result.rerank_score)      # top source's scores
for source in result.sources:
    print(source.rank, source.chunk_id, source.page_number,
          source.retrieval_score, source.rerank_score, source.cited)

# One document only, a wider shortlist, a lower cut-off
generator.answer("what is a KV cache?", document_id="handbook",
                top_k=3, candidate_k=30)
```

Stages 5, 6 and 7 are consumed, not modified: the generator calls
`CrossEncoderReranker.retrieve` with the same `top_k`, `candidate_k` and
`document_id`, so their measured baselines are untouched. The model sees only
the top reranked chunks, in reranked order, each labelled with its own
`[Source: document_id, Page: page_number]`.

### What a result contains

| Field | Meaning |
| --- | --- |
| `question` | the question that was asked |
| `answer` | the answer with verified citations, or the refusal sentence |
| `sources` | the chunks supplied to the model, in reranked order |
| `sources[].chunk_id` / `document_id` / `page_number` | citation handle, unchanged from stage 7 |
| `sources[].retrieval_score` | the stage-6 fused score (`hybrid_score`) |
| `sources[].rerank_score` | the stage-7 cross-encoder logit |
| `sources[].rank` | 1-based position in the supplied context |
| `sources[].cited` | whether the answer cited this document and page |
| `retrieval_score` / `rerank_score` | the top source's scores (`None` when nothing was found) |
| `answered_from_context` | `False` when the model said the sources are insufficient |
| `unverified_citations` | citations removed from the answer because no such source was supplied |
| `model_name` | the model that wrote the answer |

### Grounding and citations

The system prompt (`src/prompts.py`) tells the model to answer **only** from
the supplied sources, never from outside knowledge, and to support every
statement with a citation copied from the source it came from. Two rules are
enforced after the response arrives, not just requested in the prompt:

- **A citation must name a supplied source.** Every
  `[Source: <document_id>, Page: <page_number>]` in the answer is matched
  against the chunks that were sent. One that names another document or page
  is removed from the text and listed in `unverified_citations`; a source that
  is cited is marked `sources[i].cited = True`.
- **A grounded answer must cite something.** An answer that makes a claim but
  cites none of the supplied sources raises `MissingCitationError` instead of
  being returned as if it were grounded; an answer that is nothing but
  unverifiable citations raises `LLMResponseError`.

When the sources do not contain the answer, the model replies with exactly
`INSUFFICIENT_CONTEXT_ANSWER` and the result carries
`answered_from_context = False`. Empty retrieval returns the same sentence
with `sources = ()` and **no model call** — there is no canned or fabricated
answer anywhere in the stage.

### LLM configuration

`src/llm_service.py` reads everything from the environment (`.env` is loaded
if present, real environment variables win) and never hardcodes a key:

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_API_KEY` | — (required) | provider key; `GROQ_API_KEY` is accepted as a fallback |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible endpoint |
| `LLM_MODEL` | `qwen/qwen3.8-27b` | chat model |
| `LLM_TEMPERATURE` | `0.0` | sampling temperature, `0..2` |
| `LLM_MAX_TOKENS` | `512` | answer length budget, `1..8192` |
| `LLM_TIMEOUT` | `30` | seconds per request, `> 0` |
| `LLM_USER_AGENT` | `metacog/1.0` | `User-Agent` header (Cloudflare rejects `urllib`'s default with `403` / error 1010) |

```bash
cp .env.example .env     # then set LLM_API_KEY
```

The payload and response are the OpenAI chat-completions format, so changing
provider is `LLM_BASE_URL` + `LLM_MODEL` + a matching key, not a new client;
`ChatTransport` is the seam for a provider with a different wire format, and
the request uses only the standard library (`urllib`), so stage 8 adds no
dependency. `temperature`, `max_tokens` and the transport are constructor
arguments and can also be overridden per `generate(...)` call.

### Errors

| Situation | Result |
| --- | --- |
| no `LLM_API_KEY` | `LLMConfigError` before anything is sent |
| network failure, timeout, non-2xx status | `LLMRequestError` with `__cause__` and `status` |
| not JSON, no `choices[0].message.content`, blank content | `LLMResponseError` |
| blank question, non-string argument, out-of-range counts | `ValueError` / `TypeError` before retrieval |
| retrieval returns nothing | the refusal sentence, `sources=()`, no model call |
| answer without a verifiable citation | `MissingCitationError` |
| over-long query or pair | `TokenLimitExceeded` / `RerankTokenLimit` from stages 3 and 7 |

No error is answered around: the stage never falls back to an invented
answer.

### Answer-generation tests

`tests/test_llm_service.py` mocks the transport (missing key, env config,
request format, invalid bodies, HTTP errors, timeouts, URL building) and
`tests/test_answer_generator.py` scripts both the reranker and the model
(structure, scores, prompt content, `top_k`/`candidate_k` pass-through,
citation handling, the refusal, empty retrieval, API failures, validation).
Neither needs the network. One optional live test runs a real completion when
`LLM_API_KEY` (or `GROQ_API_KEY`) is set and is skipped without it, so no
real API call happens in the default run.

### Limitations

- The answer is only as good as the context: q11 and q18 of the retrieval
  benchmark have no relevant chunk among the 20 candidates, so no prompt can
  answer them (see the stage-7 evaluation above).
- Extractive grounding is not verified sentence by sentence, only its
  citations: a wrong statement that correctly cites a supplied chunk is not
  detected here. That needs an attribution metric (e.g. summarisation
  faithfulness) and is out of scope.
- One document, one model and one prompt; temperature `0.0` makes answers
  repeatable in practice, but the provider may still vary them, and nothing
  retries or caches a completion.
- The default model is a measured choice, not a guarantee. On the same
  prompt, `qwen/qwen3.8-27b` cited 5 of 5 answerable questions and refused
  the out-of-corpus one, while `openai/gpt-oss-20b` (a reasoning model) spent
  a 512-token budget on reasoning and returned empty content, and
  `openai/gpt-oss-120b` answered without a citation. A reasoning model
  needs `reasoning_effort=low` (or a larger `LLM_MAX_TOKENS`); a truncated
  answer raises `LLMResponseError` rather than being returned half-written.
  Provider catalogues retire model ids (`llama-3.1-8b-instant` is already
  gone), so `LLM_MODEL` is the knob when one disappears.

## End-to-end RAG evaluation (stage 9)

`src/rag_eval.py` scores the whole answer path — stage 6 hybrid retrieval,
stage 7 cross-encoder reranking and stage 8 generation — against
`eval/generation_queries.json`, using deterministic rule-based checks and no
judge model. `scripts/evaluate_rag.py` is the reproducible runner: it verifies
the corpus, reuses (or ingests) the stored chunks, answers every question with
the existing pipeline and prints per-question rows, aggregates, failure tags
and per-stage latency.

```python
from src.hybrid_retriever import HybridRetriever
from src.llm_service import LLMService
from src.rag_eval import (
    PipelineAnswerRunner, evaluate_answers, format_report,
    load_generation_dataset,
)

dataset = load_generation_dataset("eval/generation_queries.json")
runner = PipelineAnswerRunner(HybridRetriever(), LLMService())
report = evaluate_answers(runner, dataset, system="RAG (stages 6-8)")

print(format_report(report))
print(report.faithfulness, report.refusal_accuracy, report.failure_counts)
for result in report.results:
    print(result.query_id, result.failures, result.citation_precision)
```

| File | Purpose |
| --- | --- |
| `eval/generation_queries.json` | 15 hand-labelled questions: expected answer, supporting chunks, key points, focus terms |
| `src/rag_eval.py` | dataset schema, deterministic metrics, failure classification, report, timing runner |
| `scripts/evaluate_rag.py` | runs the pipeline plus the stage-5/6/7 baselines, prints and writes JSON |
| `tests/test_rag_eval.py` | dataset, metric, scoring, reporting and runner tests; one optional live test |

### The dataset

`eval/generation_queries.json` is a **separate** dataset from
`eval/retrieval_queries.json`; the retrieval labels are not modified or
replaced. It holds 15 questions about the same corpus at the same geometry
(500/100 characters, 287 chunks, SHA-256 pinned):

| Kind | Count | Labels |
| --- | --- | --- |
| `answerable` | 8 | expected answer, supporting chunk ids, key points, focus terms |
| `partially_answerable` | 3 | the same for the answerable part, plus `missing_part` naming what the corpus never covers |
| `unanswerable` | 4 | no supporting chunks and no key points, so a refusal is the only correct behaviour |

Every label was written by reading the chunk text, and `evidence` quotes the
passage behind it. `expected_answer` and `key_points` are hand-written, never
model output, so a change in the model cannot move the target. The dataset
schema enforces the label rules: an unanswerable question may not carry
supporting chunks or key points, an answerable one may not omit them, a
partially answerable one must say what is missing, all three kinds must be
present, and every label must belong to the dataset's document. The runner
re-checks the corpus hash, the chunk count and that every labelled chunk
exists in the recorded chunking, the same way the retrieval benchmark does.

### Metrics

| Metric | Definition | Range |
| --- | --- | --- |
| Faithfulness | share of the answer's claims (sentences, citations stripped) whose content tokens are at least 60% present in the supplied context | 0–1, `-` for a refusal |
| Answer relevance | share of the question's hand-written `focus_terms` whose words all occur in the answer | 0–1, `-` for an unanswerable question |
| Citation precision | share of citation occurrences whose sentence overlaps the supplied chunk text of the cited page by at least 60% | 0–1, `-` when nothing is cited |
| Citation coverage | share of the labelled supporting `(document, page)` pairs that a verified citation names | 0–1, `-` for an unanswerable question |
| Key-point coverage | share of the hand-written key points whose words are at least 70% present in the answer | 0–1, `-` for a refusal or an unanswerable question |
| Refusal accuracy | share of questions whose refusal behaviour matches the label | 0–1 over all questions |
| Latency | mean retrieval, reranking, generation and total time per question | seconds |

Tokens are lower-cased, punctuation-split, stop-worded and crudely stemmed, so
"recomputing" and "recomputed" compare equal. The checks are **lexical
proxies**, not entailment: a paraphrase in different words is under-credited
and a claim stitched from context words in the wrong order can be
over-credited. No LLM judge is used, so scores are reproducible and cost no
tokens; if one is added later it must be reported separately from these
numbers.

Refusal accuracy is two-sided: refusing an answerable question is an
*incorrect refusal*, answering an unanswerable one is a *missed refusal*. A
refusal makes no claims, so faithfulness and coverage are not scored for it —
the stage-8 refusal sentence is excluded from the claim set even when the
model appends it to a real answer.

### Failure analysis

Each question carries the tags it earned, and the report aggregates them:

| Tag | Meaning |
| --- | --- |
| `retrieval_miss` | at least one labelled supporting chunk was not in the supplied context |
| `empty_retrieval` | an answerable question got no context at all |
| `generation_gap` | the supporting chunks were supplied but a key point is missing from the answer |
| `unsupported_claim` | a claim is not supported by the supplied context |
| `citation_error` | a citation's page does not support the sentence that cites it |
| `citation_gap` | a labelled supporting page was not cited |
| `incorrect_refusal` | an answerable question was refused |
| `missed_refusal` | an unanswerable question was answered |
| `generation_error` | the model call failed or the answer had no verifiable citation |

Retrieval failures are separated from generation failures: `generation_gap`
is only raised when the supporting chunks *were* supplied, so a missing key
point caused by a missing chunk is reported as `retrieval_miss` rather than
blamed on generation.

### Running it

```bash
DATABASE_URL=postgresql+psycopg://metacog:metacog@localhost:5432/metacog \
  ../.venv/Scripts/python scripts/evaluate_rag.py

# corpus already ingested, machine-readable output, no baseline pass
../.venv/Scripts/python scripts/evaluate_rag.py --skip-ingest --no-baselines \
  --json rag_results.json
```

| Option | Meaning |
| --- | --- |
| `--dataset PATH` | labelled answer set (default `eval/generation_queries.json`) |
| `--corpus PATH` | PDF to ingest instead of the dataset's recorded path |
| `--database-url URL` | database to use (default `DATABASE_URL`) |
| `--k N` | reranked chunks used as context per question (default 5, max 100) |
| `--candidate-k N` | candidates stage 7 reranks per question (default 20) |
| `--rerank-model NAME` | cross-encoder for stage 7 |
| `--llm-model NAME` | chat model for stage 8 (default `LLM_MODEL`, then `qwen/qwen3.8-27b`) |
| `--retries N` | retries for a rate-limited (HTTP 429) question (default 2) |
| `--retry-backoff S` | seconds before the first retry, doubled each time (default 5) |
| `--json PATH` | write per-question results, aggregates and baselines as JSON |
| `--skip-ingest` | require the corpus to be stored already; never embed |
| `--reset-document` | replace this document's stored chunks before ingesting |
| `--no-baselines` | skip the stage-5/6/7 comparison pass |

The model needs `LLM_API_KEY` (see the stage-8 section). The runner reuses the
ingestion helpers of the retrieval benchmark, so an already-stored corpus is
never re-embedded, and stage 5, stage 6 and stage 7 are built with their own
defaults for the comparison. The JSON payload contains the dataset and corpus,
the model and reranker settings, `generation` (every per-question evaluation
plus the aggregates and failure counts) and `retrieval_baselines`.

### Results

Measured on a fresh database with the 287-chunk corpus, `k = 5`,
`candidate_k = 20`, `qwen/qwen3.8-27b` at temperature 0:

| Metric | Score |
| --- | --- |
| Faithfulness | 0.83 |
| Answer relevance | 0.68 |
| Citation precision | 0.82 |
| Citation coverage | 0.90 |
| Key-point coverage | 0.80 |
| Refusal accuracy | 0.93 (1 incorrect, 0 missed) |
| Questions with no failure | 7 / 15 |

| # | Kind | Faith | Relev | CitP | CitC | KeyP | Refusal | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g01 | A | 0.67 | 1.00 | 0.50 | 1.00 | 1.00 | ok | retrieval_miss, unsupported_claim, citation_error |
| g02 | A | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 | ok | - |
| g03 | A | 0.67 | 1.00 | 0.67 | 1.00 | 1.00 | ok | retrieval_miss, unsupported_claim, citation_error |
| g04 | A | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | ok | retrieval_miss |
| g05 | A | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 | ok | - |
| g06 | A | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | ok | retrieval_miss |
| g07 | A | 1.00 | 0.00 | 0.00 | 0.00 | 0.33 | ok | retrieval_miss, citation_error, citation_gap |
| g08 | A | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | ok | - |
| p01 | P | 0.50 | 0.50 | 1.00 | 1.00 | 1.00 | ok | unsupported_claim |
| p02 | P | - | 0.00 | - | - | 0.00 | no | incorrect_refusal, retrieval_miss |
| p03 | P | 0.50 | 1.00 | 1.00 | 1.00 | 0.50 | ok | generation_gap, unsupported_claim |
| u01 | U | - | - | - | - | - | ok | - |
| u02 | U | - | - | - | - | - | ok | - |
| u03 | U | - | - | - | - | - | ok | - |
| u04 | U | - | - | - | - | - | ok | - |

Failure counts: `retrieval_miss` 6, `unsupported_claim` 4, `citation_error` 3,
`generation_gap` 1, `citation_gap` 1, `incorrect_refusal` 1, `generation_error`
0, `missed_refusal` 0, `empty_retrieval` 0.

Retrieval baselines over the same 11 labelled questions (`k = 5`):

| System | Recall@5 | MRR@5 | nDCG@5 |
| --- | --- | --- | --- |
| Semantic (stage 5) | 0.667 | 0.712 | 0.650 |
| Hybrid (stage 6) | 0.667 | 0.712 | 0.650 |
| Hybrid + reranker (stage 7) | 0.621 | 0.818 | 0.657 |

What the numbers show:

- All four unanswerable questions were refused correctly, and no answer was
  invented for them: refusal accuracy is 14/15, with the single miss being a
  partial question (below), not an unanswerable one.
- The six `retrieval_miss` rows are recall, not generation: a labelled chunk
  fell outside the `k = 5` context. That matches the baselines (`Recall@5`
  0.62–0.67) and is why `generation_gap` appears only once.
- **g07 is a retrieval failure that the answer hid.** None of its three
  labelled loss-function chunks were in the context; the model answered from a
  page-26 chunk and cited it, and the citation check found the page does not
  support the sentence (precision 0.00, coverage 0.00). Without the citation
  check this answer would have looked grounded, because faithfulness only asks
  whether the words appear somewhere in the supplied context.
- **p02 over-refuses.** The question asks for the block's components (the
  corpus answers that) and the training GPU (it does not); the system refused
  the whole question, so it is an incorrect refusal while the unanswerable
  half was handled correctly. Partial questions are where a strict grounding
  prompt costs the most.
- **p03 answers the answerable half** and appends the refusal sentence for the
  memory half; its `generation_gap` is the lexical check failing to match
  "prior tokens" because the answer said "subsequent tokens".
- **g01 and g03 lose citation precision on paraphrased sentences.** Their
  second cited page overlaps the sentence by 0.46 and 0.5, just under the 0.6
  threshold; the claims are supported by the corpus but not by the same words.

### Latency

Mean per question, 15 questions, CPU, warm models:

| Stage | Seconds |
| --- | --- |
| Retrieval (stage 6) | 0.089 |
| Reranking (stage 7) | 1.624 |
| Generation (stage 8) | 0.779 |
| Total response | 3.995 |

The first pass, before the free tier throttled it, measured 2.40 s per
question (0.096 + 1.724 + 0.577); the 4.00 s figure includes the ~30 s of
429 backoff spread over the four rate-limited questions. Reranking is ~2x the
model call and ~18x retrieval, so candidate count is the main lever.

### Evaluation tests

`tests/test_rag_eval.py` covers tokenisation and stemming, claim splitting,
the support ratio, the dataset rules (including the label invariants above),
the shipped dataset against the real corpus, the retrieval view, every
scoring path (grounded answer, fabricated claim, wrong cited page, missing
supporting chunk, generation gap, both refusal errors, generation error), the
aggregates, the ASCII report, the instrumented pipeline with a scripted model
and a rate-limit retry. The live test runs one real completion when
`LLM_API_KEY` is set and scores it with the same checks; the default run makes
no API call.

### Limitations

- One 34-page document, 15 questions, one model and one prompt. The scores
  describe this pipeline on this corpus, not a general ranking of RAG systems.
- Every metric is a lexical proxy. Paraphrases are under-credited (g01, g03,
  p03 above) and a claim built from context words in the wrong order can be
  over-credited; faithfulness also passes a claim that repeats words found
  anywhere in the five supplied chunks, which is why citation precision is the
  sharper check for g07.
- Citation coverage is page-level, because that is the granularity the
  pipeline cites; two chunks on the cited page cannot be told apart in the
  answer.
- Refusal labels are binary per question, so a partially answerable question
  is scored against answering the answerable part, which penalises a
  deliberately conservative system (p02).
- Generation latency and even correctness depend on the provider: the free
  tier's token-per-minute limit caused three 429 errors in the first pass
  (retried by default now), and a different `--llm-model` moves all
  generation-side numbers.
- No LLM judge is used, so there is no semantic-equivalence check; adding one
  would be an optional, separately reported score.

## Retrieval tuning (stage 10)

`src/retrieval_tuning.py` holds the tuning variants and
`scripts/tune_retrieval.py` runs them against the stage-5/6/7 baselines, one
variable at a time. Stage 5, 6 and 7 were **not modified**: the baselines are
constructed with their own defaults, and every experiment changes one setting.

**No variant was adopted.** The measurements below are the reason: nothing beat
the existing configuration on the labelled questions, and the variants aimed at
the stage-9 misses made retrieval worse.

| File | Purpose |
| --- | --- |
| `src/retrieval_tuning.py` | weighted RRF, relaxed keyword branch, PRF expansion, word-window chunking, evidence overlap |
| `scripts/tune_retrieval.py` | the experiment runner, plus `--diagnose`, `--geometry` and `--stage9` modes |
| `tests/test_retrieval_tuning.py` | 54 tests: fusion maths, branch behaviour, expansion, chunking, overlap |

### Root causes of the six stage-9 `retrieval_miss` questions

`--diagnose` prints, for every labelled question, how many rows the strict
keyword query returned and where each labelled supporting chunk ranked
(`k = 100`, 287 chunks). For the six stage-9 misses (ranks of the labelled
chunks, `-` = not in the top 100):

| Question | Kind | Strict keyword rows | Semantic | Hybrid (20) | Reranked (20) |
| --- | --- | --- | --- | --- | --- |
| g01 RMSNorm vs layer norm | A | 0 | 9 / 1 | 9 / 1 | 12 / 1 |
| g03 greedy decoding | A | 0 | 3 / 2 | 3 / 2 | 7 / 1 |
| g04 transformer block parts | A | 0 | 1 / 56 | 1 / - | 1 / - |
| g06 temperature sampling | A | 0 | 3 / 8 / 91 | 3 / 8 / - | 1 / 16 / - |
| g07 pretraining loss | A | 0 | 83 / 54 / 68 | - / - / - | - / - / - |
| p02 block parts + GPU | P | 0 | 74 / 47 | - / - | - / - |

Three different causes, and they do not have the same fix:

1. **The strict keyword branch is empty.** `websearch_to_tsquery` ANDs every
   content word of the question, so the branch returned **0 rows for 29 of the
   31 labelled questions** (1 row for q12 and q14). Stage 6 has therefore been
   fusing a semantic list with an empty one for almost every question — the
   "hybrid" in practice was stage 5. A question carries words the answer
   passage never uses ("differ" in g01, "problem" in g03, "contain" and
   "besides" in g04/p02, "change" in g06, "pretrain" in g07) and any one of
   them vetoes the whole keyword list.
2. **The chunk exists but ranks 6–9.** g01's `11:86` is at semantic rank 9,
   g06's `22:181` at 3 and g03's `20:162` at 3 — and the cross-encoder demotes
   g03's chunk to 7, so reranking costs one labelled chunk on this subset.
3. **g07 and p02 are semantic failures.** Their supporting chunks rank 47–83
   and are absent from every candidate pool, so no fusion, depth or reranking
   recovers them: "loss function", "cross-entropy" and "one-hot" are exact
   terms the MiniLM vector blends into their neighbours.

The relaxed keyword branch reaches g07's terminology in a *deep* list
(`25:205` and `25:208` at relaxed ranks 39 and 19) but its own top 20 are
unrelated chunks, which is what the next section measures.

### Experiments

Measured in one pass over the 20 labelled retrieval questions with
`k = 5`, `candidate_k = 20` and `rrf_k = 60` unless the row says otherwise
(the whole run is one process, so the baselines and variants share one index
build). `d` columns are against stage 6; `s/q` is the mean seconds per
question with both models warm.

| Variant | R@5 | R@10 | MRR@5 | nDCG@5 | s/q | dR@5 | dR@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Semantic (stage 5) | 0.575 | 0.69 | 0.564 | 0.484 | 0.06 | 0.000 | 0.000 |
| Hybrid (stage 6) | 0.575 | 0.69 | 0.614 | 0.506 | 0.09 | 0.000 | 0.000 |
| Hybrid + reranker (stage 7) | **0.700** | **0.75** | **0.777** | **0.652** | 0.77 | +0.125 | +0.06 |
| Hybrid `candidate_k=40` | 0.575 | 0.69 | 0.614 | 0.506 | 0.07 | 0.000 | 0.000 |
| Hybrid `candidate_k=60` | 0.575 | 0.69 | 0.614 | 0.506 | 0.07 | 0.000 | 0.000 |
| Hybrid + reranker, depth 40 | 0.700 | 0.75 | 0.777 | 0.651 | 1.49 | +0.125 | +0.06 |
| Hybrid + reranker, depth 60 | 0.700 | 0.75 | 0.777 | 0.651 | 3.71 | +0.125 | +0.06 |
| Hybrid `rrf_k=20` | 0.575 | 0.69 | 0.614 | 0.506 | 0.07 | 0.000 | 0.000 |
| Hybrid `rrf_k=100` | 0.575 | 0.69 | 0.614 | 0.506 | 0.07 | 0.000 | 0.000 |
| Hybrid, semantic weight 2 | 0.575 | 0.69 | 0.614 | 0.506 | 0.07 | 0.000 | 0.000 |
| Hybrid, relaxed keyword (OR) | 0.550 | 0.65 | 0.642 | 0.507 | 0.08 | −0.025 | −0.04 |
| Hybrid, relaxed keyword (fallback) | 0.550 | 0.65 | 0.642 | 0.507 | 0.09 | −0.025 | −0.04 |
| Hybrid + PRF expansion | 0.420 | 0.63 | 0.414 | 0.319 | 0.10 | −0.155 | −0.06 |

The same variants on the 11 labelled answer-benchmark questions — the subset
the stage-9 misses live in (`full@5` = questions whose labelled chunks were
all retrieved):

| Variant | R@5 | full@5 | dR@5 | questions still missing a chunk |
| --- | --- | --- | --- | --- |
| Semantic (stage 5) | 0.67 | 6 | 0.00 | 5 |
| Hybrid (stage 6) | 0.67 | 6 | 0.00 | 5 |
| Hybrid + reranker (stage 7) | 0.62 | 5 | −0.05 | 6 |
| Hybrid `candidate_k=40` / `=60` | 0.67 | 6 | 0.00 | 5 |
| Hybrid + reranker, depth 40 / 60 | 0.62 | 5 | −0.05 | 6 |
| Hybrid `rrf_k=20` / `=100` | 0.67 | 6 | 0.00 | 5 |
| Hybrid, semantic weight 2 | 0.67 | 6 | 0.00 | 5 |
| Hybrid, relaxed keyword (OR / fallback) | 0.48 | 4 | −0.18 | 7 |
| Hybrid + PRF expansion | 0.44 | 2 | −0.23 | 9 |

### What each variable did

- **Candidate depth (20 → 40 → 60): no change at all**, 0.575 either way, and
  reranking a deeper pool also changes nothing (0.700) at 1.9x and 4.8x the
  latency. The extra candidates enter the fusion at `1/(60+20) = 0.0125` or
  less, below the five semantic votes they would have to displace, so depth
  alone cannot reorder the top five. **Not adopted.**
- **RRF `k` (20 / 60 / 100): no change.** With one branch empty in practice,
  changing `k` rescales a single list monotonically and cannot reorder it.
  **Not adopted.**
- **RRF weights (semantic 2): no change**, for the same reason; a weight can
  only matter when both lists vote. **Not adopted.**
- **Relaxed keyword branch (OR, and fallback): worse on the labelled set.**
  The branch finally votes — MRR@5 0.614 → 0.642 — but its votes go to chunks
  that share one common word, and on the 11 answer questions recall falls
  0.67 → 0.48: g01 (0.50 → 0.00) and p01 (1.00 → 0.00) lose their only
  labelled chunk, while g07 still scores 0.00 because its chunks sit past
  `candidate_k = 20` in the relaxed list. Fallback mode is identical because
  the strict query is empty for those questions anyway. **Not adopted.**
- **PRF query expansion: the worst variant.** Expanding the keyword query
  with the most frequent words of the first-pass chunks adds the same noise to
  the fusion and also drops g02, g08 and p03 (1.00 → 0.50 each): R@5 0.42,
  MRR@5 0.414. **Not adopted.**
- **Reranking remains the only change that helps**, and it is already stage 7:
  R@5 0.575 → 0.700, MRR@5 0.614 → 0.777, nDCG@5 0.506 → 0.652. On the
  11-question answer subset it costs one labelled chunk (0.67 → 0.62), which
  is the same demotion that shows in the stage-9 failure analysis.

### Chunk size and token chunking

The stage-5/6/7 labels are *chunk ids* at the dataset geometry, so a different
geometry shifts every id and cannot be scored with Recall@5 (`corpus_chunks`
would reject the stale labels). `--geometry` therefore measures a diagnostic:
the best share of a labelled chunk's content words found in one retrieved
chunk at `k = 5` (`evidence_overlap`), on the 20 labelled questions.

| Geometry | Chunks | Mean chars | Recovered@5 | s/q |
| --- | --- | --- | --- | --- |
| 500/100 chars (dataset) | 287 | 415 | 0.70 | 0.07 |
| 300/60 chars | 487 | 247 | 0.43 | 0.07 |
| 800/160 chars | — | — | not ingestible: a chunk is 287 tokens, the model reads 256 | — |
| 64/13 words (~165 tokens) | — | — | not ingestible: a chunk is 370 tokens | — |
| 100/20 words (~258 tokens) | — | — | not ingestible: a chunk is 258 tokens | — |

- **Smaller chunks do not help.** 300/60 splits the labelled passages, so one
  retrieved chunk can cover at most ~0.6 of a 500-character reference; 0.43 is
  about 72% of that ceiling, against the baseline's 70% — no gain, more rows
  (487 against 287) and no latency change.
- **Larger and word-window chunks are impossible, not just worse.** MiniLM
  reads 256 tokens, and one 800-character chunk already reaches 287; a
  100-word window (258 tokens) and even a 64-word window (370 tokens, because
  the document has long unbroken tokens) exceed it. `embed_chunks` rejects the
  whole document rather than truncating, which is exactly the invariant stage 3
  documents.
- **Not adopted:** the dataset geometry stays at 500/100, the geometry the
  labels were read at and the largest one the embedding model can index whole.

### Stage 9 rerun (answer quality)

The retrieval metrics above say the relaxed branch is worse; the answer-level
check asks whether that reaches the answers. Both runs use the same 15
questions, model (`qwen/qwen3.8-27b`), prompt and `candidate_k = 20`:

| Metric | Baseline (stages 6–8) | Relaxed keyword (OR) | Delta |
| --- | --- | --- | --- |
| Faithfulness | 0.833 | 0.875 | +0.042 |
| Answer relevance | 0.682 | 0.727 | +0.045 |
| Citation precision | 0.817 | 0.840 | +0.023 |
| Citation coverage | 0.900 | 0.900 | 0.000 |
| Key-point coverage | 0.803 | 0.803 | 0.000 |
| Refusal accuracy | 0.933 | 0.933 | 0.000 |
| Questions with no failure | 7 / 15 | 7 / 15 | 0 |
| Failure tags | 16 | 15 | −1 |
| Mean total seconds | 5.71 | 7.49 | +1.78 |

The baseline reproduces the published stage-9 numbers exactly (0.833 / 0.682
/ 0.817 / 0.900 / 0.803 / 0.933, 7 of 15 clean, 6 `retrieval_miss`), so the
comparison is like for like. The variant moves three claims: g01's answer
becomes faithful with a better citation (0.67 → 1.00 faithfulness, citation
precision 0.50 → 0.75, one fewer `unsupported_claim`) and g02's answer uses
the question's focus terms. That is a change in one answer's claim support, not a
systematic gain; `retrieval_miss` stays at 6 and the retrieval labels — the direct
measurement, not a lexical proxy over generated text — fell 0.67 → 0.48 on the
same questions. **Not adopted**: the answer-side change is inside the noise
one run can resolve, while the retrieval-side change is measured and negative.
The total-time difference is rate-limit backoff on the free tier, not
retrieval or generation cost (retrieval 0.076 s, reranking 0.844 s,
generation 0.651 s per question in the variant run).

### Running the experiments

```bash
DATABASE_URL=postgresql+psycopg://metacog:metacog@localhost:5432/metacog \
  ../.venv/Scripts/python scripts/tune_retrieval.py

../.venv/Scripts/python scripts/tune_retrieval.py --diagnose            # root causes
../.venv/Scripts/python scripts/tune_retrieval.py --geometry            # chunk sizes
../.venv/Scripts/python scripts/tune_retrieval.py --stage9 \
    --variant "Hybrid relaxed keyword (or)"                          # answer check
../.venv/Scripts/python scripts/tune_retrieval.py --skip-ingest --json tuning.json
```

The runner verifies the corpus hash, the chunk count and every label exactly as
the stage-5 benchmark does, ingests the corpus only when the database does not
hold it, and warms both models before timing anything. `--skip-ingest`,
`--reset-document`, `--k`, `--wide-k`, `--rerank-model`,
`--rerank-batch-size`, `--candidate-k`, `--retries` and `--retry-backoff`
behave as in the retrieval and answer benchmarks.

### Tuning tests

`tests/test_retrieval_tuning.py` covers weighted fusion (equal weights
reproduce stage 6, a zero weight mutes a list, bad weights/`k`/ids are
rejected), the weighted retriever (defaults, both-zero rejection, a swapped
keyword branch), the relaxed branch (fallback is strict-first, OR always
broadens, a one-word query is not run twice), expansion term selection
(question words, stop words and short terms excluded; frequency order),
word-window chunking (word-aligned offsets, per-page numbering, non-advancing
geometry rejected), evidence overlap, and a real database run that shows the
strict query missing `RMSNorm … differ from layer norm` while the relaxed one
finds it. Four tests need `TEST_DATABASE_URL` and are skipped without it.

### Limitations

- One 34-page document, 20 + 11 labelled questions, one embedding model and
  one cross-encoder. These are observations about this corpus, not a general
  ranking of fusion strategies.
- The retrieval labels are binary and chunk-level at 500/100; a chunk that
  partly answers a question is not labelled, and no other geometry can be
  scored at all, which is why the chunk-size evidence is a diagnostic.
- `retrieval_miss` is a recall label, not an error the model made: four of the
  six misses still produced a grounded, correctly cited answer.
- Answer-level numbers come from one run per variant at temperature 0, through
  a free tier that throttles: a one-claim difference is not a signal, and the
  latency column includes backoff.
- Only the knobs the failure analysis pointed at were tested. Query rewriting
  by a model, a different embedding model, a learned sparse retriever or
  document-level (not chunk-level) labels were out of scope.
- The relaxed branch and PRF both fail for the same measured reason — votes
  from weakly matching chunks — so a coverage-gated variant (only fuse relaxed
  hits that match at least half the question's content words) is the obvious
  next experiment, not a conclusion of this one.

## What gets installed

| Area | Packages |
| --- | --- |
| Documents | `pymupdf` (PDF), `python-docx` |
| Embeddings / ML | `sentence-transformers`, `torch` (CPU), `scikit-learn` |
| LLM | `transformers`, `accelerate`, `huggingface-hub` |
| Retrieval | `rank-bm25` |
| API | `fastapi`, `uvicorn`, `pydantic` |
| Database | `sqlalchemy`, `psycopg[binary]`, `pgvector`, `alembic` |
| Config | `python-dotenv` |

Notes:

- `pymupdf` is pinned to the 1.x line: 2.x pulls in `pymupdf4llm` and
  `pymupdf-layout`, which this module does not need.
- `torch` is resolved from `https://download.pytorch.org/whl/cpu`, so the
  install stays small and portable.
- `src/llm_service.py` posts one JSON request with the standard library's
  `urllib`, so stage 8 adds no dependency; the `transformers` stack remains
  for local experiments.

## PostgreSQL / pgvector (optional)

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Then point `DATABASE_URL` in `.env` at the database and run migrations with
Alembic once the migration environment exists:

```bash
../.venv/Scripts/python -m alembic revision --autogenerate -m "initial schema"
../.venv/Scripts/python -m alembic upgrade head
```

## Layout

```
../.venv/             local virtual environment, shared at the repository root (ignored)
../.env.example       documented environment template, shared at the repository root
../.env               your local secrets, shared at the repository root (ignored)
requirements.txt      pinned CPU-only dependency set
scripts/verify_env.py installation / import verification
alembic.ini           Alembic configuration (the database URL comes from the environment)
src/pdf_extractor.py  PDF → per-page text (pipeline stage 1)
src/chunking.py       per-page text → cited chunks (pipeline stage 2)
src/embedding_service.py  chunks → 384-dim vectors (pipeline stage 3)
src/database.py       chunks table + engine/session config (stage 4)
src/vector_store.py   insert/read embedded chunks in PostgreSQL (stage 4)
src/retriever.py      natural-language query → top-K chunks (stage 5)
src/hybrid_retriever.py  semantic + keyword search fused by RRF (stage 6)
src/reranker.py       hybrid candidates → cross-encoder reranking (stage 7)
src/llm_service.py     OpenAI-compatible chat completions (stage 8)
src/prompts.py         grounded-answer prompt text and citation labels (stage 8)
src/answer_generator.py  question → cited answer from stages 6 + 7 (stage 8)
src/retrieval_eval.py Recall@k / MRR@k / nDCG@k + dataset validation
eval/retrieval_queries.json  labelled questions for the stage-5/6/7 benchmark
scripts/evaluate_retrieval.py  run the retrieval benchmark
src/rag_eval.py       deterministic end-to-end RAG metrics + failure tags (stage 9)
eval/generation_queries.json  labelled answer set: answerable/partial/unanswerable
scripts/evaluate_rag.py  run the end-to-end RAG benchmark
src/retrieval_tuning.py  weighted RRF, relaxed keyword, PRF, word chunking (stage 10)
scripts/tune_retrieval.py  retrieval-tuning experiments, diagnosis, geometry, stage-9 rerun
alembic/              migrations (DATABASE_URL comes from the environment)
data/sample.pdf       labelled corpus the benchmarks are scored on (git-ignored)
tests/                unittest suite for every stage and the evaluation
```
