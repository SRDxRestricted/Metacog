# Metacog

Metacog answers questions about your own documents with grounded, cited answers:
PDF/DOCX ingestion, sentence-transformer embeddings, Postgres + pgvector storage,
semantic and hybrid (BM25 + vector) retrieval, cross-encoder reranking and an
LLM-written answer that cites the chunks it used — plus a hand-labelled benchmark
for the retrieval and for the answers.

Everything runs **CPU-only**. No CUDA or GPU-specific PyTorch build is installed;
GPU wheels should only be added after CUDA compatibility is verified on the target
machine.

## Repository structure

```text
Metacog/
├── rag/               RAG pipeline: sources, tests, benchmarks, migrations
│   ├── src/           pipeline stages 1-10
│   ├── tests/         unittest suite for every stage and the evaluation
│   ├── eval/          labelled retrieval and answer datasets
│   ├── scripts/       install check, benchmarks, tuning experiments
│   ├── alembic/       migrations (DATABASE_URL comes from the environment)
│   ├── alembic.ini
│   ├── requirements.txt
│   └── README.md      the RAG module documentation
├── .env.example       documented configuration template (shared)
├── .env               your local secrets, never committed (ignored)
└── .venv/             Python 3.11 environment (ignored)
```

Future application modules live at the root next to `rag/`; shared configuration
(the environment template, your `.env` and the virtual environment) stays at the
root so the modules use one setup.

## Modules

| Module | What it does | Docs |
| --- | --- | --- |
| `rag/` | Document extraction, chunking, embeddings, pgvector storage, semantic + hybrid retrieval, reranking, grounded answers, end-to-end evaluation (stage 9) and retrieval tuning (stage 10) | [rag/README.md](rag/README.md) |

## Setup

```bash
# 1. Python 3.11 environment at the repository root
uv python install 3.11
uv venv --python 3.11 .venv

# 2. Pinned, CPU-only dependencies
uv pip install -r rag/requirements.txt

# 3. Your local settings (never commit .env)
cp .env.example .env      # then edit .env
```

`rag/requirements.txt` lists every package, and `rag/scripts/verify_env.py`
checks the install without downloading a model:

```bash
cd rag && ../.venv/Scripts/python scripts/verify_env.py
```

The database layer needs PostgreSQL with the pgvector extension; point
`DATABASE_URL` in `.env` at it and migrate:

```bash
cd rag && ../.venv/Scripts/python -m alembic upgrade head
```

## Running the RAG module

Every command runs from `rag/`, using the shared environment at the root:

```bash
cd rag

# complete test suite (needs TEST_DATABASE_URL for the database tests)
../.venv/Scripts/python -m unittest discover -s tests -t .

# retrieval benchmark: stages 5, 6 and 7
../.venv/Scripts/python scripts/evaluate_retrieval.py

# end-to-end answer benchmark: stages 6, 7 and 8
../.venv/Scripts/python scripts/evaluate_rag.py

# retrieval tuning experiments: stages 5, 6, 7 and 10
../.venv/Scripts/python scripts/tune_retrieval.py --diagnose
```

`rag/README.md` documents each stage, its parameters, its measured results and
its limitations, and the run instructions for every script and mode.

## Git and local data

`.gitignore` keeps `.env`, the virtual environment, the model cache and the
local corpus (`rag/data/`, including `rag/data/sample.pdf`) out of the
repository; the labelled datasets under `rag/eval/` are tracked and each records
the corpus SHA-256 its labels belong to.
