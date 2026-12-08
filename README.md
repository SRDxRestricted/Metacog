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
├── app/               application API: interview question planning (step 1)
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
| `app/` | The application API. Step 1: the questions of one interview, planned from a résumé, a role, a subject, or any combination of them | — |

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

## Interview API

`app/` is the application backend next to the RAG module and reuses the same
`LLMService` (`rag/src/llm_service.py`), so the provider, the key and the wire
format stay in one place. Run it from the repository root:

```bash
.venv/Scripts/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

`dev.sh` runs that command after bringing up the local database: it starts
Docker Desktop if the engine is not answering, starts the `metacog-pg` Postgres
container, waits for it to accept connections, then serves the API. Only the
Knowledge Hub routes need that database; the interview routes and `/health` run
without it.

```bash
./dev.sh
```

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | `{"status":"ok","llm_configured":bool}` |
| `POST /interview/resume` | the file itself (`?filename=cv.pdf`) → the résumé's lines, by section |
| `POST /interview/questions` | `{resume, role, subject, minutes}` → the interview's questions |
| `POST /interview/evaluate` | `{question, focus, answer, stats}` → the reading of one answer |
| `POST /interview/followup` | `{question, focus, answer, stats, asked[]}` → the one follow-up that answer earns |
| `POST /interview/report` | `{answers[], role, subject}` → the whole interview, read at the end |
| `POST /interview/transcribe` | the recording itself → `{text, pauses, longest_pause, duration}` |

Every rubric quote the evaluation returns is checked against the transcript
first: one that does not occur in the answer is removed and listed in
`unverified_evidence`, so a reading can only quote what was actually said. The
verdict (`strong` / `solid` / `developing`) is derived from the score in
`rag`-independent code, never generated.

The follow-up is the adaptive half of the loop. `/interview/followup` reads one
answer for a **mistake** (something wrong), a **flaw** (unsupported,
contradictory or dodged) or a **hesitation** (hedging, or the pauses and
fillers the recorder measured), and returns **one** question that names the
claim it is about. It returns `{"followup": null}` when the answer is sound,
the same probe was already asked, or a claimed hesitation nothing supports —
it never invents a question to fill the silence. The quote behind a probe is
checked against the transcript, so a follow-up that quotes words the candidate
never said is a 502 rather than a question. In the studio, an answer that is wrong, weak or hedged raises its follow-up the
moment it is finished, and the loop steps into it before the next planned
question; a sound answer raises nothing and the loop moves on. One follow-up
per answer, and the loop still ends when you say it does.

An answer is recorded in the browser (`MediaRecorder`) and transcribed by the
API, not by the browser's own `SpeechRecognition`: that service ended the
session the moment it started on some machines, which looked like the
microphone switching off at start. `POST /interview/transcribe` takes the
recording as its raw body (`audio/webm;codecs=opus`, no multipart upload) and
forwards it to Whisper on the same OpenAI-compatible endpoint
(`TRANSCRIBE_MODEL`, `whisper-large-v3-turbo` by default). Word timestamps
become the pauses, so words per minute and pauses are measured; silence comes
back as empty text rather than an error, and a recording that cannot be
transcribed leaves the typed answer available.

The report judges every answer in **one** call (six answers cost one request,
and the scores are comparable), requires all of them to be scored, and computes
the overall score as their mean with the band derived from it. The interview
length is chosen in the studio (3, 4, 6 or 8 questions) and passed as
`questions` to `/interview/questions`.

A résumé is read by the API, not the browser: `POST /interview/resume` takes the
uploaded file as its raw body (PDF via PyMuPDF, `.docx` via python-docx, text
directly) and returns the lines grouped by the résumé's own headings —
experience, projects, education, coursework, skills — with the bullets beneath
each experience or project entry kept as its `detail`. Those lines are what the
questions are built from, so a question can name `Zerodha` or `SmartMirror` and
ask about the trade-off written under it. A file with no readable text returns
no lines and a note saying so; it is never replaced by a sample résumé.

At least one of `resume`, `role` and `subject` is required (422 otherwise).
The frontend (`frontend/src/lib/interview.ts`) falls back to its own template
when the API is not running or returns nothing usable, so an interview always
starts and every answer is kept in the tab; `VITE_API_URL` points it at the
API, defaulting to `http://127.0.0.1:8000`. The recording is sent when the
candidate presses stop, and that answer is sent for a reading only when they
ask for feedback on it.

## Git and local data

`.gitignore` keeps `.env`, the virtual environment, the model cache and the
local corpus (`rag/data/`, including `rag/data/sample.pdf`) out of the
repository; the labelled datasets under `rag/eval/` are tracked and each records
the corpus SHA-256 its labels belong to.
