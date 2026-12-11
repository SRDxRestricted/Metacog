<div align="center">

# Metacog

**One mind for everything you know.**

Study from your own documents, get quizzed on them, rehearse the interview — and see what you actually know.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-application%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![CPU only](https://img.shields.io/badge/inference-CPU%20only-informational)](#design-notes)
[![Tests](https://img.shields.io/badge/tests-unittest%20suite-success)](rag/tests)

</div>

<img src="Landing%20page.png" alt="Metacog landing page" width="100%">

---

## What it is

Metacog reads the documents you already study from, answers questions about them **with the page it found the answer on**, and turns the same material into practice: a quiz, flashcards, an explanation at three depths, and a mock interview built from your own résumé.

Nothing is answered from the model's imagination. Each answer is retrieved from your notes with a hybrid search and a cross-encoder, then checked: the citation must point at a page that exists, and a question your notes do not cover is answered as such, with no source attached.

| | |
| --- | --- |
| **Grounded by default** | Every claim cites a real page of a note you uploaded. Quotes the model invents are removed before you see them. |
| **Your material** | Workspaces, notes, quizzes and interview readings are built from your uploads — not from a demo corpus. |
| **Four ways to practise** | Explanation, quiz, flashcards, and an adapted study order, written from the same passage. |
| **An interview that listens** | Records the answer, transcribes it, reads it, and asks the one follow-up that answer earns. |
| **Skill intelligence** | Interview and quiz results become a rating per topic, with the weakest and most overdue first. |

---

## Interface

<table>
  <tr>
    <td width="50%">
      <img src="Knowledge%20Hub.png" alt="Knowledge Hub: workspaces, notes and grounded chat" width="100%">
      <p align="center"><sub><b>Knowledge Hub</b> — every subject keeps its own notes, chat and counts.</sub></p>
    </td>
    <td width="50%">
      <img src="Assistant.png" alt="Learning assistant: subject, topic and the four outputs" width="100%">
      <p align="center"><sub><b>Learning assistant</b> — pick a topic from your notes, pick what to make.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="Interview.png" alt="Interview studio: a live question from the résumé" width="100%">
      <p align="center"><sub><b>Interview studio</b> — a question built from one résumé entry, one level deeper.</sub></p>
    </td>
    <td width="50%">
      <img src="Quiz.png" alt="Quiz written from one page of the notes" width="100%">
      <p align="center"><sub><b>Quiz</b> — three questions from the passage, each with its page.</sub></p>
    </td>
  </tr>
</table>

---

## Architecture

```mermaid
flowchart LR
  subgraph client["Browser · frontend/"]
    UI["React 19 · Vite · Tailwind"]
  end

  subgraph api["FastAPI · app/"]
    IV["Interview<br/>questions · speech · transcription<br/>evaluation · follow-up · report"]
    KH["Knowledge Hub<br/>upload · ask · delete"]
    AS["Learning assistant<br/>topics · four outputs"]
  end

  subgraph rag["RAG pipeline · rag/src"]
    ST["stages 1–4<br/>extract · chunk · embed · store"]
    RT["stages 5–7<br/>semantic · hybrid · rerank"]
    GN["stage 8<br/>grounded answer + citation check"]
  end

  DB[("PostgreSQL 18<br/>+ pgvector")]
  LLM[("OpenAI-compatible<br/>LLM · STT · TTS")]

  UI --> api
  KH --> ST --> DB
  DB --> RT --> GN
  KH --> GN
  AS --> RT
  IV --> LLM
  GN --> LLM
```

The pipeline lives in `rag/` and is **imported, never copied**. The API adds the product around it: workspaces, the interview loop, the assistant, and the rules that keep an answer honest — model keys stay on the server, and a citation is only allowed to name a page that was actually supplied.

---

## Modules

| Module | What it does | Docs |
| --- | --- | --- |
| `rag/` | Stages 1–10: PDF/DOCX extraction, token-safe chunking, `all-MiniLM-L6-v2` embeddings, pgvector storage, semantic + hybrid (BM25 + vector) retrieval, cross-encoder reranking, grounded answers, and labelled evaluation and tuning | [rag/README.md](rag/README.md) |
| `app/` | The application API: interview planning, résumé reading, speech, transcription, evaluation, follow-ups, reports; the Knowledge Hub; and the learning assistant | [Endpoints](#api-reference) |
| `frontend/` | The site: landing page, auth, dashboard, Knowledge Hub, assistant, interview studio, skill intelligence | [frontend/](frontend) |

---

## The RAG pipeline

Every stage is documented, parameterised and measured in [`rag/README.md`](rag/README.md).

| Stage | Job | Detail |
| --- | --- | --- |
| 1 · Extraction | PDF / DOCX → text, per page | PyMuPDF and python-docx; a scanned PDF reports that it needs text, never a fake transcript |
| 2 · Chunking | page → chunks | Paragraph, then sentence, then word boundaries; overlap for split sentences |
| 3 · Embeddings | chunk → 384-d vector | CPU-only sentence transformer; a chunk over the model's 256-token read is **split, never silently truncated** |
| 4 · Storage | vectors in Postgres | pgvector column, HNSW and GIN indexes, SQL-side filtering by document |
| 5 · Semantic search | cosine similarity | ranked in the database, filtered before the limit |
| 6 · Hybrid search | BM25 + vector, fused | reciprocal-rank fusion; keyword-only search is possible without an embedding |
| 7 · Reranking | candidates → best few | `ms-marco-MiniLM-L6-v2` cross-encoder, with a measured relevance floor |
| 8 · Answer | passages → cited answer | the model may only cite supplied pages; a missing citation is an error, not a paragraph |
| 9 · Evaluation | labelled retrieval and answer sets | corpus-SHA-pinned datasets under `rag/eval/` |
| 10 · Tuning | diagnose and compare settings | one script, machine-readable output |

---

## The three products

### Knowledge Hub

Upload notes into a subject, ask questions across all of them or just one, and get an answer with its page. Re-uploading a note replaces it instead of duplicating it; deleting a note removes its chunks; deleting a subject removes everything it holds. Questions that ask for the shape of the notes — *"important topics from module 2"*, *"frame exam questions from these notes"* — are read from a spread across that note, so the answer is a study aid built from your material rather than a generic reply.

### Interview studio

1. **Scope** — upload a résumé, name a role, name a subject, or all three. Every question is built from that scope only.
2. **Answer** — the question is spoken with an expressive voice, and the answer is recorded in the browser.
3. **Transcription** — Whisper turns the recording into text, with word timestamps so pauses and fillers are measured.
4. **Reading** — the answer is scored against a rubric; every quote in the rubric is checked against the transcript first.
5. **Follow-up** — one probe per answer, aimed at a mistake, a flaw or a hesitation. It is an option, like feedback: ask for it and the loop steps into it.
6. **Report** — every answer is read together in one call, so the scores are comparable, and the interview's themes and next steps are written from them.

### Learning assistant

Pick a subject and a topic taken from the notes themselves, then ask for one output:

| Output | What you get |
| --- | --- |
| Explanation | The same passage at three depths — plain, standard, deeper |
| Quiz | Three multiple-choice questions with the answer's page |
| Flashcards | Four cards, passage on the back |
| Roadmap | How to start the topic, then the subtopics in order |

A quiz score is saved as a practice session, so the skill page compares it with your interviews.

---

## Tech stack

| Layer | Choice | Why |
| --- | --- | --- |
| API | FastAPI, Pydantic v2 | typed request and response models, one schema for the contracts |
| Database | PostgreSQL 18 + pgvector | filtering and ranking stay in SQL, one store for text and vectors |
| Embeddings | `all-MiniLM-L6-v2` | small, fast, CPU-only, good enough to compare passages |
| Reranking | `ms-marco-MiniLM-L6-v2` | a cross-encoder that reads the pair, not just two vectors |
| Generation | any OpenAI-compatible endpoint | Groq by default; the key, base URL and model are settings |
| Speech | Whisper (STT) and Orpheus (TTS) | the answer is transcribed, the question is spoken |
| Frontend | React 19, Vite 7, Tailwind 4, framer-motion | a fast, plain stack with no component library to fight |
| Auth | Supabase | email and password sessions for the private pages |

Everything runs **CPU-only**. No CUDA build, no GPU wheel.

---

## Quick start

**Prerequisites:** Python 3.11, [uv](https://docs.astral.sh/uv/), Docker Desktop (for Postgres + pgvector), [Bun](https://bun.sh/) or Node 20+ for the frontend, and a provider API key.

```bash
# 1 · Python environment at the repository root
uv python install 3.11
uv venv --python 3.11 .venv
uv pip install -r rag/requirements.txt

# 2 · Settings — never commit .env
cp .env.example .env        # then fill in LLM_API_KEY (or INTERVIEW_API_KEY)

# 3 · Database: container, migrations
docker run -d --name metacog-pg --restart unless-stopped \
  -e POSTGRES_USER=metacog -e POSTGRES_PASSWORD=metacog -e POSTGRES_DB=metacog \
  -p 127.0.0.1:45432:5432 pgvector/pgvector:pg18

cd rag && ../.venv/Scripts/python -m alembic upgrade head && cd ..

# 4 · API (starts Docker and the database for you, then uvicorn)
./dev.sh

# 5 · Frontend, in a second terminal
cd frontend && bun install && bun run dev
```

Open <http://127.0.0.1:5173>. The API answers on <http://127.0.0.1:8000>, with interactive docs at `/docs`.

`dev.sh` starts Docker Desktop if the engine is not answering, starts `metacog-pg`, waits for it, then serves uvicorn with `--reload`. Only the Knowledge Hub and assistant routes need the database; `/health` and the interview routes start without it.

**Other platforms:** the paths above use the Windows layout (`.venv/Scripts/python`). On macOS or Linux, use `.venv/bin/python`.

## Configuration

All settings live in `.env` (see `.env.example` for every key and its default).

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | SQLAlchemy URL for Postgres + pgvector |
| `LLM_API_KEY` | provider key for the pipeline, shared by default |
| `INTERVIEW_API_KEY` | optional: the interview's own key, so its spend stays separate |
| `ASSISTANT_API_KEY` | optional: the assistant's own key |
| `LLM_FALLBACK_API_KEY` | optional: a second key, used only when a request fails |
| `LLM_BASE_URL`, `LLM_MODEL` | any OpenAI-compatible endpoint and model |
| `CORS_ORIGINS` | the deployed frontend's origin(s); a bare `*` is ignored |
| `TRANSCRIBE_MODEL` | Whisper model used for recorded answers |

Model keys are read on the server. They never reach the browser bundle.

---

## API reference

### Interview

| Endpoint | Body | Returns |
| --- | --- | --- |
| `POST /interview/resume` | the file itself, `?filename=cv.pdf` | the résumé's lines, grouped by its own headings |
| `POST /interview/questions` | `{resume, role, subject, minutes}` | the planned questions |
| `POST /interview/transcribe` | the recording, raw `audio/webm` | `{text, pauses, longest_pause, duration}` |
| `POST /interview/speech` | `{text, voice}` | `audio/wav` for one line |
| `POST /interview/evaluate` | `{question, focus, answer, stats}` | the reading of one answer |
| `POST /interview/followup` | `{question, focus, answer, stats, asked[]}` | the one follow-up it earns, or `null` |
| `POST /interview/report` | `{answers[], role, subject}` | the whole interview, read at once |

### Knowledge Hub

| Endpoint | Body | Returns |
| --- | --- | --- |
| `POST /knowledge/upload` | the note, `?filename=&workspace=&kind=` | chunks, pages, words, and what was replaced |
| `POST /knowledge/ask` | `{question, workspace?}` | the answer, its sources, and whether it came from the notes |
| `GET /knowledge/documents` | — | every indexed note, with pages, chunks and bytes |
| `POST /knowledge/documents/delete` | `?document=` | what was removed |
| `POST /knowledge/workspaces/delete` | `?workspace=` | every note, chunk and byte removed |

### Learning assistant

| Endpoint | Body | Returns |
| --- | --- | --- |
| `GET /assistant/topics` | `?workspace=` | the topics that subject's notes cover |
| `POST /assistant/generate` | `{workspace, topic, mode}` | one output (`explanation` / `quiz` / `cards` / `roadmap`), its citation and its passages |

`GET /health` reports `{"status":"ok","llm_configured":bool}`.

---

## Project layout

```text
Metacog/
├── rag/                    RAG pipeline, tests, benchmarks, migrations
│   ├── src/                stages 1–10
│   ├── tests/              unittest suite for every stage
│   ├── eval/               labelled datasets, pinned to a corpus SHA-256
│   ├── scripts/            install check, benchmarks, tuning
│   ├── alembic/            migrations (DATABASE_URL from the environment)
│   └── README.md           the pipeline, measured
├── app/                    application API
│   ├── main.py             routes, CORS, model warm-up
│   ├── interview.py        question planning
│   ├── resume.py           résumé reading
│   ├── transcription.py    recorded answer → text
│   ├── evaluation.py       one answer, read
│   ├── followup.py         the one probe an answer earns
│   ├── report.py           the whole interview, read
│   ├── voice.py            question → speech
│   ├── knowledge.py        hub: upload, ask, delete
│   ├── assistant.py        topics and the four outputs
│   └── llm.py              shared provider wiring and the fallback key
├── frontend/               React site
├── dev.sh                  Docker → Postgres → uvicorn, one command
├── .env.example            documented configuration template
└── requirements.txt
```

---

## Tests and benchmarks

```bash
# pipeline suite (database tests need TEST_DATABASE_URL)
cd rag && ../.venv/Scripts/python -m unittest discover -s tests -t .

# retrieval benchmark: stages 5, 6 and 7
../.venv/Scripts/python scripts/evaluate_retrieval.py

# end-to-end answer benchmark: stages 6, 7 and 8
../.venv/Scripts/python scripts/evaluate_rag.py

# retrieval tuning: stages 5, 6, 7 and 10
../.venv/Scripts/python scripts/tune_retrieval.py --diagnose

# install check, no model download
../.venv/Scripts/python scripts/verify_env.py
```

The TypeScript side is checked by the build itself:

```bash
cd frontend && bun run build      # tsc --noEmit && vite build
```

---

## Design notes

These are the rules the code keeps, and why.

- **A citation must point at a supplied page.** The generator verifies every `[Source: …, Page: …]` against the passages it was given; an answer with no valid citation is an error, and a rubric or follow-up quote that is not in the transcript is dropped or refused.
- **Refusal beats invention.** A question the notes do not cover gets an answer that says so, with no source. A follow-up is `null` when the answer is sound.
- **Unrelated keys stay apart.** The pipeline, the interview and the assistant can each run on their own key, so one feature cannot exhaust another's quota.
- **A failed call is retried once** on `LLM_FALLBACK_API_KEY`; a rate limit becomes a retry, not an error page.
- **The servers hold the secrets.** Model, transcription and speech keys live in `.env`; the browser only ever asks the API.
- **Text is never silently cut.** A chunk over the embedding model's token limit is split at a word boundary; a model reply that hits its token budget is reported, not half-parsed.
- **Local models load once.** They warm at API start, and passages are cached per topic, so the first click is not the slowest one.

---

## Deploying

The API runs anywhere Python 3.11 does, and the frontend anywhere that serves static files (Vercel is configured in `frontend/vercel.json`).

1. Create the database, run `alembic upgrade head`, and set `DATABASE_URL`.
2. Set `LLM_API_KEY` (plus any optional key) and `CORS_ORIGINS` to the deployed frontend's origin.
3. Set `VITE_API_BASE_URL` in the frontend project to the deployed API.
4. Serve `app.main:app` with uvicorn or gunicorn behind a proxy.

---

## License

No license file is included in this repository. Add one before distributing or reusing the code.
