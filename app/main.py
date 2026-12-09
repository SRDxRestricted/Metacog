"""The Metacog application API.

The interview module, end to end: the questions of one interview planned from a
résumé, a role, a subject, or any combination of them; one recorded answer
turned into text; one answer judged and the one follow-up it earns; and the
whole interview read once it ends.
Plus a health check the frontend can read before hiding a feature. The RAG
pipeline (``rag/``) is imported, never modified.

Run it from the repository root, with the shared environment already installed::

    .venv/Scripts/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

The key, the endpoint and the model default to the ones stage 8 already
reads (``LLM_API_KEY``, ``LLM_BASE_URL``, ``LLM_MODEL``); ``INTERVIEW_API_KEY``
gives the interview its own key when it should not share the RAG pipeline's. The interview module adds
``INTERVIEW_TEMPERATURE``, ``INTERVIEW_MAX_TOKENS``, ``EVALUATION_*``,
``FOLLOWUP_*`` and ``REPORT_*``, and for the recording ``TRANSCRIBE_MODEL``
and ``TRANSCRIBE_TIMEOUT``.
"""

from __future__ import annotations

import os
import threading

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from rag.src.llm_service import LLMConfigError, LLMRequestError, LLMResponseError

from .assistant import (
    AssistantRequest,
    AssistantResult,
    AssistantTopics,
    generate as generate_assistant,
    topics_for,
    warm as warm_assistant,
)

from .knowledge import (
    KnowledgeAnswer,
    KnowledgeDeleteResult,
    KnowledgeDocument,
    KnowledgeError,
    KnowledgeQuestion,
    KnowledgeUploadResult,
    KnowledgeWorkspaceDeleteResult,
    MissingCitationError,
    NoteTooLarge,
    NoteUnreadable,
    RerankModelError,
    RerankTokenLimit,
    answer_question,
    delete_note,
    delete_workspace,
    ingest_note,
    list_documents,
)

from .evaluation import (
    AnswerEvaluationRequest,
    EvaluationError,
    EvaluationReport,
    generate_evaluation,
)
from .followup import (
    FollowupError,
    FollowupRequest,
    FollowupResponse,
    generate_followup,
)
from .interview import (
    DEFAULT_QUESTION_COUNT,
    InterviewFocus,
    InterviewQuestionsResponse,
    QuestionGenerationError,
    generate_questions,
    is_configured,
)
from .report import (
    InterviewReport,
    InterviewReportRequest,
    ReportError,
    generate_report,
)
from .interview_store import (
    complete_session,
    create_session,
    get_session,
    list_sessions,
)
from .skill_store import load_topics, save_topics
from .owner import user_count
from .resume import (
    MAX_RESUME_BYTES,
    ResumeReadError,
    ResumeReading,
    read_resume,
)
from .transcription import (
    MAX_AUDIO_BYTES,
    Transcription,
    TranscriptionConfigError,
    TranscriptionError,
    transcribe_answer,
)
from .voice import (
    SpeechConfigError,
    SpeechError,
    SpeechRequest,
    speak,
)

__all__ = ["app"]

#: Where the frontend is served while it is developed locally
#: (``frontend/vite.config.ts`` binds 127.0.0.1:5173, ``vite preview`` 4173).
#: Always allowed, so a local frontend can talk to either a local or a deployed
#: API; they do not widen what a production browser is allowed to reach.
DEV_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
)

DESCRIPTION = (
    "Metacog's application API. Step 1 reads the uploaded résumé into the lines "
    "an interview asks about and plans the questions of one mock interview from "
    "a résumé, a role, a subject, or any combination; step 2 turns one recorded "
    "answer into text; step 3 judges it and asks the one follow-up it earns; "
    "step 4 reads the whole interview once it ends."
)


def _origins() -> list[str]:
    """``CORS_ORIGINS`` plus the local dev origins.

    ``CORS_ORIGINS`` is a comma separated list of the deployed frontend's
    origins, e.g. ``https://metacog.vercel.app``. It is the only way a
    production origin is allowed: a bare ``*`` is dropped, so the API is never
    opened to every site.
    """
    raw = os.environ.get("CORS_ORIGINS", "").strip()
    origins = [
        origin.strip().rstrip("/")
        for origin in raw.split(",")
        if origin.strip() and origin.strip() != "*"
    ]

    for origin in DEV_ORIGINS:
        if origin not in origins:
            origins.append(origin)

    return origins


def _origin_regex() -> str | None:
    """``CORS_ORIGIN_REGEX`` for URLs that change per deploy, or ``None``.

    Preview deployments get a new origin per push, so listing them in
    ``CORS_ORIGINS`` does not work. Set an anchored pattern instead, e.g.
    ``https://metacog-.*\.vercel\.app``, which keeps the allowance to this
    project rather than every Vercel site.
    """
    raw = os.environ.get("CORS_ORIGIN_REGEX", "").strip()

    return raw or None


def _warm_models() -> None:
    """Load the local models in the background while the server answers.

    The learning assistant embeds the topic and reranks candidates with two
    models that each cost seconds to load on first use. Loading them here, as
    the API starts, keeps that cost off the student's first request. It runs in
    a thread so startup itself is not held up, and a failure is ignored: the
    first real request then loads the model itself.
    """
    threading.Thread(
        target=warm_assistant, name="metacog-warm-models", daemon=True
    ).start()


@asynccontextmanager
async def _lifespan(_: FastAPI):
    _warm_models()
    yield


app = FastAPI(
    title="Metacog interview API",
    version="0.1.0",
    description=DESCRIPTION,
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins(),
    allow_origin_regex=_origin_regex(),
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["Content-Type"],
    max_age=600,
)


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness plus whether question planning can reach a provider."""
    return {
        "status": "ok",
        "llm_configured": is_configured(),
        "questions_per_interview": DEFAULT_QUESTION_COUNT,
        "accounts": user_count(),
        "single_tenant": True,
    }


@app.post(
    "/interview/questions",
    response_model=InterviewQuestionsResponse,
    responses={
        422: {"description": "No résumé, role or subject was supplied"},
        502: {"description": "The provider failed or returned no usable question"},
        503: {"description": "No interview API key is configured"},
    },
)
def interview_questions(focus: InterviewFocus) -> InterviewQuestionsResponse:
    """Plan the questions of one interview from the focus that was supplied.

    At least one of ``resume``, ``role`` and ``subject`` is required (422
    otherwise). A 503 means no provider key is configured and a 502 means the
    call failed or returned nothing usable; the frontend falls back to its own
    template in either case, so an interview always starts.
    """
    try:
        questions, model = generate_questions(focus)
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (LLMRequestError, LLMResponseError, QuestionGenerationError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return InterviewQuestionsResponse(questions=questions, model=model)


@app.post(
    "/interview/resume",
    response_model=ResumeReading,
    responses={
        413: {"description": "The file is larger than 10 MB"},
        422: {
            "description": (
                "The file is empty, unsupported, encrypted or holds no "
                "readable text"
            )
        },
    },
)
async def interview_resume(request: Request, filename: str = "") -> ResumeReading:
    """Read one uploaded résumé into the lines an interview asks about.

    The body is the file exactly as uploaded, with the file's own
    ``Content-Type``, and its name in ``?filename=``. PDF text comes from
    PyMuPDF and Word text from ``python-docx``; the result is grouped by the
    résumé's own headings — experience, projects, education, coursework, skills
    — and each experience or project entry keeps the bullets beneath it, so the
    questions can be about the candidate's own work instead of the field.

    A file with no readable text comes back with no items and a note saying so:
    a résumé that could not be read is reported, never replaced by a sample one.
    """
    data = await request.body()

    if len(data) > MAX_RESUME_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"That file is larger than {MAX_RESUME_BYTES // (1024 * 1024)} MB. "
                "Upload the résumé on its own."
            ),
        )

    try:
        return read_resume(data, filename=filename)
    except ResumeReadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post(
    "/interview/speech",
    responses={
        200: {"content": {"audio/wav": {}}, "description": "The line, read aloud"},
        422: {"description": "The line is blank or longer than the model reads"},
        502: {"description": "The speech model failed or returned no audio"},
        503: {"description": "No interview API key is configured"},
    },
)
def interview_speech(request: SpeechRequest) -> Response:
    """Read one line of the interview aloud, as WAV audio.

    The speech model reads at most 200 characters per request, so the browser
    sends a question as pieces and plays them in order. The key never leaves
    the server; the same line in the same voice is rendered once and then
    served from memory.
    """
    try:
        audio = speak(request.text, request.voice)
    except SpeechConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except SpeechError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return Response(
        content=audio,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@app.post(
    "/interview/evaluate",
    response_model=EvaluationReport,
    responses={
        502: {"description": "The provider failed or returned no usable reading"},
        503: {"description": "No interview API key is configured"},
    },
)
def interview_evaluate(request: AnswerEvaluationRequest) -> EvaluationReport:
    """Judge one spoken answer and report how it would land.

    Every rubric quote is checked against the transcript before it is returned:
    one that does not occur in the answer is dropped and listed in
    ``unverified_evidence``, so the reading can only quote what was said.
    """
    try:
        return generate_evaluation(request)
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (LLMRequestError, LLMResponseError, EvaluationError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post(
    "/interview/followup",
    response_model=FollowupResponse,
    responses={
        502: {"description": "The provider failed or quoted words not in the answer"},
        503: {"description": "No interview API key is configured"},
    },
)
def interview_followup(request: FollowupRequest) -> FollowupResponse:
    """Ask the one follow-up question an answer deserves.

    The answer is read for a mistake (something wrong), a flaw (something
    unsupported, contradictory or dodged) or a hesitation (hedging, pauses,
    fillers), and one question comes back that goes after the most
    consequential of them. ``followup`` is null when the answer is sound,
    when the same probe was already asked, or when the hesitation nothing
    measured supports — a follow-up invented to fill the silence is the one
    thing this endpoint will not do.

    Every quote is checked against the transcript first: a follow-up that
    quotes words the candidate never said is a 502, never a question, so a
    probe can only be about something that was actually said.
    """
    try:
        return FollowupResponse(followup=generate_followup(request))
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (LLMRequestError, LLMResponseError, FollowupError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post(
    "/interview/report",
    response_model=InterviewReport,
    responses={
        502: {"description": "The provider failed or left an answer unscored"},
        503: {"description": "No interview API key is configured"},
    },
)
def interview_report(request: InterviewReportRequest) -> InterviewReport:
    """Read the whole interview once it has ended.

    Every answer is judged in one call, so the scores are comparable, and the
    overall score is their mean with the band derived from it: a report can not
    claim a band its own rows contradict.
    """
    try:
        return generate_report(request)
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (LLMRequestError, LLMResponseError, ReportError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc



# --------------------------------------------------------------------------- #
# Interview history (persisted sessions)
# --------------------------------------------------------------------------- #

from pydantic import BaseModel as _BaseModel


class _SessionCreate(_BaseModel):
    title: str
    role: str | None = None
    difficulty: str | None = None


class _SessionComplete(_BaseModel):
    report: dict


@app.post("/interview/sessions")
def interview_session_create(request: _SessionCreate) -> dict:
    """Create a persisted interview session and return its id."""
    try:
        session_id = create_session(
            title=request.title,
            role=request.role,
            difficulty=request.difficulty,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"id": session_id}


@app.post("/interview/sessions/{session_id}/complete")
def interview_session_complete(session_id: str, request: _SessionComplete) -> dict:
    """Store the finished report against the session and mark it completed."""
    try:
        complete_session(session_id, request.report)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True}


@app.get("/interview/sessions")
def interview_sessions_list() -> list[dict]:
    """List the user's persisted interview sessions, newest first."""
    try:
        return list_sessions()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/interview/sessions/{session_id}")
def interview_session_get(session_id: str) -> dict:
    """Read one persisted session, including its stored report."""
    try:
        result = get_session(session_id)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="That interview does not exist.")
    return result




# --------------------------------------------------------------------------- #
# Skill intelligence (persisted state)
# --------------------------------------------------------------------------- #

@app.get("/skills")
def skills_get() -> list[dict]:
    """Read the persisted skill topics for the current user."""
    try:
        return load_topics()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.put("/skills")
def skills_put(topics: list[dict]) -> dict:
    """Replace the persisted skill topics with the ones sent."""
    try:
        save_topics(topics)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"ok": True}


@app.post(
    "/interview/transcribe",
    response_model=Transcription,
    responses={
        413: {
            "description": (
                "The recording is larger than "
                f"{MAX_AUDIO_BYTES // (1024 * 1024)} MB"
            )
        },
        422: {"description": "The recording was empty"},
        502: {"description": "The provider failed or returned no usable text"},
        503: {"description": "No interview API key is configured"},
    },
)
async def interview_transcribe(request: Request) -> Transcription:
    """Turn one recorded answer into text, and measure where it paused.

    The body is the recording itself, exactly as ``MediaRecorder`` produced it,
    with its own ``Content-Type`` (``audio/webm;codecs=opus``). It is forwarded
    to the provider's Whisper endpoint, and the word timestamps that come back
    become the pauses, so the statistics are measured rather than guessed. The
    browser's own ``SpeechRecognition`` is not used: on some machines it ended
    the session the moment it started, while a recording only needs the
    microphone.

    Silence is not an error: a recording nobody spoke into comes back with an
    empty ``text``, which the frontend reports as "nothing was heard". A 422
    means the request carried no bytes at all, 413 that the recording is too
    large to send, 503 that no key is configured, and 502 that the provider
    failed or returned something that is not a transcription.
    """
    audio = await request.body()

    if not audio:
        raise HTTPException(status_code=422, detail="The recording was empty.")

    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"The recording is larger than {MAX_AUDIO_BYTES // (1024 * 1024)}"
                " MB. Answer in shorter passes."
            ),
        )

    try:
        return transcribe_answer(
            audio, content_type=request.headers.get("content-type", "")
        )
    except TranscriptionConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TranscriptionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


#: Said by both knowledge routes when this host has no embedding stack. The
#: pipeline is imported lazily by ``rag/src``, so the API still starts and the
#: interview routes keep working; only these two need ``torch``.
_NO_EMBEDDINGS = (
    "The embedding stack is not installed on this API (sentence-transformers "
    "and torch). Install rag/requirements.txt, or answer through a host that "
    "can run it."
)


@app.post(
    "/knowledge/upload",
    response_model=KnowledgeUploadResult,
    responses={
        413: {"description": "The note is larger than 10 MB"},
        422: {"description": "The note is empty or holds no readable text"},
        503: {"description": "No DATABASE_URL, or the embedding stack is missing"},
    },
)
async def knowledge_upload(
    request: Request,
    filename: str = "",
    workspace: str = "",
    kind: str = "",
) -> KnowledgeUploadResult:
    """Chunk, embed and store one note in the workspace's index.

    The body is the note itself: the file exactly as uploaded, or pasted text
    encoded as UTF-8. Its name arrives in ``?filename=``, the browser's
    workspace key in ``?workspace=`` and, for pasted text, ``?kind=text``.

    A PDF is read page by page on the server, so every chunk carries the page
    it came from and a later citation can name it. Re-uploading the same note
    replaces it instead of leaving two versions in the index.

    A 422 means the note had no readable text (a scanned PDF is pages of
    images), 413 that it is too large, and 503 that this host cannot embed.
    """
    body = await request.body()

    try:
        return ingest_note(
            body=body, filename=filename, workspace=workspace, kind=kind
        )
    except NoteTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except (NoteUnreadable, KnowledgeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(status_code=503, detail=_NO_EMBEDDINGS) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post(
    "/knowledge/ask",
    response_model=KnowledgeAnswer,
    responses={
        422: {"description": "The question was blank"},
        502: {"description": "The provider failed, or the answer cited nothing"},
        503: {"description": "No DATABASE_URL, no LLM_API_KEY, or no embeddings"},
    },
)
def knowledge_ask(request: KnowledgeQuestion) -> KnowledgeAnswer:
    """Answer one question from the notes that have been uploaded.

    ``workspace`` restricts the search to one workspace; without it every
    indexed note is read, which is what the hub chat does. Only chunks that
    were actually indexed can be cited: when nothing matches, the refusal
    sentence comes back with ``answered_from_context`` false and no model is
    called, so an answer is never invented to fill the page.

    A 503 means this host is missing its database, its provider key or its
    embedding stack; a 502 means the model failed or answered without citing
    one of the sources it was given.
    """
    try:
        return answer_question(
            question=request.question, workspace=request.workspace
        )
    except KnowledgeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(status_code=503, detail=_NO_EMBEDDINGS) from exc
    except (LLMRequestError, LLMResponseError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except (
        MissingCitationError,
        RerankModelError,
        RerankTokenLimit,
    ) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except RuntimeError as exc:
        # Anything left is configuration: no DATABASE_URL, no pgvector, a
        # database that will not accept the connection.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - the pipeline's own failures
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get(
    "/knowledge/documents",
    response_model=list[KnowledgeDocument],
    responses={
        503: {"description": "No DATABASE_URL, or the database refused"},
    },
)
def knowledge_documents(workspace: str = "") -> list[KnowledgeDocument]:
    """List the notes stored in one workspace, or in the whole hub.

    Each note reports the pages it has, the chunks it was split into and the
    bytes its text and vectors occupy, measured by PostgreSQL on the rows
    themselves. That is what the workspace page shows before anything is
    deleted, so a note is never removed without its size on screen.
    """
    try:
        return list_documents(workspace or None)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post(
    "/knowledge/documents/delete",
    response_model=KnowledgeDeleteResult,
    responses={
        422: {"description": "The id is blank or is not a hub note"},
        503: {"description": "No DATABASE_URL, or the database refused"},
    },
)
def knowledge_delete(document: str = "") -> KnowledgeDeleteResult:
    """Delete one note from the index: its chunks and its document row.

    Only notes stored under ``hub/`` can be deleted, so the evaluation corpus
    in the same table is never reachable from this route. The answer is how
    many chunks went with the note, so the caller can say what was freed.
    """
    try:
        return delete_note(document)
    except KnowledgeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post(
    "/knowledge/workspaces/delete",
    response_model=KnowledgeWorkspaceDeleteResult,
    responses={
        422: {"description": "The workspace key was blank"},
        503: {"description": "No DATABASE_URL, or the database refused"},
    },
)
def knowledge_delete_workspace(workspace: str = "") -> KnowledgeWorkspaceDeleteResult:
    """Delete a whole workspace: all of its notes, then the workspace row.

    Everything is matched by the id prefix the hub wrote the notes under, so
    one transaction removes the chunks, the ``documents`` rows and the
    ``workspaces`` row the hub created. It reports how many notes, chunks and
    bytes went, so the page can say what was cleared.
    """
    try:
        return delete_workspace(workspace)
    except KnowledgeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# --------------------------------------------------------------------------- #
# The AI learning assistant
# --------------------------------------------------------------------------- #
@app.get(
    "/assistant/topics",
    response_model=AssistantTopics,
    responses={
        422: {"description": "The workspace was blank"},
        503: {"description": "No DATABASE_URL, or the database refused"},
    },
)
def assistant_topics(workspace: str = "") -> AssistantTopics:
    """The topics one workspace's notes cover.

    Read from the chunks the hub indexed for that workspace, so a newly
    uploaded note names its own topics. When the provider is unavailable the
    note names are returned instead, which is still real content.
    """
    try:
        return topics_for(workspace)
    except KnowledgeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (LLMRequestError, LLMResponseError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post(
    "/assistant/generate",
    response_model=AssistantResult,
    responses={
        422: {"description": "No notes, no passage for that topic, or a bad mode"},
        502: {"description": "The provider failed, or replied without JSON"},
        503: {"description": "No DATABASE_URL, no assistant key, or no embeddings"},
    },
)
def assistant_generate(request: AssistantRequest) -> AssistantResult:
    """Generate one of the four outputs from the notes that cover a topic.

    The passages come from the same index the hub chat reads, so the page in
    the citation is a page of a note the user uploaded. The provider key stays
    on this host: the browser only ever sees the finished JSON.
    """
    try:
        return generate_assistant(request)
    except KnowledgeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(status_code=503, detail=_NO_EMBEDDINGS) from exc
    except (LLMRequestError, LLMResponseError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except (RerankModelError, RerankTokenLimit) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
