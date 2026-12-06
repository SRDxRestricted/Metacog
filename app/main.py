"""The Metacog application API.

The interview module, end to end: the questions of one interview planned from a
résumé, a role, a subject, or any combination of them; one recorded answer
turned into text; one answer judged; and the whole interview read once it ends.
Plus a health check the frontend can read before hiding a feature. The RAG
pipeline (``rag/``) is imported, never modified.

Run it from the repository root, with the shared environment already installed::

    .venv/Scripts/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

The key, the endpoint and the model are the ones stage 8 already reads
(``LLM_API_KEY``, ``LLM_BASE_URL``, ``LLM_MODEL``). The interview module adds
``INTERVIEW_TEMPERATURE``, ``INTERVIEW_MAX_TOKENS``, ``EVALUATION_*`` and
``REPORT_*``, and for the recording ``TRANSCRIBE_MODEL`` and
``TRANSCRIBE_TIMEOUT``.
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from rag.src.llm_service import LLMConfigError, LLMRequestError, LLMResponseError

from .evaluation import (
    AnswerEvaluationRequest,
    EvaluationError,
    EvaluationReport,
    generate_evaluation,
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
from .transcription import (
    MAX_AUDIO_BYTES,
    Transcription,
    TranscriptionConfigError,
    TranscriptionError,
    transcribe_answer,
)

__all__ = ["app"]

#: The dev frontend's origin (``frontend/vite.config.ts`` binds 127.0.0.1:5173).
DEFAULT_ORIGINS = ("http://127.0.0.1:5173", "http://localhost:5173")

DESCRIPTION = (
    "Metacog's application API. Step 1 plans the questions of one mock "
    "interview from a résumé, a role, a subject, or any combination; step 2 "
    "turns one recorded answer into text; step 3 judges it; step 4 reads the "
    "whole interview once it ends."
)


def _origins() -> list[str]:
    """``CORS_ORIGINS`` as a list, or the local dev origins when unset."""
    raw = os.environ.get("CORS_ORIGINS", "").strip()

    if not raw:
        return list(DEFAULT_ORIGINS)

    return [origin.strip() for origin in raw.split(",") if origin.strip()]


app = FastAPI(title="Metacog interview API", version="0.1.0", description=DESCRIPTION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins(),
    allow_methods=["GET", "POST"],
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
    }


@app.post(
    "/interview/questions",
    response_model=InterviewQuestionsResponse,
    responses={
        422: {"description": "No résumé, role or subject was supplied"},
        502: {"description": "The provider failed or returned no usable question"},
        503: {"description": "No LLM_API_KEY is configured"},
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
    "/interview/evaluate",
    response_model=EvaluationReport,
    responses={
        502: {"description": "The provider failed or returned no usable reading"},
        503: {"description": "No LLM_API_KEY is configured"},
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
    "/interview/report",
    response_model=InterviewReport,
    responses={
        502: {"description": "The provider failed or left an answer unscored"},
        503: {"description": "No LLM_API_KEY is configured"},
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
        503: {"description": "No LLM_API_KEY is configured"},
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
