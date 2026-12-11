"""Judging one spoken answer — the second stage of the interview module.

Takes one question, the transcript of the answer that was given to it and what
the microphone measured, and returns a scored, specific reading of that answer
through the ``LLMService`` of ``rag/src/llm_service.py``::

    question + focus + transcript + speech stats
                        │
                        ▼
              SYSTEM_INSTRUCTIONS (JSON only)
                        │
                        ▼
      {"score": 0, "rubric": [...], "strengths": [...], "gaps": [...]}
                        │
                        ├─ every evidence quote must occur in the transcript
                        └─ the verdict is derived from the score, never generated

Design notes
------------
* **Judged on what was said, not what was meant.** The prompt says so, and the
  code enforces the one part it can: every ``evidence`` quote must occur in the
  transcript (compared with case, punctuation and spacing ignored). A quote that
  does not is removed and listed in ``unverified_evidence``, so the model can
  never put words in the candidate's mouth and show them back as a quote.
* **The verdict is derived, never generated.** The model returns a score; the
  band (``strong`` / ``solid`` / ``developing``) is computed here, so a reading
  can never say "strong" while scoring 40.
* **An unusable reply is an error, not a guess.** A body that is not JSON, has
  no score or no usable rubric point raises :class:`EvaluationError`; the
  frontend then says feedback is unavailable and keeps the answer.
* **The answer is the only evidence.** No retrieval, no résumé and no outside
  knowledge is consulted for the judgement: a wrong statement that sounds
  confident is still wrong.
"""

from __future__ import annotations

import json
import os
import re
from typing import Literal

from pydantic import BaseModel, Field

from rag.src.llm_service import LLMService

from .llm import get_interview_service

__all__ = [
    "AnswerEvaluationRequest",
    "DEFAULT_EVALUATION_MAX_TOKENS",
    "DEFAULT_EVALUATION_TEMPERATURE",
    "EvaluationError",
    "EvaluationReport",
    "MIN_EVIDENCE_CHARS",
    "RubricPoint",
    "SpeechStats",
    "STRONG_FROM",
    "SOLID_FROM",
    "build_prompts",
    "generate_evaluation",
    "verdict_for",
]

#: A score at or above this is ``strong``, at or above ``SOLID_FROM`` is
#: ``solid``, and anything lower is ``developing``. One place decides the band.
STRONG_FROM = 80
SOLID_FROM = 60

#: Judging is a reading, not a brainstorm: little variety is wanted between
#: two runs of the same answer.
DEFAULT_EVALUATION_TEMPERATURE = 0.2

#: A rubric with quotes does not fit in 512 tokens (see ``rag/README.md``).
DEFAULT_EVALUATION_MAX_TOKENS = 900

#: A quote shorter than this cannot be checked meaningfully, so it is dropped
#: rather than matched against half the transcript by accident.
MIN_EVIDENCE_CHARS = 12

SYSTEM_INSTRUCTIONS = """You judge one spoken answer from a mock job interview.

Rules:
1. Reply with JSON only — no prose and no code fences — in exactly this shape:
   {"score": 0,
    "rubric": [{"name": "...", "hit": true, "evidence": "..."}],
    "strengths": ["..."], "gaps": ["..."], "model_answer": "..."}
2. Judge only what the ANSWER says. Never credit a point the answer does not
   make, and never guess at what the candidate meant.
3. "evidence" must be copied word for word from the ANSWER: a short quote that
   shows the point. Use an empty string when there is nothing to quote. Never
   paraphrase a quote, and never quote the QUESTION.
4. "score" is 0 to 100: how well this answer would land with a real
   interviewer for this question. Judge judgement and structure, not
   confidence, and do not reward length on its own. Score the answer fairly,
   not harshly: an answer that is clear and covers the main points is 65–80; an
   answer with its own detail and reasoning is 80–90; only an answer that
   misses the question, says almost nothing or is wrong goes below 60. Do not
   go below 40 unless the answer is empty or plainly wrong.
5. "rubric" is 3 to 4 points, each "name" at most six words, in the order a
   real interviewer would weigh them.
6. "gaps" is what to say differently next time: at most three, each one
   sentence, each about this answer rather than a general checklist.
7. "strengths" is at most two, each one sentence, and only what the answer
   actually did.
8. "model_answer" is at most 60 words: what a strong answer to this question
   would have said."""


class EvaluationError(RuntimeError):
    """The model's reply was not a usable evaluation.

    The request succeeded but the body was not JSON, carried no score, or
    produced no rubric point; nothing partial is returned, so the caller can
    say feedback is unavailable and keep the answer.
    """


class SpeechStats(BaseModel):
    """What the microphone measured, as the frontend reports it."""

    seconds: float = Field(default=0, ge=0, le=3600)
    words: int = Field(default=0, ge=0, le=5000)
    wordsPerMinute: int = Field(default=0, ge=0, le=400)
    pauses: int = Field(default=0, ge=0, le=500)
    longestPause: float = Field(default=0, ge=0, le=600)
    fillers: int = Field(default=0, ge=0, le=1000)


class AnswerEvaluationRequest(BaseModel):
    """One answer to judge, with the question it was given to."""

    question: str = Field(min_length=8, max_length=400)
    focus: str = Field(default="Interview", max_length=80)
    answer: str = Field(min_length=1, max_length=6000)
    stats: SpeechStats | None = None
    role: str | None = Field(default=None, max_length=80)
    subject: str | None = Field(default=None, max_length=80)


class RubricPoint(BaseModel):
    """One thing the answer was weighted on, and the quote that shows it."""

    name: str = Field(min_length=2, max_length=80)
    hit: bool
    evidence: str = Field(default="", max_length=300)


class EvaluationReport(BaseModel):
    """The reading of one answer."""

    score: int = Field(ge=0, le=100)
    verdict: Literal["strong", "solid", "developing"]
    rubric: list[RubricPoint] = Field(min_length=1, max_length=6)
    strengths: list[str] = Field(default_factory=list, max_length=4)
    gaps: list[str] = Field(default_factory=list, max_length=4)
    model_answer: str = Field(default="", max_length=800)
    unverified_evidence: list[str] = Field(default_factory=list)
    model: str


def verdict_for(score: int) -> Literal["strong", "solid", "developing"]:
    """The band a score falls in: the one place that decides it."""
    if score >= STRONG_FROM:
        return "strong"

    if score >= SOLID_FROM:
        return "solid"

    return "developing"


def _flatten(text: str) -> str:
    """Lower-case, strip punctuation and collapse spacing, for comparison."""
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split())


def evidence_occurs(quote: str, answer: str) -> bool:
    """Whether ``quote`` really occurs in ``answer``, ignoring punctuation.

    A quote shorter than :data:`MIN_EVIDENCE_CHARS` is never counted: it would
    match half the transcript by accident.
    """
    value = _flatten(quote)

    if len(value) < MIN_EVIDENCE_CHARS:
        return False

    return value in _flatten(answer)


def _setting(name: str, default: float) -> float:
    """``name`` from the environment as a float, or ``default`` when unset."""
    raw = os.environ.get(name, "").strip()

    if not raw:
        return default

    try:
        return float(raw)
    except ValueError:
        return default


def build_prompts(request: AnswerEvaluationRequest) -> tuple[str, str]:
    """The system and user prompts for one answer (pure, never sends a request)."""
    lines = [
        f"QUESTION: {request.question}",
        f"FOCUS: {request.focus}",
    ]

    if request.role:
        lines.append(f"ROLE: {request.role}")

    if request.subject:
        lines.append(f"SUBJECT: {request.subject}")

    if request.stats is not None:
        lines.append(
            "SPEECH: "
            f"{request.stats.words} words in {request.stats.seconds:g}s "
            f"({request.stats.wordsPerMinute} wpm), "
            f"{request.stats.pauses} pauses, "
            f"longest {request.stats.longestPause:g}s, "
            f"{request.stats.fillers} fillers"
        )

    lines.append(f"ANSWER:\n{request.answer}")

    return SYSTEM_INSTRUCTIONS, "\n".join(lines)


def _strings(value: object, *, limit: int) -> list[str]:
    """At most ``limit`` non-blank single-line strings from ``value``."""
    if not isinstance(value, list):
        return []

    out: list[str] = []

    for row in value:
        if not isinstance(row, str):
            continue

        text = " ".join(row.split())[:300]

        if text:
            out.append(text)

        if len(out) == limit:
            break

    return out


def _parse_report(raw: str, *, answer: str, model: str) -> EvaluationReport:
    """The validated report from the model's reply, or raise.

    Raises:
        EvaluationError: no JSON object, no score, or no usable rubric point.
    """
    start = raw.find("{")
    end = raw.rfind("}")

    if start == -1 or end <= start:
        raise EvaluationError("the model did not return a JSON object")

    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise EvaluationError(
            f"the model's reply is not valid JSON: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise EvaluationError("the model's reply is not a JSON object")

    score = data.get("score")

    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise EvaluationError("the model returned no score")

    points = data.get("rubric")

    if not isinstance(points, list):
        raise EvaluationError("the model returned no rubric")

    rubric: list[RubricPoint] = []
    unverified: list[str] = []

    for row in points:
        if not isinstance(row, dict):
            continue

        name = row.get("name")

        if not isinstance(name, str) or not name.strip():
            continue

        raw_quote = row.get("evidence")
        quote = " ".join(raw_quote.split())[:300] if isinstance(raw_quote, str) else ""

        if quote and not evidence_occurs(quote, answer):
            # The model attributed words the candidate never said: keep the
            # point, drop the quote, and report that it was dropped.
            unverified.append(quote)
            quote = ""

        rubric.append(
            RubricPoint(
                name=" ".join(name.split())[:80],
                hit=row.get("hit") is True,
                evidence=quote,
            )
        )

        if len(rubric) == 6:
            break

    if not rubric:
        raise EvaluationError("the model returned no usable rubric point")

    value = max(0, min(100, round(float(score))))

    return EvaluationReport(
        score=value,
        verdict=verdict_for(value),
        rubric=rubric,
        strengths=_strings(data.get("strengths"), limit=2),
        gaps=_strings(data.get("gaps"), limit=3),
        model_answer=" ".join(str(data.get("model_answer") or "").split())[:800],
        unverified_evidence=unverified,
        model=model,
    )


def generate_evaluation(
    request: AnswerEvaluationRequest,
    *,
    service: LLMService | None = None,
) -> EvaluationReport:
    """Judge one answer and report how it would land.

    Args:
        request: the question, the transcript and what was measured.
        service: the completion client; defaults to the shared stage-8 service.

    Returns:
        The score, its band, the rubric with verified quotes, what held, what
        to change, and a sketch of a strong answer.

    Raises:
        LLMConfigError: no provider key is configured, so nothing was sent.
        LLMRequestError: the request failed, timed out or was rejected.
        LLMResponseError: the reply was not a usable completion.
        EvaluationError: the reply held no score or no usable rubric.
    """
    llm = service or get_interview_service()
    system, user = build_prompts(request)
    raw = llm.generate(
        system,
        user,
        temperature=_setting(
            "EVALUATION_TEMPERATURE", DEFAULT_EVALUATION_TEMPERATURE
        ),
        max_tokens=int(
            _setting("EVALUATION_MAX_TOKENS", DEFAULT_EVALUATION_MAX_TOKENS)
        ),
    )

    return _parse_report(raw, answer=request.answer, model=llm.model_name)
