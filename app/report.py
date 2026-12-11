"""The whole interview, read at the end — the third stage of the interview module.

One call judges every answer at once, so six answers cost one request instead of
six, and the readings stay comparable because one prompt weighs all of them::

    every answer, in order
              │
              ▼
    SYSTEM_INSTRUCTIONS (JSON only)
              │
              ▼
    {"questions": [{"index": 1, "score": 0, "gap": "..."}],
     "themes": [...], "next_steps": [...], "summary": "..."}
              │
              ├─ every answer must be scored, or this is an error
              └─ the overall score and band are computed here, not generated

Design notes
------------
* **One call, one scale.** Judging each answer in its own request invites
  scores that drift (the second answer graded against the first); one prompt sees
  them all, so the numbers are comparable.
* **Every answer is scored, or nothing is returned.** A reply that misses one
  index raises :class:`ReportError`: averaging the ones that came back would
  quietly reward whatever was left out.
* **The overall score is the mean of the per-answer scores, and the band is
  derived from it.** The model never returns an overall number, so a report can
  not say "strong" while its own rows say otherwise.
* **A theme must span answers.** The prompt asks for a theme only when at least
  two answers support it; one answer is a remark, not a theme.
* **Nothing is invented.** No retrieval, no résumé and no outside knowledge:
  the report reads the transcripts and the measured speech only.

Example
-------
>>> from app.report import InterviewReportRequest, generate_report
>>> report = generate_report(InterviewReportRequest(answers=[answer]))
>>> report.score, report.verdict, len(report.questions)
(71, 'solid', 1)
"""

from __future__ import annotations

import json
import os
from typing import Literal

from pydantic import BaseModel, Field

from rag.src.llm_service import LLMService

from .llm import get_interview_service

from .evaluation import SpeechStats, verdict_for

__all__ = [
    "DEFAULT_REPORT_MAX_TOKENS",
    "DEFAULT_REPORT_TEMPERATURE",
    "InterviewReport",
    "InterviewReportRequest",
    "ReportAnswer",
    "ReportError",
    "ReportQuestion",
    "ReportTheme",
    "build_prompts",
    "generate_report",
]

#: A report covering several answers needs more room than one reading: eight
#: scored answers, themes and next steps do not fit in 512 tokens.
DEFAULT_REPORT_MAX_TOKENS = 1600

#: The same low temperature as one answer's reading: a report is a reading too.
DEFAULT_REPORT_TEMPERATURE = 0.2

SYSTEM_INSTRUCTIONS = """You review one whole mock job interview.

Rules:
1. Reply with JSON only — no prose and no code fences — in exactly this shape:
   {"questions": [{"index": 1, "score": 0, "gap": "..."}],
    "themes": [{"name": "...", "detail": "..."}],
    "next_steps": ["..."], "summary": "..."}
2. Judge every answer below, on the same scale, and keep its "index". An answer
   that was not given is not in the list, so nothing is scored for it.
3. "score" is 0 to 100 per answer: how it would land with a real interviewer
   for that question. Judge judgement and structure, and never answer length on
   its own. Score fairly, not harshly: a clear answer that covers the main
   points is 65–80; one with its own detail and reasoning is 80–90; only an
   answer that misses the question or says almost nothing goes below 60. Below
   40 is for an empty or plainly wrong answer.
4. "gap" is one sentence per answer: the single most useful thing to say
   differently next time, about that answer.
5. "themes" is what repeats across the answers — at most three, each a name of
   at most four words and one sentence of detail. Only name a theme that at
   least two answers support; one answer is a remark, not a theme.
6. "next_steps" is at most three, each one sentence, each something that could
   be practised this week.
7. "summary" is at most 40 words about the whole interview: what it showed and
   where it is closest to a real loop.
8. Never invent words the candidate did not say."""


class ReportError(RuntimeError):
    """The model's reply was not a usable report.

    The request succeeded but the body was not JSON, scored no answer, or left
    one answer unscored; nothing partial is returned, so the caller can say the
    report is unavailable and keep the answers.
    """


class ReportAnswer(BaseModel):
    """One answer, with the question it was given to."""

    question: str = Field(min_length=8, max_length=400)
    focus: str = Field(default="Interview", max_length=80)
    answer: str = Field(min_length=1, max_length=6000)
    stats: SpeechStats | None = None


class InterviewReportRequest(BaseModel):
    """The answers of one interview, in the order they were asked."""

    answers: list[ReportAnswer] = Field(min_length=1, max_length=10)
    role: str | None = Field(default=None, max_length=80)
    subject: str | None = Field(default=None, max_length=80)
    minutes: int = Field(default=20, ge=5, le=180)


class ReportQuestion(BaseModel):
    """One answer's score, and the one thing to say differently."""

    index: int = Field(ge=1, le=10)
    focus: str = Field(max_length=80)
    score: int = Field(ge=0, le=100)
    gap: str = Field(default="", max_length=300)


class ReportTheme(BaseModel):
    """Something that repeated across the answers."""

    name: str = Field(min_length=2, max_length=60)
    detail: str = Field(default="", max_length=300)


class InterviewReport(BaseModel):
    """The reading of one whole interview."""

    score: int = Field(ge=0, le=100)
    verdict: Literal["strong", "solid", "developing"]
    questions: list[ReportQuestion] = Field(min_length=1, max_length=10)
    themes: list[ReportTheme] = Field(default_factory=list, max_length=4)
    next_steps: list[str] = Field(default_factory=list, max_length=4)
    summary: str = Field(default="", max_length=600)
    model: str


def _setting(name: str, default: float) -> float:
    """``name`` from the environment as a float, or ``default`` when unset."""
    raw = os.environ.get(name, "").strip()

    if not raw:
        return default

    try:
        return float(raw)
    except ValueError:
        return default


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


def build_prompts(request: InterviewReportRequest) -> tuple[str, str]:
    """The system and user prompts for one interview (pure, never sends)."""
    lines: list[str] = []

    if request.role:
        lines.append(f"ROLE: {request.role}")

    if request.subject:
        lines.append(f"SUBJECT: {request.subject}")

    lines.append(f"LENGTH: {request.minutes} minutes")

    for number, answer in enumerate(request.answers, start=1):
        lines.append("")
        lines.append(f"ANSWER {number}")
        lines.append(f"QUESTION: {answer.question}")
        lines.append(f"FOCUS: {answer.focus}")

        if answer.stats is not None:
            lines.append(
                "SPEECH: "
                f"{answer.stats.words} words in {answer.stats.seconds:g}s "
                f"({answer.stats.wordsPerMinute} wpm), "
                f"{answer.stats.pauses} pauses, "
                f"longest {answer.stats.longestPause:g}s, "
                f"{answer.stats.fillers} fillers"
            )

        lines.append(f"SAID: {answer.answer}")

    lines.append("")
    lines.append(
        f"Score all {len(request.answers)} answers, then the themes across "
        f"them and the next steps."
    )

    return SYSTEM_INSTRUCTIONS, "\n".join(lines)


def _parse_report(
    raw: str,
    *,
    answers: list[ReportAnswer],
    model: str,
) -> InterviewReport:
    """The validated report from the model's reply, or raise.

    Raises:
        ReportError: no JSON object, no per-answer scores, or an answer left
            unscored (an average over the rest would be optimistic).
    """
    start = raw.find("{")
    end = raw.rfind("}")

    if start == -1 or end <= start:
        raise ReportError("the model did not return a JSON object")

    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ReportError(
            f"the model's reply is not valid JSON: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ReportError("the model's reply is not a JSON object")

    rows = data.get("questions")

    if not isinstance(rows, list):
        raise ReportError("the model returned no per-answer scores")

    scored: dict[int, ReportQuestion] = {}

    for row in rows:
        if not isinstance(row, dict):
            continue

        index = row.get("index")
        score = row.get("score")

        if isinstance(index, bool) or not isinstance(index, int):
            continue

        if not 1 <= index <= len(answers):
            continue

        if isinstance(score, bool) or not isinstance(score, (int, float)):
            continue

        gap = row.get("gap")
        scored[index] = ReportQuestion(
            index=index,
            focus=answers[index - 1].focus,
            score=max(0, min(100, round(float(score)))),
            gap=" ".join(gap.split())[:300] if isinstance(gap, str) else "",
        )

    missing = [
        number
        for number in range(1, len(answers) + 1)
        if number not in scored
    ]

    if missing:
        raise ReportError(
            "the model scored "
            f"{len(scored)} of {len(answers)} answers; missing "
            f"{', '.join(str(number) for number in missing)}"
        )

    questions = [scored[number] for number in sorted(scored)]
    total = round(sum(question.score for question in questions) / len(questions))

    themes: list[ReportTheme] = []

    if isinstance(data.get("themes"), list):
        for row in data["themes"]:
            if not isinstance(row, dict):
                continue

            name = row.get("name")

            if not isinstance(name, str) or not name.strip():
                continue

            detail = row.get("detail")
            themes.append(
                ReportTheme(
                    name=" ".join(name.split())[:60],
                    detail=(
                        " ".join(detail.split())[:300]
                        if isinstance(detail, str)
                        else ""
                    ),
                )
            )

            if len(themes) == 4:
                break

    summary = data.get("summary")

    return InterviewReport(
        score=total,
        verdict=verdict_for(total),
        questions=questions,
        themes=themes,
        next_steps=_strings(data.get("next_steps"), limit=4),
        summary=(
            " ".join(summary.split())[:600] if isinstance(summary, str) else ""
        ),
        model=model,
    )


def generate_report(
    request: InterviewReportRequest,
    *,
    service: LLMService | None = None,
) -> InterviewReport:
    """Read the whole interview in one call.

    Args:
        request: every answer, in the order it was asked.
        service: the completion client; defaults to the shared stage-8 service.

    Returns:
        The overall score, its band, one score and one gap per answer, the
        themes that repeated, and what to practise next.

    Raises:
        LLMConfigError: no provider key is configured, so nothing was sent.
        LLMRequestError: the request failed, timed out or was rejected.
        LLMResponseError: the reply was not a usable completion.
        ReportError: an answer was left unscored.
    """
    llm = service or get_interview_service()
    system, user = build_prompts(request)
    raw = llm.generate(
        system,
        user,
        temperature=_setting(
            "REPORT_TEMPERATURE", DEFAULT_REPORT_TEMPERATURE
        ),
        max_tokens=int(
            _setting("REPORT_MAX_TOKENS", DEFAULT_REPORT_MAX_TOKENS)
        ),
    )

    return _parse_report(raw, answers=request.answers, model=llm.model_name)
