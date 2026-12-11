"""Interview question planning — the first stage of the interview module.

Turns whatever shaping the candidate gives — a résumé, a role, a subject, or any
combination of the three — into the ordered questions of one interview, through
the ``LLMService`` of ``rag/src/llm_service.py`` (stage 8), so the provider, the
key and the wire format stay in one place::

    résumé / role / subject  ──▶  system prompt + the material
                                        │
                                        ▼
                          POST {base_url}/chat/completions
                                        │
                                        ▼
              {"questions": [{"focus": ..., "text": ...}]}  ──▶  validated

Design notes
------------
* **One part is enough.** :class:`InterviewFocus` requires at least one of the
  three, and the prompt is built only from what was supplied: nothing invents a
  role, a subject or a résumé line the candidate never mentioned. The frontend
  keeps its own template (``frontend/src/lib/interview.ts``) as the fallback,
  so an interview still starts when this API is unavailable.
* **The model returns data, never prose.** The reply is parsed as JSON and
  validated with pydantic; a fenced block, a conversational answer or a body
  with no usable question raises :class:`QuestionGenerationError` instead of
  being shown to the candidate.
* **Questions are bounded and deduplicated.** At most ``focus.questions`` (6 by
  default) are kept, blank or repeated text is dropped, and each id is assigned
  by position so the frontend can key a list on it.
* **The budget is larger than stage 8's default.** Six questions with their
  focus lines do not fit in 512 tokens, and a truncated body raises
  ``LLMResponseError`` (see ``rag/README.md``), so ``INTERVIEW_MAX_TOKENS``
  defaults to 1200.
* **Nothing is cached here.** A plan is a pure function of the focus, so a
  cache belongs around this call, not inside it.

Example
-------
>>> from app.interview import InterviewFocus, generate_questions
>>> focus = InterviewFocus(role="Backend engineer", subject="Systems design")
>>> questions, model = generate_questions(focus)          # needs LLM_API_KEY
>>> print(questions[0].text)
"""

from __future__ import annotations

import json
import os

from pydantic import BaseModel, Field, model_validator

from rag.src.llm_service import (
    LLMConfigError,
    LLMRequestError,
    LLMResponseError,
    LLMService,
)

from .llm import get_interview_service

from .resume import MAX_ITEMS, ResumeItem, Section

__all__ = [
    "API_KEY_VARIABLES",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MINUTES",
    "DEFAULT_QUESTION_COUNT",
    "DEFAULT_TEMPERATURE",
    "MAX_QUESTION_COUNT",
    "MIN_QUESTION_COUNT",
    "InterviewFocus",
    "InterviewQuestion",
    "InterviewQuestionsResponse",
    "QuestionGenerationError",
    "ResumeItem",
    "ResumeScope",
    "Section",
    "build_prompts",
    "generate_questions",
    "is_configured",
]

#: The environment variables holding the provider key, the interview's own
#: key first and the shared stage-8 key as the fallback.
API_KEY_VARIABLES = ("INTERVIEW_API_KEY", "LLM_API_KEY", "GROQ_API_KEY")

#: Questions per interview, and the bounds a caller may ask for.
DEFAULT_QUESTION_COUNT = 6
MIN_QUESTION_COUNT = 3
MAX_QUESTION_COUNT = 8

#: Length of the interview the questions are planned for.
DEFAULT_MINUTES = 20

#: Sampling temperature: some variety between two runs is wanted here, unlike
#: stage 8's grounded answers, and the questions stay about the same material.
DEFAULT_TEMPERATURE = 0.4

#: Six questions do not fit in stage 8's 512-token default, and a truncated
#: body is an error, so the interview gets its own budget.
DEFAULT_MAX_TOKENS = 1200

#: The instructions. ``{count}`` is substituted by :func:`build_prompts` with a
#: plain ``str.replace`` (never ``str.format``), so the JSON braces inside stay
#: literal.
SYSTEM_INSTRUCTIONS = """You write the questions for one friendly mock job interview.

Rules:
1. Reply with JSON only — no prose, no explanation and no code fences — in
   exactly this shape: {"questions": [{"focus": "...", "text": "..."}]}
2. Write exactly {count} questions, ordered as the interview will run them.
3. Use only the MATERIAL supplied. Never invent a role, a subject, an employer,
   a project or a résumé line that is not listed there.
4. Start easy and go a little deeper as you go. The early questions ask about
   the candidate's own work in plain words: what they do, the tools they use,
   how they start a task. Only the last questions ask for a trade-off, a
   failure or a judgement, and even those stay about their own experience.
5. Ask what a person in this job does every day. For a role, ask about the
   tools and stack they use, how they plan a piece of work, how they check it,
   and how they work with others. A backend engineer can talk about their tech
   stack; a designer can talk about the tools they design in. Never ask for a
   definition, a list, a formula or a puzzle that sounds like an exam.
6. The résumé lines are grouped by section — experience, projects, education,
   coursework, skills — and most carry a detail. When you ask about an entry,
   name it as it is written there and ask what the candidate did there, in
   plain words.
7. Where the material gives a résumé line and a subject, connect the two in the
   same question.
8. Each question must be answerable out loud in one to three minutes by
   somebody who has done the job. If it needs a textbook answer, it is wrong.
9. "focus" names what the question is about (the résumé line, the subject or
   the theme) in at most six words.
10. Ask each question as one sentence, in the second person, the way a friendly
    interviewer speaks across a table: no numbering, no preamble, no
    "candidate" and no "you should"."""

#: The line that separates the material from the instruction.
USER_INSTRUCTIONS = (
    "Write the questions from the MATERIAL only, in the order the interview "
    "will run. Start with the easy ones about the candidate's own work and the "
    "tools they use, then go a little deeper. A topic that is not listed there "
    "is not in scope."
)


class QuestionGenerationError(RuntimeError):
    """The model's reply was not a usable set of questions.

    The request succeeded but the body was not JSON, held no ``questions``
    list, or produced no question that passed validation; nothing is returned
    half-formed, so the caller can fall back to its own template.
    """


class ResumeScope(BaseModel):
    """The résumé lines the candidate chose to be asked about.

    Each item carries the section it was read under and, for an experience or
    project entry, the bullets beneath it — ``app/resume.py`` fills both, so a
    question can name the project and probe what was actually done there.
    """

    source: str = Field(default="résumé", max_length=200)
    items: list[ResumeItem] = Field(min_length=1, max_length=MAX_ITEMS)


class InterviewFocus(BaseModel):
    """What one interview is built from: any combination, at least one part.

    Raises:
        ValueError: none of ``resume``, ``role`` and ``subject`` was supplied,
            since a loop with no material would only ask generic questions.
    """

    resume: ResumeScope | None = None
    role: str | None = Field(default=None, max_length=80)
    subject: str | None = Field(default=None, max_length=80)
    level: str | None = Field(default=None, max_length=40)
    minutes: int = Field(default=DEFAULT_MINUTES, ge=5, le=90)
    questions: int = Field(
        default=DEFAULT_QUESTION_COUNT,
        ge=MIN_QUESTION_COUNT,
        le=MAX_QUESTION_COUNT,
    )

    @model_validator(mode="after")
    def _keep_one_part(self) -> "InterviewFocus":
        """Strip the free-text parts, then require at least one of them."""
        self.role = (self.role or "").strip() or None
        self.subject = (self.subject or "").strip() or None
        self.level = (self.level or "").strip() or None

        if self.resume is None and self.role is None and self.subject is None:
            raise ValueError(
                "supply a résumé, a role, a subject, or any combination: one "
                "of the three is enough"
            )

        return self


class InterviewQuestion(BaseModel):
    """One question of the loop."""

    id: str = Field(max_length=40)
    focus: str = Field(max_length=80)
    text: str = Field(min_length=12, max_length=400)


class InterviewQuestionsResponse(BaseModel):
    """The questions of one interview and the model that wrote them."""

    questions: list[InterviewQuestion] = Field(min_length=1)
    model: str


def _material(focus: InterviewFocus) -> str:
    """The MATERIAL block: only the parts that were supplied, labelled.

    A résumé line is written with its section and its detail, because that is
    what lets a question say "on SmartMirror, where you cut latency" instead of
    asking about projects in general.
    """
    lines: list[str] = []

    if focus.resume is not None:
        lines.append(f"Résumé: {focus.resume.source}")

        for item in focus.resume.items:
            detail = f" — {item.detail}" if item.detail else ""
            lines.append(f"  - [{item.section}] {item.label}{detail}")
    else:
        lines.append("Résumé: not supplied")

    lines.append(f"Role: {focus.role or 'not supplied'}")
    lines.append(f"Subject: {focus.subject or 'not supplied'}")
    lines.append(f"Level: {focus.level or 'not supplied'}")
    lines.append(f"Length: {focus.minutes} minutes")

    return "\n".join(lines)


def build_prompts(focus: InterviewFocus) -> tuple[str, str]:
    """The system and user prompts for one focus (pure, never sends a request)."""
    system = SYSTEM_INSTRUCTIONS.replace("{count}", str(focus.questions))
    user = f"MATERIAL\n{_material(focus)}\n\n{USER_INSTRUCTIONS}"

    return system, user


def _setting(name: str, default: float) -> float:
    """``name`` from the environment as a float, or ``default`` when unset."""
    raw = os.environ.get(name, "").strip()

    if not raw:
        return default

    try:
        return float(raw)
    except ValueError:
        return default


def is_configured() -> bool:
    """Whether a provider key is present, without constructing a service."""
    return any(os.environ.get(name, "").strip() for name in API_KEY_VARIABLES)


def _parse_questions(raw: str, *, limit: int) -> list[InterviewQuestion]:
    """The validated questions from the model's reply, or raise.

    Args:
        raw: the assistant's message content.
        limit: the most questions to keep.

    Raises:
        QuestionGenerationError: no JSON object, no ``questions`` list, or no
            question that passes validation.
    """
    start = raw.find("{")
    end = raw.rfind("}")

    if start == -1 or end <= start:
        raise QuestionGenerationError(
            "the model did not return a JSON object"
        )

    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise QuestionGenerationError(
            f"the model's reply is not valid JSON: {exc}"
        ) from exc

    rows = data.get("questions") if isinstance(data, dict) else None

    if not isinstance(rows, list):
        raise QuestionGenerationError(
            "the model returned no 'questions' list"
        )

    questions: list[InterviewQuestion] = []
    seen: set[str] = set()

    for row in rows:
        if not isinstance(row, dict):
            continue

        text = row.get("text")

        if not isinstance(text, str):
            continue

        value = " ".join(text.split())
        key = value.lower()

        if len(value) < 12 or key in seen:
            continue

        seen.add(key)
        focus = row.get("focus")
        label = (
            " ".join(focus.split())[:80]
            if isinstance(focus, str) and focus.strip()
            else "Interview"
        )
        questions.append(
            InterviewQuestion(
                id=f"q{len(questions) + 1}",
                focus=label,
                text=value[:400],
            )
        )

        if len(questions) == limit:
            break

    if not questions:
        raise QuestionGenerationError(
            "the model returned no usable question (blank, too short or repeated)"
        )

    return questions


def generate_questions(
    focus: InterviewFocus,
    *,
    service: LLMService | None = None,
) -> tuple[list[InterviewQuestion], str]:
    """Plan the questions of one interview.

    Args:
        focus: at least one of a résumé, a role or a subject.
        service: the completion client; defaults to the shared stage-8 service.

    Returns:
        The questions in order, and the model that wrote them.

    Raises:
        LLMConfigError: no provider key is configured, so nothing was sent.
        LLMRequestError: the request failed, timed out or was rejected.
        LLMResponseError: the reply was not a usable completion.
        QuestionGenerationError: the reply held no usable question.
    """
    llm = service or get_interview_service()
    system, user = build_prompts(focus)
    raw = llm.generate(
        system,
        user,
        temperature=_setting("INTERVIEW_TEMPERATURE", DEFAULT_TEMPERATURE),
        max_tokens=int(
            _setting("INTERVIEW_MAX_TOKENS", DEFAULT_MAX_TOKENS)
        ),
    )

    return _parse_questions(raw, limit=focus.questions), llm.model_name
