"""The follow-up question: one answer, read for what it left out.

Stage 3.5 of the interview module. After an answer is captured, the studio can
ask the one question a real interviewer would ask next — because the answer was
wrong, because it dodged, or because it hedged:

    answer + speech figures
              │
              ▼
    one completion (``{ask, kind, probe, quote, text}``)
              │
              ▼
    the quote is checked against the transcript  ──▶  the question, or nothing

What it looks for
-----------------
``mistake``
    the answer is *wrong*: a factual or technical error, a method that cannot
    work, a number that does not add up.
``flaw``
    the answer is weak rather than wrong: an unsupported claim, a
    contradiction, a decision with no trade-off, the question dodged, credit
    taken for a team's work.
``hesitation``
    the answer hedged ("I think", "maybe", "kind of"), trailed off, or lost its
    thread — and the speech figures back that up (pauses, fillers) or the words
    themselves do.

Notes for whoever changes this
------------------------------
* **Nothing is trusted from the model.** Its ``quote`` must occur in the
  transcript, word for word, or the reply is refused (:class:`FollowupError`)
  rather than asked: a follow-up that quotes words the candidate never said is
  worse than no follow-up at all.
* **No follow-up is a real answer.** ``{"ask": false}`` returns ``None``, which
  the frontend reports as "nothing worth probing"; a made-up question to fill
  the silence would be the failure mode this guards against.
* **Hesitation has to be visible.** A ``hesitation`` probe is refused unless
  the measured statistics (pauses, fillers) or the words themselves (hedges)
  show it, so "you hesitated" can never be an invention.
* **One question, not a list.** The prompt asks for the most consequential
  thing only, and the code refuses a question that is really a paragraph.
* **A repeat is dropped.** Follow-ups already asked are supplied back in
  ``asked``, and a reply that asks the same thing again returns ``None``.
"""

from __future__ import annotations

import json
import os
import re
from typing import Literal

from pydantic import BaseModel, Field

from rag.src.llm_service import LLMService

from .llm import get_interview_service

from .evaluation import MIN_EVIDENCE_CHARS, SpeechStats, evidence_occurs

__all__ = [
    "DEFAULT_FOLLOWUP_MAX_TOKENS",
    "DEFAULT_FOLLOWUP_TEMPERATURE",
    "FollowupError",
    "FollowupQuestion",
    "FollowupRequest",
    "FollowupResponse",
    "build_prompts",
    "generate_followup",
]

#: The most consequential probe first, so "what is wrong" outranks "you hedged".
KINDS = ("mistake", "flaw", "hesitation")

#: Little variety is wanted: the same answer should earn the same probe.
DEFAULT_FOLLOWUP_TEMPERATURE = 0.3

#: One question, a quote, a one-line reason: 400 tokens is comfortable.
DEFAULT_FOLLOWUP_MAX_TOKENS = 400

#: A follow-up that needs more words than this to be a question is a paragraph.
MAX_FOLLOWUP_WORDS = 45

#: Hedges that make an answer read as unsure, whatever the pauses did.
HEDGES = re.compile(
    r"\b(?:i think|i guess|i believe|maybe|perhaps|probably|presumably|"
    r"sort of|kind of|or something|not sure|i'm not sure|i am not sure|"
    r"i would say|might have|may have)\b",
    re.IGNORECASE,
)

SYSTEM_INSTRUCTIONS = """You are the interviewer's ear. You read one spoken
answer and ask the one follow-up question a real interviewer would ask next.

Rules:
1. Reply with JSON only — no prose, no explanation and no code fences — in
   exactly this shape:
   {"ask": true, "kind": "mistake", "probe": "...", "quote": "...", "text": "..."}
   or, when the answer leaves nothing worth probing:
   {"ask": false}
2. Look for three things, in this order of importance:
   "mistake" — the answer is WRONG: a factual or technical error, a method that
   cannot work, or a number that does not add up.
   "flaw" — the answer is weak rather than wrong: an unsupported claim, a
   contradiction, a decision with no trade-off, the question dodged, or credit
   taken for a team's work.
   "hesitation" — the answer hedged ("I think", "maybe", "kind of"), trailed
   off, or lost its thread.
3. Ask about ONE thing: the most consequential of them, never a list. If the
   answer is sound, reply {"ask": false}. A made-up follow-up is worse than
   none, and "no follow-up" is a real answer.
4. "text" is the exact question, in the second person, ONE sentence of at most
   30 words, the way a friendly interviewer says it across a table. It takes
   the candidate one calm step deeper into the claim it names or quotes, so
   they can answer from their own work. Never ask "tell me more", "can you
   elaborate", "walk me through that" or anything that would fit any answer.
5. "quote" is copied word for word from the ANSWER, at most 20 words, and must
   be the words the follow-up is about. It is checked against the transcript:
   a quote that is not in the answer is refused, so never paraphrase. For
   "hesitation" it may be the hedging words, or empty when only the pauses
   show it.
6. "probe" is one line, at most 120 characters, naming what is actually wrong:
   the mistake, the flaw or the hesitation.
7. Use only the QUESTION, the ANSWER and the SPEECH figures supplied. Never
   invent an employer, a project, a number or a résumé line, and never ask a
   definition, a quiz or a hypothetical puzzle."""

USER_INSTRUCTIONS = (
    "Read the ANSWER and ask the one follow-up question it deserves. If it "
    "deserves none, say so with {\"ask\": false}."
)


class FollowupError(RuntimeError):
    """The model's reply was not a usable follow-up.

    The request succeeded but the body was not JSON, named no kind, asked no
    real question, or quoted words the candidate never said. Nothing partial is
    returned: a probe that cannot be grounded is not asked.
    """


class FollowupRequest(BaseModel):
    """One captured answer, with the question it was given to."""

    question: str = Field(min_length=8, max_length=400)
    focus: str = Field(default="Interview", max_length=80)
    answer: str = Field(min_length=1, max_length=6000)
    stats: SpeechStats | None = None
    role: str | None = Field(default=None, max_length=80)
    subject: str | None = Field(default=None, max_length=80)
    asked: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Follow-up questions already asked in this interview.",
    )


class FollowupQuestion(BaseModel):
    """The one question to ask next, and what it goes after."""

    text: str = Field(
        min_length=12,
        max_length=400,
        description="The exact question, one sentence, in the second person.",
    )
    kind: Literal["mistake", "flaw", "hesitation"] = Field(
        description="What the probe is about: a wrong answer, a weak one or a hedge.",
    )
    probe: str = Field(
        default="",
        max_length=200,
        description="One line naming what is wrong with the answer.",
    )
    quote: str = Field(
        default="",
        max_length=300,
        description="The words of the answer this question is about, when there are some.",
    )
    model: str


class FollowupResponse(BaseModel):
    """The follow-up to ask, or ``null`` when the answer deserves none."""

    followup: FollowupQuestion | None = None


def _setting(name: str, default: float) -> float:
    """``name`` from the environment as a float, or ``default`` when unset."""
    raw = os.environ.get(name, "").strip()

    if not raw:
        return default

    try:
        return float(raw)
    except ValueError:
        return default


def _flatten(text: str) -> str:
    """Lower-case, strip punctuation and collapse spacing, for comparison."""
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split())


def _words(text: str) -> int:
    """How many words ``text`` holds."""
    return len(text.split())


def _hesitates(request: FollowupRequest) -> bool:
    """Whether the answer really shows hesitation, in the words or the figures.

    A `hesitation` probe is refused without this, so "you hesitated" can never
    be an invention: either the measured statistics show it, or the hedges do.
    """
    stats = request.stats

    if stats is not None and (stats.pauses >= 1 or stats.fillers >= 1):
        return True

    return HEDGES.search(request.answer) is not None


def build_prompts(request: FollowupRequest) -> tuple[str, str]:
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

    if request.asked:
        lines.append("ALREADY ASKED:")
        lines.extend(f"  - {text}" for text in request.asked)

    lines.append(f"ANSWER:\n{request.answer}")

    return SYSTEM_INSTRUCTIONS, "\n".join(lines)


def _text(raw: object) -> str:
    """The question from the model: one sentence ending in a question mark."""
    if not isinstance(raw, str):
        raise FollowupError("the model returned no follow-up question")

    text = " ".join(raw.split())

    if len(text) < 12:
        raise FollowupError("the model's follow-up question is too short")

    if _words(text) > MAX_FOLLOWUP_WORDS:
        raise FollowupError(
            "the model's follow-up is a paragraph rather than one question"
        )

    if not text.endswith("?"):
        text = f"{text.rstrip('.')}?"

    return text[:400]


def _parse(
    raw: str,
    *,
    request: FollowupRequest,
    model: str,
) -> FollowupQuestion | None:
    """The validated follow-up from the model's reply, or raise.

    Raises:
        FollowupError: no JSON object, no kind, no real question, a quote that
            is not in the answer, or a hesitation nothing supports.
    """
    start = raw.find("{")
    end = raw.rfind("}")

    if start == -1 or end <= start:
        raise FollowupError("the model did not return a JSON object")

    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise FollowupError(
            f"the model's reply is not valid JSON: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise FollowupError("the model's reply is not a JSON object")

    if data.get("ask") is False:
        return None

    kind = data.get("kind")

    if kind not in KINDS:
        raise FollowupError(
            "the model named no probe: expected 'mistake', 'flaw' or 'hesitation'"
        )

    text = _text(data.get("text"))

    probe = data.get("probe")
    reason = (
        " ".join(probe.split())[:200]
        if isinstance(probe, str) and probe.strip()
        else ""
    )

    raw_quote = data.get("quote")
    quote = (
        " ".join(raw_quote.split())[:300]
        if isinstance(raw_quote, str)
        else ""
    )

    if kind == "hesitation":
        if not _hesitates(request):
            return None

        # Hedges are short ("maybe"), so the minimum length that keeps an
        # ordinary quote honest does not apply here; it still has to occur.
        if quote and _flatten(quote) not in _flatten(request.answer):
            raise FollowupError(
                "the model quoted words the answer does not contain"
            )
    else:
        if not quote:
            raise FollowupError("the model's follow-up quotes nothing")

        if len(_flatten(quote)) < MIN_EVIDENCE_CHARS:
            raise FollowupError("the model's quote is too short to check")

        if not evidence_occurs(quote, request.answer):
            raise FollowupError(
                "the model quoted words the answer does not contain"
            )

    seen = {_flatten(asked) for asked in request.asked}

    if _flatten(text) in seen:
        # The same probe twice in one interview is noise, not a follow-up.
        return None

    return FollowupQuestion(
        text=text,
        kind=kind,
        probe=reason,
        quote=quote,
        model=model,
    )


def generate_followup(
    request: FollowupRequest,
    *,
    service: LLMService | None = None,
) -> FollowupQuestion | None:
    """Read one answer and ask the follow-up question it deserves.

    Args:
        request: the question, the transcript, what the microphone measured,
            and the follow-ups already asked in this interview.
        service: the completion client; defaults to the shared stage-8 service.

    Returns:
        The one question to ask next, or ``None`` when the answer is sound,
        already followed up, or shows a hesitation nothing supports.

    Raises:
        LLMConfigError: no provider key is configured, so nothing was sent.
        LLMRequestError: the request failed, timed out or was rejected.
        LLMResponseError: the reply was not a usable completion.
        FollowupError: the reply was no follow-up, or quoted words the answer
            does not contain.
    """
    llm = service or get_interview_service()
    system, user = build_prompts(request)
    raw = llm.generate(
        system,
        user,
        temperature=_setting(
            "FOLLOWUP_TEMPERATURE", DEFAULT_FOLLOWUP_TEMPERATURE
        ),
        max_tokens=int(
            _setting("FOLLOWUP_MAX_TOKENS", DEFAULT_FOLLOWUP_MAX_TOKENS)
        ),
    )

    return _parse(raw, request=request, model=llm.model_name)
