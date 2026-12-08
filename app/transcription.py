"""Hearing the answer: one recording, turned into text by the provider.

Stage 4 of the interview module. The browser records the answer with
``MediaRecorder`` and posts the bytes to ``POST /interview/transcribe``; this
module forwards them to the same OpenAI-compatible endpoint the questions
already use, which serves Whisper::

    MediaRecorder (browser)
              │  POST /interview/transcribe   -- the recording, unchanged
              ▼
    POST {base_url}/audio/transcriptions     -- one multipart body
         {"model": ..., "file": ..., "timestamp_granularities[]": "word"}
              │
              ▼
    text + word timestamps ──▶ pauses ──▶ measureAnswer() in the frontend

Why the browser's own ``SpeechRecognition`` is not used
-------------------------------------------------------
It is a network service *inside* the browser. On some machines and networks it
ends the session the moment it starts (``onend`` with no result, or a
``network`` error), which looked exactly like "the microphone switches off as
soon as I press start". None of that is observable from here and no amount of
restarting fixes it: the service is the thing that is gone. A recording needs
only the microphone and one HTTP call, and the key, endpoint and model are
already configured for the interview's questions.

Notes for whoever changes this
------------------------------
* **No new dependency.** The request is one multipart POST, so the standard
  library's ``urllib`` is enough, exactly like :mod:`rag.src.llm_service`.
* **Word timestamps keep the pauses real.** ``verbose_json`` with
  ``timestamp_granularities[]=word`` says when each word was spoken, so a pause
  is a gap between words rather than a guess. Without them the answer is still
  transcribed; only ``pauses`` and ``longest_pause`` stay 0.
* **Silence is not a failure.** A recording nobody spoke into comes back as
  empty text, which the frontend reports as "nothing was heard". An unusable
  body is an error instead, so the two are never confused.
* **Failures are typed and never invented.** ``TranscriptionConfigError``
  before anything is sent (no key), ``TranscriptionError`` for a network
  failure, a timeout, a non-2xx status or a body that is not a transcription.
  The key is never part of a message.
* **The body arrives raw, not as a form.** FastAPI's ``UploadFile`` needs
  ``python-multipart``; posting the recording itself as the request body keeps
  the dependency set unchanged, and the forwarded form is built here.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Mapping
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

__all__ = [
    "API_KEY_VARIABLES",
    "DEFAULT_TRANSCRIBE_BASE_URL",
    "DEFAULT_TRANSCRIBE_MODEL",
    "DEFAULT_TRANSCRIBE_TIMEOUT",
    "MAX_AUDIO_BYTES",
    "PAUSE_SECONDS",
    "Transcription",
    "TranscriptionConfigError",
    "TranscriptionError",
    "is_configured",
    "transcribe_answer",
]

#: Settings live in .env / the real environment; the real environment wins.
load_dotenv()

#: OpenAI-compatible endpoints this client speaks; Groq is the default one.
DEFAULT_TRANSCRIBE_BASE_URL = "https://api.groq.com/openai/v1"

#: Transcription model, overridable with ``TRANSCRIBE_MODEL``. The turbo
#: variant is the fast one and is accurate enough for one spoken answer.
DEFAULT_TRANSCRIBE_MODEL = "whisper-large-v3-turbo"

#: Seconds before a slow upload/transcription is abandoned. An answer is at
#: most a couple of minutes long, so this is generous, not a tight budget.
DEFAULT_TRANSCRIBE_TIMEOUT = 120.0

#: Environment variables holding the key, first non-blank one wins. The
#: interview's own key comes before the shared stage-8 one.
API_KEY_VARIABLES = ("INTERVIEW_API_KEY", "LLM_API_KEY", "GROQ_API_KEY")

#: A gap this long between two words is a pause rather than a slow word; the
#: same number the frontend used when the browser did the recognition.
PAUSE_SECONDS = 1.2

#: The provider caps one file at 25 MB; this leaves a little room for the form.
MAX_AUDIO_BYTES = 24 * 1024 * 1024

#: Sent as ``User-Agent``: Cloudflare rejects the standard library's default
#: agent with 403 / error 1010, so a request without this header can never win.
DEFAULT_USER_AGENT = "metacog/1.0"


class TranscriptionConfigError(RuntimeError):
    """A missing or invalid setting: nothing was sent, nothing was spent."""


class TranscriptionError(RuntimeError):
    """The recording could not be turned into text.

    A network failure, a timeout, a non-2xx status or a body that is not a
    transcription. :attr:`status` carries the HTTP code when there was one, and
    the API key is never part of the message.
    """

    def __init__(self, message: str, *, status: int | None = None) -> None:
        self.status = status
        super().__init__(message)


class Transcription(BaseModel):
    """What one recording said, and where it paused."""

    text: str = Field(
        description=(
            "The answer as the provider heard it, trimmed. Empty when nothing "
            "was said — that is silence, not a failure."
        )
    )
    pauses: int = Field(
        default=0,
        description="Gaps of ``PAUSE_SECONDS`` or more between two words.",
    )
    longest_pause: float = Field(
        default=0.0,
        description="The longest such gap, in seconds (one decimal).",
    )
    duration: float = Field(
        default=0.0,
        description="Length of the recording in seconds, as the provider measured it.",
    )
    model: str = Field(description="The transcription model that produced the text.")


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def _env_str(name: str) -> str:
    """``name`` from the environment, stripped; ``""`` when unset."""
    return os.environ.get(name, "").strip()


def _api_key() -> str:
    """The first non-blank key among :data:`API_KEY_VARIABLES`."""
    for name in API_KEY_VARIABLES:
        value = _env_str(name)
        if value:
            return value
    return ""


def is_configured() -> bool:
    """Whether a key is configured, so the endpoint can answer 503 up front."""
    return bool(_api_key())


def _timeout() -> float:
    """Seconds per transcription, ``TRANSCRIBE_TIMEOUT`` then ``LLM_TIMEOUT``."""
    raw = _env_str("TRANSCRIBE_TIMEOUT") or _env_str("LLM_TIMEOUT")

    if not raw:
        return DEFAULT_TRANSCRIBE_TIMEOUT

    try:
        value = float(raw)
    except ValueError as exc:
        raise TranscriptionConfigError(
            f"TRANSCRIBE_TIMEOUT must be a number, got {raw!r}"
        ) from exc

    if value <= 0.0:
        raise TranscriptionConfigError(
            f"TRANSCRIBE_TIMEOUT must be > 0 seconds, got {value}"
        )

    return value


# --------------------------------------------------------------------------- #
# The request
# --------------------------------------------------------------------------- #
def _filename_for(content_type: str) -> str:
    """The name the provider needs to know the audio's container."""
    kind = content_type.split(";", 1)[0].strip().lower()

    if "webm" in kind:
        return "answer.webm"
    if "mp4" in kind or "m4a" in kind or "aac" in kind:
        return "answer.m4a"
    if "ogg" in kind or "opus" in kind:
        return "answer.ogg"
    if "wav" in kind or "wave" in kind or "x-wav" in kind:
        return "answer.wav"
    if "mpeg" in kind or "mp3" in kind:
        return "answer.mp3"

    return "answer.webm"


def _multipart(
    audio: bytes, *, content_type: str, model: str
) -> tuple[bytes, str]:
    """One ``multipart/form-data`` body: the settings, then the recording."""
    boundary = f"----metacog{uuid.uuid4().hex}"
    parts: list[bytes] = []

    for name, value in (
        ("model", model),
        # Word timestamps are what make ``pauses`` a measurement.
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word"),
    ):
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )

    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; '
            f'filename="{_filename_for(content_type)}"\r\n'
            f"Content-Type: {content_type or 'audio/webm'}\r\n\r\n"
        ).encode("utf-8")
    )
    parts.append(audio)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    return b"".join(parts), boundary


def _error_message(error: urllib.error.HTTPError, *, limit: int = 500) -> str:
    """The API's own ``error.message`` from an error body, when it has one."""
    try:
        raw = error.read()
    except OSError:  # pragma: no cover - body already consumed
        return error.reason

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return error.reason

    if isinstance(data, Mapping):
        detail = data.get("error")
        if isinstance(detail, Mapping) and isinstance(detail.get("message"), str):
            return detail["message"][:limit]
        if isinstance(data.get("message"), str):
            return data["message"][:limit]

    return error.reason


# --------------------------------------------------------------------------- #
# The response
# --------------------------------------------------------------------------- #
def _number(value: Any) -> float | None:
    """``value`` as a finite float, or ``None`` when it is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None

    number = float(value)

    return number if number == number and abs(number) != float("inf") else None


def _pauses(words: Any) -> tuple[int, float]:
    """The pauses in a ``words`` list: how many, and the longest one.

    A pause is a gap of :data:`PAUSE_SECONDS` or more between the end of one
    word and the start of the next, which is why the request asks for word
    timestamps at all.
    """
    gaps: list[float] = []
    previous_end: float | None = None

    if isinstance(words, list):
        for row in words:
            if not isinstance(row, Mapping):
                continue

            start = _number(row.get("start"))
            end = _number(row.get("end"))

            if start is None or end is None:
                continue

            if previous_end is not None:
                gap = start - previous_end

                if gap >= PAUSE_SECONDS:
                    gaps.append(round(gap, 1))

            previous_end = end

    if not gaps:
        return 0, 0.0

    return len(gaps), max(gaps)


def _transcription_from(data: Any, *, model: str) -> Transcription:
    """The :class:`Transcription` in a provider body, or raise."""
    if not isinstance(data, Mapping):
        raise TranscriptionError(
            f"{model} returned a {type(data).__name__}, not a JSON object"
        )

    text = data.get("text")

    if not isinstance(text, str):
        raise TranscriptionError(f"{model} returned no transcription text")

    pauses, longest = _pauses(data.get("words"))
    duration = _number(data.get("duration"))
    returned = data.get("model")

    return Transcription(
        text=text.strip(),
        pauses=pauses,
        longest_pause=longest,
        duration=round(duration, 2) if duration and duration > 0 else 0.0,
        model=(
            returned.strip()
            if isinstance(returned, str) and returned.strip()
            else model
        ),
    )


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def transcribe_answer(audio: bytes, *, content_type: str = "") -> Transcription:
    """Turn one recorded answer into text.

    Args:
        audio: the recording exactly as the browser produced it.
        content_type: its ``Content-Type`` (``audio/webm;codecs=opus`` from
            ``MediaRecorder``), used to name the file the provider receives.

    Returns:
        The transcription, with the pauses between its words. ``text`` is empty
        when the recording held nothing, which is silence rather than an error.

    Raises:
        TranscriptionConfigError: no key, or a setting is unusable. Nothing
            was sent.
        TranscriptionError: the request failed, timed out, was rejected, or the
            body is not a transcription.
    """
    if not audio:
        raise TranscriptionError("the recording was empty")

    key = _api_key()

    if not key:
        raise TranscriptionConfigError(
            "no LLM API key: set INTERVIEW_API_KEY (or LLM_API_KEY / "
            "GROQ_API_KEY) in the environment, or copy .env.example to .env "
            "and fill it in. Nothing was sent."
        )

    model = _env_str("TRANSCRIBE_MODEL") or DEFAULT_TRANSCRIBE_MODEL
    base_url = _env_str("LLM_BASE_URL") or DEFAULT_TRANSCRIBE_BASE_URL
    timeout = _timeout()
    url = f"{base_url.rstrip('/')}/audio/transcriptions"
    body, boundary = _multipart(audio, content_type=content_type, model=model)

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Accept": "application/json",
        "User-Agent": _env_str("LLM_USER_AGENT") or DEFAULT_USER_AGENT,
    }

    request = urllib.request.Request(
        url, data=body, headers=headers, method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raise TranscriptionError(
            f"{url} returned HTTP {exc.code}: {_error_message(exc)}",
            status=exc.code,
        ) from exc
    except OSError as exc:  # URLError, timeouts and connection errors
        raise TranscriptionError(f"request to {url} failed: {exc}") from exc

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TranscriptionError(
            f"{url} returned a body that is not JSON: {exc}"
        ) from exc

    return _transcription_from(data, model=model)
