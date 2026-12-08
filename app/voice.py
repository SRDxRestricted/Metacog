"""Reading the interview's questions aloud, through the provider's speech model.

The browser's own speech synthesis is the operating system's voice, which is
the robotic one on Windows; this module renders the question with Orpheus
(``canopylabs/orpheus-v1-english``) instead, so the interviewer sounds like a
person. The key stays on the server: the browser asks for the audio of one
line and gets a WAV back.

    question line  ──▶  POST /interview/speech  ──▶  audio/wav

Two limits shape the API. The speech model reads at most 200 characters per
request, so a longer question is read in pieces and the browser plays them in
order; and the same line in the same voice is rendered once and then served
from memory, because a question is played again whenever the candidate comes
back to it.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import urllib.error
import urllib.request

from pydantic import BaseModel, Field

from .llm import interview_api_key

__all__ = [
    "DEFAULT_VOICE",
    "MAX_SPEECH_CHARS",
    "SPEECH_MODEL",
    "VOICES",
    "SpeechConfigError",
    "SpeechError",
    "SpeechRequest",
    "speak",
]

#: The Orpheus model Groq hosts for English speech.
SPEECH_MODEL = "canopylabs/orpheus-v1-english"

#: The voices the model offers, by the id the API takes.
VOICES = {
    "troy": "Troy",
    "daniel": "Daniel",
    "austin": "Austin",
    "hannah": "Hannah",
    "diana": "Diana",
    "autumn": "Autumn",
}

#: Used when the caller names no voice, or names one the model does not have.
DEFAULT_VOICE = "troy"

#: The most characters one request may carry; the model truncates past this,
#: so a longer line is refused rather than read half-way.
MAX_SPEECH_CHARS = 200

_DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"

#: Sent as ``User-Agent``: Cloudflare fronts the default endpoint and rejects
#: the standard library's default agent with 403 / error 1010, so a request
#: without this header can never succeed. ``LLM_USER_AGENT`` overrides it.
DEFAULT_USER_AGENT = "metacog/1.0"

_REQUEST_TIMEOUT = 30

#: Rendered lines, newest last. A question is replayed whenever the candidate
#: steps back to it, so rendering it once is worth the few megabytes.
_CACHE_SIZE = 64
_CACHE: dict[str, bytes] = {}
_CACHE_LOCK = threading.Lock()


class SpeechRequest(BaseModel):
    """One line to read aloud, and the voice to read it in."""

    text: str = Field(..., description="The line to speak, at most 200 characters.")
    voice: str | None = Field(
        default=None, description="A voice id from ``VOICES``; the default when absent."
    )


class SpeechConfigError(RuntimeError):
    """No provider key is configured, so no audio can be rendered."""


class SpeechError(RuntimeError):
    """The provider refused the line, failed, or returned no audio."""


def _base_url() -> str:
    """The provider's OpenAI-compatible base URL, the same one stage 8 reads."""
    return (os.environ.get("LLM_BASE_URL") or _DEFAULT_BASE_URL).rstrip("/")


def _cache_key(voice: str, text: str) -> str:
    return hashlib.sha256(f"{voice}\0{text}".encode("utf-8")).hexdigest()


def _remember(key: str, audio: bytes) -> None:
    """Keep ``audio`` for the next request, dropping the oldest entry if full."""
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_SIZE:
            _CACHE.pop(next(iter(_CACHE)), None)
        _CACHE[key] = audio


def speak(text: str, voice: str | None = None) -> bytes:
    """Render one line of speech and return its WAV bytes.

    Args:
        text: the line to read, already trimmed by the caller; at most
            :data:`MAX_SPEECH_CHARS` characters.
        voice: a voice id from :data:`VOICES`; anything else uses
            :data:`DEFAULT_VOICE`.

    Returns:
        The WAV audio for that line.

    Raises:
        SpeechConfigError: no provider key is configured.
        SpeechError: the line is blank or too long, or the provider failed.
    """
    key = interview_api_key()
    if not key:
        raise SpeechConfigError(
            "No interview API key is configured, so the questions cannot be "
            "read aloud. Set INTERVIEW_API_KEY or LLM_API_KEY."
        )

    line = text.strip()
    if not line:
        raise SpeechError("There is nothing to read aloud.")
    if len(line) > MAX_SPEECH_CHARS:
        raise SpeechError(
            f"That line is {len(line)} characters and the speech model reads at "
            f"most {MAX_SPEECH_CHARS}. Send it in shorter pieces."
        )

    name = (voice or DEFAULT_VOICE).strip().lower()
    if name not in VOICES:
        name = DEFAULT_VOICE

    cached = _CACHE.get(_cache_key(name, line))
    if cached is not None:
        return cached

    payload = json.dumps(
        {
            "model": SPEECH_MODEL,
            "input": line,
            "voice": name,
            "response_format": "wav",
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        f"{_base_url()}/audio/speech",
        data=payload,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "audio/wav",
            "User-Agent": os.environ.get("LLM_USER_AGENT", "").strip()
            or DEFAULT_USER_AGENT,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=_REQUEST_TIMEOUT) as response:
            audio = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:300].decode("utf-8", errors="replace").strip()
        raise SpeechError(
            f"the speech model returned HTTP {exc.code}: {detail or exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise SpeechError(f"the speech model could not be reached: {exc.reason}") from exc

    if not audio:
        raise SpeechError("the speech model returned no audio")

    _remember(_cache_key(name, line), audio)
    return audio
