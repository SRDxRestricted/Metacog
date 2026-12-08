"""The provider service the interview modules share, and the fallback wrapper.

The interview and the RAG pipeline use the same provider client
(``rag.src.llm_service.LLMService``), so they can be pointed at the same key,
but they do not have to be. When ``INTERVIEW_API_KEY`` is set the interview
runs on that key -- its own spend and rate limit -- while the RAG pipeline
keeps ``LLM_API_KEY``. Unset, it falls back to ``LLM_API_KEY`` and then
``GROQ_API_KEY``, so one key still configures the whole application.

Nothing is hardcoded: the key is read from the environment at first use, the
same way stage 8 reads it.
"""

from __future__ import annotations

import logging
import os
import threading

from rag.src.llm_service import (
    LLMRequestError,
    LLMResponseError,
    LLMService,
    TextGenerator,
)

__all__ = [
    "INTERVIEW_KEY_VARIABLES",
    "FALLBACK_KEY_VARIABLES",
    "fallback_api_key",
    "get_interview_service",
    "interview_api_key",
    "is_configured",
    "with_fallback",
]

_LOGGER = logging.getLogger(__name__)

#: Keys the interview will use, the dedicated one first.
INTERVIEW_KEY_VARIABLES = ("INTERVIEW_API_KEY", "LLM_API_KEY", "GROQ_API_KEY")

_SERVICE: LLMService | None = None
_LOCK = threading.Lock()


def interview_api_key() -> str:
    """The first non-blank key among :data:`INTERVIEW_KEY_VARIABLES`."""
    for name in INTERVIEW_KEY_VARIABLES:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def is_configured() -> bool:
    """Whether a key is present, without constructing a service."""
    return bool(interview_api_key())


#: Keys a failed request is retried on, the second provider key first.
FALLBACK_KEY_VARIABLES = ("LLM_FALLBACK_API_KEY",)

_FALLBACK: LLMService | None = None
_FALLBACK_TRIED = False
_FALLBACK_LOCK = threading.Lock()


def fallback_api_key() -> str:
    """The first non-blank fallback key, or ``""`` when none is configured."""
    for name in FALLBACK_KEY_VARIABLES:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def _fallback_service() -> LLMService | None:
    """The fallback provider, built once on first use; ``None`` when unset."""
    global _FALLBACK, _FALLBACK_TRIED
    if not _FALLBACK_TRIED:
        with _FALLBACK_LOCK:
            if not _FALLBACK_TRIED:
                _FALLBACK_TRIED = True
                key = fallback_api_key()
                if key:
                    _FALLBACK = LLMService(api_key=key)
    return _FALLBACK


class _FallbackGenerator:
    """Try the configured provider first, then the fallback key.

    A provider that is rate limited, out of quota or unreachable raises
    :class:`~rag.src.llm_service.LLMRequestError` (or answers garbage, which is
    :class:`~rag.src.llm_service.LLMResponseError`). Either way the request is
    retried once on the fallback key, and only if that fails too does the error
    reach the caller. With no fallback key configured this is the primary
    service unchanged: nothing extra is sent, and no second call is made.
    """

    def __init__(self, primary: TextGenerator, fallback: TextGenerator) -> None:
        self._primary = primary
        self._fallback = fallback
        self.model_name = primary.model_name

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Return the answer, from the primary provider or the fallback."""
        try:
            return self._primary.generate(
                system_prompt,
                user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except (LLMRequestError, LLMResponseError) as exc:
            _LOGGER.warning(
                "primary provider failed (%s); retrying on the fallback key", exc
            )

        return self._fallback.generate(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )


def with_fallback(primary: TextGenerator) -> TextGenerator:
    """``primary``, or a generator that falls back to the second key.

    Returns ``primary`` itself when no fallback key is configured, so callers
    are unchanged on a host that has only one key.
    """
    fallback = _fallback_service()
    if fallback is None or fallback.api_key == getattr(primary, "api_key", None):
        return primary
    return _FallbackGenerator(primary, fallback)


def get_interview_service() -> TextGenerator:
    """The interview's process-wide service, created on first use.

    Raises:
        LLMConfigError: no key is configured, so the first call fails instead
            of the module import.
    """
    global _SERVICE
    if _SERVICE is None:
        with _LOCK:
            if _SERVICE is None:
                key = interview_api_key()
                # No explicit key lets LLMService read LLM_API_KEY/GROQ_API_KEY.
                _SERVICE = LLMService(api_key=key or None)
    return with_fallback(_SERVICE)
