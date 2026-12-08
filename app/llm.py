"""The provider service the interview modules share.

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

import os
import threading

from rag.src.llm_service import LLMService

__all__ = [
    "INTERVIEW_KEY_VARIABLES",
    "get_interview_service",
    "interview_api_key",
    "is_configured",
]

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


def get_interview_service() -> LLMService:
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
    return _SERVICE
