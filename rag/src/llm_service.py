"""LLM chat completions — stage 8 of the Metacog RAG pipeline.

Turns one system prompt and one user prompt into the assistant's text through
one OpenAI-compatible chat-completions endpoint. It reads no chunks, builds no
prompt and parses no citation: those live in ``src/prompts.py`` and
``src/answer_generator.py``, so this module stays a reusable completion
client for any later feature that needs one::

    system + user prompt
              │
              ▼
    POST {base_url}/chat/completions     -- api.groq.com by default
         {"model": ..., "messages": [...], "temperature": ..., "max_tokens": ...}
              │
              ▼
    choices[0].message.content           -- the assistant's answer

Design notes
------------
* **Credentials come from the environment only.** ``LLM_API_KEY`` is read at
  construction time (``GROQ_API_KEY`` is accepted as a fallback), never
  defaulted and never written to source, so a checkout holds no secret. Model,
  endpoint, temperature, token budget and timeout come from ``LLM_MODEL``,
  ``LLM_BASE_URL``, ``LLM_TEMPERATURE``, ``LLM_MAX_TOKENS`` and
  ``LLM_TIMEOUT``, each overridable per instance and per call. ``.env`` is
  loaded if present, without overriding real environment variables, matching
  :mod:`src.database`.
* **An explicit ``User-Agent`` is required.** The default endpoint sits
  behind Cloudflare, which answers the standard library's default agent with
  ``403`` (error 1010), so every request sends :data:`DEFAULT_USER_AGENT`
  (overridable with ``LLM_USER_AGENT``).
* **The wire format is OpenAI's, so the provider is a setting.** The payload
  and the response shape are the OpenAI chat-completions ones, which Groq,
  together with most hosted and local gateways, speaks. Swapping providers is
  therefore ``LLM_BASE_URL`` + ``LLM_MODEL`` (and the matching key), not a
  new client; :class:`ChatTransport` is the seam for a provider whose wire
  format differs.
* **No new dependency.** The request is one JSON POST, so the standard
  library's ``urllib`` is enough; the project's dependency set is unchanged.
* **The transport is injectable.** :class:`UrllibTransport` does the HTTP
  call and :class:`ChatTransport` is the protocol behind it, so unit tests
  supply a stand-in and never touch the network or spend tokens.
* **Failures are typed and never invented answers.** Missing or blank
  credentials raise :class:`LLMConfigError` (a ``RuntimeError``) before any
  request; a network failure, timeout or non-2xx status raises
  :class:`LLMRequestError`; a body that is not JSON, has no
  ``choices[0].message.content``, or has blank content raises
  :class:`LLMResponseError`. Both keep the original exception as
  ``__cause__`` and never include the key. There is no canned answer: a
  caller must decide what to do.
* **The model is loaded once per configuration.** The default service is
  cached at module level behind a lock, like
  :func:`~src.embedding_service.get_default_service` and
  :func:`~src.reranker.get_default_scorer`.

Example
-------
>>> from src.llm_service import LLMService
>>> llm = LLMService()                      # LLM_API_KEY from .env / env
>>> llm.generate("Answer in one sentence.", "What is a KV cache?")
'A KV cache stores the key and value vectors of earlier tokens so that
 inference does not recompute them.'

>>> llm.generate("Answer in one sentence.", "What is a KV cache?",
...              temperature=0.2, max_tokens=128)
"""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any, Protocol

from dotenv import load_dotenv

__all__ = [
    "DEFAULT_LLM_BASE_URL",
    "DEFAULT_LLM_MAX_TOKENS",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_LLM_TEMPERATURE",
    "DEFAULT_LLM_TIMEOUT",
    "DEFAULT_USER_AGENT",
    "ChatTransport",
    "LLMConfigError",
    "LLMRequestError",
    "LLMResponseError",
    "LLMService",
    "TextGenerator",
    "UrllibTransport",
    "get_default_service",
]

#: Settings live in .env / the real environment; real environment wins.
load_dotenv()

#: OpenAI-compatible endpoints this client speaks; Groq is the default one.
DEFAULT_LLM_BASE_URL = "https://api.groq.com/openai/v1"

#: Instruction model, overridable with ``LLM_MODEL``. Measured on the stage-8
#: prompts: it cites correctly and does not spend the token budget on
#: reasoning. The Groq catalogue retires model ids, so this is one that exists
#: today; ``openai/gpt-oss-*`` are reasoning models and need
#: ``reasoning_effort=low`` (or a larger ``LLM_MAX_TOKENS``) to return text.
DEFAULT_LLM_MODEL = "qwen/qwen3.8-27b"

#: Deterministic by default: an answer should not change between two runs.
DEFAULT_LLM_TEMPERATURE = 0.0

#: Answer length budget per completion, overridable with ``LLM_MAX_TOKENS``.
DEFAULT_LLM_MAX_TOKENS = 512

#: Seconds before a hung request is abandoned, ``LLM_TIMEOUT``.
DEFAULT_LLM_TIMEOUT = 30.0

#: Environment variables holding the key, first non-blank one wins.
API_KEY_VARIABLES = ("LLM_API_KEY", "GROQ_API_KEY")

#: Accepted temperature range (OpenAI-compatible sampling range).
MAX_TEMPERATURE = 2.0

#: Upper bound on ``max_tokens``; a typo should not ask for a huge completion.
MAX_MAX_TOKENS = 8192

#: Sent as ``User-Agent``. Cloudflare fronts the default endpoint and rejects
#: the standard library's default agent with ``403`` / error 1010, so a request
#:   without this header can never succeed. ``LLM_USER_AGENT`` overrides it.
DEFAULT_USER_AGENT = "metacog/1.0"


class LLMConfigError(RuntimeError):
    """A missing or blank credential: nothing was sent, nothing was spent."""


class LLMRequestError(RuntimeError):
    """The request failed: network error, timeout, or a non-2xx response.

    The original exception stays available as ``__cause__`` and
    :attr:`status` carries the HTTP status when there was one. The API key is
    never part of the message.
    """

    def __init__(self, message: str, *, status: int | None = None) -> None:
        self.status = status
        super().__init__(message)


class LLMResponseError(RuntimeError):
    """The response arrived but is not a usable chat completion.

    A body that is not JSON, has no ``choices[0].message.content``, or has
    blank content is an error, never an empty answer that looks real.
    """


class ChatTransport(Protocol):
    """The one thing the service needs from an HTTP client.

    :class:`UrllibTransport` satisfies it with the standard library; unit
    tests inject a stand-in, so no test calls the real API.
    """

    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        *,
        timeout: float,
    ) -> Any:
        """POST ``payload`` as JSON and return the decoded JSON response."""
        ...


class TextGenerator(Protocol):
    """What answer generation needs from a language model.

    :class:`LLMService` satisfies it; tests use a scripted stand-in, so
    stage 8's generation code never requires a real provider.
    """

    model_name: str

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Return the assistant's text for one system/user exchange."""
        ...


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def _check_temperature(temperature: float) -> float:
    """Return ``temperature`` as a float in ``0..2``, or raise."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError(
            f"temperature must be a number, got {type(temperature).__name__}"
        )
    value = float(temperature)
    if not 0.0 <= value <= MAX_TEMPERATURE:
        raise ValueError(
            f"temperature must be in 0..{MAX_TEMPERATURE:g}, got {value}"
        )
    return value


def _check_max_tokens(max_tokens: int) -> int:
    """Return ``max_tokens`` in ``1..MAX_MAX_TOKENS``, or raise."""
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
        raise TypeError(
            f"max_tokens must be an int, got {type(max_tokens).__name__}"
        )
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    if max_tokens > MAX_MAX_TOKENS:
        raise ValueError(
            f"max_tokens must be <= {MAX_MAX_TOKENS}, got {max_tokens}"
        )
    return max_tokens


def _check_timeout(timeout: float) -> float:
    """Return ``timeout`` as a positive number of seconds, or raise."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError(f"timeout must be a number, got {type(timeout).__name__}")
    value = float(timeout)
    if value <= 0.0:
        raise ValueError(f"timeout must be > 0 seconds, got {value}")
    return value


def _env_str(name: str) -> str:
    """``name`` from the environment, stripped; ``""`` when unset."""
    return os.environ.get(name, "").strip()


def _env_float(name: str, default: float) -> float:
    """``name`` as a float, or ``default`` when unset."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise LLMConfigError(f"{name} must be a number, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    """``name`` as an int, or ``default`` when unset."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise LLMConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _first_env(names: tuple[str, ...]) -> str:
    """The first non-blank value among ``names``; ``""`` when none is set."""
    for name in names:
        value = _env_str(name)
        if value:
            return value
    return ""


# --------------------------------------------------------------------------- #
# The HTTP transport
# --------------------------------------------------------------------------- #
class UrllibTransport:
    """The standard library's ``urlopen`` behind :class:`ChatTransport`."""

    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        *,
        timeout: float,
    ) -> Any:
        """POST ``payload`` and decode the JSON body.

        Raises:
            LLMRequestError: the request failed or returned a non-2xx status;
                ``status`` carries the code and the API's message is included.
            LLMResponseError: the body is not UTF-8 JSON.
        """
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url, data=body, headers=dict(headers), method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raise LLMRequestError(
                f"{url} returned HTTP {exc.code}: {_error_message(exc)}",
                status=exc.code,
            ) from exc
        except OSError as exc:  # URLError, timeouts and connection errors
            raise LLMRequestError(f"request to {url} failed: {exc}") from exc

        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMResponseError(
                f"{url} returned a body that is not JSON: {exc}"
            ) from exc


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
# The service
# --------------------------------------------------------------------------- #
class LLMService:
    """One OpenAI-compatible chat-completions endpoint, as a text generator."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        user_agent: str | None = None,
        transport: ChatTransport | None = None,
    ) -> None:
        """Resolve credentials and generation parameters.

        Args:
            api_key: the provider key; defaults to ``LLM_API_KEY``, then
                ``GROQ_API_KEY``. Nothing is ever hardcoded.
            model: chat model; defaults to ``LLM_MODEL``, then
                :data:`DEFAULT_LLM_MODEL`.
            base_url: OpenAI-compatible endpoint; defaults to ``LLM_BASE_URL``,
                then :data:`DEFAULT_LLM_BASE_URL`.
            temperature: sampling temperature; defaults to ``LLM_TEMPERATURE``,
                then :data:`DEFAULT_LLM_TEMPERATURE`.
            max_tokens: answer length budget; defaults to ``LLM_MAX_TOKENS``,
                then :data:`DEFAULT_LLM_MAX_TOKENS`.
            timeout: seconds per request; defaults to ``LLM_TIMEOUT``, then
                :data:`DEFAULT_LLM_TIMEOUT`.
            transport: the HTTP client; defaults to :class:`UrllibTransport`.
            user_agent: sent as ``User-Agent``; defaults to
                ``LLM_USER_AGENT``, then :data:`DEFAULT_USER_AGENT`
                (Cloudflare rejects the standard library's default agent).

        Raises:
            LLMConfigError: no key is configured, or a setting is not a
                number.
            TypeError: a setting has the wrong type.
            ValueError: a setting is outside its range.
        """
        key = (
            api_key if api_key is not None else _first_env(API_KEY_VARIABLES)
        ).strip()
        if not key:
            raise LLMConfigError(
                "no LLM API key: set LLM_API_KEY (or GROQ_API_KEY) in the "
                "environment, or copy .env.example to .env and fill it in. "
                "Nothing was sent."
            )

        self.api_key = key
        self.model_name = (
            model if model is not None else _env_str("LLM_MODEL")
        ).strip() or DEFAULT_LLM_MODEL
        self.base_url = (
            base_url if base_url is not None else _env_str("LLM_BASE_URL")
        ).strip() or DEFAULT_LLM_BASE_URL
        self.temperature = _check_temperature(
            temperature
            if temperature is not None
            else _env_float("LLM_TEMPERATURE", DEFAULT_LLM_TEMPERATURE)
        )
        self.max_tokens = _check_max_tokens(
            max_tokens
            if max_tokens is not None
            else _env_int("LLM_MAX_TOKENS", DEFAULT_LLM_MAX_TOKENS)
        )
        self.timeout = _check_timeout(
            timeout
            if timeout is not None
            else _env_float("LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT)
        )
        self.user_agent = (
            user_agent
            if user_agent is not None
            else _env_str("LLM_USER_AGENT") or DEFAULT_USER_AGENT
        ).strip() or DEFAULT_USER_AGENT
        self.transport = transport or UrllibTransport()

    # -- public API ---------------------------------------------------------- #
    @property
    def url(self) -> str:
        """The chat-completions URL this service posts to."""
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def build_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """The JSON body for one exchange (validated, never sent here)."""
        _check_prompt(system_prompt, "system_prompt")
        _check_prompt(user_prompt, "user_prompt")
        return {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": (
                self.temperature
                if temperature is None
                else _check_temperature(temperature)
            ),
            "max_tokens": (
                self.max_tokens
                if max_tokens is None
                else _check_max_tokens(max_tokens)
            ),
            "stream": False,
        }

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Return the assistant's text for one system/user exchange.

        Args:
            system_prompt: the instructions (grounding, citation format).
            user_prompt: the question and its context.
            temperature: override :attr:`temperature` for this call.
            max_tokens: override :attr:`max_tokens` for this call.

        Returns:
            The assistant's message content, stripped and non-blank.

        Raises:
            TypeError: a prompt or setting has the wrong type.
            ValueError: a prompt is blank or a setting is out of range.
            LLMRequestError: the request failed, timed out or was rejected.
            LLMResponseError: the response is not a usable completion.
        """
        payload = self.build_payload(
            system_prompt, user_prompt,
            temperature=temperature, max_tokens=max_tokens,
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            # Cloudflare rejects the standard library's default agent.
            "User-Agent": self.user_agent,
        }

        try:
            data = self.transport.post_json(
                self.url, payload, headers, timeout=self.timeout
            )
        except (LLMRequestError, LLMResponseError):
            raise
        except Exception as exc:  # noqa: BLE001 - wrapped, never swallowed
            raise LLMRequestError(
                f"{self.base_url}: the chat-completions request failed: {exc}"
            ) from exc

        return _content_from(data, model_name=self.model_name)


def _check_prompt(prompt: str, name: str) -> None:
    """Reject a non-string or blank prompt before anything is sent."""
    if not isinstance(prompt, str):
        raise TypeError(f"{name} must be a str, got {type(prompt).__name__}")
    if not prompt.strip():
        raise ValueError(f"{name} is blank; nothing to send")


def _content_from(data: Any, *, model_name: str) -> str:
    """The assistant's text from a chat-completions body, or raise.

    A body that is not an object, has no ``choices[0].message.content``, has
    blank content, or reports ``finish_reason == "length"`` raises
    :class:`LLMResponseError`; it never turns into an empty or half-finished
    answer that a caller could mistake for a real one. Truncation is an error
    because a cut-off answer can lose the citation that made it checkable —
    raise ``LLM_MAX_TOKENS`` instead.
    """
    if not isinstance(data, Mapping):
        raise LLMResponseError(
            f"{model_name} returned a {type(data).__name__}, not a JSON object"
        )
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMResponseError(f"{model_name} returned no choices")
    first = choices[0]
    if not isinstance(first, Mapping):
        raise LLMResponseError(
            f"{model_name} returned a {type(first).__name__} as its first choice"
        )
    if first.get("finish_reason") == "length":
        raise LLMResponseError(
            f"{model_name} hit the max_tokens limit before finishing its "
            f"answer; raise LLM_MAX_TOKENS"
        )
    message = first.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, str):
        raise LLMResponseError(
            f"{model_name} returned no choices[0].message.content"
        )
    if not content.strip():
        raise LLMResponseError(f"{model_name} returned an empty answer")
    return content.strip()


# --------------------------------------------------------------------------- #
# Shared default service
# --------------------------------------------------------------------------- #
_DEFAULT_SERVICE: LLMService | None = None
_DEFAULT_SERVICE_LOCK = threading.Lock()


def get_default_service() -> LLMService:
    """The process-wide default service, created on first use.

    Raises:
        LLMConfigError: no key is configured, so the first call fails
            instead of the module import.
    """
    global _DEFAULT_SERVICE
    if _DEFAULT_SERVICE is None:
        with _DEFAULT_SERVICE_LOCK:
            if _DEFAULT_SERVICE is None:
                _DEFAULT_SERVICE = LLMService()
    return _DEFAULT_SERVICE
