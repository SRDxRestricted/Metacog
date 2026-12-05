"""Tests for :mod:`src.llm_service` (stage 8), with a mocked transport.

Every test injects a stand-in :class:`~src.llm_service.ChatTransport`, so no
test makes a real API call or spends a token. Only the ``UrllibTransport``
tests touch HTTP, and those mock ``urllib.request.urlopen``.
"""

from __future__ import annotations

import io
import os
import unittest
import urllib.error
from collections.abc import Mapping
from typing import Any
from unittest import mock

from src.llm_service import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_USER_AGENT,
    LLMConfigError,
    LLMRequestError,
    LLMResponseError,
    LLMService,
    UrllibTransport,
    get_default_service,
)

API_KEY = "test-key-not-a-real-secret"


def response(content: str = "a grounded answer") -> dict[str, Any]:
    """A chat-completions body with one assistant message."""
    return {
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}}
        ]
    }


class FakeTransport:
    """A :class:`ChatTransport` that records calls and replays a body."""

    def __init__(
        self,
        body: Any = None,
        *,
        fail_with: BaseException | None = None,
    ) -> None:
        self.body = response() if body is None else body
        self.fail_with = fail_with
        self.calls: list[
            tuple[str, dict[str, Any], dict[str, str], float]
        ] = []

    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        *,
        timeout: float,
    ) -> Any:
        self.calls.append((url, dict(payload), dict(headers), timeout))
        if self.fail_with is not None:
            raise self.fail_with
        return self.body


def service(**options: Any) -> tuple[LLMService, FakeTransport]:
    """A service with the test key and a fake transport."""
    transport = options.pop("transport", None) or FakeTransport(
        options.pop("body", None)
    )
    return LLMService(API_KEY, transport=transport, **options), transport


# --------------------------------------------------------------------------- #
# The request
# --------------------------------------------------------------------------- #
class LLMRequestTests(unittest.TestCase):
    def test_the_request_uses_the_openai_chat_format(self) -> None:
        llm, transport = service()

        llm.generate("be brief", "what is a corpus?")

        self.assertEqual(len(transport.calls), 1)
        url, payload, headers, timeout = transport.calls[0]
        self.assertEqual(url, f"{DEFAULT_LLM_BASE_URL}/chat/completions")
        self.assertEqual(payload["model"], DEFAULT_LLM_MODEL)
        self.assertEqual(
            payload["messages"],
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "what is a corpus?"},
            ],
        )
        self.assertEqual(payload["temperature"], DEFAULT_LLM_TEMPERATURE)
        self.assertEqual(payload["max_tokens"], DEFAULT_LLM_MAX_TOKENS)
        self.assertIs(payload["stream"], False)
        self.assertEqual(headers["Authorization"], f"Bearer {API_KEY}")
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(headers["User-Agent"], DEFAULT_USER_AGENT)
        self.assertEqual(timeout, DEFAULT_LLM_TIMEOUT)

    def test_the_defaults_are_the_documented_ones(self) -> None:
        llm, _ = service()

        self.assertEqual(llm.base_url, DEFAULT_LLM_BASE_URL)
        self.assertEqual(llm.model_name, DEFAULT_LLM_MODEL)
        self.assertEqual(llm.temperature, DEFAULT_LLM_TEMPERATURE)
        self.assertEqual(llm.max_tokens, DEFAULT_LLM_MAX_TOKENS)
        self.assertEqual(llm.timeout, DEFAULT_LLM_TIMEOUT)
        self.assertEqual(llm.model_name, "qwen/qwen3.8-27b")
        self.assertEqual(DEFAULT_LLM_MODEL, "qwen/qwen3.8-27b")

    def test_a_custom_base_url_gets_the_chat_suffix(self) -> None:
        llm, transport = service(base_url="https://example.test/v1/")

        llm.generate("s", "u")

        self.assertEqual(
            transport.calls[0][0], "https://example.test/v1/chat/completions"
        )

    def test_generation_parameters_are_configurable(self) -> None:
        llm, transport = service(temperature=0.3, max_tokens=128)

        llm.generate("s", "u")
        llm.generate("s", "u", temperature=0.9, max_tokens=64)

        self.assertEqual(transport.calls[0][1]["temperature"], 0.3)
        self.assertEqual(transport.calls[0][1]["max_tokens"], 128)
        self.assertEqual(transport.calls[1][1]["temperature"], 0.9)
        self.assertEqual(transport.calls[1][1]["max_tokens"], 64)

    def test_the_answer_is_stripped(self) -> None:
        llm, _ = service(body=response("  spaced answer\n"))

        self.assertEqual(llm.generate("s", "u"), "spaced answer")

    def test_the_payload_can_be_inspected_without_sending(self) -> None:
        llm, transport = service()

        payload = llm.build_payload("s", "u", temperature=0.1)

        self.assertEqual(payload["temperature"], 0.1)
        self.assertEqual(transport.calls, [])

    def test_prompts_are_validated_before_sending(self) -> None:
        llm, transport = service()

        for prompt in ("", "   "):
            with self.subTest(prompt=prompt):
                with self.assertRaises(ValueError):
                    llm.generate(prompt, "u")
                with self.assertRaises(ValueError):
                    llm.generate("s", prompt)
        with self.assertRaises(TypeError):
            llm.generate(None, "u")  # type: ignore[arg-type]

        self.assertEqual(transport.calls, [])


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
class LLMConfigurationTests(unittest.TestCase):
    def test_the_key_comes_from_the_environment(self) -> None:
        with mock.patch.dict(os.environ, {"LLM_API_KEY": API_KEY}):
            llm = LLMService(transport=FakeTransport())

        self.assertEqual(llm.api_key, API_KEY)

    def test_groq_api_key_is_accepted_as_a_fallback(self) -> None:
        with mock.patch.dict(
            os.environ, {"GROQ_API_KEY": API_KEY}, clear=False
        ):
            os.environ.pop("LLM_API_KEY", None)
            llm = LLMService(transport=FakeTransport())

        self.assertEqual(llm.api_key, API_KEY)

    def test_llm_api_key_wins_over_groq_api_key(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"LLM_API_KEY": API_KEY, "GROQ_API_KEY": "other"},
            clear=False,
        ):
            llm = LLMService(transport=FakeTransport())

        self.assertEqual(llm.api_key, API_KEY)

    def test_a_missing_key_is_a_config_error(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMConfigError) as caught:
                LLMService(transport=FakeTransport())

        self.assertIn("LLM_API_KEY", str(caught.exception))

    def test_a_blank_key_is_a_config_error(self) -> None:
        for key in ("", "   "):
            with self.subTest(key=key):
                with self.assertRaises(LLMConfigError):
                    LLMService(key, transport=FakeTransport())

    def test_the_user_agent_is_configurable(self) -> None:
        with mock.patch.dict(
            os.environ, {"LLM_USER_AGENT": "metacog-tests/2"}
        ):
            llm, transport = service()
            llm.generate("s", "u")

        self.assertEqual(transport.calls[0][2]["User-Agent"], "metacog-tests/2")

    def test_the_model_and_endpoint_come_from_the_environment(self) -> None:
        environment = {
            "LLM_API_KEY": API_KEY,
            "LLM_MODEL": "some/chat-model",
            "LLM_BASE_URL": "https://local.test/v1",
            "LLM_TEMPERATURE": "0.4",
            "LLM_MAX_TOKENS": "128",
            "LLM_TIMEOUT": "5",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            llm = LLMService(transport=FakeTransport())

        self.assertEqual(llm.model_name, "some/chat-model")
        self.assertEqual(llm.base_url, "https://local.test/v1")
        self.assertEqual(llm.temperature, 0.4)
        self.assertEqual(llm.max_tokens, 128)
        self.assertEqual(llm.timeout, 5.0)

    def test_a_non_numeric_environment_value_is_a_config_error(self) -> None:
        with mock.patch.dict(
            os.environ, {"LLM_TEMPERATURE": "warm"}, clear=False
        ):
            with self.assertRaises(LLMConfigError):
                LLMService(API_KEY, transport=FakeTransport())

    def test_the_settings_are_validated(self) -> None:
        for temperature in (-0.1, 2.5):
            with self.subTest(temperature=temperature):
                with self.assertRaises(ValueError):
                    LLMService(API_KEY, temperature=temperature)
        with self.assertRaises(TypeError):
            LLMService(API_KEY, temperature=True)
        for max_tokens in (0, -1, 10_000):
            with self.subTest(max_tokens=max_tokens):
                with self.assertRaises(ValueError):
                    LLMService(API_KEY, max_tokens=max_tokens)
        with self.assertRaises(TypeError):
            LLMService(API_KEY, max_tokens=True)
        for timeout in (0, -1):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    LLMService(API_KEY, timeout=timeout)

    def test_the_shared_default_service_needs_a_key(self) -> None:
        with mock.patch("src.llm_service._DEFAULT_SERVICE", None):
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(LLMConfigError):
                    get_default_service()


# --------------------------------------------------------------------------- #
# Responses and failures
# --------------------------------------------------------------------------- #
class LLMFailureTests(unittest.TestCase):
    def test_a_request_failure_is_propagated(self) -> None:
        failure = LLMRequestError("rate limited", status=429)
        llm, _ = service(transport=FakeTransport(fail_with=failure))

        with self.assertRaises(LLMRequestError) as caught:
            llm.generate("s", "u")

        self.assertIs(caught.exception, failure)
        self.assertEqual(caught.exception.status, 429)

    def test_an_unexpected_failure_is_wrapped_with_its_cause(self) -> None:
        failure = RuntimeError("connection reset")
        llm, _ = service(transport=FakeTransport(fail_with=failure))

        with self.assertRaises(LLMRequestError) as caught:
            llm.generate("s", "u")

        self.assertIs(caught.exception.__cause__, failure)
        self.assertIn("connection reset", str(caught.exception))

    def test_the_key_is_never_in_an_error_message(self) -> None:
        llm, _ = service(
            transport=FakeTransport(fail_with=RuntimeError("boom"))
        )

        with self.assertRaises(LLMRequestError) as caught:
            llm.generate("s", "u")

        self.assertNotIn(API_KEY, str(caught.exception))

    def test_a_truncated_answer_is_a_response_error(self) -> None:
        truncated = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": "A partial answer [Source: doc, Pa"},
                }
            ]
        }
        llm, _ = service(body=truncated)

        with self.assertRaises(LLMResponseError) as caught:
            llm.generate("s", "u")

        self.assertIn("max_tokens", str(caught.exception))

    def test_an_unusable_body_is_a_response_error(self) -> None:
        bodies = (
            "not an object",
            {},
            {"choices": []},
            {"choices": [{}]},
            {"choices": ["not a choice"]},
            {"choices": [{"message": {}}]},
            {"choices": [{"message": {"content": 3}}]},
            {"choices": [{"message": {"content": "   "}}]},
        )
        for body in bodies:
            with self.subTest(body=body):
                llm, _ = service(body=body)
                with self.assertRaises(LLMResponseError):
                    llm.generate("s", "u")


# --------------------------------------------------------------------------- #
# The standard-library transport
# --------------------------------------------------------------------------- #
class FakeHttpResponse:
    """A minimal stand-in for the object ``urlopen`` returns."""

    def __init__(self, body: bytes) -> None:
        self.body = body

    def read(self) -> bytes:
        return self.body

    def __enter__(self) -> "FakeHttpResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


class UrllibTransportTests(unittest.TestCase):
    def test_a_non_2xx_status_is_a_request_error(self) -> None:
        failure = urllib.error.HTTPError(
            "https://example.test/chat",
            401,
            "Unauthorized",
            {},  # type: ignore[arg-type]
            io.BytesIO(b'{"error": {"message": "invalid api key"}}'),
        )
        with mock.patch("urllib.request.urlopen", side_effect=failure):
            with self.assertRaises(LLMRequestError) as caught:
                UrllibTransport().post_json(
                    "https://example.test/chat", {}, {}, timeout=5
                )

        self.assertEqual(caught.exception.status, 401)
        self.assertIn("invalid api key", str(caught.exception))

    def test_a_connection_failure_is_a_request_error(self) -> None:
        failure = urllib.error.URLError("Name or service not known")
        with mock.patch("urllib.request.urlopen", side_effect=failure):
            with self.assertRaises(LLMRequestError):
                UrllibTransport().post_json(
                    "https://example.test/chat", {}, {}, timeout=5
                )

    def test_a_non_json_body_is_a_response_error(self) -> None:
        response = FakeHttpResponse(b"<html>oops</html>")
        with mock.patch("urllib.request.urlopen", return_value=response):
            with self.assertRaises(LLMResponseError):
                UrllibTransport().post_json(
                    "https://example.test/chat", {}, {}, timeout=5
                )

    def test_a_json_body_is_returned(self) -> None:
        response = FakeHttpResponse(b'{"choices": []}')
        with mock.patch("urllib.request.urlopen", return_value=response):
            body = UrllibTransport().post_json(
                "https://example.test/chat", {"model": "m"}, {}, timeout=5
            )

        self.assertEqual(body, {"choices": []})


if __name__ == "__main__":
    unittest.main()
