"""Tests for :mod:`src.answer_generator` (stage 8).

The ordering, prompt, citation and error tests are pure: they inject a
stand-in reranker and a scripted language model, so they neither load a model
nor call the API. The live test needs ``LLM_API_KEY`` (or ``GROQ_API_KEY``)
in the environment and is skipped without one.
"""

from __future__ import annotations

import os
import unittest
from collections.abc import Sequence

from src.answer_generator import (
    CITATION_PATTERN,
    AnswerSource,
    GeneratedAnswer,
    MissingCitationError,
    RAGAnswerGenerator,
)
from src.llm_service import (
    DEFAULT_LLM_TEMPERATURE,
    LLMRequestError,
    LLMResponseError,
)
from src.prompts import INSUFFICIENT_CONTEXT_ANSWER
from src.reranker import RerankedChunk
from src.retriever import MAX_TOP_K, RetrievedChunk


def make_hit(
    chunk_id: str = "doc:4:2",
    text: str | None = None,
    *,
    similarity: float = 0.0328,
    rerank_score: float = 5.0,
    candidate_rank: int = 1,
    rerank_rank: int = 1,
) -> RerankedChunk:
    """A stage-7 hit with the citation metadata encoded in ``chunk_id``."""
    document_id, page, _ = chunk_id.split(":")
    return RerankedChunk(
        chunk=RetrievedChunk(
            chunk_id=chunk_id,
            document_id=document_id,
            page_number=int(page),
            text=text if text is not None else f"text of {chunk_id}",
            similarity=similarity,
        ),
        rerank_score=rerank_score,
        rerank_rank=rerank_rank,
        candidate_rank=candidate_rank,
    )


def default_hits() -> list[RerankedChunk]:
    return [
        make_hit("doc:4:2", "Layer norm rescales the hidden vector.",
                 rerank_score=9.0, candidate_rank=3, rerank_rank=1),
        make_hit("doc:7:1", "RMSNorm skips the mean subtraction.",
                 rerank_score=4.0, candidate_rank=1, rerank_rank=2),
    ]


class FakeReranker:
    """A stage-7 reranker that returns prepared hits and records its calls."""

    def __init__(
        self,
        hits: Sequence[RerankedChunk],
        *,
        fail_with: BaseException | None = None,
    ) -> None:
        self.hits = list(hits)
        self.fail_with = fail_with
        self.calls: list[tuple[str, int | None, str | None, int | None]] = []

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
        candidate_k: int | None = None,
    ) -> list[RerankedChunk]:
        self.calls.append((query, top_k, document_id, candidate_k))
        if self.fail_with is not None:
            raise self.fail_with
        return self.hits if top_k is None else self.hits[:top_k]


class FakeLLM:
    """A scripted language model that records the prompts it was sent."""

    model_name = "fake/chat-model"

    def __init__(
        self,
        reply: str = "An answer [Source: doc, Page: 4].",
        *,
        fail_with: BaseException | None = None,
    ) -> None:
        self.reply = reply
        self.fail_with = fail_with
        self.calls: list[
            tuple[str, str, float | None, int | None]
        ] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append((system_prompt, user_prompt, temperature, max_tokens))
        if self.fail_with is not None:
            raise self.fail_with
        return self.reply


def build(
    hits: Sequence[RerankedChunk] | None = None,
    reply: str = "An answer [Source: doc, Page: 4].",
    **generator_options: object,
) -> tuple[RAGAnswerGenerator, FakeReranker, FakeLLM]:
    reranker = FakeReranker(default_hits() if hits is None else hits)
    llm = FakeLLM(reply)
    return (
        RAGAnswerGenerator(  # type: ignore[arg-type]
            reranker, llm, **generator_options
        ),
        reranker,
        llm,
    )


# --------------------------------------------------------------------------- #
# Response structure
# --------------------------------------------------------------------------- #
class AnswerStructureTests(unittest.TestCase):
    def test_a_result_is_a_generated_answer_with_every_field(self) -> None:
        generator, _, _ = build()

        result = generator.answer("how is layer norm computed?")

        self.assertIsInstance(result, GeneratedAnswer)
        self.assertEqual(result.question, "how is layer norm computed?")
        self.assertEqual(result.answer, "An answer [Source: doc, Page: 4].")
        self.assertTrue(result.answered_from_context)
        self.assertEqual(result.unverified_citations, ())
        self.assertEqual(result.model_name, "fake/chat-model")

    def test_the_sources_keep_the_reranked_order_and_scores(self) -> None:
        generator, _, _ = build()

        result = generator.answer("q")

        self.assertEqual(
            [(source.rank, source.chunk_id) for source in result.sources],
            [(1, "doc:4:2"), (2, "doc:7:1")],
        )
        top = result.sources[0]
        self.assertEqual(top.document_id, "doc")
        self.assertEqual(top.page_number, 4)
        self.assertAlmostEqual(top.retrieval_score, 0.0328)
        self.assertAlmostEqual(top.rerank_score, 9.0)
        self.assertAlmostEqual(result.retrieval_score or 0.0, 0.0328)
        self.assertAlmostEqual(result.rerank_score or 0.0, 9.0)

    def test_a_source_is_an_answer_source(self) -> None:
        generator, _, _ = build()

        result = generator.answer("q")

        self.assertIsInstance(result.sources[0], AnswerSource)

    def test_the_cited_source_is_marked(self) -> None:
        generator, _, _ = build(
            reply="It rescales the vector [Source: doc, Page: 4]."
        )

        result = generator.answer("q")

        self.assertTrue(result.sources[0].cited)
        self.assertFalse(result.sources[1].cited)

    def test_every_chunk_of_a_cited_page_is_marked(self) -> None:
        generator, _, _ = build(
            [make_hit("doc:4:1"), make_hit("doc:4:2")],
            reply="Both [Source: doc, Page: 4].",
        )

        result = generator.answer("q")

        self.assertEqual([source.cited for source in result.sources], [True, True])

    def test_empty_retrieval_is_the_refusal_without_a_model_call(self) -> None:
        generator, _, llm = build([])

        result = generator.answer("q")

        self.assertEqual(result.answer, INSUFFICIENT_CONTEXT_ANSWER)
        self.assertEqual(result.sources, ())
        self.assertFalse(result.answered_from_context)
        self.assertIsNone(result.retrieval_score)
        self.assertIsNone(result.rerank_score)
        self.assertEqual(llm.calls, [])


# --------------------------------------------------------------------------- #
# Retrieval and prompts
# --------------------------------------------------------------------------- #
class AnswerPromptTests(unittest.TestCase):
    def test_stage_seven_is_asked_with_the_top_k_and_document_scope(self) -> None:
        generator, reranker, _ = build()

        generator.answer("q", document_id="doc", top_k=1, candidate_k=30)

        self.assertEqual(reranker.calls, [("q", 1, "doc", 30)])

    def test_the_default_candidate_count_is_twenty(self) -> None:
        generator, reranker, _ = build()

        generator.answer("q")

        self.assertEqual(reranker.calls, [("q", 5, None, 20)])
        self.assertEqual(generator.default_top_k, 5)
        self.assertEqual(generator.default_candidate_k, 20)

    def test_only_the_top_k_chunks_reach_the_prompt(self) -> None:
        generator, _, llm = build()

        result = generator.answer("q", top_k=1)

        self.assertEqual(len(result.sources), 1)
        user_prompt = llm.calls[0][1]
        self.assertIn("Layer norm rescales the hidden vector.", user_prompt)
        self.assertNotIn("RMSNorm skips the mean subtraction.", user_prompt)

    def test_the_prompt_carries_the_labels_texts_and_question(self) -> None:
        generator, _, llm = build()

        generator.answer("how is layer norm computed?")

        system_prompt, user_prompt, _, _ = llm.calls[0]
        self.assertIn("[Source: <document_id>, Page: <page_number>]", system_prompt)
        self.assertIn(INSUFFICIENT_CONTEXT_ANSWER, system_prompt)
        self.assertIn("(1) [Source: doc, Page: 4]", user_prompt)
        self.assertIn("(2) [Source: doc, Page: 7]", user_prompt)
        self.assertIn("Layer norm rescales the hidden vector.", user_prompt)
        self.assertIn("RMSNorm skips the mean subtraction.", user_prompt)
        self.assertIn("QUESTION: how is layer norm computed?", user_prompt)

    def test_the_generation_parameters_are_passed_on(self) -> None:
        generator, _, llm = build(temperature=0.2, max_tokens=256)

        generator.answer("q")

        self.assertEqual(llm.calls[0][2:], (0.2, 256))

    def test_the_parameters_default_to_the_services_own(self) -> None:
        generator, _, llm = build()

        generator.answer("q")

        self.assertEqual(llm.calls[0][2:], (None, None))


# --------------------------------------------------------------------------- #
# Citations
# --------------------------------------------------------------------------- #
class AnswerCitationTests(unittest.TestCase):
    def test_a_citation_of_a_supplied_source_is_kept(self) -> None:
        generator, _, _ = build(
            reply="It rescales [Source: doc, Page: 4] and skips [Source: doc, Page: 7]."
        )

        result = generator.answer("q")

        self.assertIn("[Source: doc, Page: 4]", result.answer)
        self.assertIn("[Source: doc, Page: 7]", result.answer)
        self.assertEqual(result.unverified_citations, ())

    def test_a_citation_of_an_unsupplied_source_is_removed(self) -> None:
        generator, _, _ = build(
            reply="It rescales [Source: doc, Page: 4] and [Source: ghost, Page: 9]."
        )

        result = generator.answer("q")

        self.assertIn("[Source: doc, Page: 4]", result.answer)
        self.assertNotIn("ghost", result.answer)
        self.assertEqual(
            result.unverified_citations, ("[Source: ghost, Page: 9]",)
        )

    def test_a_supplied_document_with_an_unsupplied_page_is_removed(self) -> None:
        generator, _, _ = build(
            reply="It rescales [Source: doc, Page: 4] [Source: doc, Page: 99]."
        )

        result = generator.answer("q")

        self.assertNotIn("Page: 99", result.answer)
        self.assertEqual(
            result.unverified_citations, ("[Source: doc, Page: 99]",)
        )

    def test_an_answer_without_any_citation_is_rejected(self) -> None:
        generator, _, _ = build(reply="Layer norm rescales the vector.")

        with self.assertRaises(MissingCitationError):
            generator.answer("q")

    def test_an_answer_of_only_unverified_citations_is_rejected(self) -> None:
        generator, _, _ = build(reply="[Source: ghost, Page: 9]")

        with self.assertRaises(LLMResponseError):
            generator.answer("q")

    def test_the_refusal_is_not_required_to_cite(self) -> None:
        generator, _, _ = build(reply=INSUFFICIENT_CONTEXT_ANSWER)

        result = generator.answer("q")

        self.assertEqual(result.answer, INSUFFICIENT_CONTEXT_ANSWER)
        self.assertFalse(result.answered_from_context)
        self.assertEqual([source.cited for source in result.sources], [False, False])

    def test_the_pattern_matches_the_documented_format(self) -> None:
        match = CITATION_PATTERN.search("see [Source: handbook, Page: 12].")

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.group("document"), "handbook")
        self.assertEqual(match.group("page"), "12")


# --------------------------------------------------------------------------- #
# Validation and errors
# --------------------------------------------------------------------------- #
class AnswerErrorTests(unittest.TestCase):
    def test_a_blank_or_mistyped_question_is_rejected(self) -> None:
        generator, reranker, llm = build()

        for question in ("", "   "):
            with self.subTest(question=question):
                with self.assertRaises(ValueError):
                    generator.answer(question)
        with self.assertRaises(TypeError):
            generator.answer(None)  # type: ignore[arg-type]

        self.assertEqual(reranker.calls, [])
        self.assertEqual(llm.calls, [])

    def test_the_counts_are_validated(self) -> None:
        generator, reranker, _ = build()

        for top_k in (0, -1, MAX_TOP_K + 1):
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    generator.answer("q", top_k=top_k)
        for candidate_k in (0, -1, MAX_TOP_K + 1):
            with self.subTest(candidate_k=candidate_k):
                with self.assertRaises(ValueError):
                    generator.answer("q", candidate_k=candidate_k)
        with self.assertRaises(TypeError):
            generator.answer("q", top_k=True)

        self.assertEqual(reranker.calls, [])

    def test_an_api_failure_is_propagated(self) -> None:
        generator, _, _ = build()
        generator.llm = FakeLLM(  # type: ignore[assignment]
            fail_with=LLMRequestError("timeout", status=504)
        )

        with self.assertRaises(LLMRequestError) as caught:
            generator.answer("q")

        self.assertEqual(caught.exception.status, 504)

    def test_a_malformed_response_is_propagated(self) -> None:
        generator, _, _ = build()
        generator.llm = FakeLLM(  # type: ignore[assignment]
            fail_with=LLMResponseError("no choices")
        )

        with self.assertRaises(LLMResponseError):
            generator.answer("q")

    def test_a_retrieval_failure_is_propagated(self) -> None:
        reranker = FakeReranker([], fail_with=RuntimeError("database down"))
        generator = RAGAnswerGenerator(reranker, FakeLLM())  # type: ignore[arg-type]

        with self.assertRaises(RuntimeError):
            generator.answer("q")


# --------------------------------------------------------------------------- #
# The configured API, for real
# --------------------------------------------------------------------------- #
def _api_key() -> str:
    return (
        os.environ.get("LLM_API_KEY", "").strip()
        or os.environ.get("GROQ_API_KEY", "").strip()
    )


@unittest.skipUnless(
    _api_key(),
    "set LLM_API_KEY (or GROQ_API_KEY) to run the live answer-generation test",
)
class LiveAnswerTests(unittest.TestCase):
    """One real completion: retrieval is faked, the language model is not."""

    def test_the_configured_api_answers_from_the_supplied_sources(self) -> None:
        hits = [
            make_hit(
                "doc:2:3",
                "A KV cache stores the key and value vectors of earlier "
                "tokens so that inference does not recompute them.",
                rerank_score=8.0,
            ),
            make_hit(
                "doc:5:1",
                "A KV cache grows with the sequence length and consumes "
                "memory proportional to the context window.",
                rerank_score=5.0,
            ),
        ]
        generator = RAGAnswerGenerator(FakeReranker(hits))  # type: ignore[arg-type]

        result = generator.answer("What does a KV cache store?")

        self.assertTrue(result.answer.strip())
        self.assertEqual(len(result.sources), 2)
        supplied = {
            (source.document_id, source.page_number) for source in result.sources
        }
        for match in CITATION_PATTERN.finditer(result.answer):
            with self.subTest(citation=match.group(0)):
                self.assertIn(
                    (match.group("document").strip(), int(match.group("page"))),
                    supplied,
                )
        if result.answered_from_context:
            self.assertTrue(any(source.cited for source in result.sources))
        else:
            self.assertEqual(result.answer, INSUFFICIENT_CONTEXT_ANSWER)

    def test_the_live_answer_is_reproducible(self) -> None:
        generator = RAGAnswerGenerator(FakeReranker(default_hits()))  # type: ignore[arg-type]

        first = generator.answer("How does RMSNorm differ from layer norm?")
        second = generator.answer("How does RMSNorm differ from layer norm?")

        self.assertEqual(first.answer, second.answer)


if __name__ == "__main__":
    unittest.main()
