"""Tests for :mod:`src.rag_eval` (stage 9) and the shipped answer dataset.

The dataset, metric, scoring, reporting and runner tests are pure: they script
the pipeline's answers, so they neither load a model nor call the API. The
shipped dataset is checked against the real corpus when ``data/sample.pdf`` is
present, and one optional live test runs a single real completion when
``LLM_API_KEY`` (or ``GROQ_API_KEY``) is set.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from src.answer_generator import AnswerSource, GeneratedAnswer
from src.chunking import ChunkingConfig, TextChunker
from src.pdf_extractor import extract_pdf
from src.rag_eval import (
    FAILURE_TAGS,
    AnswerRun,
    GenerationDataset,
    GenerationQuery,
    PipelineAnswerRunner,
    as_retrieval_dataset,
    content_tokens,
    evaluate_answers,
    format_report,
    load_generation_dataset,
    score_query,
    split_claims,
    split_sentences,
    support_ratio,
    tokenize,
)
from src.reranker import RerankedChunk
from src.retrieval_eval import DatasetError
from src.retriever import MAX_TOP_K, RetrievedChunk

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "eval" / "generation_queries.json"
CORPUS_PATH = REPO_ROOT / "data" / "sample.pdf"

FAKE_SHA = "0" * 64
CORPUS = {
    "path": "data/sample.pdf",
    "document_id": "doc",
    "sha256": FAKE_SHA,
    "chunk_size": 500,
    "overlap": 100,
    "chunk_count": 3,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_query(
    query_id: str = "g01",
    question: str = "what is a cache?",
    answerability: str = "answerable",
    supporting: tuple[str, ...] = ("doc:1:1",),
    key_points: tuple[str, ...] = ("cache",),
    focus: tuple[str, ...] = ("cache",),
    expected: str = "a cache stores things",
    missing_part: str = "",
) -> dict[str, object]:
    return {
        "id": query_id,
        "question": question,
        "answerability": answerability,
        "expected_answer": expected,
        "supporting_chunk_ids": list(supporting),
        "key_points": list(key_points),
        "focus_terms": list(focus),
        "evidence": "the chunk says so",
        "missing_part": missing_part,
    }


def dataset_payload(queries: list[dict[str, object]] | None = None) -> dict[str, object]:
    if queries is None:
        queries = [
            make_query(),
            make_query(
                "p01",
                answerability="partially_answerable",
                question="what is a cache and how big is it?",
                supporting=("doc:1:2",),
                key_points=("residual",),
                focus=("residual",),
                missing_part="the size",
            ),
            make_query(
                "u01",
                answerability="unanswerable",
                question="who won the world cup?",
                supporting=(),
                key_points=(),
                focus=("world cup",),
                expected="",
            ),
        ]
    return {
        "version": 1,
        "name": "test",
        "description": "test dataset",
        "corpus": CORPUS,
        "queries": queries,
    }


def make_dataset(queries: list[dict[str, object]] | None = None) -> GenerationDataset:
    return GenerationDataset.model_validate(dataset_payload(queries))


def make_hit(chunk_id: str, text: str) -> RerankedChunk:
    document_id, page, _ = chunk_id.split(":")
    return RerankedChunk(
        chunk=RetrievedChunk(
            chunk_id=chunk_id,
            document_id=document_id,
            page_number=int(page),
            text=text,
            similarity=0.03,
        ),
        rerank_score=1.0,
        rerank_rank=1,
        candidate_rank=1,
    )


def make_answer(
    text: str,
    hits: list[RerankedChunk],
    *,
    cited_pages: tuple[tuple[str, int], ...] = (),
    answered: bool = True,
) -> GeneratedAnswer:
    return GeneratedAnswer(
        question="q",
        answer=text,
        sources=tuple(
            AnswerSource(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                page_number=hit.page_number,
                retrieval_score=hit.hybrid_score,
                rerank_score=hit.rerank_score,
                rank=rank,
                cited=(hit.document_id, hit.page_number) in cited_pages,
            )
            for rank, hit in enumerate(hits, start=1)
        ),
        answered_from_context=answered,
        model_name="fake/model",
    )


def make_run(
    answer: GeneratedAnswer | None,
    hits: list[RerankedChunk],
    *,
    error: str | None = None,
) -> AnswerRun:
    return AnswerRun(
        answer=answer,
        hits=tuple(hits),
        retrieval_seconds=0.01,
        rerank_seconds=0.02,
        generation_seconds=0.03,
        total_seconds=0.06,
        error=error,
    )


CONTEXT = make_hit(
    "doc:1:1",
    "The KV cache stores the key and value vectors in memory instead of "
    "recomputing them for each new token during inference.",
)
OTHER_PAGE = make_hit("doc:2:1", "Tomato soup is made by simmering tomatoes.")
SUPPORTED_ANSWER = (
    "The KV cache stores the key and value vectors in memory instead of "
    "recomputing them for each new token [Source: doc, Page: 1]."
)


# --------------------------------------------------------------------------- #
# Text analysis
# --------------------------------------------------------------------------- #
class TokenizeTests(unittest.TestCase):
    def test_lowercase_and_punctuation_are_dropped(self) -> None:
        self.assertEqual(tokenize("KV Cache, 512 tokens!"), [
            "kv", "cache", "512", "token",
        ])

    def test_inflections_compare_equal(self) -> None:
        self.assertEqual(tokenize("recomputing"), tokenize("recomputed"))
        self.assertEqual(tokenize("normalizing"), tokenize("normalized"))
        self.assertEqual(tokenize("processes"), tokenize("process"))

    def test_stopwords_and_single_characters_are_dropped(self) -> None:
        self.assertEqual(content_tokens("the a b cache of it"), ["cache"])

    def test_a_non_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            tokenize(None)  # type: ignore[arg-type]


class SupportRatioTests(unittest.TestCase):
    def test_full_overlap_is_one(self) -> None:
        self.assertEqual(support_ratio("cache keys", "cache keys"), 1.0)

    def test_no_overlap_is_zero(self) -> None:
        self.assertEqual(support_ratio("tomato soup", "cache keys"), 0.0)

    def test_half_overlap_is_half(self) -> None:
        self.assertAlmostEqual(support_ratio("cache tomatoes", "cache"), 0.5)

    def test_a_claim_without_content_tokens_is_supported(self) -> None:
        self.assertEqual(support_ratio("it is", "anything"), 1.0)


class ClaimSplitTests(unittest.TestCase):
    def test_sentences_are_split_on_punctuation_and_newlines(self) -> None:
        self.assertEqual(
            split_sentences("One. Two!\nThree?"), ["One.", "Two!", "Three?"]
        )

    def test_claims_drop_citations_and_short_fragments(self) -> None:
        claims = split_claims(
            "The cache stores key vectors [Source: doc, Page: 1]. Yes. "
            "It avoids recomputing them for every new token."
        )

        self.assertEqual(len(claims), 2)
        self.assertNotIn("Source", claims[0])
        self.assertIn("cache", claims[0])


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class DatasetValidationTests(unittest.TestCase):
    def test_a_valid_dataset_round_trips(self) -> None:
        dataset = make_dataset()

        self.assertEqual(dataset.query_count, 3)
        self.assertEqual(
            dataset.answerability_counts,
            {"answerable": 1, "partially_answerable": 1, "unanswerable": 1},
        )
        self.assertTrue(dataset.queries[2].expects_refusal)

    def test_an_unanswerable_question_cannot_have_supporting_chunks(self) -> None:
        queries = dataset_payload()["queries"]
        assert isinstance(queries, list)
        queries[2]["supporting_chunk_ids"] = ["doc:1:1"]

        with self.assertRaises(ValueError):
            GenerationDataset.model_validate(dataset_payload(queries))

    def test_an_answerable_question_needs_key_points_and_an_answer(self) -> None:
        queries = dataset_payload()["queries"]
        assert isinstance(queries, list)
        queries[0]["key_points"] = []
        with self.assertRaises(ValueError):
            GenerationDataset.model_validate(dataset_payload(queries))

        queries = dataset_payload()["queries"]
        assert isinstance(queries, list)
        queries[0]["expected_answer"] = ""
        with self.assertRaises(ValueError):
            GenerationDataset.model_validate(dataset_payload(queries))

    def test_a_partial_question_needs_a_missing_part(self) -> None:
        queries = dataset_payload()["queries"]
        assert isinstance(queries, list)
        queries[1]["missing_part"] = ""

        with self.assertRaises(ValueError):
            GenerationDataset.model_validate(dataset_payload(queries))

    def test_a_fully_answerable_question_cannot_have_a_missing_part(self) -> None:
        queries = dataset_payload()["queries"]
        assert isinstance(queries, list)
        queries[0]["missing_part"] = "something"

        with self.assertRaises(ValueError):
            GenerationDataset.model_validate(dataset_payload(queries))

    def test_every_answerability_kind_is_required(self) -> None:
        queries = [make_query(), make_query("p01",
                     answerability="partially_answerable",
                     supporting=("doc:1:2",), missing_part="x")]

        with self.assertRaises(ValueError):
            GenerationDataset.model_validate(dataset_payload(queries))

    def test_duplicate_ids_and_foreign_chunks_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_dataset([make_query(), make_query(question="again?"),
                          dataset_payload()["queries"][2]])  # type: ignore[index]

        queries = dataset_payload()["queries"]
        assert isinstance(queries, list)
        queries[0]["supporting_chunk_ids"] = ["other:1:1"]
        with self.assertRaises(ValueError):
            GenerationDataset.model_validate(dataset_payload(queries))

    def test_malformed_chunk_ids_are_rejected(self) -> None:
        for chunk_id in ("doc:0:1", "doc:1", "doc:1:x"):
            with self.subTest(chunk_id=chunk_id):
                queries = dataset_payload()["queries"]
                assert isinstance(queries, list)
                queries[0]["supporting_chunk_ids"] = [chunk_id]
                with self.assertRaises(ValueError):
                    GenerationDataset.model_validate(dataset_payload(queries))

    def test_a_missing_or_malformed_file_is_a_dataset_error(self) -> None:
        with self.assertRaises(DatasetError):
            load_generation_dataset(REPO_ROOT / "eval" / "does-not-exist.json")

        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            with self.assertRaises(DatasetError):
                load_generation_dataset(bad)


class ShippedDatasetTests(unittest.TestCase):
    """The answer benchmark that ships with the repository."""

    def setUp(self) -> None:
        self.dataset = load_generation_dataset(DATASET_PATH)

    def test_it_covers_all_three_answerability_kinds(self) -> None:
        counts = self.dataset.answerability_counts

        self.assertGreaterEqual(counts["answerable"], 5)
        self.assertGreaterEqual(counts["partially_answerable"], 2)
        self.assertGreaterEqual(counts["unanswerable"], 2)
        self.assertEqual(sum(counts.values()), self.dataset.query_count)

    def test_labels_and_evidence_are_complete(self) -> None:
        for query in self.dataset.queries:
            with self.subTest(query=query.id):
                self.assertTrue(query.question.strip())
                self.assertTrue(query.evidence.strip())
                self.assertTrue(query.focus_terms)
                if query.answerability == "unanswerable":
                    self.assertFalse(query.supporting_chunk_ids)
                    self.assertFalse(query.key_points)
                else:
                    self.assertTrue(query.supporting_chunk_ids)
                    self.assertTrue(query.key_points)
                    self.assertTrue(query.expected_answer.strip())

    def test_it_is_a_separate_dataset_from_the_retrieval_benchmark(self) -> None:
        self.assertNotEqual(DATASET_PATH.name, "retrieval_queries.json")

    @unittest.skipUnless(CORPUS_PATH.is_file(), "data/sample.pdf is not present")
    def test_corpus_hash_matches_the_file(self) -> None:
        import hashlib

        self.assertEqual(
            hashlib.sha256(CORPUS_PATH.read_bytes()).hexdigest(),
            self.dataset.corpus.sha256,
        )

    @unittest.skipUnless(CORPUS_PATH.is_file(), "data/sample.pdf is not present")
    def test_every_label_exists_in_the_recorded_chunking(self) -> None:
        chunks = TextChunker(
            ChunkingConfig(
                chunk_size=self.dataset.corpus.chunk_size,
                overlap=self.dataset.corpus.overlap,
            )
        ).chunk_document(
            extract_pdf(CORPUS_PATH),
            document_id=self.dataset.corpus.document_id,
        )
        available = {chunk.chunk_id for chunk in chunks}

        self.assertEqual(len(chunks), self.dataset.corpus.chunk_count)
        for query in self.dataset.queries:
            for chunk_id in query.supporting_chunk_ids:
                with self.subTest(query=query.id, chunk_id=chunk_id):
                    self.assertIn(chunk_id, available)


class RetrievalViewTests(unittest.TestCase):
    def test_unanswerable_questions_are_left_out(self) -> None:
        view = as_retrieval_dataset(make_dataset())

        self.assertEqual([query.id for query in view.queries], ["g01", "p01"])
        self.assertEqual(view.corpus.document_id, "doc")
        self.assertEqual(
            view.queries[0].relevant_chunk_ids, ("doc:1:1",)
        )

    def test_a_dataset_without_labels_is_an_error(self) -> None:
        queries = [make_query(
            answerability="unanswerable", supporting=(), key_points=(),
            expected="", focus=("x",),
        )]
        with self.assertRaises(ValueError):
            make_dataset(queries)


# --------------------------------------------------------------------------- #
# Scoring one answer
# --------------------------------------------------------------------------- #
class ScoreAnswerTests(unittest.TestCase):
    def score(self, query, answer_text, *, hits=None, cited_pages=None,
              answered=True):
        hits = hits or [CONTEXT]
        answer = make_answer(
            answer_text,
            hits,
            cited_pages=cited_pages or (),
            answered=answered,
        )
        return score_query(query, make_run(answer, hits))

    def test_a_fully_grounded_answer_passes_every_check(self) -> None:
        query = GenerationQuery.model_validate(make_query())

        result = self.score(query, SUPPORTED_ANSWER, cited_pages=(("doc", 1),))

        self.assertEqual(result.faithfulness, 1.0)
        self.assertEqual(result.citation_precision, 1.0)
        self.assertEqual(result.citation_coverage, 1.0)
        self.assertEqual(result.answer_relevance, 1.0)
        self.assertEqual(result.key_point_coverage, 1.0)
        self.assertTrue(result.refusal_correct)
        self.assertEqual(result.failures, ())
        self.assertIsNone(result.error)

    def test_a_claim_the_context_does_not_support_is_flagged(self) -> None:
        query = GenerationQuery.model_validate(make_query())
        answer = (
            "The KV cache stores the key and value vectors in memory "
            "[Source: doc, Page: 1]. It was introduced by Babbage in 1837 "
            "to speed up steam engines."
        )

        result = self.score(
            query, answer, cited_pages=(("doc", 1),)
        )

        self.assertIsNotNone(result.faithfulness)
        assert result.faithfulness is not None
        self.assertLess(result.faithfulness, 1.0)
        self.assertIn("unsupported_claim", result.failures)
        self.assertEqual(len(result.unsupported_claims), 1)

    def test_a_citation_of_a_supplied_but_irrelevant_page_costs_precision(
        self,
    ) -> None:
        query = GenerationQuery.model_validate(make_query())
        answer = (
            "The KV cache stores the key and value vectors in memory "
            "[Source: doc, Page: 2]."
        )

        result = self.score(
            query,
            answer,
            hits=[CONTEXT, OTHER_PAGE],
            cited_pages=(("doc", 2),),
        )

        self.assertEqual(result.citation_precision, 0.0)
        self.assertEqual(result.citation_coverage, 0.0)
        self.assertIn("citation_error", result.failures)
        self.assertIn("citation_gap", result.failures)
        self.assertEqual(result.citation_checks[0].chunk_ids, ("doc:2:1",))

    def test_missing_supporting_chunks_are_a_retrieval_miss(self) -> None:
        query = GenerationQuery.model_validate(
            make_query(supporting=("doc:1:1", "doc:3:1"))
        )

        result = self.score(
            query, SUPPORTED_ANSWER, cited_pages=(("doc", 1),)
        )

        self.assertEqual(result.missing_supporting_chunk_ids, ("doc:3:1",))
        self.assertIn("retrieval_miss", result.failures)
        self.assertNotIn("generation_gap", result.failures)

    def test_a_supplied_chunk_with_a_missed_key_point_is_a_generation_gap(
        self,
    ) -> None:
        query = GenerationQuery.model_validate(
            make_query(key_points=("cache", "residual connections"))
        )
        answer = (
            "The KV cache stores the key and value vectors in memory "
            "[Source: doc, Page: 1]."
        )

        result = self.score(query, answer, cited_pages=(("doc", 1),))

        self.assertEqual(result.key_point_coverage, 0.5)
        self.assertEqual(result.missing_key_points, ("residual connections",))
        self.assertIn("generation_gap", result.failures)

    def test_refusing_an_answerable_question_is_an_incorrect_refusal(self) -> None:
        query = GenerationQuery.model_validate(make_query())

        result = self.score(query, "I cannot answer that.", answered=False)

        self.assertTrue(result.refused)
        self.assertFalse(result.refusal_correct)
        self.assertEqual(result.answer_relevance, 0.0)
        self.assertEqual(result.key_point_coverage, 0.0)
        self.assertIsNone(result.faithfulness)
        self.assertIn("incorrect_refusal", result.failures)

    def test_refusing_an_unanswerable_question_is_correct(self) -> None:
        query = GenerationQuery.model_validate(
            make_query(
                "u01",
                answerability="unanswerable",
                supporting=(),
                key_points=(),
                expected="",
                focus=("world cup",),
            )
        )

        result = self.score(query, "I cannot answer that.", answered=False)

        self.assertTrue(result.refusal_correct)
        self.assertEqual(result.failures, ())
        self.assertIsNone(result.answer_relevance)
        self.assertIsNone(result.citation_precision)
        self.assertIsNone(result.citation_coverage)

    def test_a_refusal_makes_no_claims_to_be_faithful_to(self) -> None:
        query = GenerationQuery.model_validate(
            make_query(
                "u01",
                answerability="unanswerable",
                supporting=(),
                key_points=(),
                expected="",
                focus=("world cup",),
            )
        )

        result = self.score(
            query,
            "The provided context does not contain enough information to "
            "answer this question.",
            hits=[CONTEXT],
            answered=False,
        )

        self.assertEqual(result.claims, ())
        self.assertIsNone(result.faithfulness)
        self.assertEqual(result.failures, ())

    def test_a_refusal_sentence_appended_to_an_answer_is_not_a_claim(
        self,
    ) -> None:
        query = GenerationQuery.model_validate(make_query())
        answer = (
            SUPPORTED_ANSWER
            + " The provided context does not contain enough information to "
            "answer this question."
        )

        result = self.score(query, answer, cited_pages=(("doc", 1),))

        self.assertEqual(len(result.claims), 1)
        self.assertEqual(result.faithfulness, 1.0)
        self.assertNotIn("unsupported_claim", result.failures)

    def test_answering_an_unanswerable_question_is_a_missed_refusal(self) -> None:
        query = GenerationQuery.model_validate(
            make_query(
                "u01",
                answerability="unanswerable",
                supporting=(),
                key_points=(),
                expected="",
                focus=("world cup",),
            )
        )

        result = self.score(
            query,
            "France won the 2018 World Cup [Source: doc, Page: 1].",
            cited_pages=(("doc", 1),),
        )

        self.assertFalse(result.refused)
        self.assertIn("missed_refusal", result.failures)

    def test_an_empty_retrieval_is_flagged_for_an_answerable_question(self) -> None:
        query = GenerationQuery.model_validate(make_query())

        answer = make_answer("I cannot answer that.", [], answered=False)
        result = score_query(query, make_run(answer, []))

        self.assertIn("empty_retrieval", result.failures)
        self.assertIn("retrieval_miss", result.failures)

    def test_a_generation_error_is_recorded_without_metrics(self) -> None:
        query = GenerationQuery.model_validate(make_query())

        result = score_query(
            query,
            make_run(None, [], error="LLMRequestError: timeout"),
        )

        self.assertEqual(result.failures, ("generation_error",))
        self.assertFalse(result.refusal_correct)
        self.assertIsNone(result.faithfulness)
        self.assertEqual(result.missing_supporting_chunk_ids, ("doc:1:1",))
        self.assertIn("timeout", result.error or "")

    def test_partial_answerability_is_scored_on_its_key_points(self) -> None:
        query = GenerationQuery.model_validate(
            make_query(
                "p01",
                answerability="partially_answerable",
                supporting=("doc:1:1",),
                key_points=("cache",),
                focus=("cache",),
                missing_part="the size",
            )
        )

        result = self.score(query, SUPPORTED_ANSWER, cited_pages=(("doc", 1),))

        self.assertEqual(result.answerability, "partially_answerable")
        self.assertEqual(result.missing_part, "the size")
        self.assertEqual(result.key_point_coverage, 1.0)
        self.assertEqual(result.failures, ())


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
class ScriptedRunner:
    """An ``AnswerRunner`` that replays prepared runs per question."""

    model_name = "fake/model"

    def __init__(self, runs: dict[str, AnswerRun]) -> None:
        self.runs = runs
        self.calls: list[tuple[str, str | None, int | None, int | None]] = []

    def run(self, question, *, document_id=None, top_k=None, candidate_k=None):
        self.calls.append((question, document_id, top_k, candidate_k))
        return self.runs[question]


def scripted_report():
    dataset = make_dataset()
    answerable = dataset.queries[0].question
    partial = dataset.queries[1].question
    unanswerable = dataset.queries[2].question

    runs = {
        answerable: make_run(
            make_answer(SUPPORTED_ANSWER, [CONTEXT],
                        cited_pages=(("doc", 1),)),
            [CONTEXT],
        ),
        partial: make_run(
            make_answer("I cannot answer that.", [CONTEXT], answered=False),
            [CONTEXT],
        ),
        unanswerable: make_run(
            make_answer("I cannot answer that.", [], answered=False), []
        ),
    }
    runner = ScriptedRunner(runs)
    return runner, evaluate_answers(runner, dataset, system="scripted")


class ReportTests(unittest.TestCase):
    def test_aggregates_skip_questions_a_metric_does_not_apply_to(self) -> None:
        _, report = scripted_report()

        self.assertEqual(report.query_count, 3)
        self.assertAlmostEqual(report.faithfulness or 0.0, 1.0)
        self.assertAlmostEqual(report.answer_relevance or 0.0, (1.0 + 0.0) / 2)
        self.assertAlmostEqual(report.citation_coverage or 0.0, 1.0)
        self.assertAlmostEqual(report.refusal_accuracy, 2 / 3)
        self.assertEqual(report.incorrect_refusals, 1)
        self.assertEqual(report.missed_refusals, 0)
        self.assertEqual(report.passed, 2)

    def test_failure_counts_cover_every_tag(self) -> None:
        _, report = scripted_report()

        self.assertEqual(set(report.failure_counts), set(FAILURE_TAGS))
        self.assertEqual(report.failure_counts["incorrect_refusal"], 1)
        self.assertEqual(report.failure_counts["generation_error"], 0)

    def test_latency_is_averaged_per_stage(self) -> None:
        _, report = scripted_report()

        self.assertAlmostEqual(report.mean_retrieval_seconds or 0.0, 0.01)
        self.assertAlmostEqual(report.mean_rerank_seconds or 0.0, 0.02)
        self.assertAlmostEqual(report.mean_generation_seconds or 0.0, 0.03)
        self.assertAlmostEqual(report.mean_total_seconds, 0.06)

    def test_every_question_is_asked_the_same_way(self) -> None:
        runner, _ = scripted_report()
        dataset = make_dataset()

        evaluate_answers(runner, dataset, system="again", k=3, candidate_k=7)

        self.assertEqual(
            runner.calls[-3:],
            [
                (query.question, "doc", 3, 7)
                for query in dataset.queries
            ],
        )

    def test_the_counts_are_validated(self) -> None:
        runner, _ = scripted_report()
        dataset = make_dataset()

        for k in (0, -1, MAX_TOP_K + 1):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    evaluate_answers(runner, dataset, system="x", k=k)
        with self.assertRaises(TypeError):
            evaluate_answers(runner, dataset, system="x", k=True)  # type: ignore[arg-type]

    def test_the_text_report_lists_questions_failures_and_latency(self) -> None:
        _, report = scripted_report()

        text = format_report(report)

        self.assertTrue(text.isascii())
        self.assertIn("g01", text)
        self.assertIn("p01", text)
        self.assertIn("u01", text)
        self.assertIn("MEAN", text)
        self.assertIn("refusal accuracy", text)
        self.assertIn("incorrect_refusal", text)
        self.assertIn("Latency", text)
        self.assertIn("missing chunks", text)

    def test_an_error_is_printed_in_the_question_section(self) -> None:
        dataset = make_dataset()
        runner, _ = scripted_report()
        question = dataset.queries[0].question
        runner.runs[question] = make_run(
            None, [], error="LLMResponseError: empty"
        )

        text = format_report(evaluate_answers(runner, dataset, system="x"))

        self.assertIn("error: LLMResponseError: empty", text)


# --------------------------------------------------------------------------- #
# The real pipeline, with a fake language model
# --------------------------------------------------------------------------- #
class FakeLLM:
    """A scripted ``TextGenerator``; no network, no model."""

    model_name = "fake/model"

    def __init__(
        self, reply: str, *, fail_status: int | None = None,
        fail_times: int = 0,
    ) -> None:
        self.reply = reply
        self.fail_status = fail_status
        self.fail_times = fail_times
        self.calls = 0

    def generate(self, system_prompt, user_prompt, *, temperature=None,
                 max_tokens=None) -> str:
        from src.llm_service import LLMRequestError

        self.calls += 1
        if self.fail_status is not None and self.calls <= self.fail_times:
            raise LLMRequestError("rate limited", status=self.fail_status)
        return self.reply


class FakeHybrid:
    """A stage-6 retriever that returns prepared hits."""

    def __init__(self, hits: list[RetrievedChunk]) -> None:
        self.hits = hits
        self.calls: list[tuple[str, int | None, str | None]] = []

    def retrieve(self, query, *, top_k=None, document_id=None):
        self.calls.append((query, top_k, document_id))
        return self.hits if top_k is None else self.hits[:top_k]


class FakeScorer:
    """A deterministic stand-in for the cross-encoder."""

    model_name = "fake/cross-encoder"
    max_length = 512

    def token_length(self, query: str, text: str) -> int:
        return 32

    def predict(self, pairs, *, batch_size=None) -> list[float]:
        return [float(len(pairs) - index) for index, _ in enumerate(pairs)]


class PipelineRunnerTests(unittest.TestCase):
    def test_the_instrumented_pipeline_scores_its_own_answer(self) -> None:
        hits = [CONTEXT.chunk]
        hybrid = FakeHybrid(hits)
        dataset = make_dataset()
        question = dataset.queries[0].question
        llm = FakeLLM(SUPPORTED_ANSWER)

        runner = PipelineAnswerRunner(hybrid, llm)  # type: ignore[arg-type]
        runner.timed_reranker.inner._scorer = FakeScorer()  # type: ignore[attr-defined]
        report = evaluate_answers(runner, dataset, system="pipeline")

        self.assertEqual(hybrid.calls[0], (question, 20, "doc"))
        self.assertEqual(report.query_count, 3)
        first = report.results[0]
        self.assertEqual(first.failures, ())
        self.assertEqual(first.retrieved_chunk_ids, ("doc:1:1",))
        self.assertGreater(first.total_seconds, 0.0)
        self.assertIsNotNone(first.generation_seconds)
        self.assertIsNotNone(first.retrieval_seconds)
        self.assertIsNotNone(first.rerank_seconds)
        # The fake hybrid returns context for every question, so all three
        # reach the model; only an empty retrieval would skip the call.
        self.assertEqual(llm.calls, 3)

    def test_a_rate_limited_question_is_retried(self) -> None:
        hits = [CONTEXT.chunk]
        dataset = make_dataset()
        llm = FakeLLM(SUPPORTED_ANSWER, fail_status=429, fail_times=1)

        runner = PipelineAnswerRunner(  # type: ignore[arg-type]
            FakeHybrid(hits), llm, retries=1, retry_backoff=0.0
        )
        runner.timed_reranker.inner._scorer = FakeScorer()  # type: ignore[attr-defined]

        report = evaluate_answers(runner, dataset, system="pipeline")

        first = report.results[0]
        self.assertIsNone(first.error)
        self.assertEqual(first.failures, ())
        self.assertEqual(runner.last_attempts, 1)
        # One retry for g01, then one call each for p01 and u01.
        self.assertEqual(llm.calls, 4)

    def test_a_missing_citation_is_recorded_as_a_generation_error(self) -> None:
        hits = [CONTEXT.chunk]
        dataset = make_dataset()
        llm = FakeLLM("The cache stores key vectors.")

        runner = PipelineAnswerRunner(  # type: ignore[arg-type]
            FakeHybrid(hits), llm
        )
        runner.timed_reranker.inner._scorer = FakeScorer()  # type: ignore[attr-defined]

        report = evaluate_answers(runner, dataset, system="pipeline")

        first = report.results[0]
        self.assertEqual(first.failures, ("generation_error",))
        self.assertIn("MissingCitationError", first.error or "")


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
    "set LLM_API_KEY (or GROQ_API_KEY) to run the live evaluation test",
)
class LiveEvaluationTests(unittest.TestCase):
    def test_one_real_answer_is_scored_by_the_deterministic_checks(self) -> None:
        from src.answer_generator import RAGAnswerGenerator
        from src.llm_service import LLMService

        dataset = load_generation_dataset(DATASET_PATH)
        query = next(
            item for item in dataset.queries if item.id == "g01"
        )
        text = (
            "Layer norm subtracts the mean and divides by the standard "
            "deviation, then applies gain and offset. RMSNorm instead "
            "rescales by the root-mean-square statistic and skips the "
            "mean-centering step."
        )
        hits = [
            make_hit(
                "sample:11:86",
                "Layer normalisation subtracts the mean from each component "
                "and divides by the standard deviation, then introduces the "
                "learnable gain and offset parameters.",
            ),
            make_hit(
                "sample:11:87",
                "RMSNorm rescales the vectors by dividing by the "
                "root-mean-square statistic, but skips the mean-centering "
                "step.",
            ),
        ]

        class FixedReranker:
            default_top_k = 5
            default_candidate_k = 20

            def retrieve(self, question, *, top_k=None, document_id=None,
                         candidate_k=None):
                return hits

        generator = RAGAnswerGenerator(FixedReranker(), LLMService())  # type: ignore[arg-type]
        answer = generator.answer(query.question, top_k=2, document_id="sample")
        run = AnswerRun(
            answer=answer,
            hits=tuple(hits),
            retrieval_seconds=None,
            rerank_seconds=None,
            generation_seconds=None,
            total_seconds=0.0,
        )

        result = score_query(query, run)

        self.assertIsNone(result.error)
        self.assertTrue(result.answer.strip())
        self.assertFalse(result.refused)
        self.assertIsNotNone(result.faithfulness)
        self.assertIsNotNone(result.citation_precision)
        self.assertEqual(result.missing_supporting_chunk_ids, ())
        self.assertNotIn("incorrect_refusal", result.failures)


if __name__ == "__main__":
    unittest.main()
