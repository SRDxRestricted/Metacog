"""Tests for :mod:`src.retrieval_eval` and the shipped benchmark.

The metric, dataset and reporting tests are pure. The database test needs a
pgvector database from ``TEST_DATABASE_URL`` (never ``DATABASE_URL``) and is
skipped without one. The shipped dataset is checked against the real corpus
when ``data/sample.pdf`` is present, so a label that no longer lines up with
the recorded chunking fails here rather than quietly lowering a score.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import sqlalchemy as sa

from src.chunking import Chunk, ChunkingConfig, TextChunker
from src.database import create_db_engine, create_schema, drop_schema
from src.embedding_service import EmbeddingService
from src.hybrid_retriever import HybridRetriever
from src.pdf_extractor import extract_pdf
from src.retrieval_eval import (
    DEFAULT_K,
    DatasetError,
    EvalDataset,
    EvaluationReport,
    evaluate,
    format_report,
    load_dataset,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from src.retriever import MAX_TOP_K, RetrievedChunk, Retriever
from src.vector_store import VectorStore

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "eval" / "retrieval_queries.json"
CORPUS_PATH = REPO_ROOT / "data" / "sample.pdf"
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "").strip()

#: A syntactically valid hash for datasets that are never checked against a file.
FAKE_SHA = "0" * 64


def make_hit(chunk_id: str, similarity: float = 0.5) -> RetrievedChunk:
    document_id, page, _ = chunk_id.split(":")
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        page_number=int(page),
        text=f"text of {chunk_id}",
        similarity=similarity,
    )


def make_query(
    query_id: str = "q01",
    question: str = "what is attention?",
    relevant: tuple[str, ...] = ("doc:1:1",),
) -> dict[str, object]:
    return {
        "id": query_id,
        "question": question,
        "relevant_chunk_ids": list(relevant),
        "evidence": "the chunk says so",
    }


def dataset_payload(
    queries: list[dict[str, object]] | None = None, **corpus: object
) -> dict[str, object]:
    spec = {
        "path": "data/sample.pdf",
        "document_id": "doc",
        "sha256": FAKE_SHA,
        "chunk_size": 500,
        "overlap": 100,
        "chunk_count": 3,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    }
    spec.update(corpus)
    return {"version": 1, "corpus": spec, "queries": queries or [make_query()]}


def make_dataset(**corpus: object) -> EvalDataset:
    return EvalDataset.model_validate(dataset_payload(**corpus))


class FixedRetriever:
    """A retriever that returns prepared chunk ids per question."""

    def __init__(self, answers: dict[str, tuple[str, ...]]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, int | None, str | None]] = []

    def retrieve(self, query, *, top_k=None, document_id=None):
        self.calls.append((query, top_k, document_id))
        ids = list(self.answers.get(query, ()))
        if top_k is not None:
            ids = ids[:top_k]
        return [make_hit(chunk_id) for chunk_id in ids]


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
class RecallAtKTests(unittest.TestCase):
    def test_all_relevant_found_is_one(self) -> None:
        self.assertEqual(recall_at_k(["a", "b", "c"], ["a", "c"], k=5), 1.0)

    def test_partial_recall_is_the_covered_fraction(self) -> None:
        self.assertAlmostEqual(recall_at_k(["a", "x"], ["a", "b"], k=5), 0.5)

    def test_hits_beyond_the_cut_do_not_count(self) -> None:
        self.assertEqual(recall_at_k(["x", "y", "a"], ["a"], k=2), 0.0)
        self.assertEqual(recall_at_k(["x", "y", "a"], ["a"], k=3), 1.0)

    def test_nothing_retrieved_scores_zero(self) -> None:
        self.assertEqual(recall_at_k([], ["a"], k=5), 0.0)

    def test_duplicates_cannot_inflate_recall(self) -> None:
        self.assertEqual(recall_at_k(["a", "a", "a"], ["a", "b"], k=5), 0.5)

    def test_k_is_validated(self) -> None:
        for k in (0, -1, MAX_TOP_K + 1):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    recall_at_k(["a"], ["a"], k=k)
        for k in (5.0, "5", True):
            with self.subTest(k=k):
                with self.assertRaises(TypeError):
                    recall_at_k(["a"], ["a"], k=k)  # type: ignore[arg-type]

    def test_empty_relevance_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            recall_at_k(["a"], [], k=5)


class ReciprocalRankTests(unittest.TestCase):
    def test_first_hit_has_reciprocal_rank_one(self) -> None:
        self.assertEqual(reciprocal_rank_at_k(["a"], ["a"], k=5), 1.0)

    def test_rank_is_one_based(self) -> None:
        self.assertAlmostEqual(
            reciprocal_rank_at_k(["x", "a"], ["a"], k=5), 1 / 2
        )
        self.assertAlmostEqual(
            reciprocal_rank_at_k(["x", "y", "a"], ["a"], k=5), 1 / 3
        )

    def test_missing_or_beyond_the_cut_scores_zero(self) -> None:
        self.assertEqual(reciprocal_rank_at_k([], ["a"], k=5), 0.0)
        self.assertEqual(reciprocal_rank_at_k(["x", "a"], ["a"], k=1), 0.0)

    def test_only_the_first_relevant_hit_counts(self) -> None:
        self.assertEqual(
            reciprocal_rank_at_k(["x", "a", "b"], ["a", "b"], k=5), 0.5
        )


class NdcgAtKTests(unittest.TestCase):
    def test_ideal_ordering_scores_one(self) -> None:
        self.assertEqual(ndcg_at_k(["a", "b", "x"], ["a", "b"], k=5), 1.0)

    def test_single_relevant_hit_at_rank_two(self) -> None:
        self.assertAlmostEqual(
            ndcg_at_k(["x", "a"], ["a"], k=5), 1 / math.log2(3)
        )

    def test_gain_is_discounted_by_position(self) -> None:
        expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
        self.assertAlmostEqual(
            ndcg_at_k(["a", "x", "b"], ["a", "b"], k=5), expected
        )

    def test_no_hit_scores_zero(self) -> None:
        self.assertEqual(ndcg_at_k(["x", "y"], ["a"], k=5), 0.0)

    def test_ideal_dcg_is_capped_by_k(self) -> None:
        # Three relevant chunks, one retrieved at rank 1: IDCG uses only k=1.
        self.assertEqual(ndcg_at_k(["a"], ["a", "b", "c"], k=1), 1.0)

    def test_a_longer_k_can_only_help(self) -> None:
        retrieved = ["x", "y", "y2", "a"]
        self.assertLess(
            ndcg_at_k(retrieved, ["a"], k=2),
            ndcg_at_k(retrieved, ["a"], k=5),
        )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class DatasetValidationTests(unittest.TestCase):
    def test_valid_payload_round_trips(self) -> None:
        dataset = make_dataset()

        self.assertEqual(dataset.version, 1)
        self.assertEqual(dataset.query_count, 1)
        self.assertEqual(dataset.queries[0].relevant_chunk_ids, ("doc:1:1",))

    def test_unknown_version_is_rejected(self) -> None:
        payload = dataset_payload()
        payload["version"] = 2

        with self.assertRaises(ValueError):
            EvalDataset.model_validate(payload)

    def test_duplicate_query_ids_are_rejected(self) -> None:
        payload = dataset_payload([make_query(), make_query(question="again?")])

        with self.assertRaises(ValueError):
            EvalDataset.model_validate(payload)

    def test_empty_relevance_and_duplicate_labels_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            EvalDataset.model_validate(
                dataset_payload([make_query(relevant=())])
            )
        with self.assertRaises(ValueError):
            EvalDataset.model_validate(
                dataset_payload([make_query(relevant=("doc:1:1", "doc:1:1"))])
            )

    def test_labels_from_another_document_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            EvalDataset.model_validate(
                dataset_payload([make_query(relevant=("other:1:1",))])
            )

    def test_malformed_chunk_ids_are_rejected(self) -> None:
        for chunk_id in ("doc:0:1", "doc:1", "doc:1:x", "doc 1:1"):
            with self.subTest(chunk_id=chunk_id):
                with self.assertRaises(ValueError):
                    EvalDataset.model_validate(
                        dataset_payload([make_query(relevant=(chunk_id,))])
                    )

    def test_blank_question_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            EvalDataset.model_validate(
                dataset_payload([make_query(question="   ")])
            )

    def test_load_dataset_reports_missing_and_bad_files(self) -> None:
        with self.assertRaises(DatasetError):
            load_dataset(REPO_ROOT / "eval" / "does-not-exist.json")

        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            with self.assertRaises(DatasetError):
                load_dataset(bad)

            wrong = Path(directory) / "wrong.json"
            wrong.write_text(json.dumps({"version": 1}), encoding="utf-8")
            with self.assertRaises(DatasetError):
                load_dataset(wrong)


class ShippedDatasetTests(unittest.TestCase):
    """The benchmark that ships with the repository."""

    def setUp(self) -> None:
        self.dataset = load_dataset(DATASET_PATH)

    def test_it_has_between_fifteen_and_twenty_questions(self) -> None:
        self.assertGreaterEqual(self.dataset.query_count, 15)
        self.assertLessEqual(self.dataset.query_count, 20)

    def test_ids_questions_and_evidence_are_complete(self) -> None:
        self.assertEqual(
            len({query.id for query in self.dataset.queries}),
            self.dataset.query_count,
        )
        for query in self.dataset.queries:
            with self.subTest(query=query.id):
                self.assertTrue(query.question.strip())
                self.assertTrue(query.relevant_chunk_ids)
                self.assertTrue(query.evidence.strip())

    def test_every_label_names_a_chunk_of_the_recorded_corpus(self) -> None:
        document_id = self.dataset.corpus.document_id
        for query in self.dataset.queries:
            for chunk_id in query.relevant_chunk_ids:
                with self.subTest(query=query.id, chunk_id=chunk_id):
                    self.assertEqual(chunk_id.split(":", 1)[0], document_id)

    @unittest.skipUnless(CORPUS_PATH.is_file(), "data/sample.pdf is not present")
    def test_corpus_hash_matches_the_file(self) -> None:
        import hashlib

        digest = hashlib.sha256(CORPUS_PATH.read_bytes()).hexdigest()

        self.assertEqual(digest, self.dataset.corpus.sha256)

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
            for chunk_id in query.relevant_chunk_ids:
                with self.subTest(query=query.id, chunk_id=chunk_id):
                    self.assertIn(chunk_id, available)


# --------------------------------------------------------------------------- #
# Evaluation and reporting
# --------------------------------------------------------------------------- #
class EvaluateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = EvalDataset.model_validate(
            dataset_payload(
                [
                    make_query("q01", "what is attention?", ("doc:1:1",)),
                    make_query(
                        "q02", "what is a cache?", ("doc:1:2", "doc:1:3")
                    ),
                ]
            )
        )

    def test_each_question_is_scored_and_averaged(self) -> None:
        retriever = FixedRetriever(
            {
                "what is attention?": ("doc:1:1", "doc:1:2"),
                "what is a cache?": ("doc:1:4", "doc:1:2"),
            }
        )

        report = evaluate(retriever, self.dataset, system="test")

        self.assertEqual(report.query_count, 2)
        self.assertEqual([score.query_id for score in report.scores], ["q01", "q02"])
        self.assertAlmostEqual(report.recall_at_k, (1.0 + 0.5) / 2)
        self.assertAlmostEqual(
            report.mrr_at_k, (1.0 + 1 / 2) / 2
        )
        self.assertEqual(report.scores[0].first_relevant_rank, 1)
        self.assertEqual(report.scores[1].first_relevant_rank, 2)

    def test_both_systems_are_asked_identically(self) -> None:
        retriever = FixedRetriever({})

        report = evaluate(
            retriever, self.dataset, system="test", k=3
        )

        self.assertEqual(
            retriever.calls,
            [
                ("what is attention?", 3, "doc"),
                ("what is a cache?", 3, "doc"),
            ],
        )
        self.assertEqual(report.document_id, "doc")
        self.assertEqual(report.k, 3)

    def test_no_hits_scores_zero_everywhere(self) -> None:
        report = evaluate(FixedRetriever({}), self.dataset, system="empty")

        self.assertEqual(report.recall_at_k, 0.0)
        self.assertEqual(report.mrr_at_k, 0.0)
        self.assertEqual(report.ndcg_at_k, 0.0)
        self.assertTrue(
            all(score.first_relevant_rank is None for score in report.scores)
        )

    def test_k_shorter_than_the_result_list_cuts_it(self) -> None:
        retriever = FixedRetriever(
            {"what is attention?": ("doc:1:9", "doc:1:1")}
        )

        report = evaluate(retriever, self.dataset, system="test", k=1)

        self.assertEqual(report.scores[0].retrieved_chunk_ids, ("doc:1:9",))
        self.assertEqual(report.scores[0].recall_at_k, 0.0)

    def test_k_is_validated(self) -> None:
        for k in (0, -1, MAX_TOP_K + 1):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    evaluate(
                        FixedRetriever({}), self.dataset, system="test", k=k
                    )
        with self.assertRaises(TypeError):
            evaluate(
                FixedRetriever({}), self.dataset, system="test", k=True
            )  # type: ignore[arg-type]

    def test_default_cut_off_is_five(self) -> None:
        self.assertEqual(DEFAULT_K, 5)


class FormatReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = EvalDataset.model_validate(dataset_payload())
        self.report = evaluate(
            FixedRetriever({"what is attention?": ("doc:1:1",)}),
            self.dataset,
            system="Semantic (stage 5)",
        )

    def test_report_lists_every_question_and_the_mean(self) -> None:
        text = format_report([self.report])

        self.assertIn("Semantic (stage 5)", text)
        self.assertIn("q01", text)
        self.assertIn("MEAN", text)
        self.assertIn("R@5", text)
        self.assertIn("nDCG@5", text)

    def test_a_missing_hit_is_shown_as_a_hyphen(self) -> None:
        empty = evaluate(FixedRetriever({}), self.dataset, system="empty")

        text = format_report([empty])

        self.assertNotIn("None", text)
        self.assertIn("    -  ", text)

    def test_output_is_ascii(self) -> None:
        text = format_report([self.report])

        self.assertTrue(text.isascii())

    def test_several_reports_end_with_a_summary(self) -> None:
        text = format_report([self.report, self.report])

        self.assertIn("Summary", text)
        # One header and one summary line per report.
        self.assertEqual(text.count("Semantic (stage 5) --"), 2)


# --------------------------------------------------------------------------- #
# Real PostgreSQL + pgvector
# --------------------------------------------------------------------------- #
@unittest.skipUnless(
    TEST_DATABASE_URL,
    "set TEST_DATABASE_URL to a throwaway pgvector database to run the "
    "end-to-end evaluation test",
)
class EvaluationDatabaseTests(unittest.TestCase):
    """Both stage-5 and stage-6 retrievers feed the same harness."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = create_db_engine(TEST_DATABASE_URL)
        drop_schema(cls.engine)
        create_schema(cls.engine)
        cls.store = VectorStore(cls.engine)
        cls.embedder = EmbeddingService()

    @classmethod
    def tearDownClass(cls) -> None:
        drop_schema(cls.engine)
        cls.engine.dispose()

    def setUp(self) -> None:
        with self.engine.begin() as connection:
            connection.execute(sa.text("TRUNCATE chunks"))

        texts = {
            1: "Neural networks learn by backpropagating gradients through layers.",
            2: "Tomato soup is made by simmering ripe tomatoes with garlic.",
            3: "A KV cache stores key and value vectors so inference does not "
            "recompute them.",
            4: "Perplexity is the exponent of the mean cross-entropy loss.",
        }
        chunks = [
            Chunk(
                document_id="eval",
                page_number=1,
                chunk_index=index,
                text=text,
                char_start=0,
                char_end=len(text),
            )
            for index, text in texts.items()
        ]
        self.store.insert_chunks(self.embedder.embed_chunks(chunks))
        self.dataset = EvalDataset.model_validate(
            dataset_payload(
                [
                    make_query(
                        "q01",
                        "How do neural networks learn?",
                        ("eval:1:1",),
                    ),
                    make_query("q02", "What is a KV cache?", ("eval:1:3",)),
                ],
                document_id="eval",
                chunk_count=4,
            )
        )

    def test_semantic_and_hybrid_are_both_scored(self) -> None:
        reports = [
            evaluate(
                Retriever(self.store, self.embedder),
                self.dataset,
                system="Semantic (stage 5)",
            ),
            evaluate(
                HybridRetriever(self.store, self.embedder),
                self.dataset,
                system="Hybrid (stage 6)",
            ),
        ]

        for report in reports:
            with self.subTest(system=report.system):
                self.assertEqual(report.query_count, 2)
                for score in report.scores:
                    self.assertTrue(0.0 <= score.recall_at_k <= 1.0)
                    self.assertTrue(
                        0.0 <= score.reciprocal_rank_at_k <= 1.0
                    )
                    self.assertTrue(0.0 <= score.ndcg_at_k <= 1.0)
                    self.assertTrue(score.retrieved_chunk_ids)
                    self.assertTrue(
                        set(score.retrieved_chunk_ids)
                        <= {f"eval:1:{index}" for index in range(1, 5)}
                    )

        # The exact-term question has a keyword-visible answer, and the
        # semantic question has a clear vector neighbour: both should hit.
        self.assertEqual(reports[0].scores[0].first_relevant_rank, 1)
        self.assertEqual(reports[1].scores[1].first_relevant_rank, 1)
        self.assertGreater(reports[0].ndcg_at_k, 0.0)
        self.assertGreater(reports[1].ndcg_at_k, 0.0)


if __name__ == "__main__":
    unittest.main()
