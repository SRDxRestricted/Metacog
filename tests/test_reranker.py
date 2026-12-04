"""Tests for :mod:`src.reranker` (stage 7) and what it consumes.

The ordering, validation and error tests are pure: they inject a stand-in
``PairScorer`` and a stand-in hybrid retriever, so they neither load a model
nor touch a database. The database test needs a pgvector database from
``TEST_DATABASE_URL`` (never ``DATABASE_URL``) and the real cross-encoder,
and is skipped without one.
"""

from __future__ import annotations

import os
import unittest
from collections.abc import Sequence

from src.chunking import Chunk
from src.database import create_db_engine, create_schema, drop_schema
from src.embedding_service import EmbeddingService
from src.hybrid_retriever import HybridRetriever
from src.reranker import (
    RERANK_MODEL_NAME,
    CrossEncoderReranker,
    RerankModelError,
    RerankTokenLimit,
    RerankedChunk,
)
from src.retriever import MAX_TOP_K, RetrievedChunk
from src.vector_store import VectorStore

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "").strip()


def make_hit(
    chunk_id: str = "doc:1:1",
    text: str | None = None,
    similarity: float = 0.03,
) -> RetrievedChunk:
    document_id, page, _ = chunk_id.split(":")
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        page_number=int(page),
        text=text if text is not None else f"text of {chunk_id}",
        similarity=similarity,
    )


class FakeHybrid:
    """A hybrid retriever that returns prepared hits and records its calls."""

    def __init__(self, hits: Sequence[RetrievedChunk]) -> None:
        self.hits = list(hits)
        self.calls: list[tuple[str, int | None, str | None]] = []

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append((query, top_k, document_id))
        return self.hits if top_k is None else self.hits[:top_k]


class FakeScorer:
    """A deterministic stand-in for the cross-encoder."""

    model_name = "fake/cross-encoder"

    def __init__(
        self,
        scores: dict[str, float] | None = None,
        *,
        max_length: int = 512,
        token_counts: dict[str, int] | None = None,
        fail_with: BaseException | None = None,
        return_count: int | None = None,
    ) -> None:
        self.scores = scores or {}
        self.max_length = max_length
        self.token_counts = token_counts or {}
        self.fail_with = fail_with
        self.return_count = return_count
        self.calls: list[list[tuple[str, str]]] = []

    def token_length(self, query: str, text: str) -> int:
        return self.token_counts.get(text, 32)

    def predict(
        self, pairs: Sequence[tuple[str, str]], *, batch_size: int | None = None
    ) -> list[float]:
        self.calls.append(list(pairs))
        if self.fail_with is not None:
            raise self.fail_with
        values = [float(self.scores[text]) for _, text in pairs]
        if self.return_count is not None:
            return values[: self.return_count]
        return values


def build(
    hits: Sequence[RetrievedChunk],
    scores: dict[str, float] | None = None,
    **scorer_options: object,
) -> tuple[CrossEncoderReranker, FakeHybrid, FakeScorer]:
    hybrid = FakeHybrid(hits)
    scorer = FakeScorer(scores, **scorer_options)  # type: ignore[arg-type]
    return CrossEncoderReranker(hybrid, scorer), hybrid, scorer


def default_hits() -> list[RetrievedChunk]:
    return [
        make_hit("doc:1:1", "a", similarity=0.0161),
        make_hit("doc:1:2", "b", similarity=0.0328),
        make_hit("doc:1:3", "c", similarity=0.0159),
    ]


# --------------------------------------------------------------------------- #
# Ordering
# --------------------------------------------------------------------------- #
class RerankOrderTests(unittest.TestCase):
    def test_candidates_are_reordered_by_cross_encoder_score(self) -> None:
        reranker, _, _ = build(
            default_hits(), {"a": -3.0, "b": 9.5, "c": 1.0}
        )

        results = reranker.retrieve("q")

        self.assertEqual([hit.chunk_id for hit in results], [
            "doc:1:2",
            "doc:1:3",
            "doc:1:1",
        ])
        self.assertEqual([hit.rerank_score for hit in results], [9.5, 1.0, -3.0])

    def test_ranks_and_metadata_are_preserved(self) -> None:
        hits = default_hits()
        reranker, _, _ = build(hits, {"a": -3.0, "b": 9.5, "c": 1.0})

        results = reranker.retrieve("q")

        self.assertEqual([hit.rerank_rank for hit in results], [1, 2, 3])
        self.assertEqual([hit.candidate_rank for hit in results], [2, 3, 1])
        top = results[0]
        self.assertEqual(top.chunk_id, "doc:1:2")
        self.assertEqual(top.document_id, "doc")
        self.assertEqual(top.page_number, 1)
        self.assertEqual(top.text, "b")
        self.assertEqual(top.hybrid_score, hits[1].similarity)
        self.assertIs(top.chunk, hits[1])

    def test_top_k_cuts_the_reranked_list(self) -> None:
        reranker, _, _ = build(
            default_hits(), {"a": -3.0, "b": 9.5, "c": 1.0}
        )

        results = reranker.retrieve("q", top_k=2)

        self.assertEqual(
            [hit.chunk_id for hit in results], ["doc:1:2", "doc:1:3"]
        )
        self.assertEqual([hit.rerank_rank for hit in results], [1, 2])

    def test_a_single_candidate_is_still_scored(self) -> None:
        reranker, _, scorer = build(
            [make_hit("doc:4:2", "only")], {"only": 2.5}
        )

        results = reranker.retrieve("q")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].rerank_score, 2.5)
        self.assertEqual(results[0].rerank_rank, 1)
        self.assertEqual(len(scorer.calls), 1)

    def test_equal_scores_keep_the_hybrid_order(self) -> None:
        reranker, _, _ = build(
            default_hits(), {"a": 1.0, "b": 1.0, "c": 1.0}
        )

        results = reranker.retrieve("q")

        self.assertEqual(
            [hit.chunk_id for hit in results],
            ["doc:1:1", "doc:1:2", "doc:1:3"],
        )

    def test_every_candidate_is_scored_once_with_the_query(self) -> None:
        reranker, _, scorer = build(
            default_hits(), {"a": 1.0, "b": 2.0, "c": 3.0}
        )

        reranker.retrieve("what is a corpus?")

        self.assertEqual(
            scorer.calls,
            [[("what is a corpus?", "a"), ("what is a corpus?", "b"),
              ("what is a corpus?", "c")]],
        )

    def test_reranking_never_scores_the_same_chunk_twice(self) -> None:
        reranker, _, scorer = build(
            [make_hit("doc:1:1", "a"), make_hit("doc:1:2", "b")],
            {"a": 1.0, "b": 2.0},
        )

        results = reranker.retrieve("q")

        self.assertEqual(len(results), len({hit.chunk_id for hit in results}))
        self.assertEqual([pair[1] for pair in scorer.calls[0]], ["a", "b"])

    def test_a_result_is_a_reranked_chunk(self) -> None:
        reranker, _, _ = build([make_hit()], {"text of doc:1:1": 0.5})

        results = reranker.retrieve("q")

        self.assertIsInstance(results[0], RerankedChunk)

    def test_the_pinned_model_is_a_cross_encoder(self) -> None:
        self.assertEqual(
            RERANK_MODEL_NAME, "cross-encoder/ms-marco-MiniLM-L6-v2"
        )

    def test_default_candidate_count_is_twenty(self) -> None:
        reranker, _, _ = build([], {})

        self.assertEqual(reranker.default_candidate_k, 20)
        self.assertEqual(reranker.default_top_k, 5)


# --------------------------------------------------------------------------- #
# Retrieval from stage 6
# --------------------------------------------------------------------------- #
class RerankRetrievalTests(unittest.TestCase):
    def test_candidates_come_from_stage_six_with_candidate_k(self) -> None:
        reranker, hybrid, _ = build(
            default_hits(), {"a": 1.0, "b": 2.0, "c": 3.0}
        )

        reranker.retrieve("q", top_k=3, document_id="doc", candidate_k=7)

        self.assertEqual(hybrid.calls, [("q", 7, "doc")])

    def test_the_default_candidate_count_is_used(self) -> None:
        reranker, hybrid, _ = build(default_hits(), {"a": 1.0, "b": 2.0, "c": 3.0})

        reranker.retrieve("q")

        self.assertEqual(hybrid.calls, [("q", 20, None)])

    def test_empty_candidates_return_empty_without_scoring(self) -> None:
        reranker, _, scorer = build([])

        self.assertEqual(reranker.retrieve("q"), [])
        self.assertEqual(scorer.calls, [])

    def test_candidates_can_be_reranked_without_stage_six(self) -> None:
        reranker, hybrid, _ = build([], {"a": 4.0, "b": 1.0})

        results = reranker.rerank(
            "q", [make_hit("doc:2:1", "a"), make_hit("doc:2:2", "b")]
        )

        self.assertEqual(hybrid.calls, [])
        self.assertEqual(
            [hit.chunk_id for hit in results], ["doc:2:1", "doc:2:2"]
        )

    def test_rerank_cuts_to_top_k_too(self) -> None:
        reranker, _, _ = build([], {"a": 4.0, "b": 1.0})

        results = reranker.rerank(
            "q",
            [make_hit("doc:2:1", "a"), make_hit("doc:2:2", "b")],
            top_k=1,
        )

        self.assertEqual([hit.chunk_id for hit in results], ["doc:2:1"])


# --------------------------------------------------------------------------- #
# Validation and errors
# --------------------------------------------------------------------------- #
class RerankValidationTests(unittest.TestCase):
    def test_blank_or_mistyped_query_is_rejected(self) -> None:
        reranker, hybrid, scorer = build(default_hits(), {})

        for query in ("", "   "):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    reranker.retrieve(query)
        with self.assertRaises(TypeError):
            reranker.retrieve(None)  # type: ignore[arg-type]

        self.assertEqual(hybrid.calls, [])
        self.assertEqual(scorer.calls, [])

    def test_counts_are_validated(self) -> None:
        reranker, hybrid, _ = build(default_hits(), {})

        for top_k in (0, -1, MAX_TOP_K + 1):
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    reranker.retrieve("q", top_k=top_k)
        for candidate_k in (0, -1, MAX_TOP_K + 1):
            with self.subTest(candidate_k=candidate_k):
                with self.assertRaises(ValueError):
                    reranker.retrieve("q", candidate_k=candidate_k)
        with self.assertRaises(TypeError):
            reranker.retrieve("q", top_k=True)
        with self.assertRaises(TypeError):
            reranker.retrieve("q", candidate_k=False)

        self.assertEqual(hybrid.calls, [])

    def test_a_blank_document_id_is_rejected(self) -> None:
        reranker, hybrid, _ = build(default_hits(), {})

        with self.assertRaises(ValueError):
            reranker.retrieve("q", document_id="  ")
        with self.assertRaises(TypeError):
            reranker.retrieve("q", document_id=3)  # type: ignore[arg-type]

        self.assertEqual(hybrid.calls, [])

    def test_wrongly_typed_candidates_are_rejected(self) -> None:
        reranker, _, scorer = build([], {})

        with self.assertRaises(TypeError):
            reranker.rerank("q", "not a list")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            reranker.rerank("q", ["not a hit"])  # type: ignore[list-item]

        self.assertEqual(scorer.calls, [])

    def test_an_over_long_pair_is_rejected_before_scoring(self) -> None:
        reranker, _, scorer = build(
            [make_hit("doc:1:1", "a"), make_hit("doc:1:2", "b")],
            {"a": 1.0, "b": 2.0},
            token_counts={"b": 900},
        )

        with self.assertRaises(RerankTokenLimit) as caught:
            reranker.retrieve("q")

        self.assertIn("doc:1:2", str(caught.exception))
        self.assertEqual(caught.exception.token_count, 900)
        self.assertEqual(caught.exception.max_tokens, 512)
        self.assertEqual(scorer.calls, [])

    def test_a_pair_at_the_limit_is_accepted(self) -> None:
        reranker, _, _ = build(
            [make_hit("doc:1:1", "a")],
            {"a": 1.0},
            token_counts={"a": 512},
        )

        self.assertEqual(len(reranker.retrieve("q")), 1)

    def test_a_model_failure_is_wrapped_with_its_cause(self) -> None:
        failure = RuntimeError("out of memory")
        reranker, _, scorer = build(default_hits(), fail_with=failure)

        with self.assertRaises(RerankModelError) as caught:
            reranker.retrieve("q")

        self.assertIs(caught.exception.__cause__, failure)
        self.assertIn(scorer.model_name, str(caught.exception))
        self.assertIn("out of memory", str(caught.exception))
        self.assertEqual(len(scorer.calls), 1)

    def test_missing_scores_are_an_error(self) -> None:
        reranker, _, _ = build(
            default_hits(),
            {"a": 1.0, "b": 2.0, "c": 3.0},
            return_count=2,
        )

        with self.assertRaises(RerankModelError):
            reranker.retrieve("q")


# --------------------------------------------------------------------------- #
# Real PostgreSQL + pgvector and the real cross-encoder
# --------------------------------------------------------------------------- #
@unittest.skipUnless(
    TEST_DATABASE_URL,
    "set TEST_DATABASE_URL to a throwaway pgvector database to run the "
    "end-to-end reranking test",
)
class RerankerDatabaseTests(unittest.TestCase):
    """Stage 6 supplies the candidates, stage 7 reorders them for real."""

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
        import sqlalchemy as sa

        with self.engine.begin() as connection:
            connection.execute(sa.text("TRUNCATE chunks"))

        texts = {
            1: "Neural networks learn by backpropagating gradients through "
            "layers.",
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

    def test_the_real_cross_encoder_reranks_stage_six_candidates(self) -> None:
        reranker = CrossEncoderReranker(
            HybridRetriever(self.store, self.embedder)
        )

        hits = reranker.retrieve("What is a KV cache?", top_k=3)

        self.assertTrue(hits)
        self.assertEqual([hit.rerank_rank for hit in hits], [1, 2, 3])
        self.assertEqual(len({hit.chunk_id for hit in hits}), len(hits))
        self.assertEqual(
            [hit.rerank_score for hit in hits],
            sorted((hit.rerank_score for hit in hits), reverse=True),
        )
        for hit in hits:
            with self.subTest(chunk_id=hit.chunk_id):
                self.assertEqual(hit.document_id, "eval")
                self.assertEqual(hit.page_number, 1)
                self.assertTrue(hit.text)
                self.assertTrue(1 <= hit.candidate_rank <= 20)
        self.assertEqual(hits[0].chunk_id, "eval:1:3")
        self.assertEqual(
            reranker.retrieve("What is a KV cache?", top_k=3),
            hits,
        )


if __name__ == "__main__":
    unittest.main()
