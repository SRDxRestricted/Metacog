"""Tests for :mod:`src.retriever` (stage 5).

The validation and SQL-shape tests are pure: they use a stub store and a fixed
embedder, so they run without a database or a model. The retrieval tests need
a real PostgreSQL with pgvector, passed through ``TEST_DATABASE_URL``, and are
skipped without one — they never touch the database named by
``DATABASE_URL``. They drop and recreate the ``chunks`` table, so the target
must be a throwaway/test database:

    TEST_DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/metacog_test \\
      ../.venv/Scripts/python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import os
import unittest

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from src.chunking import Chunk
from src.database import create_db_engine, create_schema, drop_schema
from src.embedding_service import (
    EMBEDDING_DIMENSION,
    EmbeddingService,
    cosine_similarity,
)
from src.retriever import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    RetrievedChunk,
    Retriever,
)
from src.vector_store import VectorStore
from tests.test_vector_store import make_embedded, unit_vector

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "").strip()


class StubStore:
    """A store that must never be queried (validation fails first)."""

    engine = None


class FixedEmbedder:
    """Deterministic stand-in for :class:`EmbeddingService`.

    Returns ``vector`` for every query and counts calls, so tests can prove
    the model is not invoked for invalid input.
    """

    def __init__(self, vector: tuple[float, ...]) -> None:
        self.vector = vector
        self.calls: list[str] = []

    def embed_query(self, query: str) -> tuple[float, ...]:
        self.calls.append(query)
        return self.vector


class ValidationTests(unittest.TestCase):
    """Bad arguments fail before any embedding or SQL happens."""

    def setUp(self) -> None:
        self.embedder = FixedEmbedder(unit_vector(1))
        self.retriever = Retriever(store=StubStore(), embedder=self.embedder)

    def test_default_top_k_is_five(self) -> None:
        self.assertEqual(DEFAULT_TOP_K, 5)
        self.assertEqual(self.retriever.default_top_k, 5)

    def test_blank_query_is_rejected(self) -> None:
        for query in ("", "   ", "\n\t "):
            with self.subTest(query=query):
                with self.assertRaises(ValueError) as caught:
                    self.retriever.retrieve(query)
                self.assertIn("blank", str(caught.exception))
        self.assertEqual(self.embedder.calls, [])

    def test_non_string_query_is_rejected(self) -> None:
        for query in (None, 42, b"query", ["query"]):
            with self.subTest(query=query):
                with self.assertRaises(TypeError):
                    self.retriever.retrieve(query)  # type: ignore[arg-type]
        self.assertEqual(self.embedder.calls, [])

    def test_top_k_out_of_range_is_rejected(self) -> None:
        for top_k in (0, -1, -100, MAX_TOP_K + 1):
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    self.retriever.retrieve("a query", top_k=top_k)
        self.assertEqual(self.embedder.calls, [])

    def test_top_k_of_the_wrong_type_is_rejected(self) -> None:
        # True/False are ints in Python; they must not become LIMIT 1/0.
        for top_k in (5.0, "5", True, False, [5]):
            with self.subTest(top_k=top_k):
                with self.assertRaises(TypeError):
                    self.retriever.retrieve("a query", top_k=top_k)  # type: ignore[arg-type]
        self.assertEqual(self.embedder.calls, [])

    def test_top_k_bounds_are_inclusive(self) -> None:
        for top_k in (1, MAX_TOP_K):
            with self.subTest(top_k=top_k):
                self.assertEqual(self.retriever._resolve_top_k(top_k), top_k)

    def test_invalid_default_top_k_is_rejected_at_construction(self) -> None:
        for top_k in (0, MAX_TOP_K + 1):
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    Retriever(store=StubStore(), default_top_k=top_k)

    def test_blank_document_id_is_rejected(self) -> None:
        for document_id in ("", "   "):
            with self.subTest(document_id=document_id):
                with self.assertRaises(ValueError):
                    self.retriever.retrieve("a query", document_id=document_id)
        with self.assertRaises(TypeError):
            self.retriever.retrieve("a query", document_id=42)  # type: ignore[arg-type]
        self.assertEqual(self.embedder.calls, [])

    def test_wrong_width_query_embedding_is_rejected(self) -> None:
        retriever = Retriever(
            store=StubStore(), embedder=FixedEmbedder((0.1, 0.2, 0.3))
        )

        with self.assertRaises(ValueError) as caught:
            retriever.retrieve("a query")

        self.assertIn("3 dimensions", str(caught.exception))


class QueryShapeTests(unittest.TestCase):
    """The SQL is one parameterized statement using pgvector's ``<=>``."""

    def setUp(self) -> None:
        self.retriever = Retriever(
            store=StubStore(), embedder=FixedEmbedder(unit_vector(2))
        )

    def _compiled(self, *, top_k: int = 5, document_id: str | None = None):
        statement = self.retriever._build_search_statement(
            list(unit_vector(2)), top_k=top_k, document_id=document_id
        )
        return statement.compile(dialect=postgresql.dialect())

    def test_query_uses_cosine_distance_ordering_and_a_limit(self) -> None:
        sql = str(self._compiled())

        self.assertIn("<=>", sql)
        self.assertIn("ORDER BY chunks.embedding <=>", sql)
        self.assertIn("LIMIT", sql.upper())
        self.assertNotIn("1 - ", sql)  # similarity is derived, not selected

    def test_query_vector_is_bound_and_sent_once(self) -> None:
        compiled = self._compiled()

        vectors = [
            value
            for value in compiled.params.values()
            if isinstance(value, list) and len(value) == EMBEDDING_DIMENSION
        ]

        self.assertEqual(len(vectors), 1)  # reused by SELECT and ORDER BY
        self.assertNotIn("0.0,", str(compiled))  # no literal vector in the SQL

    def test_document_filter_is_a_where_clause(self) -> None:
        compiled = self._compiled(document_id="handbook")

        self.assertIn("WHERE chunks.document_id =", str(compiled))
        self.assertIn("handbook", compiled.params.values())

    def test_no_filter_means_no_where_clause(self) -> None:
        self.assertNotIn("WHERE", str(self._compiled()).upper())


@unittest.skipUnless(
    TEST_DATABASE_URL,
    "set TEST_DATABASE_URL to a throwaway pgvector database to run retrieval tests",
)
class RetrieverDatabaseTests(unittest.TestCase):
    """Semantic retrieval against a real PostgreSQL + pgvector database."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = create_db_engine(TEST_DATABASE_URL)
        drop_schema(cls.engine)
        create_schema(cls.engine)
        cls.store = VectorStore(cls.engine)
        cls.embedder = EmbeddingService()
        cls.retriever = Retriever(store=cls.store, embedder=cls.embedder)

    @classmethod
    def tearDownClass(cls) -> None:
        drop_schema(cls.engine)
        cls.engine.dispose()

    def setUp(self) -> None:
        # One document id per test, and a clean table: some tests search
        # across all documents, so rows from earlier tests must not linger.
        self.doc = self._testMethodName
        with self.engine.begin() as connection:
            connection.execute(sa.text("TRUNCATE chunks"))

    def _store_seeds(self, seeds: range, *, document_id: str | None = None) -> None:
        """Store one chunk per seed, chunk_index == seed, vector == unit_vector(seed)."""
        self.store.insert_chunks(
            [
                make_embedded(
                    document_id or self.doc,
                    chunk_index=index,
                    text=f"chunk {index} text",
                    char_start=index * 10,
                    seed=index,
                )
                for index in seeds
            ]
        )

    # -- result shape ------------------------------------------------------- #
    def test_result_carries_the_requested_fields(self) -> None:
        chunk = make_embedded(
            self.doc,
            page_number=4,
            chunk_index=2,
            text="Semantic search ranks passages by meaning, not by keyword.",
            char_start=100,
            seed=2,
        )
        self.store.insert_chunks([chunk])
        retriever = Retriever(
            store=self.store, embedder=FixedEmbedder(unit_vector(2))
        )

        results = retriever.retrieve("anything at all", top_k=3)

        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertIsInstance(result, RetrievedChunk)
        self.assertEqual(result.chunk_id, chunk.chunk_id)
        self.assertEqual(result.document_id, self.doc)
        self.assertEqual(result.page_number, 4)
        self.assertEqual(result.text, chunk.chunk.text)

    def test_identical_vector_scores_a_similarity_of_one(self) -> None:
        self._store_seeds(range(1, 4))
        retriever = Retriever(
            store=self.store, embedder=FixedEmbedder(unit_vector(3))
        )

        result = retriever.retrieve("anything at all", top_k=1)[0]

        self.assertEqual(result.chunk_id, f"{self.doc}:1:3")
        self.assertAlmostEqual(result.similarity, 1.0, places=5)

    # -- ordering ----------------------------------------------------------- #
    def test_results_are_ordered_by_descending_similarity(self) -> None:
        self._store_seeds(range(1, 6))
        retriever = Retriever(
            store=self.store, embedder=FixedEmbedder(unit_vector(3))
        )

        results = retriever.retrieve("anything at all", top_k=5)

        similarities = [result.similarity for result in results]
        self.assertEqual(len(results), 5)
        self.assertEqual(similarities, sorted(similarities, reverse=True))
        self.assertEqual(results[0].chunk_id, f"{self.doc}:1:3")

    def test_similarity_equals_cosine_similarity_of_the_stored_vector(self) -> None:
        chunk = make_embedded(self.doc, chunk_index=1, char_start=0, seed=7)
        self.store.insert_chunks([chunk])
        stored = self.store.get_chunk(chunk.chunk_id)
        assert stored is not None
        retriever = Retriever(
            store=self.store, embedder=FixedEmbedder(unit_vector(4))
        )

        result = retriever.retrieve("anything at all", top_k=1)[0]

        expected = cosine_similarity(unit_vector(4), stored.embedding)
        self.assertAlmostEqual(result.similarity, expected, places=5)
        self.assertGreaterEqual(result.similarity, -1.0)
        self.assertLessEqual(result.similarity, 1.0)

    # -- document filtering ------------------------------------------------- #
    def test_document_filter_returns_only_that_document(self) -> None:
        other = f"{self.doc}-other"
        self._store_seeds(range(1, 4))
        self._store_seeds(range(1, 4), document_id=other)
        retriever = Retriever(
            store=self.store, embedder=FixedEmbedder(unit_vector(1))
        )

        results = retriever.retrieve("anything at all", top_k=10, document_id=self.doc)

        self.assertEqual({result.document_id for result in results}, {self.doc})
        self.assertEqual(len(results), 3)
        # The filter is applied before LIMIT, so a small top_k still fills up.
        self.assertEqual(
            len(
                retriever.retrieve(
                    "anything at all", top_k=2, document_id=self.doc
                )
            ),
            2,
        )

    def test_filter_with_no_matching_document_returns_empty_list(self) -> None:
        self._store_seeds(range(1, 4))

        results = self.retriever.retrieve(
            "anything at all", document_id=f"{self.doc}-missing"
        )

        self.assertEqual(results, [])

    # -- top_k -------------------------------------------------------------- #
    def test_top_k_limits_the_number_of_hits(self) -> None:
        self._store_seeds(range(1, 9))

        self.assertEqual(
            len(self.retriever.retrieve("anything at all", top_k=2,
                                        document_id=self.doc)),
            2,
        )
        self.assertEqual(
            len(self.retriever.retrieve("anything at all", document_id=self.doc)),
            DEFAULT_TOP_K,
        )
        # Fewer rows than asked for is not an error.
        self.assertEqual(
            len(self.retriever.retrieve("anything at all", top_k=50,
                                        document_id=self.doc)),
            8,
        )

    def test_custom_default_top_k_is_used(self) -> None:
        self._store_seeds(range(1, 9))
        retriever = Retriever(
            store=self.store, embedder=FixedEmbedder(unit_vector(1)),
            default_top_k=3,
        )

        self.assertEqual(
            len(retriever.retrieve("anything at all", document_id=self.doc)), 3
        )

    def test_empty_table_returns_no_hits(self) -> None:
        results = self.retriever.retrieve(
            "anything at all", document_id=f"{self.doc}-absent"
        )

        self.assertEqual(results, [])

    # -- real model --------------------------------------------------------- #
    def test_real_embeddings_rank_the_relevant_passage_first(self) -> None:
        handbook = f"{self.doc}-handbook"
        notes = f"{self.doc}-notes"
        passages = [
            (
                "neural",
                handbook,
                2,
                "Neural networks learn by backpropagating gradients through "
                "their layers, adjusting weights to reduce the loss.",
            ),
            (
                "soup",
                handbook,
                5,
                "Tomato soup is made by simmering ripe tomatoes with garlic, "
                "basil and a little olive oil.",
            ),
            (
                "database",
                notes,
                1,
                "PostgreSQL stores row versions in heap pages and uses MVCC so "
                "readers never block writers.",
            ),
        ]
        chunks = [
            Chunk(
                document_id=document_id,
                page_number=page,
                chunk_index=1,
                text=text,
                char_start=0,
                char_end=len(text),
            )
            for _, document_id, page, text in passages
        ]
        self.store.insert_chunks(self.embedder.embed_chunks(chunks))

        results = self.retriever.retrieve(
            "How do neural networks learn from gradients?", top_k=3
        )

        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].chunk_id, f"{handbook}:2:1")
        self.assertIn("backpropagating", results[0].text)
        # And the soup is not confused with the gradients.
        self.assertGreater(
            results[0].similarity,
            next(
                hit.similarity for hit in results if "Tomato" in hit.text
            ),
        )

    # -- index -------------------------------------------------------------- #
    def test_hnsw_cosine_index_serves_the_retrieval_query(self) -> None:
        # A few hundred rows give the planner a realistic table, and seqscan
        # is disabled so the test asserts the query is *index-eligible* rather
        # than which plan wins on a toy table.
        self.store.insert_chunks(
            [
                make_embedded(
                    self.doc,
                    chunk_index=index,
                    text=f"chunk {index} text",
                    char_start=index * 10,
                    seed=index,
                )
                for index in range(1, 201)
            ]
        )
        statement = self.retriever._build_search_statement(
            list(unit_vector(3)), top_k=5
        )
        # EXPLAIN takes no bind parameters, so the vector is inlined for this
        # plan check only; the production statement binds it (see the
        # QueryShapeTests above).
        sql = str(
            statement.compile(
                dialect=postgresql.dialect(),
                compile_kwargs={"literal_binds": True},
            )
        )

        with self.engine.begin() as connection:
            connection.execute(sa.text("SET LOCAL enable_seqscan = off"))
            plan = "\n".join(
                row[0]
                for row in connection.execute(sa.text("EXPLAIN " + sql))
            )
            index_definition = connection.execute(
                sa.text(
                    "SELECT indexdef FROM pg_indexes "
                    "WHERE tablename = 'chunks' AND indexname = :name"
                ),
                {"name": "ix_chunks_embedding_hnsw"},
            ).scalar_one()

        self.assertIn("ix_chunks_embedding_hnsw", plan)
        self.assertIn("Index Scan", plan)
        self.assertIn("vector_cosine_ops", index_definition)


if __name__ == "__main__":
    unittest.main()
