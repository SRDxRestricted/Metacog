"""Tests for :mod:`src.hybrid_retriever` (stage 6).

The fusion, validation and SQL-shape tests are pure: they use stub stores and
fixed vectors, so they need neither a database nor a model. The retrieval tests
need a real PostgreSQL with pgvector, passed through ``TEST_DATABASE_URL``, and
are skipped without one — they never touch ``DATABASE_URL``. They drop and
recreate the ``chunks`` table, so the target must be a throwaway database:

    TEST_DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/metacog_test \\
      ../.venv/Scripts/python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import os
import unittest

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateColumn, CreateIndex

from src.chunking import Chunk
from src.database import ChunkRecord, create_db_engine, create_schema, drop_schema
from src.embedding_service import EmbeddingService
from src.hybrid_retriever import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RRF_K,
    MAX_RRF_K,
    HybridRetriever,
    KeywordRetriever,
    reciprocal_rank_fusion,
)
from src.retriever import MAX_TOP_K, RetrievedChunk, Retriever
from src.vector_store import VectorStore
from tests.test_retriever import FixedEmbedder, StubStore
from tests.test_vector_store import make_embedded, unit_vector

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "").strip()


def make_hit(chunk_id: str, similarity: float = 0.5, **overrides) -> RetrievedChunk:
    """A synthetic hit for fusion tests; ``doc:page:index`` builds the metadata."""
    document_id, page, index = chunk_id.split(":")
    fields: dict[str, object] = {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "page_number": int(page),
        "text": f"text of {chunk_id}",
        "similarity": similarity,
    }
    fields.update(overrides)
    return RetrievedChunk(**fields)


# --------------------------------------------------------------------------- #
# Reciprocal rank fusion
# --------------------------------------------------------------------------- #
class ReciprocalRankFusionTests(unittest.TestCase):
    """RRF combines positions, never the retrievers' raw scores."""

    def test_default_k_is_sixty(self) -> None:
        self.assertEqual(DEFAULT_RRF_K, 60)

    def test_score_is_one_over_k_plus_position(self) -> None:
        fused = reciprocal_rank_fusion([["a", "b"]], k=60)

        self.assertEqual([chunk_id for chunk_id, _ in fused], ["a", "b"])
        self.assertAlmostEqual(fused[0][1], 1 / 61, places=12)
        self.assertAlmostEqual(fused[1][1], 1 / 62, places=12)

    def test_a_chunk_in_both_lists_outranks_a_single_list_chunk(self) -> None:
        fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)

        self.assertEqual(fused[0][0], "b")
        self.assertAlmostEqual(fused[0][1], 1 / 62 + 1 / 61, places=12)
        self.assertEqual({chunk_id for chunk_id, _ in fused}, {"a", "b", "c"})

    def test_rank_not_score_decides_the_order(self) -> None:
        # The keyword list's first hit wins the fusion even though the
        # semantic list's first hit would have a much larger similarity.
        fused = reciprocal_rank_fusion([["vector-first"], ["keyword-first"]])

        self.assertEqual(fused[0][0], "keyword-first")  # tie: better rank, then id
        self.assertEqual(fused[0][1], fused[1][1])

    def test_a_larger_k_flattens_the_vote(self) -> None:
        narrow = reciprocal_rank_fusion([["a", "b"]], k=1)
        wide = reciprocal_rank_fusion([["a", "b"]], k=100)

        self.assertGreater(narrow[0][1] - narrow[1][1], wide[0][1] - wide[1][1])
        self.assertEqual([chunk_id for chunk_id, _ in narrow],
                         [chunk_id for chunk_id, _ in wide])

    def test_duplicate_across_lists_is_fused_once(self) -> None:
        fused = reciprocal_rank_fusion([["a"], ["a"]])

        self.assertEqual(len(fused), 1)
        self.assertAlmostEqual(fused[0][1], 2 / 61, places=12)

    def test_empty_input_returns_an_empty_list(self) -> None:
        self.assertEqual(reciprocal_rank_fusion([]), [])
        self.assertEqual(reciprocal_rank_fusion([[], []]), [])

    def test_ties_are_broken_deterministically(self) -> None:
        first = reciprocal_rank_fusion([["z"], ["a"]])
        second = reciprocal_rank_fusion([["a"], ["z"]])

        self.assertEqual([chunk_id for chunk_id, _ in first], ["a", "z"])
        self.assertEqual(first, second)

    def test_invalid_k_is_rejected(self) -> None:
        for k in (0, -1, MAX_RRF_K + 1):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    reciprocal_rank_fusion([["a"]], k=k)
        for k in (1.5, "60", True, False):
            with self.subTest(k=k):
                with self.assertRaises(TypeError):
                    reciprocal_rank_fusion([["a"]], k=k)  # type: ignore[arg-type]

    def test_a_repeated_id_inside_one_list_is_rejected(self) -> None:
        with self.assertRaises(ValueError) as caught:
            reciprocal_rank_fusion([["a", "b", "a"]])

        self.assertIn("more than once", str(caught.exception))

    def test_bad_ids_and_bad_rankings_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            reciprocal_rank_fusion("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            reciprocal_rank_fusion(["abc"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            reciprocal_rank_fusion([[1, 2]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([[""]])


# --------------------------------------------------------------------------- #
# Keyword SQL and schema shape (still no database)
# --------------------------------------------------------------------------- #
class KeywordQueryShapeTests(unittest.TestCase):
    """The keyword statement is parameterized and uses native text search."""

    def setUp(self) -> None:
        self.retriever = KeywordRetriever(store=StubStore())

    def _compiled(self, *, top_k: int = 5, document_id: str | None = None):
        statement = self.retriever._build_search_statement(
            "neural networks", top_k=top_k, document_id=document_id
        )
        return statement.compile(dialect=postgresql.dialect())

    def test_query_uses_native_full_text_search(self) -> None:
        sql = str(self._compiled())

        self.assertIn("websearch_to_tsquery", sql)
        self.assertIn("@@", sql)
        self.assertIn("ts_rank_cd", sql)
        self.assertIn("ORDER BY", sql.upper())
        self.assertIn("DESC", sql.upper())
        self.assertIn("LIMIT", sql.upper())

    def test_query_text_is_a_bind_parameter(self) -> None:
        compiled = self._compiled()

        self.assertNotIn("neural networks", str(compiled))
        self.assertIn("neural networks", compiled.params.values())

    def test_document_filter_is_a_where_clause(self) -> None:
        compiled = self._compiled(document_id="handbook")

        self.assertIn("chunks.document_id =", str(compiled))
        self.assertIn("handbook", compiled.params.values())

    def test_no_filter_means_no_document_clause(self) -> None:
        self.assertNotIn("document_id =", str(self._compiled()))

    def test_search_vector_is_a_stored_generated_column(self) -> None:
        column = ChunkRecord.__table__.c.search_vector
        ddl = str(CreateColumn(column).compile(dialect=postgresql.dialect()))

        self.assertIsNotNone(column.computed)
        assert column.computed is not None
        self.assertTrue(column.computed.persisted)
        self.assertIn("GENERATED ALWAYS AS", ddl)
        self.assertIn("STORED", ddl)
        self.assertIn("to_tsvector", ddl)
        self.assertIn("chunk_text", ddl)
        self.assertEqual(ddl.count("'english'"), 1)

    def test_search_vector_has_a_gin_index(self) -> None:
        index = next(
            item
            for item in ChunkRecord.__table__.indexes
            if item.name == "ix_chunks_search_vector_gin"
        )
        ddl = str(CreateIndex(index).compile(dialect=postgresql.dialect()))

        self.assertIn("USING gin", ddl)
        self.assertIn("search_vector", ddl)


# --------------------------------------------------------------------------- #
# Argument validation (no database, no model)
# --------------------------------------------------------------------------- #
class HybridValidationTests(unittest.TestCase):
    """Bad arguments fail before any embedding or SQL happens."""

    def setUp(self) -> None:
        self.embedder = FixedEmbedder(unit_vector(1))
        self.hybrid = HybridRetriever(store=StubStore(), embedder=self.embedder)

    def test_defaults(self) -> None:
        self.assertEqual(self.hybrid.default_top_k, 5)
        self.assertEqual(DEFAULT_CANDIDATE_K, 20)
        self.assertEqual(self.hybrid.default_candidate_k, DEFAULT_CANDIDATE_K)
        self.assertEqual(self.hybrid.rrf_k, DEFAULT_RRF_K)

    def test_blank_or_non_string_query_is_rejected(self) -> None:
        for query in ("", "   ", None, 42):
            with self.subTest(query=query):
                with self.assertRaises((ValueError, TypeError)):
                    self.hybrid.retrieve(query)  # type: ignore[arg-type]
        self.assertEqual(self.embedder.calls, [])

    def test_top_k_is_validated_like_stage_five(self) -> None:
        for top_k in (0, -1, MAX_TOP_K + 1):
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    self.hybrid.retrieve("a query", top_k=top_k)
        for top_k in (5.0, "5", True, [5]):
            with self.subTest(top_k=top_k):
                with self.assertRaises(TypeError):
                    self.hybrid.retrieve("a query", top_k=top_k)  # type: ignore[arg-type]
        self.assertEqual(self.embedder.calls, [])

    def test_candidate_k_is_validated(self) -> None:
        for candidate_k in (0, -1, MAX_TOP_K + 1):
            with self.subTest(candidate_k=candidate_k):
                with self.assertRaises(ValueError) as caught:
                    self.hybrid.retrieve("a query", candidate_k=candidate_k)
                self.assertIn("candidate_k", str(caught.exception))
        for candidate_k in (2.5, True):
            with self.subTest(candidate_k=candidate_k):
                with self.assertRaises(TypeError):
                    self.hybrid.retrieve("a query", candidate_k=candidate_k)  # type: ignore[arg-type]
        self.assertEqual(self.embedder.calls, [])

    def test_rrf_k_is_validated(self) -> None:
        for rrf_k in (0, -1, MAX_RRF_K + 1):
            with self.subTest(rrf_k=rrf_k):
                with self.assertRaises(ValueError):
                    self.hybrid.retrieve("a query", rrf_k=rrf_k)
        for rrf_k in (60.0, "60", True):
            with self.subTest(rrf_k=rrf_k):
                with self.assertRaises(TypeError):
                    self.hybrid.retrieve("a query", rrf_k=rrf_k)  # type: ignore[arg-type]

    def test_blank_document_id_is_rejected(self) -> None:
        for document_id in ("", "  "):
            with self.subTest(document_id=document_id):
                with self.assertRaises(ValueError):
                    self.hybrid.retrieve("a query", document_id=document_id)
        with self.assertRaises(TypeError):
            self.hybrid.retrieve("a query", document_id=42)  # type: ignore[arg-type]
        self.assertEqual(self.embedder.calls, [])

    def test_invalid_construction_defaults_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            HybridRetriever(store=StubStore(), default_top_k=0)
        with self.assertRaises(ValueError):
            HybridRetriever(store=StubStore(), default_candidate_k=0)
        with self.assertRaises(ValueError):
            HybridRetriever(store=StubStore(), rrf_k=0)
        with self.assertRaises(TypeError):
            HybridRetriever(store=StubStore(), rrf_k=True)  # type: ignore[arg-type]

    def test_keyword_retriever_validates_its_own_arguments(self) -> None:
        keyword = KeywordRetriever(store=StubStore())

        with self.assertRaises(ValueError):
            keyword.search("   ")
        with self.assertRaises(ValueError):
            keyword.search("a query", top_k=0)
        with self.assertRaises(TypeError):
            keyword.search("a query", document_id=1)  # type: ignore[arg-type]


class FusionOfHitsTests(unittest.TestCase):
    """``_fuse`` attaches the fused score and each branch's provenance."""

    def test_score_is_the_rrf_sum_and_provenance_is_kept(self) -> None:
        results = HybridRetriever._fuse(
            [make_hit("doc:1:1", 0.81)],
            [make_hit("doc:1:1", 0.42)],
            limit=5,
            rrf_k=60,
        )

        self.assertEqual(len(results), 1)
        hit = results[0]
        self.assertIsInstance(hit, RetrievedChunk)
        self.assertAlmostEqual(hit.similarity, 2 / 61, places=12)
        self.assertAlmostEqual(hit.semantic_similarity or 0.0, 0.81)
        self.assertEqual(hit.semantic_rank, 1)
        self.assertEqual(hit.keyword_rank, 1)
        self.assertEqual(hit.document_id, "doc")
        self.assertEqual(hit.page_number, 1)

    def test_keyword_only_hit_carries_no_semantic_information(self) -> None:
        results = HybridRetriever._fuse(
            [], [make_hit("doc:2:3", 0.9)], limit=5, rrf_k=60
        )

        self.assertEqual(len(results), 1)
        hit = results[0]
        self.assertIsNone(hit.semantic_similarity)
        self.assertIsNone(hit.semantic_rank)
        self.assertEqual(hit.keyword_rank, 1)
        self.assertEqual(hit.page_number, 2)

    def test_limit_and_order_follow_the_fused_ranking(self) -> None:
        semantic = [make_hit("doc:1:1"), make_hit("doc:1:2")]
        keyword = [make_hit("doc:1:2"), make_hit("doc:1:3")]

        results = HybridRetriever._fuse(semantic, keyword, limit=2, rrf_k=60)

        self.assertEqual([hit.chunk_id for hit in results], ["doc:1:2", "doc:1:1"])

    def test_two_empty_lists_fuse_to_nothing(self) -> None:
        self.assertEqual(
            HybridRetriever._fuse([], [], limit=5, rrf_k=60), []
        )


# --------------------------------------------------------------------------- #
# Real PostgreSQL + pgvector
# --------------------------------------------------------------------------- #
@unittest.skipUnless(
    TEST_DATABASE_URL,
    "set TEST_DATABASE_URL to a throwaway pgvector database to run hybrid tests",
)
class HybridRetrieverDatabaseTests(unittest.TestCase):
    """Keyword and hybrid retrieval against a real PostgreSQL + pgvector."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = create_db_engine(TEST_DATABASE_URL)
        drop_schema(cls.engine)
        create_schema(cls.engine)
        cls.store = VectorStore(cls.engine)
        cls.embedder = EmbeddingService()
        cls.keyword = KeywordRetriever(cls.store)

    @classmethod
    def tearDownClass(cls) -> None:
        drop_schema(cls.engine)
        cls.engine.dispose()

    def setUp(self) -> None:
        self.doc = self._testMethodName
        with self.engine.begin() as connection:
            connection.execute(sa.text("TRUNCATE chunks"))

    def _seed(
        self,
        text: str,
        *,
        chunk_index: int = 1,
        page: int = 1,
        seed: int | None = None,
        document_id: str | None = None,
    ) -> Chunk:
        """Store one chunk; returns the source :class:`Chunk` for its metadata."""
        chunk = Chunk(
            document_id=document_id or self.doc,
            page_number=page,
            chunk_index=chunk_index,
            text=text,
            char_start=0,
            char_end=len(text),
        )
        self.store.insert_chunks(
            [
                make_embedded(
                    chunk.document_id,
                    page_number=page,
                    chunk_index=chunk_index,
                    text=text,
                    char_start=0,
                    seed=chunk_index if seed is None else seed,
                )
            ]
        )
        return chunk

    def _hybrid(self, seed: int = 1) -> HybridRetriever:
        return HybridRetriever(self.store, FixedEmbedder(unit_vector(seed)))

    # -- keyword branch ----------------------------------------------------- #
    def test_generated_column_holds_the_stemmed_lexemes(self) -> None:
        chunk = self._seed("Neural networks learn by backpropagating gradients.")

        with self.engine.connect() as connection:
            vector = connection.execute(
                sa.text(
                    "SELECT search_vector::text FROM chunks WHERE chunk_id = :id"
                ),
                {"id": chunk.chunk_id},
            ).scalar_one()

        self.assertIn("'network'", vector)  # "networks" was stemmed
        self.assertNotIn("'networks'", vector)
        self.assertIn("'backpropag'", vector)

    def test_keyword_search_returns_only_matching_chunks(self) -> None:
        soup = self._seed(
            "Tomato soup is made by simmering ripe tomatoes with garlic.",
            chunk_index=1,
        )
        self._seed(
            "PostgreSQL stores row versions in heap pages using MVCC.",
            chunk_index=2,
        )

        hits = self.keyword.search("tomato soup", top_k=5)

        self.assertEqual([hit.chunk_id for hit in hits], [soup.chunk_id])
        self.assertIn("Tomato", hits[0].text)

    def test_keyword_search_stems_english_words(self) -> None:
        chunk = self._seed("Neural networks learn by backpropagating gradients.")

        hits = self.keyword.search("network learning", top_k=5)

        self.assertEqual([hit.chunk_id for hit in hits], [chunk.chunk_id])

    def test_keyword_search_orders_by_descending_rank(self) -> None:
        many = self._seed(
            "gradient gradient gradient gradient gradient gradient descent",
            chunk_index=1,
        )
        self._seed("gradient descent in one sentence", chunk_index=2)

        hits = self.keyword.search("gradient", top_k=5)

        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0].chunk_id, many.chunk_id)
        scores = [hit.similarity for hit in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for hit in hits:
            self.assertGreaterEqual(hit.similarity, 0.0)
            self.assertLess(hit.similarity, 1.0)

    def test_keyword_search_returns_empty_for_stop_words(self) -> None:
        self._seed("Neural networks learn by backpropagating gradients.")

        self.assertEqual(self.keyword.search("the and of", top_k=5), [])

    def test_keyword_search_without_a_match_returns_empty(self) -> None:
        self._seed("Tomato soup is made by simmering ripe tomatoes.")

        self.assertEqual(self.keyword.search("kubernetes", top_k=5), [])

    def test_multi_word_query_requires_every_content_word(self) -> None:
        # websearch_to_tsquery ANDs implicit terms, so a chunk with only one of
        # them does not match; ``or`` is the documented escape hatch.
        chunk = self._seed("Backpropagation mentioned on its own.")

        self.assertEqual(self.keyword.search("backpropagation gradients"), [])
        self.assertEqual(
            [hit.chunk_id for hit in self.keyword.search(
                "backpropagation or gradients"
            )],
            [chunk.chunk_id],
        )

    def test_keyword_search_filters_by_document(self) -> None:
        other = f"{self.doc}-other"
        self._seed("A gradient of a function.", chunk_index=1)
        self._seed("A gradient of a function.", chunk_index=2, document_id=other)

        hits = self.keyword.search("gradient", top_k=10, document_id=self.doc)

        self.assertEqual([hit.document_id for hit in hits], [self.doc])

    def test_keyword_search_respects_top_k_and_an_empty_table(self) -> None:
        for index in range(1, 5):
            self._seed(f"keyword appears in chunk {index}", chunk_index=index)

        self.assertEqual(len(self.keyword.search("keyword", top_k=2)), 2)
        self.assertEqual(len(self.keyword.search("keyword")), 4)

        with self.engine.begin() as connection:
            connection.execute(sa.text("TRUNCATE chunks"))

        self.assertEqual(self.keyword.search("keyword"), [])

    def test_keyword_results_carry_the_requested_metadata(self) -> None:
        chunk = self._seed(
            "Embeddings map text to vectors.", chunk_index=3, page=7
        )

        hit = self.keyword.search("embeddings", top_k=1)[0]

        self.assertIsInstance(hit, RetrievedChunk)
        self.assertEqual(hit.chunk_id, chunk.chunk_id)
        self.assertEqual(hit.document_id, self.doc)
        self.assertEqual(hit.page_number, 7)
        self.assertEqual(hit.text, chunk.text)

    def test_gin_index_serves_the_keyword_query(self) -> None:
        for index in range(1, 201):
            self._seed(f"chunk {index} text with keyword", chunk_index=index)

        # EXPLAIN cannot take bind parameters, and regconfig has no generic
        # literal renderer, so the same statement is written out literally for
        # the plan check only; production always binds the query text.
        sql = (
            "SELECT chunk_id FROM chunks "
            "WHERE search_vector @@ websearch_to_tsquery('english', 'keyword') "
            "ORDER BY ts_rank_cd(search_vector, "
            "websearch_to_tsquery('english', 'keyword'), 32) DESC "
            "LIMIT 5"
        )
        with self.engine.begin() as connection:
            connection.execute(sa.text("SET LOCAL enable_seqscan = off"))
            plan = "\n".join(
                row[0]
                for row in connection.execute(sa.text("EXPLAIN " + sql))
            )

        self.assertIn("ix_chunks_search_vector_gin", plan)
        self.assertIn("Index Scan", plan)

    # -- hybrid branch ------------------------------------------------------ #
    def test_hybrid_merges_hits_from_both_methods(self) -> None:
        exact = self._seed("Gradient descent updates each weight.", chunk_index=1)
        paraphrase = self._seed("Weights are nudged to lower the loss.", chunk_index=2)
        hybrid = self._hybrid(seed=2)  # the query vector equals chunk 2's

        results = hybrid.retrieve(
            "Gradient descent updates each weight.", top_k=5, candidate_k=1
        )

        self.assertEqual(
            {hit.chunk_id for hit in results},
            {exact.chunk_id, paraphrase.chunk_id},
        )
        by_id = {hit.chunk_id: hit for hit in results}
        self.assertEqual(by_id[exact.chunk_id].keyword_rank, 1)
        self.assertIsNone(by_id[exact.chunk_id].semantic_rank)
        self.assertEqual(by_id[paraphrase.chunk_id].semantic_rank, 1)
        self.assertIsNone(by_id[paraphrase.chunk_id].keyword_rank)

    def test_chunk_found_by_both_methods_ranks_first(self) -> None:
        both = self._seed("backpropagation gradients through layers", chunk_index=1)
        semantic_only = self._seed("a passage about soup", chunk_index=2, seed=6)
        keyword_only = self._seed("backpropagation mentioned once", chunk_index=3)
        hybrid = self._hybrid(seed=1)  # chunk 1's vector is the query's

        results = hybrid.retrieve(
            "backpropagation", top_k=5, candidate_k=3
        )

        self.assertEqual(results[0].chunk_id, both.chunk_id)
        self.assertIsNotNone(results[0].semantic_rank)
        self.assertIsNotNone(results[0].keyword_rank)
        ids = {hit.chunk_id for hit in results}
        self.assertIn(semantic_only.chunk_id, ids)
        self.assertIn(keyword_only.chunk_id, ids)

    def test_hybrid_results_are_ordered_by_descending_score(self) -> None:
        for index in range(1, 7):
            self._seed(f"gradient passage number {index}", chunk_index=index)
        hybrid = self._hybrid(seed=3)

        results = hybrid.retrieve("gradient passage", top_k=6)

        scores = [hit.similarity for hit in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertLessEqual(len(results), 6)

    def test_hybrid_preserves_metadata(self) -> None:
        chunk = self._seed("Vectors capture meaning.", chunk_index=4, page=9)
        hybrid = self._hybrid(seed=4)

        result = hybrid.retrieve("vectors meaning", top_k=1)[0]

        self.assertEqual(result.chunk_id, chunk.chunk_id)
        self.assertEqual(result.document_id, self.doc)
        self.assertEqual(result.page_number, 9)
        self.assertEqual(result.text, chunk.text)

    def test_candidate_k_bounds_each_branch(self) -> None:
        for index in range(1, 11):
            self._seed(f"alpha passage number {index}", chunk_index=index)
        hybrid = self._hybrid(seed=1)

        results = hybrid.retrieve("alpha passage", top_k=10, candidate_k=2)

        self.assertEqual(len(hybrid.semantic.retrieve("alpha", top_k=2)), 2)
        self.assertEqual(len(hybrid.keyword.search("alpha", top_k=2)), 2)
        self.assertLessEqual(len(results), 4)

    def test_top_k_limits_the_fused_result(self) -> None:
        for index in range(1, 8):
            self._seed(f"retrieval passage number {index}", chunk_index=index)
        hybrid = self._hybrid(seed=2)

        self.assertEqual(len(hybrid.retrieve("retrieval passage", top_k=3)), 3)
        self.assertEqual(
            len(hybrid.retrieve("retrieval passage")), hybrid.default_top_k
        )

    def test_document_filter_applies_to_both_branches(self) -> None:
        other = f"{self.doc}-other"
        self._seed("gradient passage in the first document", chunk_index=1)
        self._seed(
            "gradient passage in the second document",
            chunk_index=2,
            document_id=other,
        )
        hybrid = self._hybrid(seed=1)

        results = hybrid.retrieve("gradient passage", top_k=5, document_id=self.doc)

        self.assertTrue(results)
        self.assertEqual({hit.document_id for hit in results}, {self.doc})

    def test_rrf_k_changes_scores_but_not_the_order(self) -> None:
        for index in range(1, 5):
            self._seed(f"gradient passage number {index}", chunk_index=index)
        hybrid = self._hybrid(seed=1)

        tight = hybrid.retrieve("gradient passage", top_k=4, rrf_k=1)
        loose = hybrid.retrieve("gradient passage", top_k=4, rrf_k=60)

        self.assertEqual(
            [hit.chunk_id for hit in tight], [hit.chunk_id for hit in loose]
        )
        self.assertNotAlmostEqual(tight[0].similarity, loose[0].similarity)

    def test_hybrid_with_no_matching_document_returns_empty(self) -> None:
        self._seed("gradient passage", chunk_index=1)

        results = self._hybrid().retrieve(
            "gradient passage", document_id=f"{self.doc}-missing"
        )

        self.assertEqual(results, [])

    def test_real_embeddings_rank_the_relevant_passage_first(self) -> None:
        headings = [
            ("neural", 2, "Neural networks learn by backpropagating gradients "
                          "through their layers to reduce the loss."),
            ("soup", 5, "Tomato soup is made by simmering ripe tomatoes with "
                        "garlic, basil and olive oil."),
            ("db", 1, "PostgreSQL stores row versions in heap pages and uses "
                      "MVCC so readers never block writers."),
        ]
        chunks = [
            Chunk(
                document_id=f"{self.doc}-{name}",
                page_number=page,
                chunk_index=1,
                text=text,
                char_start=0,
                char_end=len(text),
            )
            for name, page, text in headings
        ]
        self.store.insert_chunks(self.embedder.embed_chunks(chunks))
        hybrid = HybridRetriever(self.store, self.embedder)

        results = hybrid.retrieve(
            "How do neural networks learn from backpropagating gradients?",
            top_k=3,
        )

        self.assertEqual(len(results), 3)
        self.assertIn("backpropagating", results[0].text)
        self.assertIsNotNone(results[0].keyword_rank)
        self.assertIsNotNone(results[0].semantic_rank)


if __name__ == "__main__":
    unittest.main()
