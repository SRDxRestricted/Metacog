"""Tests for :mod:`src.retrieval_tuning` (stage 10).

The fusion, expansion, word-chunking and overlap tests are pure: they need
neither a database nor a model. The retrieval tests need a real PostgreSQL
with pgvector, passed through ``TEST_DATABASE_URL``, and are skipped without
one - they never touch ``DATABASE_URL``. They drop and recreate the
``chunks`` table, so the target must be a throwaway database:

    TEST_DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/metacog_test \\
      ../.venv/Scripts/python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import math
import os
import unittest

from src.database import create_db_engine, create_schema, drop_schema
from src.hybrid_retriever import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RRF_K,
    HybridRetriever,
    KeywordRetriever,
    reciprocal_rank_fusion,
)
from src.pdf_extractor import PageText, PdfDocument
from src.retrieval_tuning import (
    DEFAULT_EXPANSION_DOCS,
    DEFAULT_EXPANSION_TERMS,
    MAX_EXPANSION_TERMS,
    MAX_FUSION_WEIGHT,
    MIN_EXPANSION_TERM_LENGTH,
    RELAXED_KEYWORD_MODES,
    PrfHybridRetriever,
    RelaxedKeywordRetriever,
    WeightedHybridRetriever,
    evidence_overlap,
    select_expansion_terms,
    weighted_reciprocal_rank_fusion,
    word_chunks,
)
from src.retriever import MAX_TOP_K, RetrievedChunk
from src.vector_store import VectorStore
from tests.test_hybrid_retriever import make_hit
from tests.test_retriever import FixedEmbedder, StubStore
from tests.test_vector_store import make_embedded, unit_vector

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "").strip()


def make_hybrid(**kwargs) -> WeightedHybridRetriever:
    """A weighted hybrid over the stub store and a fixed query vector."""
    return WeightedHybridRetriever(
        StubStore(), FixedEmbedder(unit_vector(1)), **kwargs
    )


# --------------------------------------------------------------------------- #
# Weighted reciprocal rank fusion
# --------------------------------------------------------------------------- #
class WeightedFusionTests(unittest.TestCase):
    """Weights scale one method's vote and never change its rank order."""

    def test_equal_weights_match_stage_six(self) -> None:
        rankings = [["a", "b", "c"], ["b", "d"]]

        weighted = weighted_reciprocal_rank_fusion(rankings, [1.0, 1.0])
        plain = reciprocal_rank_fusion(rankings)

        self.assertEqual(weighted, plain)

    def test_a_heavier_list_wins_a_tie(self) -> None:
        fused = weighted_reciprocal_rank_fusion(
            [["semantic-first"], ["keyword-first"]], [2.0, 1.0]
        )

        self.assertEqual(fused[0][0], "semantic-first")

    def test_a_zero_weight_mutes_a_list(self) -> None:
        fused = weighted_reciprocal_rank_fusion([["a"], ["b"]], [1.0, 0.0])

        self.assertEqual([chunk_id for chunk_id, _ in fused], ["a"])

    def test_a_vote_is_weight_over_k_plus_position(self) -> None:
        fused = weighted_reciprocal_rank_fusion([["a", "b"]], [2.0], k=60)

        self.assertAlmostEqual(fused[0][1], 2.0 / 61, places=12)
        self.assertAlmostEqual(fused[1][1], 2.0 / 62, places=12)

    def test_mismatched_weight_count_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            weighted_reciprocal_rank_fusion([["a"], ["b"]], [1.0])

    def test_bad_weights_are_rejected(self) -> None:
        for weight in (-0.1, MAX_FUSION_WEIGHT + 0.1, math.inf, math.nan):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                weighted_reciprocal_rank_fusion([["a"]], [weight])

    def test_non_numeric_weights_are_rejected(self) -> None:
        for weight in (True, "1.0", None):
            with self.subTest(weight=weight), self.assertRaises(TypeError):
                weighted_reciprocal_rank_fusion([["a"]], [weight])

    def test_bad_k_is_rejected(self) -> None:
        for k in (0, -1):
            with self.subTest(k=k), self.assertRaises(ValueError):
                weighted_reciprocal_rank_fusion([["a"]], [1.0], k=k)
        with self.assertRaises(TypeError):
            weighted_reciprocal_rank_fusion([["a"]], [1.0], k=True)

    def test_duplicate_ids_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            weighted_reciprocal_rank_fusion([["a", "a"]], [1.0])

    def test_non_string_ids_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            weighted_reciprocal_rank_fusion([[1]], [1.0])

    def test_str_rankings_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            weighted_reciprocal_rank_fusion("ab", [1.0])


# --------------------------------------------------------------------------- #
# Weighted hybrid retriever
# --------------------------------------------------------------------------- #
class WeightedHybridTests(unittest.TestCase):
    """The weighted retriever reproduces stage 6 at equal weights."""

    def test_default_weights_are_one(self) -> None:
        hybrid = make_hybrid()

        self.assertEqual(hybrid.semantic_weight, 1.0)
        self.assertEqual(hybrid.keyword_weight, 1.0)

    def test_equal_weights_fuse_like_stage_six(self) -> None:
        hybrid = make_hybrid()
        semantic = [make_hit("a:1:1", 0.9), make_hit("a:1:2", 0.8)]
        keyword = [make_hit("a:1:2"), make_hit("a:1:3")]

        weighted = hybrid._fuse(semantic, keyword, limit=5, rrf_k=DEFAULT_RRF_K)
        plain = HybridRetriever._fuse(
            semantic, keyword, limit=5, rrf_k=DEFAULT_RRF_K
        )

        self.assertEqual(
            [hit.chunk_id for hit in weighted], [hit.chunk_id for hit in plain]
        )
        for left, right in zip(weighted, plain):
            self.assertAlmostEqual(left.similarity, right.similarity, places=12)
            self.assertEqual(left.semantic_rank, right.semantic_rank)
            self.assertEqual(left.keyword_rank, right.keyword_rank)

    def test_both_weights_zero_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_hybrid(semantic_weight=0.0, keyword_weight=0.0)

    def test_negative_or_huge_weight_is_rejected(self) -> None:
        for kwargs in (
            {"semantic_weight": -1.0},
            {"keyword_weight": MAX_FUSION_WEIGHT + 1.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_hybrid(**kwargs)

    def test_keyword_branch_must_be_a_keyword_retriever(self) -> None:
        with self.assertRaises(TypeError):
            make_hybrid(keyword=object())  # type: ignore[arg-type]

    def test_a_relaxed_branch_can_be_installed(self) -> None:
        relaxed = RelaxedKeywordRetriever(StubStore(), mode="or")

        hybrid = make_hybrid(keyword=relaxed)

        self.assertIs(hybrid.keyword, relaxed)

    def test_stage_six_defaults_are_unchanged(self) -> None:
        hybrid = HybridRetriever(StubStore(), FixedEmbedder(unit_vector(1)))

        self.assertEqual(hybrid.default_candidate_k, DEFAULT_CANDIDATE_K)
        self.assertEqual(hybrid.default_candidate_k, 20)
        self.assertEqual(hybrid.rrf_k, DEFAULT_RRF_K)
        self.assertNotIsInstance(hybrid.keyword, RelaxedKeywordRetriever)


# --------------------------------------------------------------------------- #
# Relaxed keyword retriever
# --------------------------------------------------------------------------- #
class RecordingRelaxedKeyword(RelaxedKeywordRetriever):
    """A relaxed keyword branch that records queries instead of running them."""

    def __init__(self, mode: str, answers: dict[str, list] | None = None) -> None:
        super().__init__(StubStore(), mode=mode)
        self.searched: list[str] = []
        self.answers = answers or {}

    def _search_with(self, text: str, *, top_k: int, document_id):
        self.searched.append(text)
        return list(self.answers.get(text, []))


class RelaxedKeywordTests(unittest.TestCase):
    """Fallback keeps strict precision; OR always broadens."""

    def test_default_mode_is_fallback(self) -> None:
        self.assertEqual(
            RelaxedKeywordRetriever(StubStore()).mode, "fallback"
        )
        self.assertEqual(RELAXED_KEYWORD_MODES, ("fallback", "or"))

    def test_unknown_mode_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RelaxedKeywordRetriever(StubStore(), mode="and")

    def test_validation_fails_before_the_database(self) -> None:
        keyword = RelaxedKeywordRetriever(StubStore(), mode="or")

        with self.assertRaises(ValueError):
            keyword.search("   ")
        with self.assertRaises(TypeError):
            keyword.search("q", top_k=True)
        with self.assertRaises(ValueError):
            keyword.search("q", top_k=0)

    def test_fallback_is_strict_first(self) -> None:
        hit = make_hit("a:1:1")
        keyword = RecordingRelaxedKeyword(
            "fallback", {"greedy decoding": [hit]}
        )

        hits = keyword.search("greedy decoding")

        self.assertEqual([result.chunk_id for result in hits], ["a:1:1"])
        self.assertEqual(keyword.searched, ["greedy decoding"])

    def test_fallback_broadens_when_strict_is_empty(self) -> None:
        keyword = RecordingRelaxedKeyword("fallback")

        self.assertEqual(keyword.search("what is rmsnorm and layer norm"), [])
        self.assertEqual(
            keyword.searched,
            [
                "what is rmsnorm and layer norm",
                "what or is or rmsnorm or and or layer or norm",
            ],
        )

    def test_or_mode_always_broadens(self) -> None:
        keyword = RecordingRelaxedKeyword("or")

        keyword.search("greedy decoding")

        self.assertEqual(keyword.searched, ["greedy or decoding"])

    def test_one_word_fallback_queries_once(self) -> None:
        keyword = RecordingRelaxedKeyword("fallback")

        self.assertEqual(keyword.search("rmsnorm"), [])
        self.assertEqual(keyword.searched, ["rmsnorm"])

    def test_stage_six_keyword_branch_is_not_relaxed(self) -> None:
        keyword = KeywordRetriever(StubStore())

        self.assertNotIsInstance(keyword, RelaxedKeywordRetriever)
        self.assertFalse(hasattr(keyword, "mode"))


# --------------------------------------------------------------------------- #
# Query expansion
# --------------------------------------------------------------------------- #
class ExpansionTermTests(unittest.TestCase):
    """Expansion terms are topic words of the first pass, never the question."""

    def test_excludes_question_stopwords_and_short_terms(self) -> None:
        terms = select_expansion_terms(
            "Which components does a transformer block contain?",
            ["The feedforward layer uses residual connections."],
            limit=4,
        )

        self.assertIn("feedforward", terms)
        self.assertIn("residual", terms)
        self.assertIn("connections", terms)
        for excluded in ("components", "transformer", "block", "contain"):
            self.assertNotIn(excluded, terms)
        for stopword in ("the", "does", "uses"):
            self.assertNotIn(stopword, terms)

    def test_ranks_by_document_frequency_then_frequency(self) -> None:
        terms = select_expansion_terms(
            "temperature",
            [
                "cross entropy measures the difference",
                "cross entropy and one hot",
            ],
            limit=2,
        )

        # "cross" and "entropy" are in both texts, so frequency wins and
        # the alphabet breaks the tie; "difference" is in only one text.
        self.assertEqual(terms, ("cross", "entropy"))

    def test_returns_at_most_limit(self) -> None:
        terms = select_expansion_terms(
            "question", ["alpha beta gamma delta"], limit=2
        )

        self.assertEqual(len(terms), 2)

    def test_empty_texts_give_nothing(self) -> None:
        self.assertEqual(select_expansion_terms("question", []), ())

    def test_min_length_is_five(self) -> None:
        self.assertEqual(MIN_EXPANSION_TERM_LENGTH, 5)
        self.assertEqual(select_expansion_terms("q", ["four mode"]), ())

    def test_blank_question_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            select_expansion_terms("  ", ["text"])

    def test_str_texts_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_expansion_terms("question", "text")  # type: ignore[arg-type]

    def test_bad_limit_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            select_expansion_terms("question", ["text"], limit=0)
        with self.assertRaises(ValueError):
            select_expansion_terms(
                "question", ["text"], limit=MAX_EXPANSION_TERMS + 1
            )


class PrfRetrieverTests(unittest.TestCase):
    """The PRF retriever keeps stage 6's defaults for everything else."""

    def test_defaults(self) -> None:
        hybrid = PrfHybridRetriever(
            StubStore(), FixedEmbedder(unit_vector(1))
        )

        self.assertEqual(hybrid.expansion_terms, DEFAULT_EXPANSION_TERMS)
        self.assertEqual(hybrid.expansion_docs, DEFAULT_EXPANSION_DOCS)
        self.assertEqual(hybrid.default_candidate_k, DEFAULT_CANDIDATE_K)
        self.assertEqual(hybrid.rrf_k, DEFAULT_RRF_K)

    def test_out_of_range_counts_are_rejected(self) -> None:
        for kwargs in (
            {"expansion_terms": 0},
            {"expansion_terms": MAX_EXPANSION_TERMS + 1},
            {"expansion_docs": 0},
            {"expansion_docs": MAX_TOP_K + 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PrfHybridRetriever(
                    StubStore(), FixedEmbedder(unit_vector(1)), **kwargs
                )

    def test_non_integer_counts_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PrfHybridRetriever(
                StubStore(), FixedEmbedder(unit_vector(1)), expansion_terms=True
            )


# --------------------------------------------------------------------------- #
# Word-window chunking
# --------------------------------------------------------------------------- #
def make_document(pages: list[str], *, path: str = "data/tokens.pdf") -> PdfDocument:
    """A document whose pages are the given texts."""
    return PdfDocument(
        path=path,
        pages=[
            PageText(page_number=number, text=text)
            for number, text in enumerate(pages, start=1)
        ],
    )


class WordChunkTests(unittest.TestCase):
    """Word windows are word-aligned, citeable character slices."""

    def test_windows_advance_by_chunk_minus_overlap(self) -> None:
        page = " ".join(f"w{index}" for index in range(1, 11))

        chunks = word_chunks(make_document([page]), words_per_chunk=4, overlap_words=1)

        self.assertEqual([chunk.text for chunk in chunks], [
            "w1 w2 w3 w4",
            "w4 w5 w6 w7",
            "w7 w8 w9 w10",
        ])
        self.assertEqual([chunk.chunk_index for chunk in chunks], [1, 2, 3])

    def test_offsets_reproduce_the_text(self) -> None:
        page = "alpha beta gamma   delta epsilon zeta"
        document = make_document([page])

        chunks = word_chunks(document, words_per_chunk=2, overlap_words=0)

        for chunk in chunks:
            self.assertEqual(page[chunk.char_start:chunk.char_end], chunk.text)

    def test_numbering_continues_across_pages(self) -> None:
        chunks = word_chunks(
            make_document(["alpha beta", "", "gamma delta"]),
            words_per_chunk=2,
            overlap_words=0,
        )

        self.assertEqual(
            [(chunk.page_number, chunk.chunk_index) for chunk in chunks],
            [(1, 1), (3, 2)],
        )

    def test_default_document_id_is_the_file_stem(self) -> None:
        chunks = word_chunks(
            make_document(["alpha beta"]), words_per_chunk=2, overlap_words=0
        )

        self.assertEqual(chunks[0].document_id, "tokens")

    def test_bad_geometry_is_rejected(self) -> None:
        document = make_document(["alpha beta"])
        for words, overlap in ((0, 0), (4, 4), (4, 5)):
            with self.subTest(words=words, overlap=overlap), self.assertRaises(
                ValueError
            ):
                word_chunks(
                    document, words_per_chunk=words, overlap_words=overlap
                )

    def test_non_integer_geometry_is_rejected(self) -> None:
        document = make_document(["alpha beta"])
        with self.assertRaises(TypeError):
            word_chunks(document, words_per_chunk=True)

    def test_a_non_document_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            word_chunks("data/tokens.pdf")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Evidence overlap
# --------------------------------------------------------------------------- #
class EvidenceOverlapTests(unittest.TestCase):
    """The overlap diagnostic measures whether a passage is still reachable."""

    def test_identical_text_is_one(self) -> None:
        self.assertEqual(
            evidence_overlap(
                "RMSNorm rescales by the root-mean-square statistic",
                ["RMSNorm rescales by the root-mean-square statistic"],
            ),
            1.0,
        )

    def test_unrelated_text_is_zero(self) -> None:
        self.assertEqual(
            evidence_overlap("greedy decoding is deterministic", ["quantum"]),
            0.0,
        )

    def test_the_best_retrieved_text_counts(self) -> None:
        ratio = evidence_overlap(
            "RMSNorm skips the mean-centering step",
            ["nothing here", "RMSNorm skips the mean-centering step"],
        )

        self.assertEqual(ratio, 1.0)

    def test_a_partial_hit_is_a_fraction(self) -> None:
        ratio = evidence_overlap(
            "RMSNorm skips the mean-centering step",
            ["RMSNorm"],
        )

        self.assertAlmostEqual(ratio, 1 / 5, places=12)

    def test_a_blank_reference_scores_zero(self) -> None:
        self.assertEqual(evidence_overlap("the and of", ["RMSNorm"]), 0.0)

    def test_str_retrieved_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evidence_overlap("text", "text")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Real keyword search and fusion (needs a test database)
# --------------------------------------------------------------------------- #
@unittest.skipUnless(TEST_DATABASE_URL, "TEST_DATABASE_URL is not set")
class DatabaseTests(unittest.TestCase):
    """A real corpus demonstrates the strict query finding nothing."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = create_db_engine(TEST_DATABASE_URL)
        drop_schema(cls.engine)
        create_schema(cls.engine)
        cls.store = VectorStore(cls.engine)
        cls.store.insert_chunks(
            [
                make_embedded(
                    "tune",
                    page_number=1,
                    chunk_index=1,
                    text=(
                        "RMSNorm rescales a vector by the root-mean-square "
                        "statistic and skips the mean-centering step that "
                        "layer norm applies."
                    ),
                    seed=1,
                ),
                make_embedded(
                    "tune",
                    page_number=2,
                    chunk_index=1,
                    text=(
                        "Greedy decoding picks the most probable token at "
                        "each step, so the text is repetitive."
                    ),
                    seed=2,
                ),
            ]
        )

    @classmethod
    def tearDownClass(cls) -> None:
        drop_schema(cls.engine)
        cls.engine.dispose()

    def test_strict_query_misses_where_or_finds_the_chunk(self) -> None:
        query = "What is RMSNorm and how does it differ from layer norm?"

        strict = KeywordRetriever(self.store).search(
            query, top_k=5, document_id="tune"
        )
        relaxed = RelaxedKeywordRetriever(self.store, mode="or").search(
            query, top_k=5, document_id="tune"
        )

        self.assertEqual(strict, [])  # "differ" is not in the chunk
        self.assertIn("tune:1:1", [hit.chunk_id for hit in relaxed])

    def test_fallback_keeps_strict_results(self) -> None:
        query = "greedy decoding"

        fallback = RelaxedKeywordRetriever(self.store).search(
            query, top_k=5, document_id="tune"
        )
        strict = KeywordRetriever(self.store).search(
            query, top_k=5, document_id="tune"
        )

        self.assertEqual(
            [hit.chunk_id for hit in fallback],
            [hit.chunk_id for hit in strict],
        )
        self.assertIn("tune:2:1", [hit.chunk_id for hit in fallback])

    def test_equal_weights_return_stage_six_results(self) -> None:
        embedder = FixedEmbedder(unit_vector(1))
        plain = HybridRetriever(self.store, embedder)
        weighted = WeightedHybridRetriever(self.store, embedder)

        expected = plain.retrieve("rmsnorm", top_k=2, document_id="tune")
        actual = weighted.retrieve("rmsnorm", top_k=2, document_id="tune")

        self.assertEqual(
            [hit.chunk_id for hit in actual],
            [hit.chunk_id for hit in expected],
        )

    def test_prf_retriever_returns_hits(self) -> None:
        hybrid = PrfHybridRetriever(
            self.store, FixedEmbedder(unit_vector(1))
        )

        hits = hybrid.retrieve("How is RMSNorm computed?", top_k=2, document_id="tune")

        self.assertTrue(hits)
        self.assertLessEqual(len(hits), 2)
        self.assertTrue(all(isinstance(hit, RetrievedChunk) for hit in hits))
