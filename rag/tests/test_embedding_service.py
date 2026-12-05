"""Unit tests for :mod:`src.embedding_service`.

Run from the rag/ module root:

    ../.venv/Scripts/python -m unittest discover -s tests -t . -v

The first run downloads ``all-MiniLM-L6-v2`` (~90 MB) into the Hugging Face
cache; later runs are offline and take a few seconds.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.chunking import Chunk
from src.embedding_service import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_NAME,
    EmbeddedChunk,
    EmbeddingService,
    TokenLimitExceeded,
    cosine_similarity,
)


def make_chunk(
    index: int,
    text: str,
    *,
    document_id: str = "handbook",
    page_number: int = 1,
    char_start: int = 0,
) -> Chunk:
    return Chunk(
        document_id=document_id,
        page_number=page_number,
        chunk_index=index,
        text=text,
        char_start=char_start,
        char_end=char_start + len(text),
    )


def unit(vector: tuple[float, ...]) -> float:
    return math.sqrt(sum(value * value for value in vector))


class ServiceTestCase(unittest.TestCase):
    """Shares one service, and therefore one loaded model, across the class."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.service = EmbeddingService()


class DimensionAndCountTests(ServiceTestCase):
    def test_chunk_and_query_embeddings_have_384_dimensions(self) -> None:
        embedded = self.service.embed_chunks([make_chunk(1, "A short sentence.")])
        query = self.service.embed_query("a short sentence")

        self.assertEqual(len(embedded[0].embedding), EMBEDDING_DIMENSION)
        self.assertEqual(embedded[0].dimension, EMBEDDING_DIMENSION)
        self.assertEqual(len(query), EMBEDDING_DIMENSION)

    def test_model_reports_the_expected_width(self) -> None:
        self.assertEqual(self.service.dimension, EMBEDDING_DIMENSION)
        self.assertEqual(self.service.model_name, EMBEDDING_MODEL_NAME)
        self.assertGreater(self.service.max_seq_length, 0)

    def test_output_count_and_order_match_the_input(self) -> None:
        chunks = [
            make_chunk(index, f"Chunk number {index} discusses topic {index}.")
            for index in range(1, 6)
        ]

        embedded = self.service.embed_chunks(chunks)

        self.assertEqual(len(embedded), len(chunks))
        self.assertEqual(
            [item.chunk_id for item in embedded],
            [chunk.chunk_id for chunk in chunks],
        )
        self.assertEqual(
            [item.chunk.chunk_index for item in embedded],
            list(range(1, 6)),
        )

    def test_vectors_are_finite_and_unit_length(self) -> None:
        embedded = self.service.embed_chunks(
            [make_chunk(1, "Retrieval augmented generation over documents.")]
        )

        vector = embedded[0].embedding
        self.assertTrue(all(math.isfinite(value) for value in vector))
        # Normalised by default, so cosine similarity is just a dot product.
        self.assertAlmostEqual(unit(vector), 1.0, places=5)

    def test_minilm_normalises_itself_even_without_the_flag(self) -> None:
        # all-MiniLM-L6-v2 ends in a Normalize module, so vectors are unit
        # length either way; ``normalize=True`` only re-normalises after the
        # float32 round-trip (1.0000000087 -> 1.0).
        vector = EmbeddingService(normalize=False).embed_query(
            "Retrieval augmented generation"
        )

        self.assertAlmostEqual(unit(vector), 1.0, places=5)


class MetadataPreservationTests(ServiceTestCase):
    def test_every_piece_of_chunk_metadata_survives(self) -> None:
        chunk = make_chunk(
            7,
            "Neural retrieval models rank passages by similarity.",
            document_id="handbook",
            page_number=12,
            char_start=340,
        )

        embedded = self.service.embed_chunks([chunk])[0]

        self.assertIs(embedded.chunk, chunk)
        self.assertEqual(embedded.chunk_id, "handbook:12:7")
        self.assertEqual(embedded.chunk_id, chunk.chunk_id)
        self.assertEqual(embedded.document_id, "handbook")
        self.assertEqual(embedded.page_number, 12)
        self.assertEqual(embedded.chunk.text, chunk.text)
        self.assertEqual(embedded.chunk.char_start, 340)
        self.assertEqual(embedded.chunk.char_end, chunk.char_end)
        self.assertEqual(embedded.chunk.chunk_index, 7)

    def test_embedded_chunk_rejects_a_wrong_width_vector(self) -> None:
        chunk = make_chunk(1, "Some text.")

        with self.assertRaises(ValueError):
            EmbeddedChunk(chunk=chunk, embedding=(0.1, 0.2, 0.3))


class QueryEmbeddingTests(ServiceTestCase):
    def test_query_embedding_is_independent_of_document_embeddings(self) -> None:
        query = "what is a corpus"

        before = self.service.embed_query(query)
        self.service.embed_chunks(
            [make_chunk(1, "A corpus is a body of text used for linguistics.")]
        )
        after = self.service.embed_query(query)

        # Same vector: query embedding shares no state with the chunk batch.
        self.assertEqual(before, after)
        self.assertAlmostEqual(cosine_similarity(before, after), 1.0, places=6)

    def test_query_is_closest_to_the_matching_chunk(self) -> None:
        matching = make_chunk(1, "A corpus is a large body of text used for linguistics.")
        unrelated = make_chunk(2, "Bake the sourdough for forty minutes at 220 degrees.")

        query = self.service.embed_query("what is a corpus in linguistics")
        first, second = self.service.embed_chunks([matching, unrelated])

        self.assertGreater(
            cosine_similarity(query, first.embedding),
            cosine_similarity(query, second.embedding),
        )

    def test_blank_query_raises(self) -> None:
        for query in ("", "   ", "\n\t "):
            with self.subTest(query=query), self.assertRaises(ValueError):
                self.service.embed_query(query)

    def test_non_string_query_raises(self) -> None:
        with self.assertRaises(TypeError):
            self.service.embed_query(b"bytes are not text")  # type: ignore[arg-type]


class CosineSimilarityTests(unittest.TestCase):
    def test_identical_vectors_score_one(self) -> None:
        vector = (0.2, -0.5, 0.7, 0.0)

        self.assertAlmostEqual(cosine_similarity(vector, vector), 1.0, places=9)

    def test_orthogonal_vectors_score_zero(self) -> None:
        self.assertAlmostEqual(cosine_similarity((1.0, 0.0), (0.0, 1.0)), 0.0)

    def test_opposite_vectors_score_minus_one(self) -> None:
        self.assertAlmostEqual(cosine_similarity((1.0, 2.0), (-1.0, -2.0)), -1.0)

    def test_is_symmetric_and_scale_invariant(self) -> None:
        left = (0.3, 0.4, 0.5)
        right = (0.9, 0.1, -0.4)

        self.assertAlmostEqual(
            cosine_similarity(left, right), cosine_similarity(right, left), places=9
        )
        self.assertAlmostEqual(
            cosine_similarity(left, right),
            cosine_similarity(tuple(5 * value for value in left), right),
            places=9,
        )

    def test_accepts_numpy_arrays(self) -> None:
        self.assertAlmostEqual(
            cosine_similarity(
                np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])
            ),
            1.0,
            places=9,
        )

    def test_rejects_mismatched_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            cosine_similarity((1.0, 2.0), (1.0, 2.0, 3.0))

    def test_rejects_zero_and_non_finite_vectors(self) -> None:
        with self.assertRaises(ValueError):
            cosine_similarity((0.0, 0.0), (1.0, 1.0))
        with self.assertRaises(ValueError):
            cosine_similarity((1.0, float("nan")), (1.0, 1.0))
        with self.assertRaises(ValueError):
            cosine_similarity((), ())


class EmptyAndInvalidInputTests(ServiceTestCase):
    def test_empty_inputs_return_empty_outputs(self) -> None:
        self.assertEqual(self.service.embed_chunks([]), [])
        self.assertEqual(self.service.embed_texts([]), [])

    def test_non_chunk_items_raise(self) -> None:
        with self.assertRaises(TypeError):
            self.service.embed_chunks(["not a chunk"])  # type: ignore[list-item]

    def test_blank_chunk_text_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.service.embed_chunks([make_chunk(1, "   ")])

    def test_bare_string_instead_of_texts_raises(self) -> None:
        with self.assertRaises(TypeError):
            self.service.embed_texts("one string")  # type: ignore[arg-type]

    def test_blank_text_at_index_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.service.embed_texts(["fine", ""])

    def test_invalid_configuration_raises(self) -> None:
        with self.assertRaises(ValueError):
            EmbeddingService(batch_size=0)
        with self.assertRaises(ValueError):
            EmbeddingService(expected_dimension=0)

    def test_model_width_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            EmbeddingService(expected_dimension=99).dimension


class _FakeTokenizer:
    """Whitespace tokens plus the two special tokens MiniLM adds."""

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        return {"input_ids": ["[CLS]", *text.split(), "[SEP]"]}


class _FakeModel:
    """Stands in for the loaded model: same tokenizer and limit, cheap encode."""

    max_seq_length = 256
    tokenizer = _FakeTokenizer()
    encode_calls = 0

    def get_embedding_dimension(self) -> int:
        return EMBEDDING_DIMENSION

    def encode(self, texts, **kwargs) -> np.ndarray:
        type(self).encode_calls += 1
        rows = []
        for text in texts:
            row = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
            row[sum(ord(char) for char in text) % EMBEDDING_DIMENSION] = 1.0
            rows.append(row)
        return np.stack(rows)


class FakeService(EmbeddingService):
    """Token-limit tests without a download: the fake tokenizer counts."""

    @property
    def model(self) -> _FakeModel:
        return _FakeModel()


class TokenLimitTests(unittest.TestCase):
    """Oversized text is rejected by name, never silently truncated."""

    def setUp(self) -> None:
        self.service = FakeService()
        _FakeModel.encode_calls = 0

    def test_chunk_over_the_limit_raises_with_its_details(self) -> None:
        # 300 words + 2 special tokens = 302 tokens, over the 256 limit.
        chunk = make_chunk(3, " ".join(["word"] * 300), page_number=12)

        with self.assertRaises(TokenLimitExceeded) as caught:
            self.service.embed_chunks([chunk])

        error = caught.exception
        self.assertIsInstance(error, ValueError)
        self.assertEqual(error.label, f"chunk {chunk.chunk_id}")
        self.assertEqual(error.token_count, 302)
        self.assertEqual(error.max_tokens, 256)
        self.assertIn(chunk.chunk_id, str(error))  # "handbook:12:3"
        self.assertIn("302", str(error))
        self.assertIn("256", str(error))

    def test_oversized_chunk_stops_the_batch_before_anything_is_encoded(self) -> None:
        chunks = [
            make_chunk(1, "A short and valid chunk."),
            make_chunk(2, " ".join(["word"] * 300)),
        ]

        with self.assertRaises(TokenLimitExceeded):
            self.service.embed_chunks(chunks)

        # Nothing reached the model, so the batch is not half embedded.
        self.assertEqual(_FakeModel.encode_calls, 0)

    def test_chunk_at_exactly_the_limit_is_accepted(self) -> None:
        # 254 words + 2 special tokens = 256, the limit itself.
        chunk = make_chunk(1, " ".join(["word"] * 254))

        embedded = self.service.embed_chunks([chunk])

        self.assertEqual(len(embedded), 1)
        self.assertEqual(len(embedded[0].embedding), EMBEDDING_DIMENSION)
        self.assertEqual(embedded[0].chunk_id, chunk.chunk_id)

    def test_token_count_comes_from_the_model_tokenizer(self) -> None:
        self.assertEqual(self.service.token_length("one two three"), 5)
        self.assertEqual(
            self.service.check_token_limit("one two", label="chunk x:1:1"), 4
        )

    def test_oversized_query_is_rejected_as_a_query(self) -> None:
        with self.assertRaises(TokenLimitExceeded) as caught:
            self.service.embed_query(" ".join(["word"] * 300))

        self.assertEqual(caught.exception.label, "query")
        self.assertEqual(caught.exception.token_count, 302)

    def test_valid_query_is_still_embedded(self) -> None:
        vector = self.service.embed_query("what is a corpus")

        self.assertEqual(len(vector), EMBEDDING_DIMENSION)

    def test_oversized_raw_text_is_rejected_naming_its_index(self) -> None:
        with self.assertRaises(TokenLimitExceeded) as caught:
            self.service.embed_texts(["fine", " ".join(["word"] * 300)])

        self.assertEqual(caught.exception.label, "text at index 1")
        self.assertEqual(_FakeModel.encode_calls, 0)


class ModelReuseTests(unittest.TestCase):
    def test_services_with_the_same_configuration_share_one_model(self) -> None:
        first = EmbeddingService()
        second = EmbeddingService()

        # One download, one copy in memory, not one per service.
        self.assertIs(first.model, second.model)


if __name__ == "__main__":
    unittest.main()
