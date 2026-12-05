"""Tests for :mod:`src.vector_store` and the stage-4 schema.

The database tests need a real PostgreSQL with pgvector, passed through
``TEST_DATABASE_URL``; without it they are skipped rather than pointed at the
application database named by ``DATABASE_URL``. They drop and recreate the
``chunks`` table, so the target must be a throwaway/test database.

    TEST_DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/metacog_test \
      ../.venv/Scripts/python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import math
import os
import unittest
from unittest import mock

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.chunking import Chunk
from src.database import (
    ChunkRecord,
    create_db_engine,
    create_schema,
    drop_schema,
    get_database_url,
)
from src.embedding_service import EMBEDDING_DIMENSION, EmbeddedChunk
from src.vector_store import DuplicateChunkError, VectorStore

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "").strip()


def unit_vector(seed: int) -> tuple[float, ...]:
    """Deterministic 384-dimensional unit vector, so rows are distinguishable."""
    values = [
        ((seed * 37 + index * 11) % 97) - 48.0 for index in range(EMBEDDING_DIMENSION)
    ]
    norm = math.sqrt(sum(value * value for value in values))
    return tuple(value / norm for value in values)


def make_embedded(
    document_id: str,
    *,
    page_number: int = 1,
    chunk_index: int = 1,
    text: str = "A chunk of text.",
    char_start: int = 0,
    seed: int = 1,
) -> EmbeddedChunk:
    chunk = Chunk(
        document_id=document_id,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        char_start=char_start,
        char_end=char_start + len(text),
    )
    return EmbeddedChunk(chunk=chunk, embedding=unit_vector(seed))


class DatabaseUrlTests(unittest.TestCase):
    """Configuration is environment-driven, with no built-in credentials."""

    def test_missing_url_raises_with_setup_instructions(self) -> None:
        with mock.patch.dict(os.environ, {"DATABASE_URL": ""}):
            with self.assertRaises(RuntimeError) as caught:
                get_database_url()

        message = str(caught.exception)
        self.assertIn("DATABASE_URL", message)
        self.assertIn("postgresql+psycopg://", message)

    def test_url_is_read_verbatim_from_the_environment(self) -> None:
        url = "postgresql+psycopg://someone:secret@db.example:5432/metacog"

        with mock.patch.dict(os.environ, {"DATABASE_URL": url}):
            self.assertEqual(get_database_url(), url)


@unittest.skipUnless(
    TEST_DATABASE_URL,
    "set TEST_DATABASE_URL to a throwaway pgvector database to run storage tests",
)
class VectorStoreTests(unittest.TestCase):
    """Real PostgreSQL + pgvector behaviour, schema and constraints included."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = create_db_engine(TEST_DATABASE_URL)
        drop_schema(cls.engine)
        create_schema(cls.engine)
        cls.store = VectorStore(cls.engine)

    @classmethod
    def tearDownClass(cls) -> None:
        drop_schema(cls.engine)
        cls.engine.dispose()

    def setUp(self) -> None:
        # One document id per test, so tests share the table without colliding.
        self.doc = self._testMethodName

    def _embedded(self, index: int = 1, page: int = 1, **kwargs) -> EmbeddedChunk:
        kwargs.setdefault("text", f"chunk {index} text")
        kwargs.setdefault("char_start", index * 10)
        kwargs.setdefault("seed", index + 1)
        return make_embedded(
            self.doc, page_number=page, chunk_index=index, **kwargs
        )

    # -- insertion ---------------------------------------------------------- #
    def test_batch_insert_writes_every_chunk(self) -> None:
        chunks = [self._embedded(index, page=(index - 1) // 2 + 1) for index in range(1, 6)]

        self.assertEqual(self.store.insert_chunks(chunks), len(chunks))
        self.assertEqual(self.store.count_chunks(document_id=self.doc), len(chunks))

    def test_batching_splits_rows_across_statements(self) -> None:
        chunks = [self._embedded(index) for index in range(1, 12)]

        self.assertEqual(self.store.insert_chunks(chunks, batch_size=3), 11)
        self.assertEqual(self.store.count_chunks(document_id=self.doc), 11)

    def test_empty_batch_writes_nothing(self) -> None:
        self.assertEqual(self.store.insert_chunks([]), 0)
        self.assertEqual(self.store.count_chunks(document_id=self.doc), 0)

    # -- retrieval and metadata -------------------------------------------- #
    def test_retrieval_preserves_every_piece_of_metadata(self) -> None:
        chunk = self._embedded(
            7, page=12, text="Neural retrieval models rank passages.", char_start=340
        )
        self.store.insert_chunks([chunk])

        stored = self.store.get_chunk(chunk.chunk_id)

        self.assertIsNotNone(stored)
        assert stored is not None  # for type checkers
        self.assertEqual(stored.chunk_id, chunk.chunk_id)
        self.assertEqual(stored.document_id, self.doc)
        self.assertEqual(stored.page_number, 12)
        self.assertEqual(stored.chunk.chunk_index, 7)
        self.assertEqual(stored.chunk.text, chunk.chunk.text)
        self.assertEqual(stored.chunk.char_start, 340)
        self.assertEqual(stored.chunk.char_end, chunk.chunk.char_end)
        self.assertEqual(stored.chunk.char_count, chunk.chunk.char_count)
        self.assertEqual(stored.chunk.word_count, chunk.chunk.word_count)
        self.assertEqual(len(stored.embedding), EMBEDDING_DIMENSION)
        for stored_value, original in zip(stored.embedding, chunk.embedding):
            self.assertAlmostEqual(stored_value, original, places=6)

    def test_get_chunks_returns_document_order(self) -> None:
        for page, index in ((2, 3), (1, 1), (2, 2)):
            self.store.insert_chunks([self._embedded(index, page=page)])

        stored = self.store.get_chunks(document_id=self.doc)

        self.assertEqual([item.chunk.chunk_index for item in stored], [1, 2, 3])
        self.assertEqual([item.page_number for item in stored], [1, 2, 2])
        self.assertEqual([item.chunk_id for item in stored], [
            f"{self.doc}:1:1",
            f"{self.doc}:2:2",
            f"{self.doc}:2:3",
        ])

    def test_limit_and_offset_paginate_the_order(self) -> None:
        self.store.insert_chunks([self._embedded(index) for index in range(1, 6)])

        page = self.store.get_chunks(document_id=self.doc, limit=2, offset=2)

        self.assertEqual([item.chunk.chunk_index for item in page], [3, 4])

    def test_get_chunks_only_returns_the_requested_document(self) -> None:
        self.store.insert_chunks([self._embedded(1)])
        self.store.insert_chunks([make_embedded("another_document")])

        stored = self.store.get_chunks(document_id=self.doc)

        self.assertEqual([item.document_id for item in stored], [self.doc])

    def test_missing_chunk_returns_none(self) -> None:
        self.assertIsNone(self.store.get_chunk(f"{self.doc}:1:999"))

    # -- duplicates and constraints ---------------------------------------- #
    def test_duplicate_chunk_ids_are_skipped_by_default(self) -> None:
        self.assertEqual(self.store.insert_chunks([self._embedded(1), self._embedded(2)]), 2)

        inserted = self.store.insert_chunks(
            [self._embedded(1), self._embedded(2), self._embedded(3)]
        )

        self.assertEqual(inserted, 1)  # only the new chunk was written
        self.assertEqual(self.store.count_chunks(document_id=self.doc), 3)

    def test_duplicate_chunk_ids_can_raise_instead(self) -> None:
        self.store.insert_chunks([self._embedded(1)])

        with self.assertRaises(DuplicateChunkError):
            self.store.insert_chunks(
                [self._embedded(1), self._embedded(2)], on_conflict="error"
            )

        # The whole batch was rolled back, not partially written.
        self.assertEqual(self.store.count_chunks(document_id=self.doc), 1)

    def test_unique_constraint_lives_in_the_database(self) -> None:
        chunk = self._embedded(1)
        self.store.insert_chunks([chunk])

        with Session(self.engine) as session:
            session.add(
                ChunkRecord(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk.chunk_index,
                    chunk_text="bypassing the store",
                    char_start=0,
                    char_end=5,
                    embedding=list(chunk.embedding),
                )
            )
            with self.assertRaises(IntegrityError):
                session.commit()
            session.rollback()

        self.assertEqual(self.store.count_chunks(document_id=self.doc), 1)

    # -- embedding dimensions ---------------------------------------------- #
    def test_embedding_is_a_384_dimensional_pgvector_column(self) -> None:
        self.store.insert_chunks([self._embedded(1)])

        with self.engine.connect() as connection:
            dimensions = connection.execute(
                sa.text(
                    "SELECT vector_dims(embedding) FROM chunks "
                    "WHERE chunk_id = :chunk_id"
                ),
                {"chunk_id": self._embedded(1).chunk_id},
            ).scalar_one()
            column_type = connection.execute(
                sa.text(
                    "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                    "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
                )
            ).scalar_one()

        self.assertEqual(dimensions, EMBEDDING_DIMENSION)
        self.assertEqual(column_type, f"vector({EMBEDDING_DIMENSION})")

    def test_wrong_width_embedding_is_rejected_before_writing(self) -> None:
        chunk = self._embedded(1)
        broken = EmbeddedChunk.model_construct(
            chunk=chunk.chunk, embedding=(0.1, 0.2, 0.3)
        )

        with self.assertRaises(ValueError) as caught:
            self.store.insert_chunks([broken])

        self.assertIn(chunk.chunk_id, str(caught.exception))
        self.assertEqual(self.store.count_chunks(document_id=self.doc), 0)

    # -- argument validation ----------------------------------------------- #
    def test_non_embedded_chunk_items_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.store.insert_chunks([{"chunk_id": "not-a-chunk"}])  # type: ignore[list-item]

    def test_invalid_arguments_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.insert_chunks([self._embedded(1)], on_conflict="replace")
        with self.assertRaises(ValueError):
            self.store.insert_chunks([self._embedded(1)], batch_size=0)
        with self.assertRaises(ValueError):
            self.store.get_chunks(limit=0)
        with self.assertRaises(ValueError):
            self.store.get_chunks(offset=-1)
        with self.assertRaises(ValueError):
            self.store.get_chunk("  ")


if __name__ == "__main__":
    unittest.main()
