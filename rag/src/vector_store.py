"""Persistent vector storage — stage 4 of the Metacog RAG pipeline.

Writes :class:`~src.embedding_service.EmbeddedChunk` objects into PostgreSQL
(pgvector) and reads them back. It stores and returns vectors; search, ranking
and generation belong to later stages.

Design notes
------------
* **Batches are one transaction.** ``insert_chunks`` writes every batch inside
  a single transaction, so a failure part-way leaves no partial document
  behind. Statements are split every ``batch_size`` rows (default 100) to stay
  well under PostgreSQL's 65,535 bind-parameter limit — a 384-dim vector plus
  seven scalar columns is ~391 parameters per row.
* **Incremental ingestion is idempotent.** The default
  ``on_conflict="skip"`` maps to ``INSERT ... ON CONFLICT (chunk_id) DO
  NOTHING``, so re-ingesting a document adds only what is new and returns the
  number of rows actually written. ``on_conflict="error"`` leaves the plain
  insert in place and translates the unique-violation into
  :class:`DuplicateChunkError` for callers that must not re-run.
* **``chunk_id`` is the conflict target**, not a surrogate id: it is the
  chunk's stable citation handle, so the same text on the same page cannot be
  stored twice even across processes.
* **Metadata is rebuilt into the real dataclasses.** Reads return
  :class:`~src.embedding_service.EmbeddedChunk` objects holding a fresh
  :class:`~src.chunking.Chunk`, so every downstream consumer sees exactly the
  same types and invariants the embedding stage produced.
* **Vectors round-trip as float32.** pgvector stores 4-byte floats, so a
  returned embedding equals the inserted one to float32 precision, not
  bit-for-bit; the tuple type and 384-length validation still apply.
* **Reads are ordered by citation.** ``get_chunks`` sorts by document, page
  and chunk index, so retrieved text reads in document order.

Example
-------
>>> from src.database import create_db_engine
>>> from src.vector_store import VectorStore
>>> store = VectorStore(create_db_engine())
>>> store.insert_chunks(embedded)            # duplicates are skipped
2
>>> store.get_chunk("handbook:12:7").page_number
12
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from src.chunking import Chunk
from src.database import ChunkRecord, create_db_engine, session_factory
from src.embedding_service import EMBEDDING_DIMENSION, EmbeddedChunk

__all__ = ["DuplicateChunkError", "VectorStore"]

#: Rows per INSERT statement. 100 * ~391 bind parameters ≈ 39k, safely under
#: PostgreSQL's 65,535 limit, while staying a single round trip per batch.
DEFAULT_BATCH_SIZE = 100


class DuplicateChunkError(RuntimeError):
    """A chunk_id already exists and ``on_conflict="error"`` was requested."""


class VectorStore:
    """CRUD for embedded chunks in a pgvector-backed PostgreSQL table."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or create_db_engine()
        self._sessions = session_factory(self.engine)

    # -- writes ------------------------------------------------------------- #
    def insert_chunks(
        self,
        chunks: Sequence[EmbeddedChunk],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        on_conflict: str = "skip",
    ) -> int:
        """Insert ``chunks``; return the number of rows actually written.

        Args:
            chunks: validated embeddings to persist.
            batch_size: rows per INSERT statement (bounds bind parameters).
            on_conflict: ``"skip"`` ignores chunks whose ``chunk_id`` already
                exists; ``"error"`` raises :class:`DuplicateChunkError`
                instead.

        Raises:
            TypeError: an item is not an :class:`EmbeddedChunk`.
            ValueError: an embedding is not 384-dimensional, or an argument is
                out of range.
            DuplicateChunkError: ``on_conflict="error"`` and a row exists.
        """
        if on_conflict not in {"skip", "error"}:
            raise ValueError(
                f'on_conflict must be "skip" or "error", got {on_conflict!r}'
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        items = list(chunks)
        for index, item in enumerate(items):
            if not isinstance(item, EmbeddedChunk):
                raise TypeError(
                    f"item at index {index} must be an EmbeddedChunk, got "
                    f"{type(item).__name__}"
                )
            # EmbeddedChunk already validates this; the check also covers
            # objects built with model_construct() or future looser types.
            if len(item.embedding) != EMBEDDING_DIMENSION:
                raise ValueError(
                    f"chunk {item.chunk_id} has a {len(item.embedding)}-"
                    f"dimensional embedding, expected {EMBEDDING_DIMENSION}"
                )

        if not items:
            return 0

        inserted = 0
        try:
            with self._sessions() as session, session.begin():
                for start in range(0, len(items), batch_size):
                    rows = [
                        self._to_row(item)
                        for item in items[start : start + batch_size]
                    ]
                    statement = pg_insert(ChunkRecord).values(rows)
                    if on_conflict == "skip":
                        statement = statement.on_conflict_do_nothing(
                            index_elements=[ChunkRecord.chunk_id]
                        )
                    # Count from RETURNING, not rowcount: a multi-row INSERT
                    # goes through the driver's executemany path, where the
                    # affected-row count is not dependable across drivers.
                    statement = statement.returning(ChunkRecord.chunk_id)
                    inserted += len(session.execute(statement).all())
        except IntegrityError as exc:
            raise DuplicateChunkError(
                "at least one chunk_id already exists in the chunks table "
                "(unique constraint uq_chunks_chunk_id); use on_conflict="
                '"skip" to ignore duplicates or delete the old rows first'
            ) from exc
        return inserted

    # -- reads -------------------------------------------------------------- #
    def get_chunk(self, chunk_id: str) -> EmbeddedChunk | None:
        """Return the stored chunk with ``chunk_id``, or ``None``."""
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string")

        with self._sessions() as session:
            record = session.scalar(
                select(ChunkRecord).where(ChunkRecord.chunk_id == chunk_id)
            )
            return None if record is None else self._to_embedded(record)

    def get_chunks(
        self,
        *,
        document_id: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[EmbeddedChunk]:
        """Return stored chunks in document order, optionally filtered.

        Ordered by ``document_id``, ``page_number`` and ``chunk_index`` so the
        result reads like the source document. ``limit``/``offset`` paginate
        that order.
        """
        if limit is not None and limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")

        statement = select(ChunkRecord).order_by(
            ChunkRecord.document_id,
            ChunkRecord.page_number,
            ChunkRecord.chunk_index,
            ChunkRecord.id,  # tie-break: makes the order total
        )
        if document_id is not None:
            statement = statement.where(ChunkRecord.document_id == document_id)
        if limit is not None:
            statement = statement.limit(limit)
        if offset:
            statement = statement.offset(offset)

        with self._sessions() as session:
            return [self._to_embedded(record) for record in session.scalars(statement)]

    def count_chunks(self, *, document_id: str | None = None) -> int:
        """Number of stored chunks, optionally for one document."""
        statement = select(func.count()).select_from(ChunkRecord)
        if document_id is not None:
            statement = statement.where(ChunkRecord.document_id == document_id)

        with self._sessions() as session:
            return int(session.scalar(statement) or 0)

    # -- mapping ------------------------------------------------------------ #
    @staticmethod
    def _to_row(item: EmbeddedChunk) -> dict[str, object]:
        """Flatten an :class:`EmbeddedChunk` into insert values."""
        chunk = item.chunk
        return {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "chunk_text": chunk.text,
            "char_start": chunk.char_start,
            "char_end": chunk.char_end,
            "embedding": list(item.embedding),
        }

    @staticmethod
    def _to_embedded(record: ChunkRecord) -> EmbeddedChunk:
        """Rebuild the pipeline's dataclasses from a stored row."""
        chunk = Chunk(
            document_id=record.document_id,
            page_number=record.page_number,
            chunk_index=record.chunk_index,
            text=record.chunk_text,
            char_start=record.char_start,
            char_end=record.char_end,
        )
        # pgvector returns a numpy array; convert to plain floats so the
        # result survives JSON and matches the embedding stage's contract.
        embedding = tuple(float(value) for value in record.embedding)
        return EmbeddedChunk(chunk=chunk, embedding=embedding)
