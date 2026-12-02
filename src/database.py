"""Database configuration and schema — stage 4 of the Metacog pipeline.

Defines the ``chunks`` table (SQLAlchemy 2.0 declarative, with a pgvector
column) and the engine/session plumbing read from environment variables. It
opens no connection at import time: importing this module is free, and a URL
is only required when an engine is actually built.

Design notes
------------
* **Credentials come from the environment only.** ``DATABASE_URL`` is read at
  call time and never defaulted to a user/password, so nothing secret is in
  source. ``.env`` is loaded if present (without overriding real environment
  variables) because the rest of the project documents its settings there.
* **``chunk_id`` is the natural key.** The surrogate ``id`` keeps the primary
  key small and stable, while ``UNIQUE (chunk_id)`` is what makes ingestion
  idempotent: a document can be re-ingested without creating twins, and the
  constraint (not application code) is what guarantees it.
* **``vector(384)`` is enforced by PostgreSQL, not just by Python.**
  ``pgvector`` rejects a wrong-width vector at write time, so a row can never
  hold a truncated or padded embedding.
* **HNSW with ``vector_cosine_ops``** is created now even though search is not
  implemented yet: vectors are normalised at embed time, so cosine is the
  metric the next stage will use, and building the index on an empty table is
  cheap. Dropping and recreating it later would be more expensive.
* **Checks mirror the ``Chunk`` invariants** (1-based page and index,
  non-negative start, ``char_end > char_start``, non-blank text). These are
  cheap and stop a hand-written row from being unreadable by
  :class:`~src.chunking.Chunk`, which validates on construction.
* **Keyword search is a generated column, not a trigger.** ``search_vector``
  is ``to_tsvector('english', chunk_text)`` computed by PostgreSQL (``STORED``)
  from the text itself, so it can never drift out of date and every existing
  row gained one when migration ``0002`` ran. A GIN index makes the ``@@``
  match and ranking fast; the application never writes the column, and no
  extra infrastructure (Elasticsearch, a separate search table) is needed.
* **Alembic owns the deployed schema.** :func:`create_schema` exists for
  throwaway/test databases; production schema changes go through
  ``alembic/versions``.

Example
-------
>>> from src.database import create_db_engine
>>> from src.vector_store import VectorStore
>>> store = VectorStore(create_db_engine())
>>> store.count_chunks()
0
"""

from __future__ import annotations

import os
from datetime import datetime

from dotenv import load_dotenv
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from src.embedding_service import EMBEDDING_DIMENSION

__all__ = [
    "Base",
    "ChunkRecord",
    "create_db_engine",
    "create_schema",
    "drop_schema",
    "TSVECTOR_CONFIG",
    "get_database_url",
    "session_factory",
]

# Settings live in .env / the real environment; real environment wins.
load_dotenv()

#: Table holding one row per embedded chunk.
CHUNKS_TABLE = "chunks"

#: PostgreSQL text-search configuration used to index ``chunk_text``. The
#: ``english`` dictionary stems words ("networks" matches "network") and drops
#: stop words. It is part of ``search_vector``'s definition, so changing it
#: means a new migration that rewrites the generated column.
TSVECTOR_CONFIG = "english"


class Base(DeclarativeBase):
    """Declarative base; ``alembic/env.py`` migrates this metadata."""


class ChunkRecord(Base):
    """One embedded chunk: the chunk's text, provenance and its vector."""

    __tablename__ = CHUNKS_TABLE
    __table_args__ = (
        UniqueConstraint("chunk_id", name="uq_chunks_chunk_id"),
        CheckConstraint("page_number >= 1", name="ck_chunks_page_number_positive"),
        CheckConstraint("chunk_index >= 1", name="ck_chunks_chunk_index_positive"),
        CheckConstraint("char_start >= 0", name="ck_chunks_char_start_non_negative"),
        CheckConstraint("char_end > char_start", name="ck_chunks_char_range_valid"),
        CheckConstraint("length(chunk_text) > 0", name="ck_chunks_text_not_blank"),
        Index("ix_chunks_document_id", "document_id"),
        # Ordered reads of one document: page order, then chunk order.
        Index(
            "ix_chunks_document_order",
            "document_id",
            "page_number",
            "chunk_index",
        ),
        # Keyword search (stage 6): GIN answers ``search_vector @@ tsquery``
        # without scanning the table, the same way HNSW answers <=> ordering.
        Index(
            "ix_chunks_search_vector_gin",
            "search_vector",
            postgresql_using="gin",
        ),
        # Approximate cosine search for the retrieval stage, built now while
        # the table is empty. Vectors are unit length, so cosine == dot product.
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    chunk_id: Mapped[str] = mapped_column(String(255), nullable=False)
    document_id: Mapped[str] = mapped_column(String(255), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    # Lexemes of chunk_text, maintained by PostgreSQL; never written by us.
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed(f"to_tsvector('{TSVECTOR_CONFIG}', chunk_text)", persisted=True),
        nullable=False,
    )
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(
        Vector(EMBEDDING_DIMENSION), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<ChunkRecord {self.chunk_id!r} page={self.page_number} "
            f"index={self.chunk_index}>"
        )


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def get_database_url() -> str:
    """Return ``DATABASE_URL``, or explain how to set it.

    Raises:
        RuntimeError: when the variable is unset or blank. There is no default
            URL on purpose — a built-in user/password would be a hardcoded
            credential.
    """
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Point it at a PostgreSQL database with "
            "the pgvector extension, for example:\n"
            "  DATABASE_URL=postgresql+psycopg://USER:PASSWORD@localhost:5432/metacog\n"
            "Copy .env.example to .env to keep it out of your shell history."
        )
    return url


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc


def create_db_engine(url: str | None = None) -> Engine:
    """Build an engine for ``url`` (default: ``DATABASE_URL``).

    Pool sizing and SQL echo come from ``DB_POOL_SIZE``,
    ``DB_POOL_MAX_OVERFLOW`` and ``DB_ECHO``. ``pool_pre_ping`` makes a long
    lived process recover from a database restart instead of failing the next
    request.
    """
    return create_engine(
        url or get_database_url(),
        echo=_env_flag("DB_ECHO"),
        pool_size=_env_int("DB_POOL_SIZE", 5),
        max_overflow=_env_int("DB_POOL_MAX_OVERFLOW", 10),
        pool_pre_ping=True,
    )


def session_factory(engine: Engine):
    """Return a ``sessionmaker`` bound to ``engine``."""
    from sqlalchemy.orm import sessionmaker

    return sessionmaker(bind=engine, expire_on_commit=False)


# --------------------------------------------------------------------------- #
# Schema helpers (tests and throwaway databases; Alembic owns deployments)
# --------------------------------------------------------------------------- #
def create_schema(engine: Engine) -> None:
    """Create the pgvector extension and every table in one go."""
    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)


def drop_schema(engine: Engine) -> None:
    """Drop every table this metadata knows about (leaves the extension)."""
    Base.metadata.drop_all(engine)
