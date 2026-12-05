"""Create the chunks table with a pgvector embedding column.

Revision ID: 0001_chunks
Revises:
Create Date: 2026-12-02

The extension is created first so the ``vector(384)`` column type exists. It is
deliberately not dropped in ``downgrade``: other schemas may use it, and
dropping an extension is a database-wide action.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0001_chunks"
down_revision = None
branch_labels = None
depends_on = None

EMBEDDING_DIMENSION = 384


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "chunks",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("chunk_id", sa.String(length=255), nullable=False),
        sa.Column("document_id", sa.String(length=255), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("chunk_text", sa.Text(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIMENSION), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("chunk_id", name="uq_chunks_chunk_id"),
        sa.CheckConstraint("page_number >= 1", name="ck_chunks_page_number_positive"),
        sa.CheckConstraint("chunk_index >= 1", name="ck_chunks_chunk_index_positive"),
        sa.CheckConstraint("char_start >= 0", name="ck_chunks_char_start_non_negative"),
        sa.CheckConstraint("char_end > char_start", name="ck_chunks_char_range_valid"),
        sa.CheckConstraint("length(chunk_text) > 0", name="ck_chunks_text_not_blank"),
    )
    op.create_index("ix_chunks_document_id", "chunks", ["document_id"])
    op.create_index(
        "ix_chunks_document_order",
        "chunks",
        ["document_id", "page_number", "chunk_index"],
    )
    # Cosine HNSW index: the vectors are unit length, and the next stage will
    # rank by cosine distance. Building it now keeps the table empty/fast.
    op.create_index(
        "ix_chunks_embedding_hnsw",
        "chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    # Dropping the table drops its indexes (including the HNSW one) with it,
    # so this works even if an index was already removed by hand.
    op.drop_table("chunks")
