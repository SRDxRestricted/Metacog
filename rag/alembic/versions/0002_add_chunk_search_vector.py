"""Add the full-text search vector and its GIN index.

Revision ID: 0002_fulltext
Revises: 0001_chunks
Create Date: 2026-12-02

``search_vector`` is a *generated* column: PostgreSQL computes
``to_tsvector('english', chunk_text)`` itself, so it cannot drift from the text
and no trigger or application code has to maintain it. Adding it rewrites the
table once and fills the lexemes for every existing row, which is the point —
chunks ingested before this migration are searchable immediately.

The GIN index is what makes ``search_vector @@ tsquery`` cheap: it stores the
lexemes, so a keyword lookup does not scan the table. The two-argument
``to_tsvector(regconfig, text)`` form is required here because the
single-argument form depends on ``default_text_search_config`` and is therefore
not immutable, while a generated column's expression must be.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0002_fulltext"
down_revision = "0001_chunks"
branch_labels = None
depends_on = None

TSVECTOR_CONFIG = "english"


def upgrade() -> None:
    op.add_column(
        "chunks",
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed(
                f"to_tsvector('{TSVECTOR_CONFIG}', chunk_text)", persisted=True
            ),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_chunks_search_vector_gin",
        "chunks",
        ["search_vector"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    # Dropping the column would drop the index with it; the index is named
    # explicitly so a partially applied upgrade can still be rolled back.
    op.drop_index("ix_chunks_search_vector_gin", table_name="chunks")
    op.drop_column("chunks", "search_vector")
