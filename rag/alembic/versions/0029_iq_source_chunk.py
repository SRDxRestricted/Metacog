"""Add interview_questions.source_chunk_id, the grounding link from the schema.

Revision ID: 0029_iq_source_chunk
Revises: 0028_interview_evaluations

(The id is short because ``alembic_version.version_num`` is ``varchar(32)``;
``0029_interview_question_source_chunk`` does not fit and the upgrade aborts
before anything is written.)
Create Date: 2026-12-07

The schema diagram draws ``interview_questions.source_chunk_id → chunks.id``,
the passage a question was generated from, exactly as ``flashcards`` already
links the chunk a card was written from. That foreign key was missing, so this
revision adds the column, its foreign key and its index. Nothing else changes and
no data is rewritten.

Details
-------
* **``chunks.id`` is the BIGINT surrogate**, not the ``chunk_id`` citation string
  (``"handbook:1:1"``): `chunks` is the pre-existing RAG table whose primary key
  is the integer, and the citation string is not unique by construction.
* **Nullable, ``ON DELETE SET NULL``.** A question is not deleted because the
  passage it came from was, and a hand-written or partially grounded question has
  no chunk at all. This mirrors ``fk_flashcards_source_chunk_id_chunks``, the
  same link for study cards.
* **Indexed** (``ix_interview_questions_source_chunk_id``). PostgreSQL does not
  index foreign keys, and the ``SET NULL`` on a chunk delete would otherwise scan
  the whole table to find the rows to rewrite; the same read ("questions drawn
  from this passage") uses it.

``downgrade`` drops the index, the foreign key and the column, leaving
``interview_questions`` as revision ``0028`` had it.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0029_iq_source_chunk"
down_revision = "0028_interview_evaluations"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "interview_questions",
        sa.Column("source_chunk_id", sa.BigInteger(), nullable=True),
    )
    op.create_foreign_key(
        "fk_interview_questions_source_chunk_id_chunks",
        "interview_questions",
        "chunks",
        ["source_chunk_id"],
        ["id"],
        # A question outlives the passage it was generated from.
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_interview_questions_source_chunk_id",
        "interview_questions",
        ["source_chunk_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_interview_questions_source_chunk_id", table_name="interview_questions"
    )
    op.drop_constraint(
        "fk_interview_questions_source_chunk_id_chunks",
        "interview_questions",
        type_="foreignkey",
    )
    op.drop_column("interview_questions", "source_chunk_id")
