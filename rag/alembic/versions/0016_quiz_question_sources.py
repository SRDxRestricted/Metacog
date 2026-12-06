"""Create the quiz_question_sources table.

Revision ID: 0016_quiz_question_sources
Revises: 0015_question_options
Create Date: 2026-12-06

The citation trail of a generated question: one row per ``(question, chunk)``
pair, recording which passages the question and its answer were generated from.
The quiz counterpart of ``chat_message_sources``, with the same shape. Attempts
(``quiz_attempts``, ``quiz_attempt_answers``) are separate and are **not**
created here.

Columns
-------
* ``question_id`` — UUID, NOT NULL, foreign key to ``questions.id``, and the
  first half of the primary key.
* ``chunk_id`` — **BIGINT**, NOT NULL, foreign key to **``chunks.id``**, and the
  second half of the primary key. ``chunks`` carries two identifiers: the
  ``bigint`` surrogate ``id`` (its primary key) and a ``varchar(255)``
  ``chunk_id`` — the readable citation handle
  (``document_id:page_number:chunk_index``, unique). This column references the
  **surrogate**, as the design requires: it is the stable key a join and the
  cascade use, whereas the citation string is content that can be rebuilt from
  the chunk's own columns. ``chunks.chunk_id`` is deliberately *not* referenced;
  the writer resolves its string to ``chunks.id`` through ``uq_chunks_chunk_id``.
  Nothing in ``chunks`` is altered by this migration: the primary key stays
  ``bigint``, ``embedding`` stays ``VECTOR(384)``, ``search_vector`` stays a
  generated ``TSVECTOR``, and the HNSW and GIN indexes are untouched (no
  ``DROP``/``ALTER`` on ``chunks`` appears in this file).

Primary key
-----------
``PRIMARY KEY (question_id, chunk_id)``. A source is a *link*, not an entity, so
the pair is its identity: no surrogate id is invented, the key enforces "one
question lists a chunk once" (the same passage cannot be counted twice), and the
row can never be orphaned from either end. No separate unique constraint is
needed.

Index
-----
The primary key indexes ``(question_id, chunk_id)``; its leading column serves
"the sources of this question" and the question-side cascade, so **no separate
``question_id`` index** is created — it would duplicate the left side of the
primary key's B-tree and only add write cost.
``ix_quiz_question_sources_chunk_id`` covers the other direction ("which
questions did this chunk generate") and the chunk-side cascade, neither of which
has any usable index otherwise; PostgreSQL does not index foreign keys.

Delete behaviour
----------------
Both foreign keys are ``ON DELETE CASCADE``, and only the association is lost —
the row is a link; the question and the chunk are the data:

* Deleting a question — directly, or by deleting its quiz (``questions`` already
  cascades from ``quizzes``) — drops that question's citations, never a chunk.
* Deleting a chunk — a re-ingest deletes and rewrites a document's chunks —
  drops the links pointing at it, never the question or its options. With
  ``NO ACTION`` ordinary re-ingestion would fail while any question still cited
  an old chunk: that would break retrieval rather than protect it.

The acknowledged cost: after a re-ingest a question keeps its text but loses the
row that proved which passage it came from. If provenance must outlive
re-ingestion, the durable copy is a snapshot (document id, page, quoted span) on
the question — not a second foreign key.

Nothing above changes: ``questions`` still cascades from ``quizzes``, and
``quizzes`` keeps ``NO ACTION`` from workspaces and users. ``downgrade`` drops
the index and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0016_quiz_question_sources"
down_revision = "0015_question_options"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "quiz_question_sources",
        # Composite key: a source is the pair (which question, which chunk), so
        # it has no identity of its own and no surrogate id. NOT NULL follows
        # from the primary key.
        sa.Column("question_id", postgresql.UUID(as_uuid=True), nullable=False),
        # bigint -> chunks.id (the surrogate primary key), not chunks.chunk_id
        # (the varchar citation handle).
        sa.Column("chunk_id", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint("question_id", "chunk_id"),
        sa.ForeignKeyConstraint(
            ["question_id"],
            ["questions.id"],
            name="fk_quiz_question_sources_question_id_questions",
            # Part of the question: it goes when the question goes.
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["chunks.id"],
            name="fk_quiz_question_sources_chunk_id_chunks",
            # The link goes when the chunk is rewritten on re-ingest; the
            # question and everything else stay.
            ondelete="CASCADE",
        ),
    )
    # The primary key's leading column covers question_id lookups, so only the
    # chunk side needs its own index (reads and the chunk-side cascade).
    op.create_index(
        "ix_quiz_question_sources_chunk_id", "quiz_question_sources", ["chunk_id"]
    )


def downgrade() -> None:
    op.drop_index(
        "ix_quiz_question_sources_chunk_id", table_name="quiz_question_sources"
    )
    op.drop_table("quiz_question_sources")
