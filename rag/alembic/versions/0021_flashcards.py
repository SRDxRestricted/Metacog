"""Create the flashcards table.

Revision ID: 0021_flashcards
Revises: 0020_topic_mastery
Create Date: 2026-12-06

One study card: a prompt and its answer, owned by a workspace and an author and
optionally traceable to the document chunk it was written from. The review
tables (``review_schedule``, ``flashcard_reviews``) are deliberately **not**
created here.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``. A card has no natural key:
  the same prompt may legitimately appear twice, and an author may rewrite one
  in place.
* ``workspace_id`` — NOT NULL, foreign key to ``workspaces.id``: the deck a card
  belongs to.
* ``created_by`` — NOT NULL, foreign key to ``users.id``, the
  ``auth.users``-aligned profile, so the ``sub`` a request carries is already a
  valid author.
* ``source_chunk_id`` — nullable ``BIGINT``, foreign key to ``chunks.id``.
  **``chunks.id`` is the surrogate key; ``chunks.chunk_id`` is the readable
  ``document_id:page:index`` citation string and is never referenced here.**
  Nullable because a card may be written by hand with no source at all, and
  because deleting the chunk must leave the card intact.
* ``front_text`` — NOT NULL ``TEXT``: the prompt. Two ``TEXT`` columns rather
  than one delimited blob, matching the ``Flashcard`` shape the frontend already
  produces (``front`` / ``back`` in
  ``frontend/src/lib/assistant.ts``), so each side stays addressable and neither
  has a length bound worth enforcing.
* ``back_text`` — NOT NULL ``TEXT``: the answer, a copy the card owns.
* ``created_at`` — NOT NULL timestamptz, default ``CURRENT_TIMESTAMP``. A card
  is an object, not a running figure, so one timestamp suffices; revision state
  belongs to the review tables added later.

No generator is added
---------------------
Flashcard generation exists only in the browser today
(``frontend/src/lib/llm.ts`` builds ``cards`` for the studio UI); the RAG stages
stop at grounded answers. This migration therefore stores cards and invents no
format, prompt or generator.

Delete behaviour
----------------
* ``workspace_id`` → ``NO ACTION``: deleting a workspace with cards is refused,
  the same guard ``documents`` and ``quizzes`` use.
* ``created_by`` → ``NO ACTION``: a card keeps its author.
* ``source_chunk_id`` → ``ON DELETE SET NULL``: re-ingesting or removing a
  document deletes its chunks, and that must not destroy cards a person still
  wants. ``SET NULL`` keeps the card and forgets only its provenance —
  ``CASCADE`` would erase study material as a side effect of a re-index, and
  ``NO ACTION`` would make deleting one chunk fail because a card cites it. The
  card text is a copy, not a projection of the chunk, so it loses nothing.

Indexes
-------
``ix_flashcards_workspace_id`` (a workspace's deck),
``ix_flashcards_created_by`` (a user's cards) and
``ix_flashcards_source_chunk_id`` ("which cards cite this chunk" — also the
lookup ``SET NULL`` performs when a chunk is deleted). No unique constraint
prefixes any of them, and PostgreSQL does not index foreign keys, so each is
needed.

Nothing existing is altered: no chunk, embedding or index is touched.
``downgrade`` drops the three indexes and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0021_flashcards"
down_revision = "0020_topic_mastery"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "flashcards",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=False),
        # chunks.id is BIGINT; chunks.chunk_id is a string and is not a key.
        sa.Column("source_chunk_id", sa.BigInteger(), nullable=True),
        sa.Column("front_text", sa.Text(), nullable=False),
        sa.Column("back_text", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_flashcards_workspace_id_workspaces",
            # A workspace cleanup must not delete a user's cards.
            ondelete="NO ACTION",
        ),
        sa.ForeignKeyConstraint(
            ["created_by"],
            ["users.id"],
            name="fk_flashcards_created_by_users",
            ondelete="NO ACTION",
        ),
        sa.ForeignKeyConstraint(
            ["source_chunk_id"],
            ["chunks.id"],
            name="fk_flashcards_source_chunk_id_chunks",
            # Removing a chunk must not destroy the cards written from it.
            ondelete="SET NULL",
        ),
    )
    op.create_index("ix_flashcards_workspace_id", "flashcards", ["workspace_id"])
    op.create_index("ix_flashcards_created_by", "flashcards", ["created_by"])
    op.create_index(
        "ix_flashcards_source_chunk_id", "flashcards", ["source_chunk_id"]
    )


def downgrade() -> None:
    op.drop_index("ix_flashcards_source_chunk_id", table_name="flashcards")
    op.drop_index("ix_flashcards_created_by", table_name="flashcards")
    op.drop_index("ix_flashcards_workspace_id", table_name="flashcards")
    op.drop_table("flashcards")
