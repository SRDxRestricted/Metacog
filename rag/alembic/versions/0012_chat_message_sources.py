"""Create the chat_message_sources table.

Revision ID: 0012_chat_message_sources
Revises: 0011_chat_messages
Create Date: 2026-12-06

The evidence behind an answer: one row per ``(chat message, chunk)`` pair, with
the position and the two scores the retrieval pipeline gave that chunk. Batches
of chat history, ``chat_sessions`` → ``chat_messages`` → here, end with this
table.

Columns
-------
* ``message_id`` — UUID, NOT NULL, foreign key to ``chat_messages.id``, and the
  *first half of the primary key*.
* ``chunk_id`` — **BIGINT**, NOT NULL, foreign key to **``chunks.id``**, and the
  second half of the primary key. ``chunks`` carries two identifiers: the
  ``bigint`` surrogate ``id`` (its primary key) and a ``varchar(255)``
  ``chunk_id`` that is the readable citation handle
  (``document_id:page_number:chunk_index``, unique). This column references the
  **surrogate**, per the design: it is the stable key a join and the cascade
  use. ``chunks.chunk_id`` is deliberately *not* referenced — it is content
  that appears in citation text, and the application resolves its string to
  ``chunks.id`` via ``uq_chunks_chunk_id`` when it writes a source row.
  Nothing in ``chunks`` is altered by this migration: its primary key stays
  ``bigint``, ``embedding`` stays ``VECTOR(384)``, ``search_vector`` stays a
  generated ``TSVECTOR``, and the HNSW and GIN indexes are untouched (no
  ``DROP``/``ALTER`` on ``chunks`` appears in this file at all).
* ``rank`` — nullable INTEGER, the 1-based position of the chunk among those
  supplied to the model (1 = best), mirroring
  ``AnswerSource.rank``. Nullable, not defaulted to 0: an unranked source has
  no position, and 0 would be a position that never occurs.
* ``hybrid_score`` — nullable ``double precision``. The stage-6 fused score: the
  reciprocal-rank-fusion sum ``Σ 1/(60 + rank(c))`` that
  ``HybridRetriever`` reports as ``RetrievedChunk.similarity`` and
  ``AnswerSource`` calls ``retrieval_score``. Positions, not distances, so it is
  comparable only within one question.
* ``rerank_score`` — nullable ``double precision``. The stage-7 cross-encoder
  logit; unbounded, not a probability, comparable only within one question.
  Both scores are ``double precision`` because they are computed as Python
  floats — the widest IEEE-754 binary float, exact for what was computed, so no
  extra rounding appears at the database, and NULL is representable for a
  retrieval-only write path.

Primary key
-----------
``PRIMARY KEY (message_id, chunk_id)``. A source is a *link*, not an entity, so
the pair is its identity: there is no surrogate ``id`` to invent, the key
enforces "one message lists a chunk once" (the same evidence cannot be counted
twice), and the row can never be orphaned from either end. It also means no
separate unique constraint is needed.

Indexes
-------
* The primary key indexes ``(message_id, chunk_id)``; its leading column serves
  "the sources of this message" and the message-side cascade, so **no separate
  ``message_id`` index** is created — it would duplicate the left side of the
  primary key's B-tree and only add write cost.
* ``ix_chat_message_sources_chunk_id`` on ``chunk_id``. Reading "which answers
  cited this chunk" and the chunk-side cascade have no usable index otherwise,
  and PostgreSQL does not index foreign keys.

Delete behaviour
----------------
Both foreign keys are ``ON DELETE CASCADE``, and only the association is lost —
the case the design asks to consider. A source row is a link; the message and
the chunk are the data:

* Deleting an assistant message — directly, or through its session
  (``0011``) or a deliberately deleted session — drops that answer's citation
  rows, because they belong to it, and never touches ``chunks``.
* Deleting a chunk (a document is re-ingested, which deletes and rewrites its
  chunks) drops the links pointing at it and never touches the answers. With
  ``NO ACTION`` ordinary re-ingestion would fail while any chat still cited an
  old chunk — that would break retrieval rather than protect it.

The acknowledged cost: after a re-ingest, a stored answer keeps its text but
loses the row that proved which chunk it came from. If provenance must outlive
re-ingestion, the durable copy is a snapshot in ``chat_messages.metadata``
(document id, page, quoted span) — not a second foreign key. Nothing above this
table changes: ``chat_messages`` and ``chat_sessions`` keep their own rules
(``chat_sessions`` is still ``NO ACTION`` from workspaces and users, so a
workspace with conversations is still refused).

``downgrade`` drops the index and the table; no message, session or chunk row is
touched.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0012_chat_message_sources"
down_revision = "0011_chat_messages"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chat_message_sources",
        # Composite key: a source is the pair (which message, which chunk), so
        # it has no identity of its own and no surrogate id. NOT NULL follows
        # from the primary key.
        sa.Column("message_id", postgresql.UUID(as_uuid=True), nullable=False),
        # bigint -> chunks.id (the surrogate primary key), not chunks.chunk_id
        # (the varchar citation handle).
        sa.Column("chunk_id", sa.BigInteger(), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=True),
        sa.Column("hybrid_score", sa.Double(), nullable=True),
        sa.Column("rerank_score", sa.Double(), nullable=True),
        sa.PrimaryKeyConstraint("message_id", "chunk_id"),
        sa.ForeignKeyConstraint(
            ["message_id"],
            ["chat_messages.id"],
            name="fk_chat_message_sources_message_id_chat_messages",
            # Part of the message: it goes when the message goes.
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["chunks.id"],
            name="fk_chat_message_sources_chunk_id_chunks",
            # The link goes when the chunk is rewritten on re-ingest; the
            # message and every other source stay.
            ondelete="CASCADE",
        ),
    )
    # The primary key's leading column covers message_id lookups, so only the
    # chunk side needs its own index (reads and the chunk-side cascade).
    op.create_index(
        "ix_chat_message_sources_chunk_id", "chat_message_sources", ["chunk_id"]
    )


def downgrade() -> None:
    op.drop_index(
        "ix_chat_message_sources_chunk_id", table_name="chat_message_sources"
    )
    op.drop_table("chat_message_sources")
