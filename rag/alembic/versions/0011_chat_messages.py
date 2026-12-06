"""Create the chat_messages table.

Revision ID: 0011_chat_messages
Revises: 0010_chat_sessions
Create Date: 2026-12-05

One row per turn inside a :class:`chat_sessions` row: the user's question, the
assistant's answer, or a system instruction. The session row is the header; this
is the transcript. ``chat_message_sources`` (the chunks a given answer cited) is
deliberately **not** created here and is the next table.

Columns
-------
* ``id`` — UUID primary key, filled by PostgreSQL's ``gen_random_uuid()`` so a
  row inserted from pgAdmin or a script also gets one. Surrogate, like every
  other id here: a turn has no stable natural key.
* ``session_id`` — NOT NULL, foreign key to ``chat_sessions.id``. The session
  this turn belongs to; see the delete behaviour below.
* ``role`` — NOT NULL ``varchar(50)``, and deliberately **not** CHECK-constrained.
  The values written are ``('system', 'user', 'assistant')`` — the exact names
  ``src/llm_service.py`` already sends in the chat-completions payload and reads
  back from ``choices[0].message.role``, so the database and the provider share
  one vocabulary. The frontend's ``ChatMessage.role`` type is
  ``"user" | "ai"``; ``"ai"`` is a display alias for ``"assistant"`` and is
  mapped at the API boundary, because storing two spellings of the same turn
  would make every transcript query need a ``CASE``.
  The chat-completions format has roles this application does not emit yet
  (``tool``, ``function``, provider-specific ones), so no CHECK is added: the
  table records what was said, and a closed list would make adding a role an
  ``ALTER TABLE`` with a full validation scan. Requirement honoured: no
  unnecessary restriction.
* ``content`` — NOT NULL, TEXT. The message itself, and the only place the text
  lives: the payload's ``message.content`` is stored here, *not* in
  ``metadata``. ``text`` rather than ``varchar`` because an answer can be long
  and PostgreSQL treats the two identically; a length limit would only be able
  to truncate.
* ``model_name`` — nullable ``varchar(255)``. The model that produced an
  ``assistant`` turn (the same value ``Answer.model_name`` already carries from
  ``llm_service.model_name``). NULL for ``user`` and ``system`` turns, which no
  model wrote — a default would fabricate provenance. Kept per message, not per
  session, so a conversation that outlives a model change still says which model
  wrote which answer.
* ``metadata`` — nullable JSONB, for facts *about* the turn rather than its text:
  token counts, latency, finish reason, retry count, the citation-verification
  outcome. Same reasoning as ``documents.metadata``: per-provider details differ,
  so they do not each get a column. The Python attribute is ``msg_metadata``
  (``Base.metadata`` is SQLAlchemy's registry); the column name is unchanged.
* ``created_at`` — NOT NULL timestamptz, default ``CURRENT_TIMESTAMP``. What
  orders a transcript. No ``updated_at``: history is append-only here, so an
  edited answer is a new row, not a silent rewrite.

Delete behaviour: ``ON DELETE CASCADE``
---------------------------------------
The same rule ``document_ingestion_jobs`` uses, for the same reason. A message
is not data in its own right — it is the content of exactly one session, it is
never cited by anything, and it must never be what makes a chat undeletable.
With ``NO ACTION`` a session could not be removed until every turn had been
deleted by hand, which no caller would do.

This cascade goes **one level only**. ``chat_sessions`` keeps ``NO ACTION`` from
``workspaces`` and ``users`` (``0010``), so deleting a workspace or a user is
still refused while conversations exist, and chat history is lost only when a
session is deleted deliberately. Nothing in this migration touches
``chat_sessions``, ``chunks``, ``documents`` or the RAG code.

Index
-----
``ix_chat_messages_session_id``. PostgreSQL does not index foreign keys, and
every read of a transcript filters on it ("the messages of this session"), as
does the ``ON DELETE CASCADE`` check.

``downgrade`` drops the index and the table. Only chat messages are lost;
``chat_sessions`` and everything above it is untouched.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0011_chat_messages"
down_revision = "0010_chat_sessions"
branch_labels = None
depends_on = None

#: Documented for readers of this migration; the column is intentionally not
#: constrained to this tuple (see the module docstring).
CHAT_MESSAGE_ROLES = ("system", "user", "assistant")


def upgrade() -> None:
    op.create_table(
        "chat_messages",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("role", sa.String(length=50), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("model_name", sa.String(length=255), nullable=True),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["chat_sessions.id"],
            name="fk_chat_messages_session_id_chat_sessions",
            # A turn is the content of its session: it goes with the session
            # instead of blocking its deletion (documented above).
            ondelete="CASCADE",
        ),
    )
    # PostgreSQL does not index foreign keys; transcript reads and the cascade
    # check both filter on session_id.
    op.create_index("ix_chat_messages_session_id", "chat_messages", ["session_id"])


def downgrade() -> None:
    # Named explicitly so a half-applied upgrade can still be rolled back; the
    # table drop below would remove the index anyway.
    op.drop_index("ix_chat_messages_session_id", table_name="chat_messages")
    op.drop_table("chat_messages")
