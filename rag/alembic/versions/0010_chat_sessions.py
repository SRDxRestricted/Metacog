"""Create the chat_sessions table.

Revision ID: 0010_chat_sessions
Revises: 0009_chunks_document_fk
Create Date: 2026-12-05

One row per chat conversation: the header of a chat, not its turns. A session
says *where* a conversation happened (which workspace) and *whose* it is (which
user), so retrieval can be scoped to the workspace's documents and the sidebar
can list a person's history without reading the transcript.

``chat_messages`` and ``chat_message_sources`` are deliberately **not** created
here. They are the next tables and will reference ``chat_sessions.id``.

Columns
-------
* ``id`` — UUID primary key, filled by PostgreSQL's ``gen_random_uuid()`` so a
  row inserted from pgAdmin or a script also gets an id. It is a surrogate key:
  nothing about a conversation is stable enough to be a natural key, and an
  opaque id also means the API never has to parse one.
* ``workspace_id`` — NOT NULL, foreign key to ``workspaces.id``. A chat answers
  only from the documents of its workspace, so a session with no workspace
  would have nothing to search and no way to scope retrieval.
* ``user_id`` — NOT NULL, foreign key to ``users.id``. The owner of the
  conversation. Keeping this separate from the workspace is what makes "my
  chats" a single indexed column and stops sharing a workspace from exposing
  somebody else's history.
* ``title`` — nullable ``varchar(255)``. A session is created when the composer
  opens, before there is a question to summarise, so "no title yet" must be
  representable. It is a sidebar label: not unique, not required.
* ``created_at`` — NOT NULL timestamptz, default ``CURRENT_TIMESTAMP``. Same
  choice as every other table here: correct even when the writer forgets it,
  and time-zone aware so ordering is unambiguous across regions. There is no
  ``updated_at``: once ``chat_messages`` exists, last activity is
  ``max(chat_messages.created_at)``, and a duplicated copy would need
  maintaining on every message insert and could drift out of date.

Delete behaviour: ``NO ACTION`` on both keys
--------------------------------------------
Matching ``workspaces``, ``workspace_members`` and ``documents``. Chat history
is user content, so deleting a workspace or a user that still has conversations
is **refused** rather than silently cascading the transcript away. Removing such
a workspace is a deliberate two-step: delete its sessions, then the workspace.
``users.id`` itself cascades from ``auth.users`` (``0006_auth_link``), so an auth
user deletion is refused here while any session survives — the intended guard,
not an obstacle to work around.

Indexes
-------
``ix_chat_sessions_workspace_id`` and ``ix_chat_sessions_user_id``. PostgreSQL
does not index foreign keys automatically, and both columns are filtered on
directly ("sessions in this workspace", "this user's sessions") and scanned by
the two ``NO ACTION`` delete checks.

Workspace membership is not enforced here
-----------------------------------------
``workspace_members`` already holds ``(workspace_id, user_id)``, so a composite
foreign key to it would prove the user may read the workspace. It is
deliberately absent: it would forbid keeping history for a user later removed
from the workspace (the sessions would have to be deleted first), and it would
stop a workspace's creator from chatting until a membership row happened to
exist. Authorisation is applied per request by the API; this table records the
facts.

``downgrade`` drops the two indexes and the table. Only chat session headers are
lost; ``workspaces``, ``users``, ``documents`` and ``chunks`` are untouched.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0010_chat_sessions"
down_revision = "0009_chunks_document_fk"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chat_sessions",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=True),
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
            name="fk_chat_sessions_workspace_id_workspaces",
            # Chat history is user content: deleting the workspace must not
            # take it silently. Delete the sessions explicitly, then the
            # workspace (documented in the module docstring).
            ondelete="NO ACTION",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_chat_sessions_user_id_users",
            ondelete="NO ACTION",
        ),
    )
    # PostgreSQL does not index foreign keys; both are filtered on directly and
    # are checked by the NO ACTION delete rules above.
    op.create_index("ix_chat_sessions_workspace_id", "chat_sessions", ["workspace_id"])
    op.create_index("ix_chat_sessions_user_id", "chat_sessions", ["user_id"])


def downgrade() -> None:
    # Named explicitly so a half-applied upgrade can still be rolled back; the
    # table drop below would remove the indexes anyway.
    op.drop_index("ix_chat_sessions_user_id", table_name="chat_sessions")
    op.drop_index("ix_chat_sessions_workspace_id", table_name="chat_sessions")
    op.drop_table("chat_sessions")
