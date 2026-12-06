"""Create the quizzes table.

Revision ID: 0013_quizzes
Revises: 0012_chat_message_sources
Create Date: 2026-12-06

The header of a quiz: the thing a workspace lists and a user opens. Questions
(``questions``, ``question_options``, ``quiz_question_sources``) and runs
through them (``quiz_attempts``, ``quiz_attempt_answers``) are separate tables
and are deliberately **not** created here.

Columns
-------
* ``id`` — UUID primary key, filled by ``gen_random_uuid()`` so a row inserted
  from pgAdmin or a script also gets one. Surrogate, like every other id here: a
  quiz has no stable natural key (its title is a label the author may repeat or
  change).
* ``workspace_id`` — NOT NULL, foreign key to ``workspaces.id``. The workspace a
  quiz belongs to, and the corpus it may be generated from. Indexed: PostgreSQL
  does not index foreign keys, and the quiz list of a workspace — as well as the
  delete check — filters on it.
* ``created_by`` — NOT NULL, foreign key to ``users.id``. The author. It points
  at the ``public.users`` profile whose key *is* ``auth.users.id`` (module 1), so
  the UUID a signed-in request carries in ``sub`` is already a valid value and
  no separate author table or email copy is needed. Indexed for \"quizzes I
  created\" and for the delete check.
* ``title`` — NOT NULL ``varchar(255)``. The topic the quiz was named after, and
  what a list of quizzes shows. A label, not a key: not unique. Unlike
  ``chat_sessions.title`` it is required, because a quiz is created after a
  topic is chosen rather than when an empty composer opens.
* ``status`` — NOT NULL ``varchar(50)``, default ``'draft'``, constrained by
  ``ck_quizzes_status_valid`` to ``('draft', 'active', 'archived')``:

  - ``draft`` — created, the questions are not final yet (generation pending or
    being revised);
  - ``active`` — the questions are set and the quiz is answerable;
  - ``archived`` — retired and hidden from the default list, kept so its
    questions and attempts stay readable.

  There is deliberately no ``completed``: a quiz can be attempted more than
  once, so \"finished\" is a fact about one attempt (``quiz_attempts``) and not
  about the quiz definition — the same reasoning that keeps ``chat_sessions``
  free of an ``updated_at``. The CHECK is built from the same tuple
  ``src.database.QUIZ_STATUSES`` uses, so a typo or a stray API value cannot
  store a state nothing understands, and a new state is one migration away.
* ``settings`` — nullable JSONB. Configuration only: ``difficulty``,
  ``question_count``, ``time_limit_seconds``, ``source_document_ids``,
  ``question_types``, whether explanations/citations are required — the knobs a
  generation call reads and the form shows. **Questions, options and answers are
  never stored here**; they are rows in the tables that follow, so each is
  keyed, gradable, citable and queryable on its own instead of hidden in a JSON
  blob. Nullable because a quiz may be created before settings are chosen;
  ``{}`` would claim choices were made.
* ``created_at`` / ``updated_at`` — NOT NULL timestamptz, default
  ``CURRENT_TIMESTAMP``. ``updated_at`` has no trigger: a status or settings
  change writes a new value explicitly, the rule ``documents`` already follows,
  so the writer that knows what changed is the one that stamps it.

Relationships
-------------
``workspaces.id → quizzes.workspace_id`` (one workspace, many quizzes) and
``users.id → quizzes.created_by`` (one author, many quizzes). Both are
``NO ACTION``, matching ``documents`` and ``chat_sessions``: a quiz is authored
content — generated questions and attempt history hang off it — so deleting a
workspace or a user that still has quizzes is refused rather than silently
destroying it, and removing such a workspace stays a deliberate two-step.

``created_by`` is attribution, not access control. Read/write access is decided
by ``workspace_members`` (the workspace creator, an ``owner``/``admin`` or a
plain ``member``); there is no composite foreign key to ``workspace_members``,
because it would forbid quizzes by an author later removed from the workspace
and would stop a workspace creator with no membership row from making one.

Nothing existing is altered: no earlier revision is edited, no model or table is
recreated, and ``chunks``, ``documents``, ``chat_*`` and the RAG pipeline are
untouched. ``downgrade`` drops the two indexes and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0013_quizzes"
down_revision = "0012_chat_message_sources"
branch_labels = None
depends_on = None

#: Kept in step with ``src.database.QUIZ_STATUSES``; the CHECK below is built
#: from it so the constraint and the Python tuple cannot drift.
QUIZ_STATUSES = ("draft", "active", "archived")

DEFAULT_QUIZ_STATUS = "draft"


def upgrade() -> None:
    op.create_table(
        "quizzes",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column(
            "status",
            sa.String(length=50),
            server_default=sa.text(f"'{DEFAULT_QUIZ_STATUS}'"),
            nullable=False,
        ),
        sa.Column("settings", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN (" + ", ".join(repr(s) for s in QUIZ_STATUSES) + ")",
            name="ck_quizzes_status_valid",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_quizzes_workspace_id_workspaces",
            # Authored content: the workspace cannot be deleted while it exists.
            ondelete="NO ACTION",
        ),
        sa.ForeignKeyConstraint(
            ["created_by"],
            ["users.id"],
            name="fk_quizzes_created_by_users",
            # Attribution, not cascade: a user with quizzes cannot be removed.
            ondelete="NO ACTION",
        ),
    )
    # PostgreSQL does not index foreign keys; both are query paths ("quizzes in
    # this workspace", "quizzes I created") and both are scanned by the delete
    # checks above.
    op.create_index("ix_quizzes_workspace_id", "quizzes", ["workspace_id"])
    op.create_index("ix_quizzes_created_by", "quizzes", ["created_by"])


def downgrade() -> None:
    op.drop_index("ix_quizzes_created_by", table_name="quizzes")
    op.drop_index("ix_quizzes_workspace_id", table_name="quizzes")
    op.drop_table("quizzes")
