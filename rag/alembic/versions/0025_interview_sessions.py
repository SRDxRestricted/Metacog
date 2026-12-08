"""Create the interview_sessions table.

Revision ID: 0025_interview_sessions
Revises: 0024_flashcard_reviews
Create Date: 2026-12-07

Module 6: one row per mock-interview sitting. A session belongs to a workspace
and a user, may name the uploaded résumé it was built from, and records when it
started, when it finished and where it stands. No transcript or report table is
created here, and nothing existing is altered.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``, like every table in this
  module.
* ``workspace_id`` — NOT NULL, foreign key to ``workspaces.id``, indexed. A
  session is scoped to one workspace, so "this workspace's practice history"
  needs no nullable branch.
* ``user_id`` — NOT NULL, foreign key to ``users.id``, indexed. Ownership, and
  the column "my sessions" filters on.
* ``resume_document_id`` — nullable, foreign key to ``documents.id``,
  ``ON DELETE SET NULL``. Not every run is built from a résumé, so the column
  is nullable; the sitting is the record and outlives the file, so deleting a
  document clears this pointer instead of refusing the delete or taking the
  session with it. Indexed because a ``SET NULL`` otherwise scans the whole
  child table to find the rows to rewrite.
* ``title`` — ``VARCHAR(255)`` NOT NULL, the project's length for a human name
  (``workspaces.name``, ``documents.file_name``).
* ``status`` — ``VARCHAR(50)`` NOT NULL, default ``'created'``, constrained to
  :data:`INTERVIEW_SESSION_STATUSES` (``created``, ``in_progress``,
  ``completed``, ``abandoned``). ``created`` is the honest default: the row
  exists before anyone speaks. ``abandoned`` keeps a sitting somebody left as a
  record rather than a row to delete, the same vocabulary ``quiz_attempts``
  uses.
* ``started_at`` / ``completed_at`` — nullable ``TIMESTAMPTZ``. NULL is the
  honest value before the first question and before the run finishes; a default
  of ``CURRENT_TIMESTAMP`` on ``started_at`` would claim a start that never
  happened. ``ck_interview_sessions_completed_not_before_start`` stops a finish
  from preceding its start when both are present.
* ``created_at`` / ``updated_at`` — NOT NULL ``TIMESTAMPTZ``, default
  ``CURRENT_TIMESTAMP``. No trigger, matching ``documents``: a state transition
  writes ``updated_at`` explicitly.

Indexes
-------
``ix_interview_sessions_workspace_id``, ``ix_interview_sessions_user_id`` and
``ix_interview_sessions_resume_document_id``. PostgreSQL does not index foreign
keys; the first two serve the two history views and their delete checks, the
third serves the ``SET NULL`` action on ``documents``.

Delete behaviour
----------------
``workspace_id`` and ``user_id`` are ``ON DELETE NO ACTION``, matching
``documents`` and ``quiz_attempts``: deleting a workspace or a user that still
has sittings is refused rather than silently cascading somebody's practice
history away, so clearing it is a deliberate two-step. ``resume_document_id`` is
the one ``SET NULL`` in the table, and only because the column is nullable and
the session must survive its input file.

Nothing existing is created or altered. ``downgrade`` drops the indexes and the
table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0025_interview_sessions"
down_revision = "0024_flashcard_reviews"
branch_labels = None
depends_on = None

# Kept in step with ``INTERVIEW_SESSION_STATUSES`` in ``src/database.py``; the
# CHECK is generated from this tuple so the two can never disagree.
INTERVIEW_SESSION_STATUSES = ("created", "in_progress", "completed", "abandoned")

DEFAULT_INTERVIEW_SESSION_STATUS = "created"


def upgrade() -> None:
    op.create_table(
        "interview_sessions",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("resume_document_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column(
            "status",
            sa.String(length=50),
            server_default=sa.text(f"'{DEFAULT_INTERVIEW_SESSION_STATUS}'"),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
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
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            "status IN ("
            + ", ".join(repr(status) for status in INTERVIEW_SESSION_STATUSES)
            + ")",
            name="ck_interview_sessions_status_valid",
        ),
        sa.CheckConstraint(
            "completed_at IS NULL OR started_at IS NULL"
            " OR completed_at >= started_at",
            name="ck_interview_sessions_completed_not_before_start",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_interview_sessions_workspace_id_workspaces",
            # A workspace's practice history is not deleted as a side effect.
            ondelete="NO ACTION",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_interview_sessions_user_id_users",
            ondelete="NO ACTION",
        ),
        sa.ForeignKeyConstraint(
            ["resume_document_id"],
            ["documents.id"],
            name="fk_interview_sessions_resume_document_id_documents",
            # The sitting outlives the file it was built from.
            ondelete="SET NULL",
        ),
    )
    op.create_index(
        "ix_interview_sessions_workspace_id", "interview_sessions", ["workspace_id"]
    )
    op.create_index(
        "ix_interview_sessions_user_id", "interview_sessions", ["user_id"]
    )
    op.create_index(
        "ix_interview_sessions_resume_document_id",
        "interview_sessions",
        ["resume_document_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_interview_sessions_resume_document_id", table_name="interview_sessions"
    )
    op.drop_index("ix_interview_sessions_user_id", table_name="interview_sessions")
    op.drop_index(
        "ix_interview_sessions_workspace_id", table_name="interview_sessions"
    )
    op.drop_table("interview_sessions")
