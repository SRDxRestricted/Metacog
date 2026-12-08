"""Add interview_sessions.role and difficulty.

Revision ID: 0030_interview_session_fields
Revises: 0029_iq_source_chunk
Create Date: 2026-12-07

The schema diagram gives an interview session a target ``role`` and a planned
``difficulty``, next to its title. Both are qualities of the run the user asked
for ("a senior backend interview"), not of any single question — per-question
difficulty stays on ``interview_questions.difficulty``.

Both columns are nullable and unconstrained:

* **Nullable** because a session row exists as soon as it is created, before the
  product knows (or the user has chosen) a role or level, and inventing a
  default would make "not chosen" unrepresentable.
* **No CHECK** because nothing in this repository defines a role or difficulty
  vocabulary. Unlike ``questions.question_type``, whose tuple reflects the only
  format the application can render, these are free labels; a closed set here
  would turn every new label into a migration.

Nothing existing is rewritten: adding a nullable column with no default is a
catalogue-only change in PostgreSQL, and ``downgrade`` drops the two columns.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0030_interview_session_fields"
down_revision = "0029_iq_source_chunk"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "interview_sessions", sa.Column("role", sa.String(length=100), nullable=True)
    )
    op.add_column(
        "interview_sessions",
        sa.Column("difficulty", sa.String(length=50), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("interview_sessions", "difficulty")
    op.drop_column("interview_sessions", "role")
