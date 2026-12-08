"""Create the interview_questions table.

Revision ID: 0026_interview_questions
Revises: 0025_interview_sessions
Create Date: 2026-12-07

The questions asked in a mock interview, one row each, with follow-ups expressed
as rows pointing at the question they follow. ``interview_sessions`` owns these
rows; no answer or transcript table is created here, and nothing existing is
altered.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``, like every table in this
  module.
* ``session_id`` — NOT NULL, foreign key to ``interview_sessions.id``,
  ``ON DELETE CASCADE``. A question is not data in its own right, it is the
  content of one session, so a deliberately deleted session takes its questions
  with it (the same rule ``questions.quiz_id`` follows).
* ``parent_question_id`` — nullable self-referencing foreign key to
  ``interview_questions.id``, ``ON DELETE CASCADE``, indexed. NULL for a
  first-level question; set when this row is a follow-up to another. A follow-up
  only means something in the context of the question it answers, so a deleted
  parent takes its follow-ups with it. ``ck_interview_questions_not_own_parent``
  refuses the one-row cycle (a question that is its own follow-up); longer
  cycles are the writer's responsibility because a CHECK cannot walk the table.
* ``question_order`` — NOT NULL ``INTEGER``, checked ``>= 1``. 1-based position
  in the session's transcript, follow-ups included: a follow-up occupies its own
  position, and the tree is expressed by ``parent_question_id`` alone.
* ``question_text`` — NOT NULL ``TEXT``, checked not blank. An empty prompt is a
  generation failure, not a question.
* ``question_type`` — NOT NULL ``VARCHAR(50)``. Deliberately unconstrained:
  unlike ``questions.question_type``, whose closed vocabulary reflects the only
  format the application can render and grade, nothing in this repository defines
  interview question kinds, so a tuple here would invent a vocabulary and turn
  every new label into a migration.
* ``difficulty`` — nullable ``VARCHAR(50)``, for the same reason unconstrained.
* ``expected_answer`` — nullable ``TEXT`` prose, not a grading key: a behavioral
  question has no single right answer and nothing grades an interview offline.
* ``created_at`` — NOT NULL ``TIMESTAMPTZ``, default ``CURRENT_TIMESTAMP``. When
  the question was written; the run's own start is
  ``interview_sessions.started_at``. No ``updated_at``: a question is not edited
  after it is asked.

Unique constraint
-----------------
``uq_interview_questions_session_id_question_order`` on
``(session_id, question_order)``, exactly the rule ``questions`` already follows
for ``(quiz_id, question_order)``: two questions cannot occupy position 3 of the
same session, so a retry or a double-submitted generation cannot leave two
"Question 3" rows for the UI to pick between arbitrarily.

Indexes
-------
The unique constraint's index has ``session_id`` as its leading column, so every
"questions of this session" read and the session-side cascade are already served
and no separate ``ix_interview_questions_session_id`` is created — it would be a
duplicate B-tree with every insert paying for it again.
``ix_interview_questions_parent_question_id`` covers the other direction ("this
question's follow-ups" and the parent-side cascade check), which would otherwise
scan the table.

Nothing existing is created or altered. ``downgrade`` drops the index and the
table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0026_interview_questions"
down_revision = "0025_interview_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "interview_questions",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "parent_question_id", postgresql.UUID(as_uuid=True), nullable=True
        ),
        sa.Column("question_order", sa.Integer(), nullable=False),
        sa.Column("question_text", sa.Text(), nullable=False),
        sa.Column("question_type", sa.String(length=50), nullable=False),
        sa.Column("difficulty", sa.String(length=50), nullable=True),
        sa.Column("expected_answer", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        # One position per session; its index also serves session_id lookups.
        sa.UniqueConstraint(
            "session_id",
            "question_order",
            name="uq_interview_questions_session_id_question_order",
        ),
        sa.CheckConstraint(
            "question_order >= 1",
            name="ck_interview_questions_question_order_positive",
        ),
        sa.CheckConstraint(
            "length(question_text) > 0",
            name="ck_interview_questions_question_text_not_blank",
        ),
        sa.CheckConstraint(
            "parent_question_id IS NULL OR parent_question_id <> id",
            name="ck_interview_questions_not_own_parent",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["interview_sessions.id"],
            name="fk_interview_questions_session_id_interview_sessions",
            # The session's own content: it goes with the session.
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["parent_question_id"],
            ["interview_questions.id"],
            name="fk_interview_questions_parent_question_id_interview_questions",
            # A follow-up has no meaning without the question it follows.
            ondelete="CASCADE",
        ),
    )
    # The unique index covers session_id lookups; only the parent side needs its
    # own index (follow-up reads and the parent-side delete check).
    op.create_index(
        "ix_interview_questions_parent_question_id",
        "interview_questions",
        ["parent_question_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_interview_questions_parent_question_id", table_name="interview_questions"
    )
    op.drop_table("interview_questions")
