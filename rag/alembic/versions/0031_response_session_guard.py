"""Make a response's session provably the session of its question.

Revision ID: 0031_response_session_guard
Revises: 0030_interview_session_fields
Create Date: 2026-12-07

``interview_responses`` carries both ``question_id`` and ``session_id``. The
question already belongs to exactly one session, so the pair can disagree: a
writer can insert an answer that names session A while pointing at a question
from session B. Nothing caught that, and every read that scopes answers by
session ("this transcript") or by question ("the answer to this question") would
then disagree with the other.

Fix: a composite foreign key instead of the single-column one.

* ``uq_interview_questions_id_session_id`` on ``interview_questions (id,
  session_id)`` is the target. It is redundant with the primary key on ``id``
  alone, but a composite key needs a unique pair to reference, and the index it
  creates is cheap on a table that holds a session's questions.
* ``fk_interview_responses_question_session`` on
  ``interview_responses (question_id, session_id)`` references that pair, so a
  mismatched pair is refused by the database rather than trusted from the writer.
  It carries the same ``ON DELETE CASCADE`` the single-column key had, and the
  single-column key ``fk_interview_responses_question_id_interview_questions`` is
  dropped: the composite one already proves the question exists, and keeping
  both would give PostgreSQL two cascade paths to the same row.

``uq_interview_responses_session_id_question_id`` and the session foreign key are
untouched, so "one response per question per session" and the session cascade
still hold. Existing rows are validated when the constraint is added; the table
is empty today, so nothing can fail.

``downgrade`` restores the single-column foreign key and drops the composite key
and the unique pair.
"""

from __future__ import annotations

from alembic import op

revision = "0031_response_session_guard"
down_revision = "0030_interview_session_fields"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_unique_constraint(
        "uq_interview_questions_id_session_id",
        "interview_questions",
        ["id", "session_id"],
    )
    op.drop_constraint(
        "fk_interview_responses_question_id_interview_questions",
        "interview_responses",
        type_="foreignkey",
    )
    op.create_foreign_key(
        "fk_interview_responses_question_session",
        "interview_responses",
        "interview_questions",
        ["question_id", "session_id"],
        ["id", "session_id"],
        ondelete="CASCADE",
    )


def downgrade() -> None:
    op.drop_constraint(
        "fk_interview_responses_question_session",
        "interview_responses",
        type_="foreignkey",
    )
    op.create_foreign_key(
        "fk_interview_responses_question_id_interview_questions",
        "interview_responses",
        "interview_questions",
        ["question_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.drop_constraint(
        "uq_interview_questions_id_session_id",
        "interview_questions",
        type_="unique",
    )
