"""Create the quiz_attempt_answers table.

Revision ID: 0018_quiz_attempt_answers
Revises: 0017_quiz_attempts
Create Date: 2026-12-06

One answer a student gave in one attempt, plus how it was marked. Closes
module 4: ``quizzes`` → ``questions`` → ``question_options`` /
``quiz_question_sources``, and ``quiz_attempts`` → here.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``. Surrogate: an answer has no
  natural key beyond the pair below.
* ``attempt_id`` — NOT NULL, foreign key to ``quiz_attempts.id``, ``ON DELETE
  CASCADE``. Answers are the content of one attempt, so deleting an attempt
  deliberately takes them with it; they are never the reason an attempt cannot
  be removed.
* ``question_id`` — NOT NULL, foreign key to ``questions.id``, ``ON DELETE NO
  ACTION``. This asymmetry is deliberate: a question that somebody has answered
  can no longer be deleted, because a cascade here would silently destroy
  recorded student answers along with the only record of what they answered.
  Replacing a quiz after it has been sat is an archive-and-regenerate
  operation, not a delete, so the original question and answer data survive.
* ``submitted_answer`` — nullable JSONB, **only what the student gave**, shaped
  by ``questions.question_type``: today ``{\"option_id\": \"<uuid>\"}`` for
  ``mcq`` (the frontend's ``answer: option id``); a future ``multi_select``
  would store ``{\"option_ids\": [...]}`` and a descriptive item ``{\"text\":
  \"...\"}``. The correct answer is never copied in — it stays on
  ``question_options.is_correct`` / ``questions.answer_key``, so a submitted
  answer cannot disagree with the key it is graded against. NULL means the
  question was skipped, which is not the same as an empty answer.
* ``is_correct`` — nullable BOOLEAN. NULL until graded; ``false`` must not stand
  in for \"not yet marked\", especially for a descriptive answer a model grades
  asynchronously.
* ``marks_awarded`` — nullable ``NUMERIC(8,2)``, checked non-negative. Points
  given for this answer, so partial credit is representable. NUMERIC rather than
  float for the same reason as ``quiz_attempts.score``: a mark is an exact
  decimal a person reads, and binary floating point cannot hold 8.30.
* ``created_at`` / ``updated_at`` — NOT NULL timestamptz, default
  ``CURRENT_TIMESTAMP``. ``created_at`` is when the student answered;
  ``updated_at`` is rewritten explicitly when grading lands (no trigger, the rule
  ``quizzes`` and ``documents`` already follow), so \"when was this marked\" is
  answerable from the row.

Unique constraint
-----------------
``uq_quiz_attempt_answers_attempt_id_question_id`` on
``(attempt_id, question_id)``: a student answers a given question once per
attempt. A correction replaces the first answer, so the unique key makes \"one
answer per question per attempt\" true in the database instead of merely
intended, and leaves no ambiguity in scoring or in a results view.

Indexes
-------
The unique constraint's index has ``attempt_id`` as its leading column, so every
\"answers of this attempt\" read and the attempt-side cascade are already served
and no separate ``ix_quiz_attempt_answers_attempt_id`` is created.
``ix_quiz_attempt_answers_question_id`` covers the other direction — \"every
attempt's answer to this question\" (item analysis) and the ``NO ACTION`` delete
check on ``questions`` — which would otherwise scan the table.

Descriptive answers and AI grading
----------------------------------
An objective answer can be marked synchronously; a free-text answer is scored by
a model later, so all three grading columns are nullable and the writer fills
``is_correct``, ``marks_awarded`` and ``updated_at`` together. Grading output
that is not a mark — model name, rationale, confidence — is not the student's
text and does not belong in ``submitted_answer``; storing it is a deliberate
future column (or a JSONB ``grading`` field) with its own migration.

Nothing existing is altered and no table is recreated. ``downgrade`` drops the
index and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0018_quiz_attempt_answers"
down_revision = "0017_quiz_attempts"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "quiz_attempt_answers",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("attempt_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("question_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "submitted_answer", postgresql.JSONB(astext_type=sa.Text()), nullable=True
        ),
        sa.Column("is_correct", sa.Boolean(), nullable=True),
        sa.Column("marks_awarded", sa.Numeric(8, 2), nullable=True),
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
        # One answer per question per attempt; its index also serves attempt_id.
        sa.UniqueConstraint(
            "attempt_id",
            "question_id",
            name="uq_quiz_attempt_answers_attempt_id_question_id",
        ),
        sa.CheckConstraint(
            "marks_awarded IS NULL OR marks_awarded >= 0",
            name="ck_quiz_attempt_answers_marks_non_negative",
        ),
        sa.ForeignKeyConstraint(
            ["attempt_id"],
            ["quiz_attempts.id"],
            name="fk_quiz_attempt_answers_attempt_id_quiz_attempts",
            # The attempt's own content: it goes with the attempt.
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["question_id"],
            ["questions.id"],
            name="fk_quiz_attempt_answers_question_id_questions",
            # Answer history: an answered question is not deletable.
            ondelete="NO ACTION",
        ),
    )
    # The unique index covers attempt_id lookups; only the question side needs
    # its own index (item analysis and the questions delete check).
    op.create_index(
        "ix_quiz_attempt_answers_question_id", "quiz_attempt_answers", ["question_id"]
    )


def downgrade() -> None:
    op.drop_index(
        "ix_quiz_attempt_answers_question_id", table_name="quiz_attempt_answers"
    )
    op.drop_table("quiz_attempt_answers")
