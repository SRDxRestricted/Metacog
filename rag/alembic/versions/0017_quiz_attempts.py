"""Create the quiz_attempts table.

Revision ID: 0017_quiz_attempts
Revises: 0016_quiz_question_sources
Create Date: 2026-12-06

One run through a quiz by one user: when it started, whether it was handed in,
and what it scored. The individual answers (``quiz_attempt_answers``) are the
next table and are deliberately **not** created here.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``. Surrogate: an attempt has no
  natural key (the same user can sit the same quiz more than once).
* ``quiz_id`` — NOT NULL, foreign key to ``quizzes.id``. Which quiz was sat.
  Indexed: PostgreSQL does not index foreign keys, and \"all attempts at this
  quiz\" (class average, delete check) filters on it.
* ``user_id`` — NOT NULL, foreign key to ``users.id``. Who sat it — the
  ``public.users`` profile whose key *is* ``auth.users.id``, so the id a request
  carries in ``sub`` is already a valid value. Indexed for a user's own history.
* ``status`` — NOT NULL ``varchar(50)``, default ``'in_progress'``, constrained
  by ``ck_quiz_attempts_status_valid`` to ``('in_progress', 'submitted',
  'abandoned')``: started with no score yet; answers handed in (scoring may
  still be writing); closed deliberately without finishing, kept as a record.
  This is not the ingestion vocabulary of ``documents.status`` — those words
  describe pipeline work, these describe a person sitting a quiz. The CHECK is
  built from the same tuple ``src.database.QUIZ_ATTEMPT_STATUSES`` uses.
* ``score`` — nullable ``NUMERIC(8,2)``. Points earned. NULL until the attempt
  is submitted or evaluated, because 0 would read as \"scored zero\" on a run
  nobody has marked. **NUMERIC, not float:** a mark is an exact decimal people
  read and can dispute, and binary floating point cannot represent 0.10
  exactly — accumulating points in float turns 8.30 into 8.299999999999999 and
  breaks an \"equal to full marks\" comparison for no reason. ``(8,2)`` stores two
  decimal places exactly and allows up to 999 999.99, far beyond any quiz total
  while still bounded.
* ``max_score`` — nullable ``NUMERIC(8,2)``. The sum of the quiz's
  ``questions.points``; NULL while unknown (e.g. before generation settles).
* ``started_at`` — NOT NULL timestamptz, default ``CURRENT_TIMESTAMP``.
* ``submitted_at`` — nullable timestamptz. NULL precisely while the attempt is
  still in progress, which is why it cannot be NOT NULL.

Checks
------
``score >= 0`` and ``max_score >= 0`` (a negative mark is a bug), ``score <=
max_score`` when both are present (a mark above full marks is not a result), and
``submitted_at >= started_at`` when submitted. A NULL comparison passes, so an
attempt with no score yet satisfies all of them.

Relationships and delete behaviour
----------------------------------
``quizzes.id → quiz_attempts.quiz_id`` (one quiz, many attempts) and ``users.id
→ quiz_attempts.user_id`` (one user, many attempts). **Both are ``NO ACTION``**:
attempts are assessment history, so deleting a quiz or a user that still has
attempts is refused rather than cascading — a cascade would let removing a quiz
silently erase somebody's marks, and removing an account destroy every result it
earned. Clearing them stays a deliberate two-step. (``users.id`` still cascades
from ``auth.users``, so an auth user with attempts is refused too — the same
guard as workspaces and documents.) Nothing about ``quizzes`` or ``questions``
changes; in particular, deleting a quiz that has no attempts still cascades its
questions and options, as before.

Both foreign keys are indexed explicitly; nothing existing is altered and
``downgrade`` drops the two indexes and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0017_quiz_attempts"
down_revision = "0016_quiz_question_sources"
branch_labels = None
depends_on = None

#: Kept in step with ``src.database.QUIZ_ATTEMPT_STATUSES``.
QUIZ_ATTEMPT_STATUSES = ("in_progress", "submitted", "abandoned")

DEFAULT_QUIZ_ATTEMPT_STATUS = "in_progress"


def upgrade() -> None:
    op.create_table(
        "quiz_attempts",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("quiz_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "status",
            sa.String(length=50),
            server_default=sa.text(f"'{DEFAULT_QUIZ_ATTEMPT_STATUS}'"),
            nullable=False,
        ),
        # Numeric, not float: a mark is an exact decimal, not a binary fraction.
        sa.Column("score", sa.Numeric(8, 2), nullable=True),
        sa.Column("max_score", sa.Numeric(8, 2), nullable=True),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        # NULL while the attempt is still in progress.
        sa.Column("submitted_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            "status IN ("
            + ", ".join(repr(s) for s in QUIZ_ATTEMPT_STATUSES)
            + ")",
            name="ck_quiz_attempts_status_valid",
        ),
        sa.CheckConstraint(
            "score IS NULL OR score >= 0", name="ck_quiz_attempts_score_non_negative"
        ),
        sa.CheckConstraint(
            "max_score IS NULL OR max_score >= 0",
            name="ck_quiz_attempts_max_score_non_negative",
        ),
        sa.CheckConstraint(
            "score IS NULL OR max_score IS NULL OR score <= max_score",
            name="ck_quiz_attempts_score_within_max",
        ),
        sa.CheckConstraint(
            "submitted_at IS NULL OR submitted_at >= started_at",
            name="ck_quiz_attempts_submitted_not_before_start",
        ),
        sa.ForeignKeyConstraint(
            ["quiz_id"],
            ["quizzes.id"],
            name="fk_quiz_attempts_quiz_id_quizzes",
            # Assessment history: a quiz that was sat is not deleted.
            ondelete="NO ACTION",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_quiz_attempts_user_id_users",
            # Assessment history: an account with results is not deleted.
            ondelete="NO ACTION",
        ),
    )
    op.create_index("ix_quiz_attempts_quiz_id", "quiz_attempts", ["quiz_id"])
    op.create_index("ix_quiz_attempts_user_id", "quiz_attempts", ["user_id"])


def downgrade() -> None:
    op.drop_index("ix_quiz_attempts_user_id", table_name="quiz_attempts")
    op.drop_index("ix_quiz_attempts_quiz_id", table_name="quiz_attempts")
    op.drop_table("quiz_attempts")
