"""Create the interview_evaluations table.

Revision ID: 0028_interview_evaluations
Revises: 0027_interview_responses
Create Date: 2026-12-07

One scored evaluation of an interview session: four 0…100 scores, prose
feedback, and JSONB detail. A session may be evaluated more than once, and every
run is kept. Nothing existing is altered.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``, like every table in this
  module.
* ``session_id`` — NOT NULL, foreign key to ``interview_sessions.id``,
  ``ON DELETE CASCADE``, indexed.
* ``overall_score`` / ``communication_score`` / ``technical_score`` /
  ``problem_solving_score`` — nullable ``NUMERIC(5,2)``. ``NUMERIC`` rather than
  float for the same reason as ``quiz_attempts.score``: a mark is an exact
  decimal a person reads and can dispute, and binary floating point cannot hold
  87.35 exactly. Nullable means "not scored", which is not the same as a real
  score of 0 — an evaluation may judge one dimension before another, and each
  ``ck_interview_evaluations_*_score_range`` is written ``IS NULL OR …`` so it
  constrains only values that exist, keeping every score inside 0…100.
* ``strengths`` / ``improvements`` / ``evaluation_breakdown`` — nullable
  ``JSONB``. The shape is the evaluator's, not the schema's: strengths and
  improvements are lists of short strings today, and the breakdown may carry
  per-question or per-dimension detail that changes as the prompt does. JSONB
  (not JSON) keeps those queryable and indexable later without a rewrite. They
  stay separate from ``detailed_feedback``, which is the prose a person reads.
* ``detailed_feedback`` — nullable ``TEXT``, the written feedback.
* ``created_at`` — NOT NULL ``TIMESTAMPTZ``, default ``CURRENT_TIMESTAMP``: when
  this run was scored, which orders re-evaluations and decides which is current.
  No ``updated_at``: re-scoring writes a new row, so a result never silently
  changes under a reader.

Why ``session_id`` is not unique
--------------------------------
An evaluation is a *run*, not a property of the session. Re-scoring after a
prompt or model change is normal, and a unique key would either block it or force
the previous result to be overwritten — destroying the comparison that makes a
re-score worth doing. Every run keeps its own row and ``created_at``, so "the
current evaluation" is the newest row for the session. A future ``is_current``
flag can be added deliberately if the product wants one; this migration does not
close that door.

Index
-----
``ix_interview_evaluations_session_id`` serves the only read this table has —
"this session's evaluations, newest first" — and the session-side cascade check.
PostgreSQL does not index foreign keys, and nothing here is unique, so it is a
plain single-column index.

``downgrade`` drops the index and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0028_interview_evaluations"
down_revision = "0027_interview_responses"
branch_labels = None
depends_on = None

#: ``(column, constraint name)`` for the four nullable 0…100 scores.
SCORE_CHECKS = (
    ("overall_score", "ck_interview_evaluations_overall_score_range"),
    ("communication_score", "ck_interview_evaluations_communication_score_range"),
    ("technical_score", "ck_interview_evaluations_technical_score_range"),
    ("problem_solving_score", "ck_interview_evaluations_problem_solving_score_range"),
)


def upgrade() -> None:
    op.create_table(
        "interview_evaluations",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("overall_score", sa.Numeric(5, 2), nullable=True),
        sa.Column("communication_score", sa.Numeric(5, 2), nullable=True),
        sa.Column("technical_score", sa.Numeric(5, 2), nullable=True),
        sa.Column("problem_solving_score", sa.Numeric(5, 2), nullable=True),
        sa.Column("strengths", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "improvements", postgresql.JSONB(astext_type=sa.Text()), nullable=True
        ),
        sa.Column("detailed_feedback", sa.Text(), nullable=True),
        sa.Column(
            "evaluation_breakdown",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        *(
            sa.CheckConstraint(
                f"{column} IS NULL OR ({column} >= 0 AND {column} <= 100)",
                name=name,
            )
            for column, name in SCORE_CHECKS
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["interview_sessions.id"],
            name="fk_interview_evaluations_session_id_interview_sessions",
            # An evaluation has no meaning without the session it judges.
            ondelete="CASCADE",
        ),
    )
    # "This session's evaluations, newest first" and the session-side delete
    # check. Not unique: a session may be scored more than once.
    op.create_index(
        "ix_interview_evaluations_session_id", "interview_evaluations", ["session_id"]
    )


def downgrade() -> None:
    op.drop_index(
        "ix_interview_evaluations_session_id", table_name="interview_evaluations"
    )
    op.drop_table("interview_evaluations")
