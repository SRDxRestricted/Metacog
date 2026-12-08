"""Create the interview_responses table.

Revision ID: 0027_interview_responses
Revises: 0026_interview_questions
Create Date: 2026-12-07

One row per answer a candidate gave to one interview question: what they typed,
the transcript of what they said, and a reference to the recording. It is the
input a report is written from. Nothing existing is altered.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``, like every table in this
  module.
* ``session_id`` — NOT NULL, foreign key to ``interview_sessions.id``,
  ``ON DELETE CASCADE``. The answer's scope and the filter a transcript read
  uses.
* ``question_id`` — NOT NULL, foreign key to ``interview_questions.id``,
  ``ON DELETE CASCADE``, indexed. Kept alongside ``session_id`` even though a
  question already implies its session, because the two columns are the honest
  scope of the unique rule below and both cascades must agree. The database
  cannot check that the question belongs to that session without a composite key
  on ``interview_questions``, which would modify an existing table; the writer
  must set both consistently, and the composite unique key is what makes a
  contradictory pair visible.
* ``response_text`` — nullable ``TEXT``: what the candidate typed. NULL when the
  answer arrived as audio only.
* ``transcript`` — nullable ``TEXT``: the speech-to-text output for
  ``audio_url``. NULL until transcription runs.
* ``audio_url`` — nullable ``TEXT``: a URL or object-storage key, never the
  bytes. PostgreSQL is not a blob store, and a byte array here would bloat every
  backup and row read for a file nothing queries. ``TEXT`` so a signed URL or a
  long key is never truncated.
* ``response_duration_seconds`` — nullable ``INTEGER``, checked non-negative.
  NULL means it was not measured (a typed answer has no duration); a negative
  duration is impossible, so the CHECK rejects it instead of letting it skew an
  average later.
* ``created_at`` — NOT NULL ``TIMESTAMPTZ``, default ``CURRENT_TIMESTAMP``: when
  the answer was stored, which is what orders a transcript. No ``updated_at``: a
  correction replaces the row and gets a new timestamp, so "when was this said"
  stays honest.

No CHECK forces one of the three content columns to be present: an empty answer
is a real outcome a report should show, and requiring one would make it
unrepresentable.

Unique constraint
-----------------
``uq_interview_responses_session_id_question_id`` on
``(session_id, question_id)``: one response per question per session, exactly as
``quiz_attempt_answers`` makes one answer per question per attempt. An interview
session is a single pass — it is not retaken the way a quiz is — so a second
answer to the same question in one session is a correction that replaces the
first, not a second attempt; a retake is a new session.

Indexes
-------
The unique constraint's index has ``session_id`` as its leading column, so every
"answers in this session" read and the session-side cascade are already served
and no separate ``ix_interview_responses_session_id`` is created.
``ix_interview_responses_question_id`` covers the other direction ("the answer
to this question") and the question-side cascade check, which would otherwise
scan the table.

Delete behaviour
----------------
Both foreign keys are ``ON DELETE CASCADE``: a response is content — a reply to a
question in a session — so it cannot outlive either. This also keeps the two
paths consistent: with ``NO ACTION`` on the question, deleting a session would
fail, because the question cascade would hit responses the session cascade was
still holding.

``downgrade`` drops the index and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0027_interview_responses"
down_revision = "0026_interview_questions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "interview_responses",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("question_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("response_text", sa.Text(), nullable=True),
        sa.Column("transcript", sa.Text(), nullable=True),
        sa.Column("audio_url", sa.Text(), nullable=True),
        sa.Column("response_duration_seconds", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        # One response per question per session; its index also serves session_id.
        sa.UniqueConstraint(
            "session_id",
            "question_id",
            name="uq_interview_responses_session_id_question_id",
        ),
        sa.CheckConstraint(
            "response_duration_seconds IS NULL OR response_duration_seconds >= 0",
            name="ck_interview_responses_duration_non_negative",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["interview_sessions.id"],
            name="fk_interview_responses_session_id_interview_sessions",
            # The session's own content: it goes with the session.
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["question_id"],
            ["interview_questions.id"],
            name="fk_interview_responses_question_id_interview_questions",
            # An answer has no meaning without the question it answers.
            ondelete="CASCADE",
        ),
    )
    # The unique index covers session_id lookups; only the question side needs
    # its own index (answers to one question and the question-side delete check).
    op.create_index(
        "ix_interview_responses_question_id", "interview_responses", ["question_id"]
    )


def downgrade() -> None:
    op.drop_index(
        "ix_interview_responses_question_id", table_name="interview_responses"
    )
    op.drop_table("interview_responses")
