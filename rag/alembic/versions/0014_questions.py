"""Create the questions table.

Revision ID: 0014_questions
Revises: 0013_quizzes
Create Date: 2026-12-06

The questions of a quiz: position, format, text, answer key, explanation and
points. Options (``question_options``), the chunks a question was generated from
(``quiz_question_sources``) and student answers (``quiz_attempt_answers``) are
separate tables and are deliberately **not** created here.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``. Surrogate: a question has no
  stable natural key — its text may be regenerated and its position may change.
* ``quiz_id`` — NOT NULL, foreign key to ``quizzes.id``.
* ``question_order`` — NOT NULL INTEGER, 1-based, checked positive and **unique
  per quiz** through ``uq_questions_quiz_id_question_order``. Two questions
  cannot both be \"Question 3\" of one quiz, so a retried or double-submitted
  generation cannot leave the UI two rows at the same position.
* ``question_text`` — NOT NULL TEXT, checked non-blank. The prompt a student
  reads. ``text`` for the same reason as ``chat_messages.content``: unlimited,
  no truncation, identical performance.
* ``question_type`` — NOT NULL ``varchar(50)``, constrained by
  ``ck_questions_question_type_valid`` to ``('mcq',)``. That is the one format
  the application actually has: ``frontend/src/lib/assistant.ts`` defines
  ``QuizQuestion`` as a prompt, a list of ``{id, text}`` options and one correct
  option id, and no backend code generates anything else. Adding a format
  (``true_false``, ``short_answer`` …) is one edit to ``QUESTION_TYPES`` plus its
  migration, so a stored row can never claim a type nothing can render or grade.
* ``answer_key`` — nullable JSONB, the machine-readable key *for the type*, so
  each format stores the structure it needs without a sparse column per format:
  ``{\"correct_option_id\": \"...\"}`` for ``mcq`` today; a future
  ``short_answer`` could hold ``{\"accepted\": [\"...\"], \"case_sensitive\":
  false}``, a numeric one ``{\"value\": 0.5, \"tolerance\": 0.01}``. It never
  holds the question text, and it is not the explanation. For ``mcq`` it is also
  not the long-term home of the options: when ``question_options`` exists, the
  option's own ``is_correct`` flag is the single source of truth and this column
  may be NULL — exactly one place holds the truth for a given type.
* ``explanation`` — nullable TEXT. \"Why the answer is this\": feedback shown
  after answering. Separate from the key so the key stays a small
  machine-readable object and prose can be edited without touching grading.
* ``points`` — NOT NULL INTEGER, default 1, checked ``>= 0``. A quiz total is
  the sum of these; a negative value would let a question subtract from a score,
  a typo that silently changes a mark. Zero is allowed (an item worth nothing).
* ``created_at`` — NOT NULL timestamptz, default ``CURRENT_TIMESTAMP``. When the
  question was written; the quiz's own order is ``question_order``.

Answer security
---------------
``answer_key`` must not be reachable by a student before submission. That is a
read rule, not a table rule: the API must project explicit columns
(``id, question_order, question_text, question_type, points``) or use a student
schema that omits ``answer_key`` (and ``question_options.is_correct``), and only
serve the key on the grading path or after submission. A ``SELECT *`` or a
default ORM load straight into a response model would leak it.

Relationship
------------
``quizzes.id → questions.quiz_id``: one quiz, many questions. ``ON DELETE
CASCADE`` — a question is the quiz's own content, with no meaning outside it, so
it goes when the quiz goes rather than making the quiz undeletable. Nothing
further up changes: ``quizzes`` keeps ``NO ACTION`` from workspaces and users, so
a workspace or author with quizzes is still refused.

The unique constraint on ``(quiz_id, question_order)`` also indexes ``quiz_id``
as its leading column, which is why no separate ``ix_questions_quiz_id`` exists:
a second B-tree on the same leading column would only duplicate write cost for
the reads the unique index already serves.

Nothing existing is altered: no earlier revision is edited and no table is
recreated. ``downgrade`` drops the table (and with it the unique index).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0014_questions"
down_revision = "0013_quizzes"
branch_labels = None
depends_on = None

#: Kept in step with ``src.database.QUESTION_TYPES`` (the single format the
#: application supports today). The CHECK below is built from it.
QUESTION_TYPES = ("mcq",)

DEFAULT_QUESTION_POINTS = 1


def upgrade() -> None:
    op.create_table(
        "questions",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("quiz_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("question_order", sa.Integer(), nullable=False),
        sa.Column("question_text", sa.Text(), nullable=False),
        sa.Column("question_type", sa.String(length=50), nullable=False),
        sa.Column("answer_key", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("explanation", sa.Text(), nullable=True),
        sa.Column(
            "points",
            sa.Integer(),
            server_default=sa.text(str(DEFAULT_QUESTION_POINTS)),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        # One position per quiz, and the index this constraint creates also
        # serves every quiz_id lookup (leading column), so no separate index.
        sa.UniqueConstraint(
            "quiz_id",
            "question_order",
            name="uq_questions_quiz_id_question_order",
        ),
        sa.CheckConstraint(
            "question_type IN (" + ", ".join(repr(t) for t in QUESTION_TYPES) + ")",
            name="ck_questions_question_type_valid",
        ),
        sa.CheckConstraint(
            "question_order >= 1", name="ck_questions_question_order_positive"
        ),
        sa.CheckConstraint("points >= 0", name="ck_questions_points_non_negative"),
        sa.CheckConstraint(
            "length(question_text) > 0", name="ck_questions_question_text_not_blank"
        ),
        sa.ForeignKeyConstraint(
            ["quiz_id"],
            ["quizzes.id"],
            name="fk_questions_quiz_id_quizzes",
            # The quiz's own content: it goes with the quiz.
            ondelete="CASCADE",
        ),
    )


def downgrade() -> None:
    op.drop_table("questions")
