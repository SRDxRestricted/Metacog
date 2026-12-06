"""Create the question_options table.

Revision ID: 0015_question_options
Revises: 0014_questions
Create Date: 2026-12-06

The answer options of a multiple-choice question, and which one is right.
Options are a property of *some* questions: an open-ended or descriptive item
has no rows here, and nothing forces one to exist. ``quiz_question_sources``
(the chunks a question was generated from) and the attempt tables are separate
and are deliberately **not** created here.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``. Surrogate: an option's text
  and position are both editable, so it has no stable natural key.
* ``question_id`` — NOT NULL, foreign key to ``questions.id``, ``ON DELETE
  CASCADE``. An option is one choice of one question; it goes with the question
  (and so with the quiz, through ``questions.quiz_id``) and must never be what
  makes a question undeletable.
* ``option_text`` — NOT NULL TEXT. What the student reads as a choice.
* ``option_order`` — NOT NULL INTEGER, 1-based, checked positive and **unique
  per question** through ``uq_question_options_question_id_option_order``. Two
  options cannot both be choice 2, so a retried insert cannot leave two "B"s.
* ``is_correct`` — NOT NULL BOOLEAN, default ``false``. The answer itself.

How correct options are stored
------------------------------
Correctness lives on the option, as a flag: for a single-answer question the
right answer is the option whose ``is_correct`` is true. There is no second
place recording it — ``questions.answer_key`` stays NULL for ``mcq`` once
options exist (it is reserved for formats that have no option rows), because an
id in a JSON key and a flag on a row are two records of the same fact and would
eventually disagree.

The application's only format is single-answer multiple choice: the frontend's
``QuizQuestion`` carries one ``answer: option id``
(``frontend/src/lib/assistant.ts``) and its UI marks ``answers[id] ===
question.answer``, so a question with two true options is one it cannot grade.
``uq_question_options_one_correct`` — a **partial** unique index on
``question_id`` ``WHERE is_correct`` — makes the database reject the second true
option instead of letting a bad generation produce a question with two right
answers. It also serves the grading lookup ("the one correct option of this
question"). Multi-select is plausible later; enabling it is a deliberate
migration that drops this index, not an accident of inserting one more row.

Zero correct options is allowed by the schema: generation writes the options
before the key is settled and a ``draft`` question may have none yet. "Exactly
one when the quiz becomes ``active``" is a publication check, not a column
constraint — PostgreSQL cannot express "exactly one row per parent" without a
trigger or a deferred constraint, and a trigger would have to be maintained on
every insert, update and delete.

Answer security
---------------
``is_correct`` must not reach a student before submission, the same rule as
``questions.answer_key``. The read path must project explicit columns (``id,
option_order, option_text``) or use a student schema that omits this flag, and
serve it only through grading or a post-submission review. A ``SELECT *`` into a
pre-submission payload would hand the answer away.

Indexes
-------
* ``uq_question_options_question_id_option_order`` — the unique constraint, and
  because its leading column is ``question_id`` it is also the index every
  "options of this question" read and the cascade check uses. No separate
  ``ix_question_options_question_id`` is created; it would be a duplicate B-tree
  with every insert paying for it again.
* ``uq_question_options_one_correct`` — the partial unique index above.

Relationship
------------
``questions.id → question_options.question_id``: one question, many options;
each option belongs to exactly one question. ``ON DELETE CASCADE`` only. Nothing
above changes: ``questions`` still cascades from ``quizzes``, and ``quizzes``
keeps ``NO ACTION`` from workspaces and users.

Nothing existing is altered: no earlier revision is edited and no table is
recreated. ``downgrade`` drops both indexes and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0015_question_options"
down_revision = "0014_questions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "question_options",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("question_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("option_text", sa.Text(), nullable=False),
        sa.Column("option_order", sa.Integer(), nullable=False),
        sa.Column(
            "is_correct",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        # One position per question; the index it creates also serves
        # question_id lookups (leading column), so no separate index.
        sa.UniqueConstraint(
            "question_id",
            "option_order",
            name="uq_question_options_question_id_option_order",
        ),
        sa.CheckConstraint(
            "option_order >= 1", name="ck_question_options_option_order_positive"
        ),
        sa.ForeignKeyConstraint(
            ["question_id"],
            ["questions.id"],
            name="fk_question_options_question_id_questions",
            # The question's own content: it goes with the question.
            ondelete="CASCADE",
        ),
    )
    # Single-answer questions: at most one true option each. Partial, so the
    # other options are never compared to each other.
    op.create_index(
        "uq_question_options_one_correct",
        "question_options",
        ["question_id"],
        unique=True,
        postgresql_where=sa.text("is_correct"),
    )


def downgrade() -> None:
    op.drop_index("uq_question_options_one_correct", table_name="question_options")
    op.drop_table("question_options")
