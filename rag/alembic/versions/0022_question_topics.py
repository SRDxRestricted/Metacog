"""Create the question_topics table.

Revision ID: 0022_question_topics
Revises: 0021_flashcards
Create Date: 2026-12-07

The many-to-many link between ``questions`` and ``topics``: which subject matter
a question assesses. A question may target several topics and a topic is
assessed by many questions, so the relationship lives in its own table rather
than in a column on either side. No other table is created or altered here.

Columns
-------
* ``question_id`` — UUID, NOT NULL, foreign key to ``questions.id``, and the
  first half of the primary key.
* ``topic_id`` — UUID, NOT NULL, foreign key to ``topics.id``, and the second
  half of the primary key.

Both columns are UUIDs because both parents use UUID surrogate keys
(``gen_random_uuid()``); there is no integer key to join on anywhere in the quiz
or topic schema.

Primary key
-----------
``PRIMARY KEY (question_id, topic_id)``. A question-topic association is a
*link*, not an entity, so the pair is its identity: no surrogate id is invented,
the key enforces "a question lists a topic once" (duplicate associations are a
primary-key violation, not rows for reads to de-duplicate), and the row can
never be orphaned from either end. No separate unique constraint is needed —
the primary key already is one.

Index
-----
The primary key indexes ``(question_id, topic_id)``; its leading column serves
"the topics of this question" and the question-side cascade, so **no separate
``question_id`` index** is created — it would duplicate the left side of the
primary key's B-tree and only add write cost.
``ix_question_topics_topic_id`` covers the other direction ("which questions
assess this topic") and the topic-side cascade, neither of which has any usable
index otherwise; PostgreSQL does not index foreign keys.

Delete behaviour
----------------
Both foreign keys are ``ON DELETE CASCADE``, and only the association is lost:

* Deleting a question — directly, or by deleting its quiz (``questions`` already
  cascades from ``quizzes``) — drops its topic links, never a topic.
* Deleting a topic — including a whole branch removed by ``topics``'
  self-referencing cascade — drops the links pointing at it, never a question.
  ``NO ACTION`` would make a topic undeletable while any question mentioned it
  and would break the taxonomy's own delete, which is a worse failure than
  forgetting an association. Unlike ``topic_mastery`` (a person's progress,
  which refuses the delete), a link carries no history worth preserving.

Nothing existing is altered: ``questions`` and ``topics`` keep their keys,
columns and sets of constraints, and no table is recreated. ``downgrade`` drops
the index and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0022_question_topics"
down_revision = "0021_flashcards"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "question_topics",
        # Composite key: an association is the pair (which question, which
        # topic), so it has no identity of its own and no surrogate id. NOT
        # NULL follows from the primary key.
        sa.Column("question_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("topic_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.PrimaryKeyConstraint("question_id", "topic_id"),
        sa.ForeignKeyConstraint(
            ["question_id"],
            ["questions.id"],
            name="fk_question_topics_question_id_questions",
            # The link is part of the question: it goes when the question goes.
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["topic_id"],
            ["topics.id"],
            name="fk_question_topics_topic_id_topics",
            # The link goes with the topic; the question and its options stay.
            ondelete="CASCADE",
        ),
    )
    # The primary key's leading column covers question_id lookups, so only the
    # topic side needs its own index (reads and the topic-side cascade).
    op.create_index("ix_question_topics_topic_id", "question_topics", ["topic_id"])


def downgrade() -> None:
    op.drop_index("ix_question_topics_topic_id", table_name="question_topics")
    op.drop_table("question_topics")
