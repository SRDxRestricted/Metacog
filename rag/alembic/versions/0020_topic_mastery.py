"""Create the topic_mastery table.

Revision ID: 0020_topic_mastery
Revises: 0019_topics
Create Date: 2026-12-06

How well one user knows one topic inside one workspace: a normalised mastery
figure (0…1) and how much evidence stands behind it. Flashcards, review
schedules and topic links are separate tables and are deliberately **not**
created here.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``. Surrogate: the identity that
  matters is the ``(workspace, user, topic)`` triple, enforced below.
* ``workspace_id`` — NOT NULL, foreign key to ``workspaces.id``. The workspace
  whose material the figure was computed from, so the same person can hold
  different mastery in different workspaces.
* ``user_id`` — NOT NULL, foreign key to ``users.id``, the
  ``auth.users``-aligned profile, so the id a request carries in ``sub`` is
  already a valid value.
* ``topic_id`` — NOT NULL, foreign key to ``topics.id``.
* ``mastery_score`` — NOT NULL ``NUMERIC(5,4)``, default 0, checked
  ``0 <= mastery_score <= 1``. **NUMERIC, not float:** a proportion compared
  against thresholds (\"reached 0.8000?\") must be exact — binary floating point
  cannot store 0.1 or 0.8 precisely, so accumulated steps drift and a boundary
  comparison fails for no reason. ``(5,4)`` gives four decimal places exactly.
  The default of 0 means a freshly created row reads \"nothing mastered\", which
  is honest for a record that exists but has no evidence yet.
* ``confidence`` — nullable ``NUMERIC(5,4)``, checked ``0…1`` when present. It
  answers a different question from ``mastery_score``: how much evidence there
  is. One strong attempt and ten consistent ones can report the same mastery with
  different confidence. NULL because it may be unknown until an aggregator
  computes it — ``0`` would claim \"no evidence\" as a measured fact.
* ``updated_at`` — NOT NULL timestamptz, default ``CURRENT_TIMESTAMP``,
  rewritten by the aggregator when it recomputes (no trigger, the rule
  ``quizzes`` and ``documents`` follow). There is deliberately no ``created_at``:
  the row is a running figure, not an event.

No mastery formula is defined here
----------------------------------
Nothing in the codebase computes mastery today. The quiz tables hold exact
decimals — ``quiz_attempts.score`` / ``max_score``, per-answer
``quiz_attempt_answers.marks_awarded`` / ``is_correct`` — and
``frontend/src/lib/skills.ts`` derives a 0-100 display rating from localStorage
sessions. Turning those into a 0…1 mastery figure (latest attempt, best attempt,
recency-weighted decay, an average over answers) is a product decision for the
aggregator that writes this row. A DEFAULT or trigger expressing one would
silently choose that policy for every caller, so this migration stores the
number and nothing else.

Unique constraint
-----------------
``uq_topic_mastery_workspace_user_topic`` on
``(workspace_id, user_id, topic_id)``: one mastery record per person per topic
per workspace. An aggregate that runs twice, or two requests racing, then
produce one row that is updated rather than two rows whose values disagree and
make \"my mastery\" ambiguous. The write path is an upsert on this key.

Indexes
-------
The unique key's leading column serves \"mastery in this workspace\", so no
separate ``workspace_id`` index is created (it would duplicate the left side of
that B-tree). ``ix_topic_mastery_user_id`` ("my mastery across workspaces") and
``ix_topic_mastery_topic_id`` (\"everyone's mastery of this topic\") each need
their own, since PostgreSQL does not index foreign keys and neither column
prefixes the unique key.

Delete behaviour
----------------
All three foreign keys are ``NO ACTION``: mastery and confidence are the
product's record of a person's progress, so deleting a workspace, a user or a
topic that still has mastery rows is refused rather than cascading — a cleanup
must never silently erase progress. Clearing them is a deliberate statement.
(``users.id`` still cascades from ``auth.users``, so an auth user with mastery is
refused too, the same guard as workspaces, documents and attempts.)

Nothing existing is altered and no table is recreated. ``downgrade`` drops the
two indexes and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0020_topic_mastery"
down_revision = "0019_topics"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "topic_mastery",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("topic_id", postgresql.UUID(as_uuid=True), nullable=False),
        # Normalised 0…1: exact decimals, not binary fractions.
        sa.Column(
            "mastery_score",
            sa.Numeric(5, 4),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column("confidence", sa.Numeric(5, 4), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        # One record per person per topic per workspace; also indexes workspace_id.
        sa.UniqueConstraint(
            "workspace_id",
            "user_id",
            "topic_id",
            name="uq_topic_mastery_workspace_user_topic",
        ),
        sa.CheckConstraint(
            "mastery_score >= 0 AND mastery_score <= 1",
            name="ck_topic_mastery_mastery_score_range",
        ),
        sa.CheckConstraint(
            "confidence IS NULL OR (confidence >= 0 AND confidence <= 1)",
            name="ck_topic_mastery_confidence_range",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_topic_mastery_workspace_id_workspaces",
            # Progress is not deleted by a cleanup.
            ondelete="NO ACTION",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_topic_mastery_user_id_users",
            # Progress is not deleted by a cleanup.
            ondelete="NO ACTION",
        ),
        sa.ForeignKeyConstraint(
            ["topic_id"],
            ["topics.id"],
            name="fk_topic_mastery_topic_id_topics",
            # Progress is not deleted by a cleanup.
            ondelete="NO ACTION",
        ),
    )
    # The unique key covers workspace_id lookups; user and topic need their own.
    op.create_index("ix_topic_mastery_user_id", "topic_mastery", ["user_id"])
    op.create_index("ix_topic_mastery_topic_id", "topic_mastery", ["topic_id"])


def downgrade() -> None:
    op.drop_index("ix_topic_mastery_topic_id", table_name="topic_mastery")
    op.drop_index("ix_topic_mastery_user_id", table_name="topic_mastery")
    op.drop_table("topic_mastery")
