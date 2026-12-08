"""Create the flashcard_reviews table.

Revision ID: 0024_flashcard_reviews
Revises: 0023_review_schedule
Create Date: 2026-12-07

The append-only history of reviews: one row per time a learner rated a card.
``review_schedule`` stays the single source of the *current* scheduling state;
this table records *events*, so the current state can always be explained and a
review is never overwritten. No other table is created or altered here.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``. Surrogate: an event has no
  natural key (the same card may be reviewed twice in a second) and is never
  edited.
* ``schedule_id`` — NOT NULL, foreign key to ``review_schedule.id``, indexed.
* ``rating`` — NOT NULL ``INTEGER``, the SM-2 quality scale ``0…5``, checked.
  ``review_schedule`` already stores SM-2's exact state (``ease_factor``
  starting at 2.50, ``repetitions``, ``lapses``), and SM-2 grades each recall
  from 0 (blackout) to 5 (perfect); a rating below 3 is a lapse. No other
  per-card rating scale exists in this project — the 0-100 numbers in
  ``frontend/src/lib/skills.ts`` are *topic* scores derived in the browser from
  localStorage, not a flashcard judgment — so the standard scale is used rather
  than one invented here.
* ``reviewed_at`` — NOT NULL ``TIMESTAMPTZ``, default ``CURRENT_TIMESTAMP``.
  When the learner answered, not when the row was written; a backfill may set
  the real instant.
* ``previous_interval`` / ``next_interval`` — nullable ``INTEGER``, checked
  non-negative. The before/after values of ``review_schedule.interval_days``
  for this review. Recorded rather than recomputed because the schedule is
  mutable: once the next review advances it, the interval this rating produced
  is only recoverable from this row. NULL means "not recorded" (a first review
  has nothing to compare against; a caller may log a rating before a scheduler
  chooses the next interval) — ``0`` would be a different claim.

What is deliberately not stored
-------------------------------
No ``due_at``, ``ease_factor``, ``repetitions`` or authoritative
``interval_days``: those stay on ``review_schedule``, and copying them into
every review would let the two disagree and give "what is due?" two answers. A
review row says what happened; the schedule says where things stand.

No unique constraint
--------------------
Two reviews of the same card at the same instant are two events, not a
duplicate — unlike ``quiz_attempt_answers``, where one attempt has one answer
per question. Each review is a separate immutable row; nothing is updated in
place, and there is no ``updated_at`` because a review is never edited.

Checks
------
``ck_flashcard_reviews_rating_range`` (``rating BETWEEN 0 AND 5``) is the SM-2
scale, so a 1-5 star value, a 0-100 percentage or a negative cannot be stored
by mistake. ``ck_flashcard_reviews_previous_interval_non_negative`` and
``ck_flashcard_reviews_next_interval_non_negative`` keep an interval from
claiming a negative number of days when it is provided.

Index
-----
``ix_flashcard_reviews_schedule_id`` serves "this schedule's history" (the
read that reconstructs how a card reached its current interval) and the
foreign-key delete check. PostgreSQL does not index foreign keys. It is a plain
single-column index: a schedule's history is small, so ordering a few rows by
``reviewed_at`` needs no composite index.

Delete behaviour
----------------
``ON DELETE NO ACTION``: review history is not deleted as a side effect. A
schedule with reviews cannot be removed until those reviews are deleted
deliberately, and — because ``review_schedule`` itself cascades from
``flashcards`` and ``users`` — deleting a card that has been reviewed is
refused too, rather than silently erasing the record of what somebody studied.
This is the same asymmetry ``quiz_attempt_answers`` uses for ``question_id``:
the child that is merely *content* cascades, the child that is *history* does
not. ``CASCADE`` would have made a card cleanup destroy the learning record,
which is exactly the accident this rule prevents.

Nothing existing is altered: ``review_schedule`` keeps its keys, columns and
constraints. ``downgrade`` drops the index and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0024_flashcard_reviews"
down_revision = "0023_review_schedule"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "flashcard_reviews",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("schedule_id", postgresql.UUID(as_uuid=True), nullable=False),
        # SM-2 quality: 0 (blackout) … 5 (perfect).
        sa.Column("rating", sa.Integer(), nullable=False),
        sa.Column(
            "reviewed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column("previous_interval", sa.Integer(), nullable=True),
        sa.Column("next_interval", sa.Integer(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            "rating >= 0 AND rating <= 5",
            name="ck_flashcard_reviews_rating_range",
        ),
        sa.CheckConstraint(
            "previous_interval IS NULL OR previous_interval >= 0",
            name="ck_flashcard_reviews_previous_interval_non_negative",
        ),
        sa.CheckConstraint(
            "next_interval IS NULL OR next_interval >= 0",
            name="ck_flashcard_reviews_next_interval_non_negative",
        ),
        sa.ForeignKeyConstraint(
            ["schedule_id"],
            ["review_schedule.id"],
            name="fk_flashcard_reviews_schedule_id_review_schedule",
            # History is not deleted as a side effect of removing a schedule.
            ondelete="NO ACTION",
        ),
    )
    op.create_index(
        "ix_flashcard_reviews_schedule_id", "flashcard_reviews", ["schedule_id"]
    )


def downgrade() -> None:
    op.drop_index(
        "ix_flashcard_reviews_schedule_id", table_name="flashcard_reviews"
    )
    op.drop_table("flashcard_reviews")
