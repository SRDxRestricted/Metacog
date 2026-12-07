"""Create the review_schedule table.

Revision ID: 0023_review_schedule
Revises: 0022_question_topics
Create Date: 2026-12-07

Where one learner stands with one card: when ``flashcards`` should next be
shown and the figures a spaced-repetition scheduler advances. The card is
shared material, the schedule is personal, so the pair ``(user, flashcard)`` is
unique and two people studying the same card keep independent rows.
``flashcard_reviews`` (the per-review history) is deliberately **not** created
here.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``. Surrogate: the identity
  that matters is the ``(user_id, flashcard_id)`` pair, enforced below.
* ``flashcard_id`` — NOT NULL, foreign key to ``flashcards.id``: the card being
  scheduled.
* ``user_id`` — NOT NULL, foreign key to ``users.id``, the
  ``auth.users``-aligned profile, so the id a request carries in ``sub`` is
  already a valid value.
* ``due_at`` — NOT NULL ``TIMESTAMPTZ``: the instant the card becomes due.
  Stored, not derived, so a scheduler can pull a card forward (a lapse) or push
  it back (an override); "review now" is ``due_at <= now()``, one indexed range
  scan. No default: a schedule with no due date has no meaning, so the writer
  must choose one.
* ``interval_days`` — NOT NULL ``INTEGER``, default 0. The interval the
  scheduler last chose, in whole days; 0 is "never reviewed".
* ``ease_factor`` — NOT NULL ``NUMERIC(5,2)``, default 2.50. **NUMERIC, not
  float:** ease is multiplied and compared against a floor, and a boundary
  comparison must be exact — 2.50 is not representable as a binary fraction.
  2.50 is the standard SM-2 starting ease.
* ``repetitions`` — NOT NULL ``INTEGER``, default 0: consecutive successful
  reviews.
* ``lapses`` — NOT NULL ``INTEGER``, default 0: times the learner forgot the
  card, kept for statistics and penalty logic.
* ``created_at`` / ``updated_at`` — NOT NULL ``TIMESTAMPTZ``, default
  ``CURRENT_TIMESTAMP``. ``created_at`` is when the schedule was made,
  ``updated_at`` the last write that advanced it (no trigger: the writer sets
  it, the rule ``documents`` and ``topic_mastery`` follow).

No scheduling algorithm is defined here
---------------------------------------
Nothing in ``rag/src`` computes an interval. The only related code is the
browser's ``reviewInterval()`` (``frontend/src/lib/skills.ts``), a display
heuristic that maps a topic's localStorage rating to a gap of days — not a
per-card scheduler, and not something this table can adopt without inventing a
mapping. The defaults above are therefore the neutral SM-2 starting state, and
how a review advances them is the writer's decision. A DEFAULT or trigger
expressing a policy would silently choose it for every caller, so this migration
stores the numbers and nothing else. ``interval_days`` (the policy's interval)
and ``due_at`` (the outcome) are both kept so an audit can compare them.

Unique constraint
-----------------
``uq_review_schedule_user_flashcard`` on ``(user_id, flashcard_id)``: one
active schedule per learner per card. Two rows for the same pair would make
"when is this due?" ambiguous, and a scheduler that runs twice or two requests
racing would otherwise create them. The write path is an upsert on this key;
history belongs to ``flashcard_reviews``, which does not exist yet.

Checks
------
``interval_days``, ``repetitions`` and ``lapses`` are checked ``>= 0`` and
``ease_factor`` ``> 0``, so a decrement bug or a hand-written row cannot store a
state no scheduler could produce (a negative interval would schedule a card in
the past forever, and a zero ease has no meaning).

Indexes
-------
The unique key's leading column serves "my schedules" and "what is due for me",
so no separate ``user_id`` index is created (it would duplicate the left side of
that B-tree). ``ix_review_schedule_flashcard_id`` answers "who is studying this
card" and is the lookup the card-side cascade performs; ``ix_review_schedule_due_at``
serves the global due sweep (``due_at <= now()``). PostgreSQL does not index
foreign keys, and neither column prefixes the unique key.

Delete behaviour
----------------
Both foreign keys are ``ON DELETE CASCADE``. These rows are per-user activity
state, like ``quiz_attempts``, not the product's record of progress like
``topic_mastery``: if the learner is removed their schedules have no owner, and
if the card is removed there is nothing left to schedule. ``NO ACTION`` would
make a card undeletable and block an account cleanup; ``SET NULL`` is not
possible because ``flashcard_id`` is NOT NULL by design.

Nothing existing is altered: ``flashcards`` and ``users`` keep their keys,
columns and constraints. ``downgrade`` drops the indexes and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0023_review_schedule"
down_revision = "0022_question_topics"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "review_schedule",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("flashcard_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        # Stored, not computed from created_at + interval: an override must be
        # expressible.
        sa.Column("due_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "interval_days",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        # Exact decimals: ease is compared against a floor.
        sa.Column(
            "ease_factor",
            sa.Numeric(5, 2),
            server_default=sa.text("2.50"),
            nullable=False,
        ),
        sa.Column(
            "repetitions",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "lapses",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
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
        # One active schedule per learner per card; also indexes user_id.
        sa.UniqueConstraint(
            "user_id",
            "flashcard_id",
            name="uq_review_schedule_user_flashcard",
        ),
        sa.CheckConstraint(
            "interval_days >= 0",
            name="ck_review_schedule_interval_days_non_negative",
        ),
        sa.CheckConstraint(
            "repetitions >= 0",
            name="ck_review_schedule_repetitions_non_negative",
        ),
        sa.CheckConstraint(
            "lapses >= 0",
            name="ck_review_schedule_lapses_non_negative",
        ),
        sa.CheckConstraint(
            "ease_factor > 0",
            name="ck_review_schedule_ease_factor_positive",
        ),
        sa.ForeignKeyConstraint(
            ["flashcard_id"],
            ["flashcards.id"],
            name="fk_review_schedule_flashcard_id_flashcards",
            # A schedule with no card has nothing left to schedule.
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_review_schedule_user_id_users",
            # Per-user activity state, not progress worth blocking a delete on.
            ondelete="CASCADE",
        ),
    )
    # The unique key covers user_id lookups; card and due sweep need their own.
    op.create_index(
        "ix_review_schedule_flashcard_id", "review_schedule", ["flashcard_id"]
    )
    op.create_index("ix_review_schedule_due_at", "review_schedule", ["due_at"])


def downgrade() -> None:
    op.drop_index("ix_review_schedule_due_at", table_name="review_schedule")
    op.drop_index("ix_review_schedule_flashcard_id", table_name="review_schedule")
    op.drop_table("review_schedule")
