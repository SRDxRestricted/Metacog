"""Create the topics table.

Revision ID: 0019_topics
Revises: 0018_quiz_attempt_answers
Create Date: 2026-12-06

The global study taxonomy: one row per topic, optionally nested under a parent
topic through a self-referencing foreign key. Module 5's mastery, flashcard and
review tables hang off these rows and are deliberately **not** created here.

Columns
-------
* ``id`` — UUID primary key, ``gen_random_uuid()``. Surrogate: the name is the
  thing people type, but it can be reworded, so it is not the key.
* ``parent_topic_id`` — nullable UUID, foreign key to **``topics.id``** (this
  same table). NULL means a top-level topic; otherwise the topic is a subtopic of
  the row it points at. Indexed: PostgreSQL does not index foreign keys, and
  \"the children of this topic\" (the tree walk) as well as the cascade filter on
  it.
* ``name`` — NOT NULL ``varchar(255)``, **globally unique** (``uq_topics_name``).
  Topics are a global taxonomy, not workspace-owned — the design diagram has no
  ``workspace_id`` and the frontend's ``Topic`` is ``{ name, subject, code,
  weight, target }`` with no ownership — so \"Backpropagation\" is one row no
  matter who studies it, and a second insert is a uniqueness violation rather
  than a duplicate subject that splits mastery history. Names compare
  case-sensitively; ``citext`` or a ``lower(name)`` unique index is a deliberate
  future migration if that is wanted (``users.email`` uses ``citext`` because an
  email is one identity; topic names are curated by the application).
* ``description`` — nullable TEXT, an optional gloss for the UI.
* ``created_at`` — NOT NULL timestamptz, default ``CURRENT_TIMESTAMP``.

Self-reference
--------------
``topics.id → topics.parent_topic_id``: one parent topic has many subtopics,
each subtopic has at most one parent, and a top-level topic has none. It is a
tree in one table (no second \"subtopics\" table with two columns).

* ``ck_topics_not_own_parent`` — ``parent_topic_id IS NULL OR parent_topic_id
  <> id`` — refuses the one-row cycle the database can see.
* **Deeper cycles** (A → B → A or longer) cannot be expressed as a row
  constraint: they are prevented when a parent is assigned, by walking the
  ancestors with a recursive CTE and refusing the update if this topic is already
  among them. That is an application rule (documented on the model); a trigger is
  the alternative if the table must defend itself against writers that bypass the
  API.
* ``ON DELETE CASCADE`` — deleting a topic deletes its branch. A subtopic has no
  meaning without its parent (\"Vanishing gradients\" would silently become a
  top-level topic), so a delete removes the whole subtree deliberately, the same
  way ``questions`` go with their ``quiz``. Later tables that reference topics
  decide for themselves whether history blocks such a delete.

Nothing existing is altered and no table is recreated. ``downgrade`` drops the
index and the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0019_topics"
down_revision = "0018_quiz_attempt_answers"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "topics",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("parent_topic_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        # Global taxonomy: one row per subject, as the design diagram specifies.
        sa.UniqueConstraint("name", name="uq_topics_name"),
        # The one-row cycle the database can see; longer cycles are an
        # application check (documented above).
        sa.CheckConstraint(
            "parent_topic_id IS NULL OR parent_topic_id <> id",
            name="ck_topics_not_own_parent",
        ),
        sa.ForeignKeyConstraint(
            ["parent_topic_id"],
            ["topics.id"],
            name="fk_topics_parent_topic_id_topics",
            # A subtopic has no meaning without its parent: the branch goes.
            ondelete="CASCADE",
        ),
    )
    op.create_index("ix_topics_parent_topic_id", "topics", ["parent_topic_id"])


def downgrade() -> None:
    op.drop_index("ix_topics_parent_topic_id", table_name="topics")
    op.drop_table("topics")
