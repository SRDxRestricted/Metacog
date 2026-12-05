"""Create the users table.

Revision ID: 0003_users
Revises: 0002_fulltext
Create Date: 2026-12-05

The ``citext`` extension is enabled first, idempotently, so the ``email`` column
type exists on a database where it was never installed; the statement is a
no-op (a notice, not an error) where it already is. It is deliberately not
dropped in ``downgrade``: dropping an extension is a database-wide action that
could break other schemas, the same reasoning ``0001`` applies to ``vector``.

Columns:

* ``id`` — UUID primary key, filled by PostgreSQL's built-in
  ``gen_random_uuid()`` (PostgreSQL 13+, no ``pgcrypto`` required), so inserts
  from pgAdmin or a script also get an id.
* ``email`` — CITEXT, NOT NULL, unique: case-insensitive by type, and
  ``uq_users_email`` (not application code) is what prevents duplicates.
* ``full_name`` — optional display name.
* ``password_hash`` — optional text holding a salted, slow hash (bcrypt/argon2)
  for a custom login; NULL means "no local password" (invited, SSO or migrated
  user). No plaintext password is ever stored here.
* ``is_active`` — NOT NULL boolean, default TRUE, for soft deactivation.
* ``created_at`` — NOT NULL timestamptz, default CURRENT_TIMESTAMP.

``downgrade`` drops the table, which also drops its unique constraint/index;
only the rows in ``users`` are lost, and re-running ``upgrade`` recreates it.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003_users"
down_revision = "0002_fulltext"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS citext")
    op.create_table(
        "users",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("email", postgresql.CITEXT(), nullable=False),
        sa.Column("full_name", sa.String(length=255), nullable=True),
        sa.Column("password_hash", sa.Text(), nullable=True),
        sa.Column(
            "is_active",
            sa.Boolean(),
            server_default=sa.text("TRUE"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("email", name="uq_users_email"),
    )


def downgrade() -> None:
    # The primary key and uq_users_email (with its unique index) go with the
    # table; the citext extension stays installed on purpose.
    op.drop_table("users")
