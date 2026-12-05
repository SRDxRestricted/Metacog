"""Create the workspaces table.

Revision ID: 0004_workspaces
Revises: 0003_users
Create Date: 2026-12-05

``created_by`` is a foreign key to ``users.id`` with the default ``NO ACTION``
delete rule: a workspace cannot exist without a valid creator, and deleting a
user who still owns workspaces is refused rather than silently cascading the
loss of their data. The constraint is named ``fk_workspaces_created_by_users``
so pgAdmin, ``ALTER TABLE`` and future migrations can refer to it explicitly.

PostgreSQL does not index foreign key columns on its own, so
``ix_workspaces_created_by`` is created separately: it serves "workspaces of
this user" lookups and the referential-integrity check on user changes.

``downgrade`` drops the index and the table. Only rows in ``workspaces`` are
lost; ``users`` is untouched, and the foreign key disappears with the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0004_workspaces"
down_revision = "0003_users"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "workspaces",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["created_by"],
            ["users.id"],
            name="fk_workspaces_created_by_users",
        ),
    )
    op.create_index("ix_workspaces_created_by", "workspaces", ["created_by"])


def downgrade() -> None:
    # Named explicitly so a half-applied upgrade can still be rolled back; the
    # table drop below would remove the index anyway.
    op.drop_index("ix_workspaces_created_by", table_name="workspaces")
    op.drop_table("workspaces")
