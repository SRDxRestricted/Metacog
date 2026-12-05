"""Create the workspace_members join table.

Revision ID: 0005_workspace_members
Revises: 0004_workspaces
Create Date: 2026-12-05

One row per (workspace, user) membership — the many-to-many link between
``workspaces`` and ``users``.

* The primary key is the pair ``(workspace_id, user_id)``, so the same user
  cannot join the same workspace twice; the database enforces it rather than
  application code. PostgreSQL's primary-key index is ordered by
  ``workspace_id`` first, which already serves "members of this workspace".
* ``ix_workspace_members_user_id`` covers the other direction ("workspaces of
  this user"), which the composite key cannot serve because ``user_id`` is its
  second column. ``workspace_id`` is not indexed again: the primary-key index
  already does that, and a duplicate would only cost writes.
* ``ck_workspace_members_role_valid`` restricts ``role`` to
  ``('owner', 'admin', 'member')``; ``owner`` created the workspace, ``admin``
  manages members, ``member`` reads and contributes. The default ``'member'``
  is the least privileged role.
* Both foreign keys use the default ``NO ACTION`` rule, matching
  ``workspaces``: a workspace or user that still has memberships cannot be
  deleted by accident.

``downgrade`` drops the index and the table; rows in ``workspaces``, ``users``
and every other table are untouched.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0005_workspace_members"
down_revision = "0004_workspaces"
branch_labels = None
depends_on = None

WORKSPACE_ROLES = ("owner", "admin", "member")
DEFAULT_WORKSPACE_ROLE = "member"


def upgrade() -> None:
    op.create_table(
        "workspace_members",
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "role",
            sa.String(length=50),
            server_default=sa.text(f"'{DEFAULT_WORKSPACE_ROLE}'"),
            nullable=False,
        ),
        sa.Column(
            "joined_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint(
            "workspace_id", "user_id", name="pk_workspace_members"
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_workspace_members_workspace_id_workspaces",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_workspace_members_user_id_users",
        ),
        sa.CheckConstraint(
            "role IN ("
            + ", ".join(repr(role) for role in WORKSPACE_ROLES)
            + ")",
            name="ck_workspace_members_role_valid",
        ),
    )
    # "Workspaces of this user": the reverse of the primary-key order.
    op.create_index("ix_workspace_members_user_id", "workspace_members", ["user_id"])


def downgrade() -> None:
    # Named explicitly so a half-applied upgrade can still be rolled back.
    op.drop_index("ix_workspace_members_user_id", table_name="workspace_members")
    op.drop_table("workspace_members")
