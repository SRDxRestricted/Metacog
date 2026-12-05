"""Create the documents table.

Revision ID: 0007_documents
Revises: 0006_auth_link
Create Date: 2026-12-05

One row per uploaded document — the file a workspace added, who added it, where
its bytes are stored, and where it sits in the ingestion pipeline. The ``chunks``
table already stores the extracted text; this table is the record of the source
those chunks came from.

Columns
-------
* ``id`` — UUID primary key, filled by PostgreSQL's ``gen_random_uuid()`` so a
  row inserted from pgAdmin or a script also gets an id.
* ``workspace_id`` — NOT NULL, foreign key to ``workspaces.id``.
* ``uploaded_by`` — NOT NULL, foreign key to ``users.id``.
* ``rag_key`` — NOT NULL, ``varchar(255)``, globally unique. This is the string
  ``chunks.document_id`` already holds: the chunker defaults the id to the file
  stem, so ``handbook.pdf`` produces ``handbook:1:1``, ``handbook:1:2``, … The
  unique constraint is what makes re-ingestion idempotent and keeps a citation
  resolvable to exactly one document.
* ``file_name`` — NOT NULL, the name the user uploaded (display only).
* ``storage_key`` — NOT NULL, TEXT: the object-storage key holding the bytes.
  TEXT rather than varchar because a key is a path, not a label, and truncating
  it would make the file unreachable.
* ``mime_type`` — nullable, ``varchar(100)``; unknown until the upload is
  inspected, so it cannot be NOT NULL.
* ``status`` — NOT NULL, ``varchar(50)``, default ``'pending'``, restricted by
  ``ck_documents_status_valid`` to ``('pending', 'processing', 'indexed',
  'failed')``. Nothing in the application wrote a document status before this
  table existed, so these are the stages the pipeline actually has: created,
  being processed (extract → chunk → embed), chunks written, or aborted with the
  reason in ``metadata``.
* ``metadata`` — nullable JSONB for per-document facts that differ by format
  (page count, OCR warnings, extractor settings, failure reason).
* ``created_at`` / ``updated_at`` — NOT NULL timestamptz, default
  ``CURRENT_TIMESTAMP``. There is no update trigger: a state transition writes
  ``updated_at`` explicitly, so the writer decides what "updated" means.

Delete behaviour
----------------
Both foreign keys use the default ``NO ACTION`` rule, matching ``workspaces`` and
``workspace_members``: deleting a workspace or a user that still has documents is
refused instead of silently cascading the loss of the files and their chunks.
``NO ACTION`` also means PostgreSQL makes no implicit change to ``chunks``.
Chunks are never cascade-deleted by this table — an explicit cleanup path
(delete chunks by ``document_id``, then the row) is application policy, and
changing that is a deliberate future migration.

Deliberately not done here
--------------------------
* No ``document_ingestion_jobs`` table and no second chunks table.
* No foreign key from ``chunks.document_id`` to ``documents.rag_key``:
  ``chunks`` predates this table and holds rows from the evaluation corpus
  (``sample``, ``tune``) that have no uploaded document behind them, so the
  constraint would reject existing data and break retrieval.

``downgrade`` drops the indexes and the table. Only rows in ``documents`` are
lost; ``workspaces``, ``users`` and ``chunks`` are untouched.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0007_documents"
down_revision = "0006_auth_link"
branch_labels = None
depends_on = None

DOCUMENT_STATUSES = ("pending", "processing", "indexed", "failed")
DEFAULT_DOCUMENT_STATUS = "pending"


def upgrade() -> None:
    op.create_table(
        "documents",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("uploaded_by", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("rag_key", sa.String(length=255), nullable=False),
        sa.Column("file_name", sa.String(length=255), nullable=False),
        sa.Column("storage_key", sa.Text(), nullable=False),
        sa.Column("mime_type", sa.String(length=100), nullable=True),
        sa.Column(
            "status",
            sa.String(length=50),
            server_default=sa.text(f"'{DEFAULT_DOCUMENT_STATUS}'"),
            nullable=False,
        ),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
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
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_documents_workspace_id_workspaces",
        ),
        sa.ForeignKeyConstraint(
            ["uploaded_by"],
            ["users.id"],
            name="fk_documents_uploaded_by_users",
        ),
        sa.UniqueConstraint("rag_key", name="uq_documents_rag_key"),
        sa.CheckConstraint(
            "status IN ("
            + ", ".join(repr(status) for status in DOCUMENT_STATUSES)
            + ")",
            name="ck_documents_status_valid",
        ),
    )
    # PostgreSQL does not index foreign keys; both are filtered on directly
    # ("documents in this workspace", "documents uploaded by this user") and
    # are checked by the NO ACTION delete rules above.
    op.create_index("ix_documents_workspace_id", "documents", ["workspace_id"])
    op.create_index("ix_documents_uploaded_by", "documents", ["uploaded_by"])


def downgrade() -> None:
    # Named explicitly so a half-applied upgrade can still be rolled back; the
    # table drop below would remove the indexes anyway.
    op.drop_index("ix_documents_uploaded_by", table_name="documents")
    op.drop_index("ix_documents_workspace_id", table_name="documents")
    op.drop_table("documents")
