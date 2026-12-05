"""Create the document_ingestion_jobs table.

Revision ID: 0008_ingestion_jobs
Revises: 0007_documents
Create Date: 2026-12-05

One row per ingestion attempt for one document: the audit trail of the pipeline
run, not the data itself. A document can accumulate many rows — the first
attempt, a retry after a failure, a re-ingest after the file was replaced — so
history is never overwritten and the newest row is the current state.

Columns
-------
* ``id`` — UUID primary key, filled by PostgreSQL's ``gen_random_uuid()`` so a
  row inserted from pgAdmin or a script also gets an id.
* ``document_id`` — NOT NULL, foreign key to ``documents.id``.
* ``status`` — NOT NULL, ``varchar(50)``, default ``'pending'``, restricted by
  ``ck_document_ingestion_jobs_status_valid`` to the *same* four values
  ``documents.status`` uses: ``('pending', 'processing', 'indexed', 'failed')``.
  Reusing the vocabulary is deliberate — a job that reaches ``indexed`` is what
  moves its document to ``indexed``, and one that ends ``failed`` leaves the
  document ``failed`` with the reason in ``error_message``. Two different sets
  of words would let the tables disagree about what "done" means.
* ``current_stage`` — nullable ``varchar(100)``. The values are the pipeline's
  own stages, taken from the module docstrings that already define them:

  ==================  =======  ===========================================
  value               stage    module
  ==================  =======  ===========================================
  ``extraction``      1        ``src/pdf_extractor.py``
  ``chunking``        2        ``src/chunking.py``
  ``embedding``       3        ``src/embedding_service.py``
  ``storage``         4        ``src/vector_store.py``
  ==================  =======  ===========================================

  ``ck_document_ingestion_jobs_stage_valid`` accepts NULL (nothing started yet)
  or one of those four, so a job can never record a stage the code cannot
  perform.
* ``attempt_count`` — NOT NULL integer, default 0. ``>= 0`` is a CHECK
  (``ck_document_ingestion_jobs_attempt_count_non_negative``), so a decrement
  bug or a hand-written row cannot claim a negative number of attempts and
  mislead retry/backoff logic. A queued job has not been attempted yet, hence
  the 0 default.
* ``error_message`` — nullable TEXT: the failure reason, unbounded because a
  stack-trace summary should not be truncated into something misleading.
* ``created_at`` — NOT NULL timestamptz: when the job was queued.
* ``updated_at`` — NOT NULL timestamptz: the last write of any kind. No
  trigger, matching ``documents``: the writer sets it when it changes state.
* ``started_at`` — nullable timestamptz: when a worker picked the job up.
* ``completed_at`` — nullable timestamptz: when it reached a terminal state
  (``indexed`` or ``failed``). Both are nullable because a queued or in-flight
  job has not reached those points. Durations then come from the data itself:
  run time is ``completed_at - started_at``, queue wait is
  ``started_at - created_at``.

Delete behaviour
----------------
``ON DELETE CASCADE`` — a deliberate exception to the ``NO ACTION`` rule used by
``workspaces``, ``users`` and ``documents``. Those cascades would destroy a
user's actual data; a job row is bookkeeping *about* that data. It has no
meaning without its document, it is never the source of a citation, and it
should not block deleting a document. Cascading removes run history and nothing
else: ``chunks`` is untouched, and deleting a job never deletes a chunk (chunks
are matched to a document by ``document_id``/``rag_key`` value, not by a
foreign key).

``downgrade`` drops the index and the table. Only rows in
``document_ingestion_jobs`` are lost; ``documents`` and ``chunks`` are untouched.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0008_ingestion_jobs"
down_revision = "0007_documents"
branch_labels = None
depends_on = None

#: Same four values as ``documents.status`` (see 0007) so the two tables share
#: one vocabulary.
INGESTION_JOB_STATUSES = ("pending", "processing", "indexed", "failed")
DEFAULT_INGESTION_JOB_STATUS = "pending"

#: The pipeline's real stages — stage 1..4 from ``src/`` module docstrings.
INGESTION_STAGES = ("extraction", "chunking", "embedding", "storage")


def upgrade() -> None:
    op.create_table(
        "document_ingestion_jobs",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "status",
            sa.String(length=50),
            server_default=sa.text(f"'{DEFAULT_INGESTION_JOB_STATUS}'"),
            nullable=False,
        ),
        sa.Column("current_stage", sa.String(length=100), nullable=True),
        sa.Column(
            "attempt_count",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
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
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name="fk_document_ingestion_jobs_document_id_documents",
            # Bookkeeping, not data: it dies with its document instead of
            # blocking the delete (documented in the module docstring).
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "status IN ("
            + ", ".join(repr(status) for status in INGESTION_JOB_STATUSES)
            + ")",
            name="ck_document_ingestion_jobs_status_valid",
        ),
        sa.CheckConstraint(
            "current_stage IS NULL OR current_stage IN ("
            + ", ".join(repr(stage) for stage in INGESTION_STAGES)
            + ")",
            name="ck_document_ingestion_jobs_stage_valid",
        ),
        sa.CheckConstraint(
            "attempt_count >= 0",
            name="ck_document_ingestion_jobs_attempt_count_non_negative",
        ),
    )
    # PostgreSQL does not index foreign keys; "jobs of this document" and the
    # ON DELETE CASCADE check both filter on it.
    op.create_index(
        "ix_document_ingestion_jobs_document_id",
        "document_ingestion_jobs",
        ["document_id"],
    )


def downgrade() -> None:
    # Named explicitly so a half-applied upgrade can still be rolled back; the
    # table drop below would remove the index anyway.
    op.drop_index(
        "ix_document_ingestion_jobs_document_id",
        table_name="document_ingestion_jobs",
    )
    op.drop_table("document_ingestion_jobs")
