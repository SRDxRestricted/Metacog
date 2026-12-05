"""Link ``chunks.document_id`` to ``documents.rag_key``.

Revision ID: 0009_chunks_document_fk
Revises: 0008_ingestion_jobs
Create Date: 2026-12-05

The ``chunks`` table predates ``documents``: it stores the extracted, embedded
text and identifies its source by ``document_id``, a ``varchar(255)`` that is the
citation prefix (``document_id:page_number:chunk_index``). ``documents`` now
records that source in its globally unique ``rag_key``. This migration makes the
link explicit at the database level:

    documents.rag_key  <——  chunks.document_id      (many chunks per document)

What this migration does
-----------------------
Exactly one thing: ``ADD CONSTRAINT fk_chunks_document_id_documents FOREIGN KEY
(document_id) REFERENCES documents (rag_key) ON DELETE NO ACTION``.

Nothing else about ``chunks`` is touched. The table name, the ``bigint`` primary
key, ``vector(384)``, ``uq_chunks_chunk_id``, the HNSW index
``ix_chunks_embedding_hnsw``, the GIN index ``ix_chunks_search_vector_gin``, the
composite ``ix_chunks_document_order`` and ``ix_chunks_document_id`` all stay
exactly as they are. ``document_id`` stays ``varchar(255)`` — changing it to UUID
would rewrite every chunk, break the ``document_id:page:index`` citation format
that retrieval, reranking and answer-citation code all parse, and lose the
readable handle in every stored ``chunk_id``.

No new index is created: PostgreSQL does not index foreign keys automatically,
but ``ix_chunks_document_id`` (from ``0001``) already exists and is exactly the
index the referential-integrity check needs. The referenced side needs a unique
index, which ``uq_documents_rag_key`` provides.

Delete behaviour: ``NO ACTION``
-------------------------------
Deleting a document that still has chunks is **refused**. Chunks are the RAG
data itself — the only thing retrieval can return and the only thing a citation
can point at — so silently cascading their deletion when a document row is
removed is the one outcome that cannot be undone. ``NO ACTION`` makes the loss
explicit: removing a document means deleting its chunks first (they are matched
by value, so ``DELETE FROM chunks WHERE document_id = <rag_key>``), then the
document; its ingestion jobs follow by their own ``ON DELETE CASCADE``. Because
the constraint is ``NO ACTION`` rather than ``RESTRICT``, the check is deferred
to the end of the statement, which keeps bulk deletes of both tables in one
statement possible.

Data safety
-----------
Adding the foreign key requires every existing ``chunks.document_id`` to have a
matching ``documents.rag_key``. Nothing is deleted or rewritten here:

* the pre-flight block below counts the *distinct* orphan ``document_id`` values
  and, if any exist, raises with the first five of them and changes nothing —
  the migration aborts and existing chunks stay intact;
* an empty ``chunks`` table (the case in this database today) passes trivially:
  there are no rows to validate, so the constraint is added immediately;
* a ``chunks`` table that does not exist at all is skipped with a notice, so the
  migration is harmless on a database restored without the RAG table.

Backfilling missing documents
-----------------------------
Do **not** delete chunks to satisfy the constraint. Create the document rows the
chunks already imply, using the identifiers they already carry. Compute the
full expression once (``DISTINCT`` matters: a document has many chunks, and one
row per document is required) and inspect it before inserting:

.. code-block:: sql

    -- 1. See exactly which documents are missing, and how many chunks each has.
    SELECT ch.document_id, count(*) AS chunks, min(ch.created_at) AS first_seen
    FROM chunks ch
    WHERE NOT EXISTS (SELECT 1 FROM documents d WHERE d.rag_key = ch.document_id)
    GROUP BY ch.document_id
    ORDER BY ch.document_id;

.. code-block:: sql

    -- 2. Create them. rag_key comes from the chunk itself; workspace_id and
    --    uploaded_by must be real rows (both columns are NOT NULL), so pick the
    --    workspace and user that own this corpus. ``status = 'indexed'`` is
    --    correct precisely because the chunks already exist and are retrievable.
    INSERT INTO documents
        (workspace_id, uploaded_by, rag_key, file_name, storage_key, status, metadata)
    SELECT
        :workspace_id,                       -- an existing workspaces.id
        :uploaded_by,                        -- an existing users.id
        ch.document_id,
        ch.document_id || '.pdf',            -- best known original name
        'legacy/' || ch.document_id,         -- best known storage key
        'indexed',
        jsonb_build_object('backfilled_from', 'chunks', 'chunk_count', ch.chunks)
    FROM (
        SELECT document_id, count(*) AS chunks
        FROM chunks
        GROUP BY document_id
    ) ch
    WHERE NOT EXISTS (SELECT 1 FROM documents d WHERE d.rag_key = ch.document_id)
    ON CONFLICT (rag_key) DO NOTHING;

Then re-run the migration. ``downgrade`` drops only the constraint; no row is
modified in either direction, so data is preserved on the way back too.
"""

from __future__ import annotations

from alembic import op

revision = "0009_chunks_document_fk"
down_revision = "0008_ingestion_jobs"
branch_labels = None
depends_on = None

#: Refuses to add the constraint while a chunk points at a document that does
#: not exist. Deliberately has no trailing semicolon: Alembic appends one.
#: ``count(*)`` is over ``DISTINCT document_id``, so the number reported is
#: documents to create, not chunks to fix.
_PREFLIGHT = """
DO $$
DECLARE
    missing bigint;
    orphans text;
    total_chunks bigint;
BEGIN
    IF to_regclass('public.documents') IS NULL THEN
        RAISE EXCEPTION
            'public.documents does not exist. Run 0007_documents first. '
            'No changes were made.';
    END IF;

    IF to_regclass('public.chunks') IS NULL THEN
        RAISE NOTICE
            'public.chunks not found: skipping the document foreign key.';
        RETURN;
    END IF;

    SELECT count(*) INTO total_chunks FROM public.chunks;

    SELECT count(*) INTO missing
    FROM (SELECT DISTINCT document_id FROM public.chunks) ch
    WHERE NOT EXISTS (
        SELECT 1 FROM public.documents d WHERE d.rag_key = ch.document_id
    );

    IF missing > 0 THEN
        SELECT string_agg(t.document_id, ', ') INTO orphans
        FROM (
            SELECT DISTINCT ch.document_id
            FROM public.chunks ch
            WHERE NOT EXISTS (
                SELECT 1 FROM public.documents d WHERE d.rag_key = ch.document_id
            )
            ORDER BY 1
            LIMIT 5
        ) t;

        RAISE EXCEPTION
            '% document(s) referenced by % existing chunk(s) have no matching '
            'documents.rag_key (e.g. %). No changes were made and no chunk was '
            'modified. Backfill the documents table from the identifiers the '
            'chunks already carry (workspace_id and uploaded_by must be real '
            'rows; status = ''indexed'' because the chunks are already '
            'retrievable), then re-run this migration. See the module docstring '
            'of 0009_chunks_document_fk for the exact INSERT ... SELECT.',
            missing, total_chunks, orphans;
    END IF;
END $$
"""


def upgrade() -> None:
    # Abort before touching anything if referential integrity is not in place.
    op.execute(_PREFLIGHT)

    op.create_foreign_key(
        "fk_chunks_document_id_documents",
        source_table="chunks",
        referent_table="documents",
        local_cols=["document_id"],
        remote_cols=["rag_key"],
        # Chunks are the RAG data; deleting a document must not take them
        # silently. Delete the chunks explicitly first, then the document.
        ondelete="NO ACTION",
    )


def downgrade() -> None:
    # Drops the link only: no chunk, document or index is touched, so the
    # rollback is data-safe in both directions.
    op.drop_constraint(
        "fk_chunks_document_id_documents",
        "chunks",
        type_="foreignkey",
    )
