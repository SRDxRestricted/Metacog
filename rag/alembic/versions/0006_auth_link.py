"""Link the profile table to Supabase Auth.

Revision ID: 0006_auth_link
Revises: 0005_workspace_members
Create Date: 2026-12-05

Supabase Auth becomes the identity provider: ``auth.users`` owns credentials,
``public.users`` becomes the Metacog profile table whose primary key *is* the
auth user id. After this migration a signed-in user's JWT ``sub`` is a valid key
in ``public.users`` and therefore in ``workspaces.created_by`` and
``workspace_members.user_id``.

What changes
------------
* ``users.id`` loses its ``gen_random_uuid()`` default — ids come from
  ``auth.users``. A default would let an insert create a profile no auth user
  owns.
* ``users.email`` becomes nullable: it is a cached copy of
  ``auth.users.email`` for the API to read, not the source of truth.
* ``password_hash`` is dropped. Supabase Auth hashes and verifies passwords;
  keeping a second hash would be an unmanaged parallel login path.
* ``is_active`` is dropped. Account suspension is ``auth.users.banned_until``;
  a second flag would disagree with it. Rows deliberately set to FALSE abort
  the migration instead of being silently discarded (see the guard below).
* ``users.id → auth.users(id) ON DELETE CASCADE`` is added, so a profile can
  only exist for a real auth user and deleting the auth user removes it.
* Profiles are backfilled for auth users that do not have one yet.
* Triggers create the profile row on signup and keep the cached email in step
  with ``auth.users.email``.

Safely handling existing data
-----------------------------
Nothing is altered until three pre-flight checks pass; each raises with the
offending row count and changes nothing:

1. every ``public.users.id`` must exist in ``auth.users`` (otherwise the new
   foreign key cannot be validated);
2. no row may still hold a ``password_hash`` — those hashes cannot be imported
   into Supabase Auth, so dropping the column would silently strand those users
   (re-create them in Auth, then ``UPDATE public.users SET password_hash =
   NULL`` and re-run);
3. no row may carry a deliberate ``is_active = FALSE`` suspension.

Portability
-----------
Every ``auth``-dependent step is wrapped in ``to_regclass('auth.users')``
guards, so ``alembic upgrade head`` still succeeds on a plain
PostgreSQL/pgvector database (local Docker, CI), where the profile remains
keyed by any UUID. Rollback restores the dropped columns but cannot restore
password hashes — they are unrecoverable by design.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0006_auth_link"
down_revision = "0005_workspace_members"
branch_labels = None
depends_on = None

#: Refuses to touch anything until the data fits the new shape. Deliberately
#: has no trailing semicolon: Alembic appends one to every statement.
_PREFLIGHT = """
DO $$
DECLARE
    orphans bigint;
    sample text;
    hashed bigint;
    suspended bigint;
BEGIN
    IF to_regclass('auth.users') IS NOT NULL THEN
        SELECT count(*) INTO orphans
        FROM public.users u
        WHERE NOT EXISTS (SELECT 1 FROM auth.users a WHERE a.id = u.id);

        IF orphans > 0 THEN
            SELECT string_agg(t.id::text, ', ') INTO sample
            FROM (
                SELECT u.id FROM public.users u
                WHERE NOT EXISTS (SELECT 1 FROM auth.users a WHERE a.id = u.id)
                ORDER BY u.id
                LIMIT 5
            ) t;
            RAISE EXCEPTION
                'public.users has % row(s) with no matching auth.users row (e.g. %). '
                'Create those users in Supabase Auth, or merge/delete the profile rows, '
                'then re-run. No changes were made.', orphans, sample;
        END IF;
    END IF;

    SELECT count(*) INTO hashed FROM public.users WHERE password_hash IS NOT NULL;
    IF hashed > 0 THEN
        RAISE EXCEPTION
            'public.users has % row(s) with a password_hash. Those hashes cannot be '
            'imported into Supabase Auth, so dropping the column would strand them. '
            'Re-create those users in Auth (signup or password reset), then run '
            'UPDATE public.users SET password_hash = NULL; and re-run this migration. '
            'No changes were made.', hashed;
    END IF;

    SELECT count(*) INTO suspended FROM public.users WHERE is_active = FALSE;
    IF suspended > 0 THEN
        RAISE EXCEPTION
            'public.users has % row(s) with is_active = FALSE. Suspension becomes '
            'auth.users.banned_until; record those bans in Supabase Auth first. '
            'No changes were made.', suspended;
    END IF;
END $$
"""

#: Adds the foreign key, then backfills a profile for every auth user that
#: lacks one. ``ON CONFLICT DO NOTHING`` means a pre-existing profile row, or an
#: existing cached email that belongs to a different row, cannot abort the run;
#: such a conflict is a data problem to inspect afterwards, not a half-applied
#: migration.
_LINK_AND_BACKFILL = """
DO $$
BEGIN
    IF to_regclass('auth.users') IS NULL THEN
        RAISE NOTICE 'auth.users not found: skipping the Supabase Auth link (plain PostgreSQL).';
        RETURN;
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'fk_users_id_auth_users'
    ) THEN
        ALTER TABLE public.users
            ADD CONSTRAINT fk_users_id_auth_users
            FOREIGN KEY (id) REFERENCES auth.users (id) ON DELETE CASCADE;
    END IF;

    INSERT INTO public.users (id, email)
    SELECT a.id, a.email FROM auth.users a
    ON CONFLICT DO NOTHING;
END $$
"""

#: Signup: a new auth user gets a profile row immediately, so no code path has
#: to remember to create one. Email change: the cached copy follows the source
#: of truth. ``SECURITY DEFINER`` is required because the writer of
#: ``auth.users`` is GoTrue, and ``search_path`` is pinned so the definer's
#: rights cannot be redirected by a caller-supplied path.
#:
#: Each statement is its own ``EXECUTE``: plpgsql expects one command per
#: dynamic string, and the tags ``$do$`` / ``$ddl$`` / ``$fn$`` are distinct
#: because dollar quoting is textual — a nested ``$$`` would end the block.
_INSTALL_TRIGGERS = """
DO $do$
BEGIN
    IF to_regclass('auth.users') IS NULL THEN
        RAISE NOTICE 'auth.users not found: profile triggers not created.';
        RETURN;
    END IF;

    EXECUTE $ddl$
        CREATE OR REPLACE FUNCTION public.handle_new_user()
        RETURNS trigger
        LANGUAGE plpgsql
        SECURITY DEFINER
        SET search_path = public
        AS $fn$
        BEGIN
            INSERT INTO public.users (id, email, full_name)
            VALUES (NEW.id, NEW.email, NEW.raw_user_meta_data ->> 'full_name')
            ON CONFLICT DO NOTHING;
            RETURN NEW;
        END;
        $fn$
    $ddl$;

    EXECUTE $ddl$
        CREATE OR REPLACE FUNCTION public.handle_user_email_change()
        RETURNS trigger
        LANGUAGE plpgsql
        SECURITY DEFINER
        SET search_path = public
        AS $fn$
        BEGIN
            UPDATE public.users SET email = NEW.email WHERE id = NEW.id;
            RETURN NEW;
        END;
        $fn$
    $ddl$;

    EXECUTE $ddl$
        DROP TRIGGER IF EXISTS on_auth_user_created ON auth.users
    $ddl$;

    EXECUTE $ddl$
        CREATE TRIGGER on_auth_user_created
            AFTER INSERT ON auth.users
            FOR EACH ROW EXECUTE FUNCTION public.handle_new_user()
    $ddl$;

    EXECUTE $ddl$
        DROP TRIGGER IF EXISTS on_auth_user_email_changed ON auth.users
    $ddl$;

    EXECUTE $ddl$
        CREATE TRIGGER on_auth_user_email_changed
            AFTER UPDATE OF email ON auth.users
            FOR EACH ROW
            WHEN (OLD.email IS DISTINCT FROM NEW.email)
            EXECUTE FUNCTION public.handle_user_email_change()
    $ddl$;
END $do$
"""

_UNLINK = """
DO $$
BEGIN
    IF to_regclass('auth.users') IS NOT NULL THEN
        DROP TRIGGER IF EXISTS on_auth_user_created ON auth.users;
        DROP TRIGGER IF EXISTS on_auth_user_email_changed ON auth.users;
    END IF;
    DROP FUNCTION IF EXISTS public.handle_new_user();
    DROP FUNCTION IF EXISTS public.handle_user_email_change();
    ALTER TABLE public.users DROP CONSTRAINT IF EXISTS fk_users_id_auth_users;
END $$
"""

#: ``email NOT NULL`` cannot come back while any profile lacks an address, and
#: inventing one would be worse than refusing.
_EMAIL_NOT_NULL_GUARD = """
DO $$
DECLARE
    missing bigint;
BEGIN
    SELECT count(*) INTO missing FROM public.users WHERE email IS NULL;
    IF missing > 0 THEN
        RAISE EXCEPTION
            'Cannot restore users.email NOT NULL: % row(s) have no email. '
            'Fill them in first.', missing;
    END IF;
END $$
"""


def upgrade() -> None:
    # Refuse to touch anything until the data fits the new shape.
    op.execute(_PREFLIGHT)

    op.drop_column("users", "password_hash")
    op.drop_column("users", "is_active")
    op.alter_column(
        "users",
        "email",
        existing_type=postgresql.CITEXT(),
        existing_nullable=False,
        nullable=True,
    )
    # Ids come from auth.users; a generated fallback would hide a missing one.
    op.alter_column("users", "id", server_default=None)

    op.execute(_LINK_AND_BACKFILL)

    # The triggers live on auth.users, so they exist only where that schema
    # does, and only a role that owns the table (the Supabase `postgres` user)
    # can create them.
    op.execute(_INSTALL_TRIGGERS)


def downgrade() -> None:
    op.execute(_UNLINK)
    op.execute(_EMAIL_NOT_NULL_GUARD)

    op.alter_column(
        "users",
        "email",
        existing_type=postgresql.CITEXT(),
        existing_nullable=True,
        nullable=False,
    )
    op.alter_column("users", "id", server_default=sa.text("gen_random_uuid()"))
    # Restored empty: the hashes were never recoverable after the upgrade, and
    # a placeholder would be worse than NULL.
    op.add_column(
        "users",
        sa.Column(
            "is_active",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("TRUE"),
        ),
    )
    op.add_column("users", sa.Column("password_hash", sa.Text(), nullable=True))
