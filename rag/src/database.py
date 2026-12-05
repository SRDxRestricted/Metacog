"""Database configuration and schema — stage 4 of the Metacog pipeline.

Defines the ``chunks`` table (SQLAlchemy 2.0 declarative, with a pgvector
column), the ``users``, ``workspaces`` and ``workspace_members`` tables (UUID
primary keys, ``citext`` email) and the engine/session plumbing read from
environment variables. It
opens no connection at import time: importing this module is free, and a URL
is only required when an engine is actually built.

Design notes
------------
* **Credentials come from the environment only.** ``DATABASE_URL`` is read at
  call time and never defaulted to a user/password, so nothing secret is in
  source. ``.env`` is loaded if present (without overriding real environment
  variables) because the rest of the project documents its settings there.
* **``chunk_id`` is the natural key.** The surrogate ``id`` keeps the primary
  key small and stable, while ``UNIQUE (chunk_id)`` is what makes ingestion
  idempotent: a document can be re-ingested without creating twins, and the
  constraint (not application code) is what guarantees it.
* **``vector(384)`` is enforced by PostgreSQL, not just by Python.**
  ``pgvector`` rejects a wrong-width vector at write time, so a row can never
  hold a truncated or padded embedding.
* **HNSW with ``vector_cosine_ops``** is created now even though search is not
  implemented yet: vectors are normalised at embed time, so cosine is the
  metric the next stage will use, and building the index on an empty table is
  cheap. Dropping and recreating it later would be more expensive.
* **Checks mirror the ``Chunk`` invariants** (1-based page and index,
  non-negative start, ``char_end > char_start``, non-blank text). These are
  cheap and stop a hand-written row from being unreadable by
  :class:`~src.chunking.Chunk`, which validates on construction.
* **Keyword search is a generated column, not a trigger.** ``search_vector``
  is ``to_tsvector('english', chunk_text)`` computed by PostgreSQL (``STORED``)
  from the text itself, so it can never drift out of date and every existing
  row gained one when migration ``0002`` ran. A GIN index makes the ``@@``
  match and ranking fast; the application never writes the column, and no
  extra infrastructure (Elasticsearch, a separate search table) is needed.
* **Alembic owns the deployed schema.** :func:`create_schema` exists for
  throwaway/test databases; production schema changes go through
  ``alembic/versions``.

Example
-------
>>> from src.database import create_db_engine
>>> from src.vector_store import VectorStore
>>> store = VectorStore(create_db_engine())
>>> store.count_chunks()
0
"""

from __future__ import annotations

import os
from datetime import datetime
from uuid import UUID

from dotenv import load_dotenv
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    PrimaryKeyConstraint,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import CITEXT, TSVECTOR, UUID as PGUUID
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from src.embedding_service import EMBEDDING_DIMENSION

__all__ = [
    "Base",
    "ChunkRecord",
    "DEFAULT_WORKSPACE_ROLE",
    "UserRecord",
    "WORKSPACE_ROLES",
    "WorkspaceMemberRecord",
    "WorkspaceRecord",
    "create_db_engine",
    "create_schema",
    "drop_schema",
    "TSVECTOR_CONFIG",
    "get_database_url",
    "session_factory",
]

# Settings live in .env / the real environment; real environment wins.
load_dotenv()

#: Table holding one row per embedded chunk.
CHUNKS_TABLE = "chunks"

#: Table holding one row per application user.
USERS_TABLE = "users"

#: Table holding one row per workspace (a user-owned container for documents).
WORKSPACES_TABLE = "workspaces"

#: Table holding one row per (workspace, user) membership.
WORKSPACE_MEMBERS_TABLE = "workspace_members"

#: Roles a workspace member may hold: ``owner`` created the workspace,
#: ``admin`` manages its members, ``member`` reads and contributes. The CHECK
#: constraint on ``workspace_members.role`` is built from this tuple, so adding
#: a role is a migration that changes both together.
WORKSPACE_ROLES = ("owner", "admin", "member")

#: Role a membership gets when the caller does not name one.
DEFAULT_WORKSPACE_ROLE = "member"

#: PostgreSQL text-search configuration used to index ``chunk_text``. The
#: ``english`` dictionary stems words ("networks" matches "network") and drops
#: stop words. It is part of ``search_vector``'s definition, so changing it
#: means a new migration that rewrites the generated column.
TSVECTOR_CONFIG = "english"


class Base(DeclarativeBase):
    """Declarative base; ``alembic/env.py`` migrates this metadata."""


class ChunkRecord(Base):
    """One embedded chunk: the chunk's text, provenance and its vector."""

    __tablename__ = CHUNKS_TABLE
    __table_args__ = (
        UniqueConstraint("chunk_id", name="uq_chunks_chunk_id"),
        CheckConstraint("page_number >= 1", name="ck_chunks_page_number_positive"),
        CheckConstraint("chunk_index >= 1", name="ck_chunks_chunk_index_positive"),
        CheckConstraint("char_start >= 0", name="ck_chunks_char_start_non_negative"),
        CheckConstraint("char_end > char_start", name="ck_chunks_char_range_valid"),
        CheckConstraint("length(chunk_text) > 0", name="ck_chunks_text_not_blank"),
        Index("ix_chunks_document_id", "document_id"),
        # Ordered reads of one document: page order, then chunk order.
        Index(
            "ix_chunks_document_order",
            "document_id",
            "page_number",
            "chunk_index",
        ),
        # Keyword search (stage 6): GIN answers ``search_vector @@ tsquery``
        # without scanning the table, the same way HNSW answers <=> ordering.
        Index(
            "ix_chunks_search_vector_gin",
            "search_vector",
            postgresql_using="gin",
        ),
        # Approximate cosine search for the retrieval stage, built now while
        # the table is empty. Vectors are unit length, so cosine == dot product.
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    chunk_id: Mapped[str] = mapped_column(String(255), nullable=False)
    document_id: Mapped[str] = mapped_column(String(255), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    # Lexemes of chunk_text, maintained by PostgreSQL; never written by us.
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed(f"to_tsvector('{TSVECTOR_CONFIG}', chunk_text)", persisted=True),
        nullable=False,
    )
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(
        Vector(EMBEDDING_DIMENSION), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<ChunkRecord {self.chunk_id!r} page={self.page_number} "
            f"index={self.chunk_index}>"
        )


class UserRecord(Base):
    """One application user account.

    Design notes
    ------------
    * **``id`` mirrors the Supabase Auth user id.** The row is a profile, so
      its primary key *is* ``auth.users.id``: the JWT a signed-in user carries
      puts that id in ``sub``, which means the id the API receives is a valid
      key here and in every table that references it. There is deliberately no
      ``gen_random_uuid()`` default — a default would let a stray insert create
      a profile no auth user owns, and ``workspaces.created_by`` would then
      point at a human who cannot sign in.
    * **``email`` is ``citext``.** Comparing and indexing it case-insensitively
      is the database's job, so ``Ada@Example.com`` and ``ada@example.com`` are
      the same account and the unique constraint catches it. The type comes
      from the ``citext`` extension, which the migration enables idempotently.
    * **``email`` is unique by constraint, not by application code.**
      ``uq_users_email`` is what guarantees one row per address under
      concurrent inserts; a ``SELECT``-then-``INSERT`` check would race.
    * **No credential columns.** Supabase Auth owns passwords, email
      verification and account suspension, so this table has no
      ``password_hash`` and no ``is_active`` — storing a second hash would
      create a parallel login path, and a "banned" flag would shadow
      ``auth.users.banned_until``. Identity facts live in ``auth.users`` only.
    * **``email`` is a nullable cached copy.** ``auth.users.email`` is the
      source of truth; ``public.users.email`` exists so the API can list or
      search members without reading the ``auth`` schema, which is not exposed
      to ``anon``/``authenticated``. Migration ``0006`` keeps it honest with a
      trigger on signup and on email change. It is nullable because a profile
      may legitimately exist before an address is known.
    * **``created_at`` is ``timestamptz`` with a server default.** Storing the
      instant with its time zone avoids ambiguity for users in different
      regions, and ``CURRENT_TIMESTAMP`` means the value is correct even when
      the writer forgets to set it.

    **The foreign key to ``auth.users`` lives in the database, not in this
    metadata.** ``0006_auth_link`` adds
    ``users.id → auth.users(id) ON DELETE CASCADE`` (guarded so a plain
    PostgreSQL database still migrates), but declaring it here would make
    ``Base.metadata`` depend on a schema this project does not own: every
    ``create_all``/``create_schema`` on a local test database would try to
    resolve ``auth.users`` and fail. Migrations own the deployed schema, so
    that is where the constraint is declared.
    """

    __tablename__ = USERS_TABLE
    __table_args__ = (UniqueConstraint("email", name="uq_users_email"),)

    #: Same value as ``auth.users.id``; assigned by Supabase Auth on signup,
    #: never generated here.
    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
    )
    email: Mapped[str | None] = mapped_column(CITEXT, nullable=True)
    full_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    # Reverse side of ``WorkspaceRecord.creator``; no column, so no DDL.
    workspaces: Mapped[list[WorkspaceRecord]] = relationship(
        "WorkspaceRecord",
        back_populates="creator",
    )

    # Reverse side of ``WorkspaceMemberRecord.user``; no column, so no DDL.
    memberships: Mapped[list[WorkspaceMemberRecord]] = relationship(
        "WorkspaceMemberRecord",
        back_populates="user",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<UserRecord {self.id!s} {self.email!r}>"


class WorkspaceRecord(Base):
    """One workspace: a container a single user created and owns.

    Design notes
    ------------
    * **``created_by`` is a real foreign key**, not a free-floating UUID. The
      database refuses a workspace whose creator does not exist, so a deleted
      or mistyped user id cannot leave an orphan behind; the application never
      has to police it.
    * **``ON DELETE`` is the default ``NO ACTION``.** Deleting a user who still
      owns workspaces fails instead of silently cascading the loss of every
      workspace (and, later, their documents). If the product decides that a
      deleted user should take their workspaces with them, that is a deliberate
      new migration, not an accident of the default.
    * **``created_by`` is indexed explicitly.** PostgreSQL does not index a
      foreign key column automatically, and both "my workspaces" and the
      delete check above filter on it.
    * **Many workspaces per user, exactly one creator each.** The column is
      NOT NULL, so a workspace cannot exist without an owner, and nothing here
      is unique, so a user may create any number of them. Membership/sharing
      is a separate concern and a separate table.
    """

    __tablename__ = WORKSPACES_TABLE
    __table_args__ = (Index("ix_workspaces_created_by", "created_by"),)

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    created_by: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "users.id",
            name="fk_workspaces_created_by_users",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    creator: Mapped[UserRecord] = relationship(
        "UserRecord",
        back_populates="workspaces",
    )

    # Reverse side of ``WorkspaceMemberRecord.workspace``; no column, no DDL.
    memberships: Mapped[list[WorkspaceMemberRecord]] = relationship(
        "WorkspaceMemberRecord",
        back_populates="workspace",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<WorkspaceRecord {self.id!s} {self.name!r}>"


class WorkspaceMemberRecord(Base):
    """One membership: the join row between a workspace and a user.

    Design notes
    ------------
    * **The primary key is the pair ``(workspace_id, user_id)``.** A user is a
      member of a workspace at most once, and the database enforces it: a
      duplicate join row is a primary-key violation, not something application
      code has to check first. That is also what makes the many-to-many
      relation a set rather than a bag.
    * **The composite key is also an index.** PostgreSQL indexes primary keys,
      and ``(workspace_id, user_id)`` is ordered by workspace first, so "list
      this workspace's members" is served without any extra index. The reverse
      question — "which workspaces does this user belong to?" — cannot use it
      (``user_id`` is the second column), hence the separate
      ``ix_workspace_members_user_id``. Indexing ``workspace_id`` again would
      only duplicate the primary-key index and cost writes.
    * **``role`` is constrained by the database.** ``ck_workspace_members_role_valid``
      allows only :data:`WORKSPACE_ROLES`, so a typo or a stray API value cannot
      store an authority level nothing understands. The default is
      :data:`DEFAULT_WORKSPACE_ROLE` (``'member'``), the least privileged role.
    * **Both foreign keys use ``NO ACTION``**, matching ``workspaces``: deleting
      a workspace or a user that still has memberships is refused instead of
      silently cascading. Membership rows are cheap to recreate; an accidental
      ``ON DELETE CASCADE`` from a wrong id is not recoverable.
    * **``owner`` is a role here, not a second source of truth.**
      ``workspaces.created_by`` remains the workspace's creator; the role
      records what a member is allowed to do. Keeping the creator a row in
      this table too is what lets one query answer "who can see this".
    """

    __tablename__ = WORKSPACE_MEMBERS_TABLE
    __table_args__ = (
        PrimaryKeyConstraint(
            "workspace_id", "user_id", name="pk_workspace_members"
        ),
        CheckConstraint(
            "role IN ("
            + ", ".join(repr(role) for role in WORKSPACE_ROLES)
            + ")",
            name="ck_workspace_members_role_valid",
        ),
        Index("ix_workspace_members_user_id", "user_id"),
    )

    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "workspaces.id",
            name="fk_workspace_members_workspace_id_workspaces",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "users.id",
            name="fk_workspace_members_user_id_users",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        server_default=text(f"'{DEFAULT_WORKSPACE_ROLE}'"),
    )
    joined_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    workspace: Mapped[WorkspaceRecord] = relationship(
        "WorkspaceRecord",
        back_populates="memberships",
    )
    user: Mapped[UserRecord] = relationship(
        "UserRecord",
        back_populates="memberships",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<WorkspaceMemberRecord workspace={self.workspace_id!s} "
            f"user={self.user_id!s} role={self.role!r}>"
        )


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def get_database_url() -> str:
    """Return ``DATABASE_URL``, or explain how to set it.

    Raises:
        RuntimeError: when the variable is unset or blank. There is no default
            URL on purpose — a built-in user/password would be a hardcoded
            credential.
    """
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Point it at a PostgreSQL database with "
            "the pgvector extension, for example:\n"
            "  DATABASE_URL=postgresql+psycopg://USER:PASSWORD@localhost:5432/metacog\n"
            "Copy .env.example to .env to keep it out of your shell history."
        )
    return url


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc


def create_db_engine(url: str | None = None) -> Engine:
    """Build an engine for ``url`` (default: ``DATABASE_URL``).

    Pool sizing and SQL echo come from ``DB_POOL_SIZE``,
    ``DB_POOL_MAX_OVERFLOW`` and ``DB_ECHO``. ``pool_pre_ping`` makes a long
    lived process recover from a database restart instead of failing the next
    request.
    """
    return create_engine(
        url or get_database_url(),
        echo=_env_flag("DB_ECHO"),
        pool_size=_env_int("DB_POOL_SIZE", 5),
        max_overflow=_env_int("DB_POOL_MAX_OVERFLOW", 10),
        pool_pre_ping=True,
    )


def session_factory(engine: Engine):
    """Return a ``sessionmaker`` bound to ``engine``."""
    from sqlalchemy.orm import sessionmaker

    return sessionmaker(bind=engine, expire_on_commit=False)


# --------------------------------------------------------------------------- #
# Schema helpers (tests and throwaway databases; Alembic owns deployments)
# --------------------------------------------------------------------------- #
def create_schema(engine: Engine) -> None:
    """Create the pgvector and citext extensions and every table in one go."""
    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        # ``users.email`` is a CITEXT column; create_all would fail without it.
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS citext"))
    Base.metadata.create_all(engine)


def drop_schema(engine: Engine) -> None:
    """Drop every table this metadata knows about (leaves the extension)."""
    Base.metadata.drop_all(engine)
