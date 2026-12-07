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
from decimal import Decimal
from uuid import UUID

from dotenv import load_dotenv
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    Double,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Numeric,
    PrimaryKeyConstraint,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import CITEXT, JSONB, TSVECTOR, UUID as PGUUID
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from src.embedding_service import EMBEDDING_DIMENSION

__all__ = [
    "Base",
    "CHAT_MESSAGES_TABLE",
    "CHAT_MESSAGE_ROLES",
    "CHAT_MESSAGE_SOURCES_TABLE",
    "CHAT_SESSIONS_TABLE",
    "ChatMessageRecord",
    "ChatMessageSourceRecord",
    "ChatSessionRecord",
    "ChunkRecord",
    "DEFAULT_DOCUMENT_STATUS",
    "DEFAULT_INGESTION_JOB_STATUS",
    "DEFAULT_QUIZ_STATUS",
    "DEFAULT_WORKSPACE_ROLE",
    "DOCUMENT_INGESTION_JOBS_TABLE",
    "DOCUMENT_STATUSES",
    "DOCUMENTS_TABLE",
    "DocumentIngestionJobRecord",
    "DocumentRecord",
    "FLASHCARDS_TABLE",
    "FlashcardRecord",
    "INGESTION_JOB_STATUSES",
    "INGESTION_STAGES",
    "QUESTIONS_TABLE",
    "QUESTION_OPTIONS_TABLE",
    "QUESTION_TOPICS_TABLE",
    "QUESTION_TYPES",
    "QUIZ_ATTEMPTS_TABLE",
    "QUIZ_ATTEMPT_ANSWERS_TABLE",
    "QUIZ_ATTEMPT_STATUSES",
    "QUIZ_QUESTION_SOURCES_TABLE",
    "DEFAULT_QUIZ_ATTEMPT_STATUS",
    "QuestionOptionRecord",
    "QuestionTopicRecord",
    "QuizAttemptAnswerRecord",
    "QuizAttemptRecord",
    "QuizQuestionSourceRecord",
    "QUIZZES_TABLE",
    "TOPIC_MASTERY_TABLE",
    "TOPICS_TABLE",
    "TopicMasteryRecord",
    "TopicRecord",
    "QUIZ_STATUSES",
    "QuestionRecord",
    "QuizRecord",
    "FLASHCARD_REVIEWS_TABLE",
    "FlashcardReviewRecord",
    "REVIEW_SCHEDULE_TABLE",
    "ReviewScheduleRecord",
    "DEFAULT_INTERVIEW_SESSION_STATUS",
    "INTERVIEW_EVALUATIONS_TABLE",
    "INTERVIEW_QUESTIONS_TABLE",
    "INTERVIEW_RESPONSES_TABLE",
    "INTERVIEW_SESSIONS_TABLE",
    "INTERVIEW_SESSION_STATUSES",
    "InterviewEvaluationRecord",
    "InterviewQuestionRecord",
    "InterviewResponseRecord",
    "InterviewSessionRecord",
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

#: Table holding one row per uploaded document.
DOCUMENTS_TABLE = "documents"

#: Where a document sits in the ingestion pipeline. Nothing in the application
#: wrote a status before this table existed, so these are the stages the
#: pipeline actually has: ``pending`` (row created, file not yet processed),
#: ``processing`` (extraction/chunking/embedding running), ``indexed`` (chunks
#: written and retrievable), ``failed`` (ingestion aborted; ``metadata`` says
#: why). The CHECK constraint on ``documents.status`` is built from this tuple,
#: so adding a state is a migration that changes both together.
DOCUMENT_STATUSES = ("pending", "processing", "indexed", "failed")

#: Status a document gets when the caller does not name one: uploaded but not
#: yet processed, which is the only safe default (it never claims retrievability).
DEFAULT_DOCUMENT_STATUS = "pending"

#: Table holding one row per chat conversation inside a workspace.
CHAT_SESSIONS_TABLE = "chat_sessions"

#: Table holding one row per message in a chat session.
CHAT_MESSAGES_TABLE = "chat_messages"

#: Table joining a chat message to the chunks its answer was grounded in.
CHAT_MESSAGE_SOURCES_TABLE = "chat_message_sources"

#: Table holding one row per authored question inside a quiz.
QUESTIONS_TABLE = "questions"

#: Table holding one row per answer option of a multiple-choice question.
QUESTION_OPTIONS_TABLE = "question_options"

#: Table joining a quiz question to the chunks it was generated from.
QUIZ_QUESTION_SOURCES_TABLE = "quiz_question_sources"

#: Question formats the application can actually produce and grade. Today that
#: is one: ``mcq`` — the frontend's only question shape is
#: ``QuizQuestion { prompt, options: {id, text}[], answer: option id, note }``
#: (``frontend/src/lib/assistant.ts``), a single-answer multiple-choice item, and
#: nothing in the backend generates any other form. The CHECK constraint on
#: ``questions.question_type`` is built from this tuple, so supporting a new
#: format (``true_false``, ``short_answer``, ``multi_select``) is one edit here
#: plus its migration — not a silent row nothing can render or grade.
QUESTION_TYPES = ("mcq",)

#: Points a question is worth when the caller does not say: one, the unit a quiz
#: total is naturally counted in.
DEFAULT_QUESTION_POINTS = 1

#: Table holding one row per quiz a workspace owns.
QUIZZES_TABLE = "quizzes"

#: Quiz lifecycle states: ``draft`` (created, its questions are not final yet),
#: ``active`` (answerable — its questions are set), ``archived`` (retired and
#: hidden, but kept so its questions and attempts stay readable).
#:
#: These are the vocabulary this application gets, and the CHECK constraint on
#: ``quizzes.status`` is built from this tuple, so adding a state is a migration
#: that changes both together.
#:
#: Note what is *not* here: there is no ``completed``. A quiz can be attempted
#: more than once, so "finished" is a fact about one run, not about the quiz —
#: that lives on ``quiz_attempts`` (``started_at`` / ``submitted_at`` / score),
#: exactly as `chat_sessions` keeps no ``updated_at`` because activity is a fact
#: about the messages.
QUIZ_STATUSES = ("draft", "active", "archived")

#: Status a quiz gets when the caller does not name one: existing, but with no
#: questions to answer yet, so it cannot be mistaken for one ready to take.
DEFAULT_QUIZ_STATUS = "draft"

#: Table holding one row per run through a quiz.
QUIZ_ATTEMPTS_TABLE = "quiz_attempts"

#: Table holding one row per answer a student gave in an attempt.
QUIZ_ATTEMPT_ANSWERS_TABLE = "quiz_attempt_answers"

#: Table holding one row per topic in the study taxonomy.
TOPICS_TABLE = "topics"

#: Table joining a question to the topics it assesses.
QUESTION_TOPICS_TABLE = "question_topics"

#: Table holding one study card: a front prompt and a back answer.
FLASHCARDS_TABLE = "flashcards"

#: Table holding one user's review state for one flashcard: when the card is
#: due and the figures the scheduler advances (interval, ease, repetitions,
#: lapses). One row per (user, flashcard).
REVIEW_SCHEDULE_TABLE = "review_schedule"

#: Table holding the append-only history of reviews: one row per time a learner
#: rated a card, so the schedule's current state can always be explained.
FLASHCARD_REVIEWS_TABLE = "flashcard_reviews"

#: Table holding one row per (workspace, user, topic) mastery figure.
TOPIC_MASTERY_TABLE = "topic_mastery"

#: Attempt states: ``in_progress`` (started, no score yet), ``submitted``
#: (answers handed in, scoring may still be writing), ``abandoned`` (left and
#: closed deliberately — an incomplete run kept as a record rather than
#: deleted). The CHECK constraint on ``quiz_attempts.status`` is built from this
#: tuple, so adding a state is a migration that changes both together.
#:
#: This is deliberately **not** the documents' ``pending/processing/indexed/``
#: ``failed`` vocabulary: those words describe ingestion work, while an attempt
#: describes a person sitting a quiz. The three states here are the ones the
#: application can reach, and the ones a history view needs to tell apart.
QUIZ_ATTEMPT_STATUSES = ("in_progress", "submitted", "abandoned")

#: Status a new attempt gets: opened, nothing answered yet.
DEFAULT_QUIZ_ATTEMPT_STATUS = "in_progress"

#: Table holding one row per mock-interview sitting.
INTERVIEW_SESSIONS_TABLE = "interview_sessions"

#: Interview lifecycle states: ``created`` (row exists, nothing said yet),
#: ``in_progress`` (started, transcript being recorded), ``completed`` (run
#: finished), ``abandoned`` (left and closed deliberately — an incomplete run
#: kept as a record rather than deleted). The CHECK constraint on
#: ``interview_sessions.status`` is built from this tuple, so adding a state is
#: a migration that changes both together. ``abandoned`` is here for the same
#: reason ``quiz_attempts`` has it: a sitting somebody walked away from is a
#: fact worth keeping, not a row to erase.
INTERVIEW_SESSION_STATUSES = ("created", "in_progress", "completed", "abandoned")

#: Status a new interview session gets: it exists, but nobody has started it.
DEFAULT_INTERVIEW_SESSION_STATUS = "created"

#: Table holding one row per question asked in an interview session, including
#: follow-ups (a follow-up names the question it hangs off).
INTERVIEW_QUESTIONS_TABLE = "interview_questions"

#: Table holding one row per answer a candidate gave to one interview question.
#: Audio is referenced (``audio_url``), never stored here.
INTERVIEW_RESPONSES_TABLE = "interview_responses"

#: Table holding one scored evaluation of an interview session. A session may be
#: evaluated more than once (a re-run, a newer model), each run its own row.
INTERVIEW_EVALUATIONS_TABLE = "interview_evaluations"

#: Roles a message may carry. These are the names the application already uses:
#: ``src/llm_service.py`` sends ``{"role": "system"|"user"}`` and reads the
#: reply from ``choices[0].message`` with ``role == "assistant"``, so the stored
#: vocabulary is the OpenAI chat-completions one. The frontend's
#: ``ChatMessage.role`` is ``"user" | "ai"`` — ``"ai"`` is a display alias for
#: ``"assistant"``, mapped at the API boundary; storing two spellings of the
#: same turn would make every transcript query need a ``CASE``.
#:
#: There is deliberately **no CHECK constraint** on this column. The wire format
#: has more roles than this application sends today (``tool``, ``function``, and
#: provider-specific ones), and the table's job is to record what was said, not
#: to decide which roles an endpoint may emit. Enforcing a closed set here would
#: turn adding a role into an ``ALTER TABLE`` with a full validation scan.
CHAT_MESSAGE_ROLES = ("system", "user", "assistant")

#: Table holding one row per ingestion attempt for a document.
DOCUMENT_INGESTION_JOBS_TABLE = "document_ingestion_jobs"

#: Stages an ingestion job moves through, named after the pipeline modules that
#: perform them: ``extraction`` (stage 1, ``src/pdf_extractor.py``), ``chunking``
#: (stage 2, ``src/chunking.py``), ``embedding`` (stage 3,
#: ``src/embedding_service.py``) and ``storage`` (stage 4,
#: ``src/vector_store.py``). The CHECK constraint on
#: ``document_ingestion_jobs.current_stage`` is built from this tuple, so a job
#: cannot record a stage the pipeline does not have.
INGESTION_STAGES = ("extraction", "chunking", "embedding", "storage")

#: Job states, deliberately the *same* vocabulary as :data:`DOCUMENT_STATUSES`
#: so the two tables never disagree: a job that reaches ``indexed`` is what
#: moves its document to ``indexed``, and a job that ends ``failed`` leaves the
#: document ``failed`` with the reason in ``error_message``.
INGESTION_JOB_STATUSES = DOCUMENT_STATUSES

#: Status a new job gets: queued, nothing attempted yet.
DEFAULT_INGESTION_JOB_STATUS = "pending"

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
    #: Citation prefix, ``document_id:page_number:chunk_index``. It is a string,
    #: not a UUID: the value is the readable handle that appears in citations
    #: and it points at ``documents.rag_key`` (a string) rather than at a
    #: document's surrogate id.
    document_id: Mapped[str] = mapped_column(
        String(255),
        ForeignKey(
            "documents.rag_key",
            name="fk_chunks_document_id_documents",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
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

    # Reverse side of ``DocumentRecord.chunks``; no column, so no DDL.
    # ``passive_deletes="all"`` leaves the delete to the database: the foreign
    # key is NO ACTION, so PostgreSQL refuses to delete a document that still
    # has chunks. Without it the ORM would try to null ``document_id`` first,
    # which the NOT NULL column rejects with a far less useful error.
    document: Mapped[DocumentRecord] = relationship(
        "DocumentRecord",
        back_populates="chunks",
        passive_deletes="all",
    )

    # Reverse side of ``FlashcardRecord.source_chunk``; no column, so no DDL.
    # ``SET NULL`` on the foreign key means a deleted chunk only clears the
    # citation on the cards written from it; ``passive_deletes`` lets the
    # database do that instead of the ORM loading every card first.
    flashcards: Mapped[list[FlashcardRecord]] = relationship(
        "FlashcardRecord",
        back_populates="source_chunk",
        passive_deletes="all",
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

    # Reverse side of ``DocumentRecord.uploader``; no column, so no DDL.
    documents: Mapped[list[DocumentRecord]] = relationship(
        "DocumentRecord",
        back_populates="uploader",
    )

    # Reverse side of ``ChatSessionRecord.user``; no column, so no DDL.
    chat_sessions: Mapped[list[ChatSessionRecord]] = relationship(
        "ChatSessionRecord",
        back_populates="user",
    )

    # Reverse side of ``QuizRecord.creator``; no column, so no DDL.
    quizzes: Mapped[list[QuizRecord]] = relationship(
        "QuizRecord",
        back_populates="creator",
    )

    # Reverse side of ``QuizAttemptRecord.user``; no column, so no DDL.
    quiz_attempts: Mapped[list[QuizAttemptRecord]] = relationship(
        "QuizAttemptRecord",
        back_populates="user",
        passive_deletes="all",
    )

    # Reverse side of ``TopicMasteryRecord.user``; no column, so no DDL.
    topic_mastery: Mapped[list[TopicMasteryRecord]] = relationship(
        "TopicMasteryRecord",
        back_populates="user",
        passive_deletes="all",
    )

    # Reverse side of ``FlashcardRecord.creator``; no column, so no DDL.
    flashcards: Mapped[list[FlashcardRecord]] = relationship(
        "FlashcardRecord",
        back_populates="creator",
    )

    # Reverse side of ``ReviewScheduleRecord.user``; no column, so no DDL.
    # ``passive_deletes="all"`` leaves the delete to the database: the foreign
    # key is ON DELETE CASCADE, so a removed user takes their review rows with
    # them instead of the ORM nulling a NOT NULL column and failing.
    review_schedules: Mapped[list[ReviewScheduleRecord]] = relationship(
        "ReviewScheduleRecord",
        back_populates="user",
        passive_deletes="all",
    )

    # Reverse side of ``InterviewSessionRecord.user``; no column, so no DDL.
    # ``passive_deletes="all"`` leaves deletes to the database, whose foreign
    # key is ON DELETE NO ACTION: a user with sittings is refused, not erased.
    interview_sessions: Mapped[list[InterviewSessionRecord]] = relationship(
        "InterviewSessionRecord",
        back_populates="user",
        passive_deletes="all",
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

    # Reverse side of ``DocumentRecord.workspace``; no column, so no DDL.
    documents: Mapped[list[DocumentRecord]] = relationship(
        "DocumentRecord",
        back_populates="workspace",
    )

    # Reverse side of ``ChatSessionRecord.workspace``; no column, so no DDL.
    chat_sessions: Mapped[list[ChatSessionRecord]] = relationship(
        "ChatSessionRecord",
        back_populates="workspace",
    )

    # Reverse side of ``QuizRecord.workspace``; no column, so no DDL.
    quizzes: Mapped[list[QuizRecord]] = relationship(
        "QuizRecord",
        back_populates="workspace",
    )

    # Reverse side of ``TopicMasteryRecord.workspace``; no column, so no DDL.
    topic_mastery: Mapped[list[TopicMasteryRecord]] = relationship(
        "TopicMasteryRecord",
        back_populates="workspace",
        passive_deletes="all",
    )

    # Reverse side of ``FlashcardRecord.workspace``; no column, so no DDL.
    flashcards: Mapped[list[FlashcardRecord]] = relationship(
        "FlashcardRecord",
        back_populates="workspace",
    )

    # Reverse side of ``InterviewSessionRecord.workspace``; no column, no DDL.
    interview_sessions: Mapped[list[InterviewSessionRecord]] = relationship(
        "InterviewSessionRecord",
        back_populates="workspace",
        passive_deletes="all",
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


class DocumentRecord(Base):
    """One uploaded document: the file a workspace added and its ingest status.

    Design notes
    ------------
    * **``rag_key`` is the natural, globally unique key.** It is the string
      that ``chunks.document_id`` already holds (the chunker defaults to the
      file stem, so ``handbook.pdf`` becomes ``handbook`` and its chunks are
      ``handbook:1:1``…). ``uq_documents_rag_key`` is what makes ingestion
      idempotent: re-uploading the same source cannot create a second row for
      the same citation handle, and the constraint — not application code —
      guarantees it.
    * **``rag_key`` is globally unique, not unique per workspace.** A citation
      is just ``document_id:page:index`` with no workspace in it, so two rows
      sharing a key would make a retrieved chunk attribute its source
      ambiguously. Uniqueness across the table is what keeps that citation
      resolvable to exactly one document.
    * **There is deliberately no foreign key from ``chunks.document_id`` to
      ``rag_key``.** ``chunks`` predates this table and holds rows from the
      evaluation corpus (``sample``, ``tune``) with no uploaded document
      behind them; adding the constraint would reject those rows and break
      existing retrieval. The link stays by value, and ``rag_key`` is indexed
      unique so that lookup is cheap.
    * **The primary key is a generated UUID**, like ``workspaces``: ``id`` is
      what the API, storage paths and future job rows will refer to, while
      ``rag_key`` is the stable ingestion handle. Both are needed — one is
      opaque, the other is the citation prefix.
    * **``workspace_id`` is NOT NULL** — a document always belongs to the
      workspace that owns it, so retrieval can be scoped with one column and
      no nullable branch. ``uploaded_by`` is NOT NULL for attribution, so
      "who added this" never requires reading ``chunks``.
    * **Both foreign keys use the default ``NO ACTION`` rule**, matching
      ``workspaces`` and ``workspace_members``. Deleting a workspace or a user
      that still has documents is refused rather than silently cascading the
      loss of the files and their chunks; ``NO ACTION`` also means PostgreSQL
      makes no implicit change to ``chunks``. A deliberate cleanup path (cascade
      plus chunk deletion, or a move to another workspace) is a future
      migration, not an accident of a default.
    * **``metadata`` is JSONB and free-form on purpose.** Page counts, OCR
      warnings, error messages and extractor settings differ per format, so
      they live in one column instead of a new column per extractor. It is
      nullable: an uploaded-but-unprocessed row has nothing to say yet.
    * **The Python attribute is ``doc_metadata``, not ``metadata``.**
      ``Base.metadata`` is SQLAlchemy's registry of tables; a column attribute
      of that name on a mapped class would shadow it. The database column is
      still called ``metadata``.
    * **``status`` is constrained by the database.** ``ck_documents_status_valid``
      allows only :data:`DOCUMENT_STATUSES`, so a typo or a stray API value
      cannot store a state nothing understands, and ``indexed`` can never be
      confused with ``failed``. The default is :data:`DEFAULT_DOCUMENT_STATUS`
      (``'pending'``), which claims nothing about retrievability.
    * **``updated_at`` has a server default but no trigger.** It is set to
      ``CURRENT_TIMESTAMP`` on insert so the column is never NULL; a state
      transition writes a new value explicitly, which keeps the writer in
      charge of what "updated" means.
    """

    __tablename__ = DOCUMENTS_TABLE
    __table_args__ = (
        UniqueConstraint("rag_key", name="uq_documents_rag_key"),
        CheckConstraint(
            "status IN ("
            + ", ".join(repr(status) for status in DOCUMENT_STATUSES)
            + ")",
            name="ck_documents_status_valid",
        ),
        Index("ix_documents_workspace_id", "workspace_id"),
        Index("ix_documents_uploaded_by", "uploaded_by"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "workspaces.id",
            name="fk_documents_workspace_id_workspaces",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    uploaded_by: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "users.id",
            name="fk_documents_uploaded_by_users",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    #: Citation prefix shared with ``chunks.document_id``; globally unique.
    rag_key: Mapped[str] = mapped_column(String(255), nullable=False)
    #: Original file name as the user uploaded it (display only).
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    #: Where the bytes live (object-storage key); ``TEXT`` so no path is cut off.
    storage_key: Mapped[str] = mapped_column(Text, nullable=False)
    mime_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    status: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        server_default=text(f"'{DEFAULT_DOCUMENT_STATUS}'"),
    )
    # Column is ``metadata``; the attribute avoids clashing with Base.metadata.
    doc_metadata: Mapped[dict | None] = mapped_column(
        "metadata", JSONB, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    workspace: Mapped[WorkspaceRecord] = relationship(
        "WorkspaceRecord",
        back_populates="documents",
    )
    uploader: Mapped[UserRecord] = relationship(
        "UserRecord",
        back_populates="documents",
    )

    # Reverse side of ``DocumentIngestionJobRecord.document``; no column, no DDL.
    ingestion_jobs: Mapped[list[DocumentIngestionJobRecord]] = relationship(
        "DocumentIngestionJobRecord",
        back_populates="document",
        cascade="all, delete-orphan",
    )

    # Reverse side of ``ChunkRecord.document``: the retrievable text of this
    # document. No cascade — ``fk_chunks_document_id_documents`` is NO ACTION,
    # so a document with chunks cannot be deleted; removing the chunks is an
    # explicit, considered step.
    chunks: Mapped[list[ChunkRecord]] = relationship(
        "ChunkRecord",
        back_populates="document",
        passive_deletes="all",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<DocumentRecord {self.rag_key!r} workspace={self.workspace_id!s} "
            f"status={self.status!r}>"
        )


class DocumentIngestionJobRecord(Base):
    """One ingestion attempt for one document — the audit trail of a run.

    Design notes
    ------------
    * **A document can have many jobs.** A retry after a failure, a re-ingest
      after the user replaced the file, and the first attempt are all separate
      rows, so history is never overwritten. The newest row is the current one;
      ``created_at`` orders them.
    * **``status`` reuses :data:`DOCUMENT_STATUSES`** rather than inventing a
      second vocabulary: ``pending`` (queued, nothing attempted), ``processing``
      (a worker is running it), ``indexed`` (chunks written and retrievable),
      ``failed`` (aborted; ``error_message`` says why). One set of words across
      both tables means the job and the document cannot disagree about what
      "done" means. ``ck_document_ingestion_jobs_status_valid`` enforces it.
    * **``current_stage`` reuses the pipeline's own stage names** — the four
      stages that actually exist, taken from the module docstrings: ``extraction``
      (stage 1), ``chunking`` (stage 2), ``embedding`` (stage 3) and ``storage``
      (stage 4). A stage name here is therefore always something the code can
      perform. The CHECK allows NULL (nothing started) as well as those four.
    * **``attempt_count`` cannot go negative.** ``ck_document_ingestion_jobs_attempt_count_non_negative``
      stops a decrement bug or a hand-written row from claiming a negative
      number of attempts, which would make backoff logic misbehave. It defaults
      to 0 because a queued job has not been attempted yet.
    * **Four timestamps answer four different questions.** ``created_at`` is
      when the job was queued, ``started_at`` when a worker picked it up,
      ``completed_at`` when it reached a terminal state (success or failure),
      and ``updated_at`` the last write of any kind. ``started_at`` and
      ``completed_at`` are nullable because a queued or in-flight job has not
      reached those points; a duration is ``completed_at - started_at`` and a
      queue wait is ``started_at - created_at``.
    * **``ON DELETE CASCADE`` is the deliberate exception to this project's rule.**
      ``workspaces``/``users``/``documents`` refuse deletion rather than cascade,
      because the cascaded rows would be the user's actual data. A job row is
      bookkeeping *about* that data: it has no meaning without its document, it
      is never the source of a citation, and nobody would want it to block the
      deletion of a document. Cascading here deletes history and nothing else —
      ``chunks`` is untouched, and deleting a job never deletes a chunk.
    """

    __tablename__ = DOCUMENT_INGESTION_JOBS_TABLE
    __table_args__ = (
        CheckConstraint(
            "status IN ("
            + ", ".join(repr(status) for status in INGESTION_JOB_STATUSES)
            + ")",
            name="ck_document_ingestion_jobs_status_valid",
        ),
        CheckConstraint(
            "current_stage IS NULL OR current_stage IN ("
            + ", ".join(repr(stage) for stage in INGESTION_STAGES)
            + ")",
            name="ck_document_ingestion_jobs_stage_valid",
        ),
        CheckConstraint(
            "attempt_count >= 0",
            name="ck_document_ingestion_jobs_attempt_count_non_negative",
        ),
        Index("ix_document_ingestion_jobs_document_id", "document_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    document_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "documents.id",
            name="fk_document_ingestion_jobs_document_id_documents",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        server_default=text(f"'{DEFAULT_INGESTION_JOB_STATUS}'"),
    )
    #: One of :data:`INGESTION_STAGES`; NULL before the job starts.
    current_stage: Mapped[str | None] = mapped_column(String(100), nullable=True)
    attempt_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("0"),
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    document: Mapped[DocumentRecord] = relationship(
        "DocumentRecord",
        back_populates="ingestion_jobs",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<DocumentIngestionJobRecord {self.id!s} document={self.document_id!s} "
            f"status={self.status!r} stage={self.current_stage!r}>"
        )


class ChatSessionRecord(Base):
    """One chat conversation inside a workspace — the header, not the messages.

    Design notes
    ------------
    * **A session belongs to both a workspace and a user.** ``workspace_id``
      scopes retrieval: a chat may only answer from the documents of its own
      workspace. ``user_id`` records who owns the conversation, so "my chats"
      is one indexed column and sharing a workspace never exposes another
      person's history. Both columns are NOT NULL: a session with no workspace
      would have nothing to search, and one with no user would be unattributed.
    * **``title`` is nullable ``varchar(255)``.** A session is created the
      moment the user opens the composer, before there is a first question to
      summarise, so "no title yet" has to be representable. A title is a label
      for the sidebar, not a key, so it is neither unique nor required.
    * **``created_at`` is ``timestamptz`` with a server default.**
      ``CURRENT_TIMESTAMP`` is correct even when the writer forgets it, and the
      time zone keeps ordering unambiguous. There is deliberately no
      ``updated_at``: the last activity of a conversation is
      ``max(chat_messages.created_at)`` once that table exists, and a copy here
      would have to be maintained on every message insert and could drift.
    * **No messages live here.** ``chat_messages`` and
      ``chat_message_sources`` are separate tables created later; this table is
      the parent they will point at. Keeping the header and the turns apart is
      what lets a conversation be listed without reading its transcript.
    * **Nothing is cascade-deleted.** Both foreign keys use the default
      ``NO ACTION``, matching ``workspaces``, ``workspace_members`` and
      ``documents``. Chat history is user content: deleting a workspace or a
      user that still has conversations is refused rather than silently wiping
      the transcript, and removing such a workspace is a deliberate two-step
      (delete the sessions, then the workspace). Note that ``users.id`` itself
      cascades from ``auth.users`` (``0006``) — deleting an auth user will be
      refused here while any session survives, which is the intended guard.
    * **Both foreign keys are indexed.** PostgreSQL does not index foreign
      keys, and every chat query filters on one of them: "sessions in this
      workspace" (the sidebar of a workspace) and "this user's sessions".
      They are also what the ``NO ACTION`` delete checks scan.
    * **Workspace membership is not enforced by a composite foreign key.**
      ``(workspace_id, user_id)`` exists in ``workspace_members``, so a
      composite FK to it would guarantee the user may read the workspace, but
      it would also forbid sessions for a user removed from the workspace (their
      history would have to be deleted first) and it would make the *creator* of
      a workspace unable to chat until a membership row was written. Access is
      a policy decision the API applies per request; this table records the
      facts.
    """

    __tablename__ = CHAT_SESSIONS_TABLE
    __table_args__ = (
        Index("ix_chat_sessions_workspace_id", "workspace_id"),
        Index("ix_chat_sessions_user_id", "user_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "workspaces.id",
            name="fk_chat_sessions_workspace_id_workspaces",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "users.id",
            name="fk_chat_sessions_user_id_users",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    #: Sidebar label; NULL until the first question is summarised.
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    workspace: Mapped[WorkspaceRecord] = relationship(
        "WorkspaceRecord",
        back_populates="chat_sessions",
    )
    user: Mapped[UserRecord] = relationship(
        "UserRecord",
        back_populates="chat_sessions",
    )

    # Reverse side of ``ChatMessageRecord.session``. No column, so no DDL.
    # ``cascade="all, delete-orphan"`` matches ``documents.ingestion_jobs``: a
    # message has no meaning outside its session, so the ORM deletes the turns
    # with their header, and the database does the same on its own (the foreign
    # key is ON DELETE CASCADE) when a row is removed without the ORM.
    messages: Mapped[list[ChatMessageRecord]] = relationship(
        "ChatMessageRecord",
        back_populates="session",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<ChatSessionRecord {self.id!s} workspace={self.workspace_id!s} "
            f"title={self.title!r}>"
        )


class ChatMessageRecord(Base):
    """One turn in a chat session: who spoke, what was said, and by which model.

    Design notes
    ------------
    * **``session_id`` owns the row.** ``ON DELETE CASCADE``, the same rule
      ``document_ingestion_jobs`` uses for the same reason: a message is not
      data in its own right, it is the *content of one session*. It has no
      meaning once the session is gone and must never be the thing that makes a
      chat undeletable — with ``NO ACTION`` here, a session could never be
      removed until every turn was deleted by hand, which no caller would do.
      This does **not** cascade any further up: ``chat_sessions`` itself is
      ``NO ACTION`` from ``workspaces``/``users``, so deleting a workspace is
      still refused while conversations exist. Chat history is only ever lost
      when a session is deleted deliberately.
    * **``role`` is a free ``varchar(50)``, not a CHECK.** The stored values are
      :data:`CHAT_MESSAGE_ROLES` — ``system``, ``user``, ``assistant`` — which
      are the names ``src/llm_service.py`` already puts on the wire. The column
      is left open because the chat-completions format has roles this
      application does not send yet (``tool``, ``function``, provider-specific
      ones); a CHECK would turn adding one into an ``ALTER TABLE`` with a full
      table scan. The frontend's ``"ai"`` is a display alias for
      ``"assistant"`` and is mapped at the API boundary rather than stored as a
      second spelling.
    * **``content`` is TEXT and is the message itself.** Not JSONB, not a
      varchar: an answer can be long, and PostgreSQL's unlimited ``text`` and
      ``varchar`` have identical performance, so the length limit would only
      ever truncate an answer. It is NOT NULL because a turn with no text is
      not a turn.
    * **``metadata`` is for facts about the turn, not the text.** Token counts,
      latency, finish reason, retry count, a citation-verification flag — things
      that differ per provider call. Keeping them here instead of adding a
      column each is the same reasoning as ``documents.metadata``. The Python
      attribute is ``msg_metadata`` so it does not shadow ``Base.metadata``; the
      database column is still ``metadata``.
    * **``model_name`` is nullable on purpose.** A user or system turn was not
      produced by a model, so writing a value there would be a lie; only
      ``assistant`` turns carry one. It is stored per message rather than per
      session because a long conversation can outlive a model change, and then
      the transcript still says which model wrote which answer.
    * **``created_at`` orders a transcript.** NOT NULL timestamptz with a server
      default, and ``ix_chat_messages_session_id`` makes "these messages" cheap;
      ordering by ``created_at`` within one session is then a small sort. No
      ``updated_at``: chat history is append-only in this design, and an edited
      answer would be a new row (or a deliberate future migration), not a
      silently rewritten one.
    """

    __tablename__ = CHAT_MESSAGES_TABLE
    __table_args__ = (Index("ix_chat_messages_session_id", "session_id"),)

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    session_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "chat_sessions.id",
            name="fk_chat_messages_session_id_chat_sessions",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    #: One of :data:`CHAT_MESSAGE_ROLES`; no CHECK, so new wire roles need no
    #: migration.
    role: Mapped[str] = mapped_column(String(50), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    #: The model that wrote an ``assistant`` turn; NULL for user/system turns.
    model_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # Column is ``metadata``; the attribute avoids clashing with Base.metadata.
    msg_metadata: Mapped[dict | None] = mapped_column(
        "metadata", JSONB, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    session: Mapped[ChatSessionRecord] = relationship(
        "ChatSessionRecord",
        back_populates="messages",
    )
    # Reverse side of ``ChatMessageSourceRecord.message``; no column, no DDL.
    # A citation has no meaning without the answer it belongs to, so the
    # collection is delete-orphan, like ``ChatSessionRecord.messages``.
    sources: Mapped[list[ChatMessageSourceRecord]] = relationship(
        "ChatMessageSourceRecord",
        back_populates="message",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<ChatMessageRecord {self.id!s} session={self.session_id!s} "
            f"role={self.role!r} chars={len(self.content or '')}>"
        )


class ChatMessageSourceRecord(Base):
    """One chunk an assistant turn was grounded in, with its retrieval scores.

    The evidence behind an answer. A message in :data:`CHAT_MESSAGES_TABLE`
    stores the text the model wrote; this table records *which chunks the model
    was given* and *how each one ranked*, so an answer can be audited (or its
    citations re-checked) long after the request is gone.

    Design notes
    ------------
    * **The primary key is ``(message_id, chunk_id)``.** A source row is a
      *fact about a pair*, not an object with its own identity: "message M used
      chunk C". No surrogate ``id`` is needed, and the composite key states the
      rule the data must obey — one message cannot cite the same chunk twice,
      because listing the same chunk twice would be the same evidence counted
      twice in a ranking. A repeated insert is rejected by the database instead
      of producing a duplicate row that every read would have to de-duplicate.
    * **``chunk_id`` is a ``BIGINT`` referencing ``chunks.id`` — not
      ``chunks.chunk_id``.** ``chunks`` has both: a ``BIGINT`` surrogate primary
      key and a separate ``VARCHAR(255)`` ``chunk_id`` that is the readable
      citation handle (``document_id:page_number:chunk_index``, unique).
      The surrogate is what this FK must point at: it is the stable key an
      index join uses, while the citation string is *content* (it can be
      rebuilt from the chunk's own columns) and is what appears in the answer
      text. The application's :class:`~src.answer_generator.AnswerSource`
      carries the string ``chunk_id``, so the writer resolves it to
      ``chunks.id`` through ``uq_chunks_chunk_id`` when it records sources.
      Nothing about ``chunks`` changes: its primary key, ``VECTOR(384)``
      embedding, generated ``TSVECTOR``, HNSW and GIN indexes stay exactly as
      they are, and this table only reads them.
    * **Both foreign keys cascade, and only the association is lost.** This is
      the case the design asks about: a source row is a *link*, not the data on
      either end. Deleting an assistant message (or its session) therefore
      drops its links — they are part of that answer — without touching the
      chunks. Deleting a chunk (a document is re-ingested, which deletes and
      rewrites its chunks) drops the links pointing at it without touching the
      answers: with ``NO ACTION``, ordinary re-ingestion would fail while any
      chat still cited an old chunk, which would break retrieval rather than
      protect it. The cost is acknowledged: after a re-ingest a stored answer
      keeps its text but loses the row that proved which chunk it came from.
      If an audit trail must outlive re-ingestion, the durable copy belongs in
      ``chat_messages.metadata`` (document id, page, quoted span) — a snapshot,
      not a second foreign key.
    * **``rank`` is nullable, 1-based, and the reranked position.** It mirrors
      :attr:`~src.answer_generator.AnswerSource.rank`, the position among the
      chunks actually supplied to the model (1 = best). Nullable because a
      source can be recorded without a ranking (a code path that only knows
      retrieval), and a 0 default would invent a position that does not exist.
    * **``hybrid_score`` is the stage-6 fused score.** It is the value
      :class:`~src.hybrid_retriever.HybridRetriever` puts in
      :attr:`~src.retriever.RetrievedChunk.similarity` — the reciprocal-rank-
      fusion sum, ``Σ 1/(60 + rank)`` over the branches that found the chunk —
      which :class:`~src.answer_generator.AnswerSource` exposes as
      ``retrieval_score``. Named for the stage that produced it. It is
      **comparable only within one question**: it is built from positions, not
      distances, so it means "this chunk beat that one for this query" and
      never "this chunk is 0.03 relevant" across queries.
    * **``rerank_score`` is the stage-7 cross-encoder logit.** Unbounded and
      not a probability; it is only meaningful against the other candidates of
      the same question. Both scores are ``double precision``: they are
      computed in Python floats, and float8 is exact for what was computed, so
      no rounding is added at the database. They are nullable because a
      retrieval-only write path has no rerank score, and a chunk can be stored
      from the fused list before reranking.
    * **``ix_chat_message_sources_chunk_id`` is the only extra index.** The
      primary key already indexes ``(message_id, chunk_id)``, and its leading
      column serves every "sources of this message" read and the message-side
      cascade, so a separate ``message_id`` index would be pure duplicate
      write cost. Lookups by chunk — "which answers cited this chunk", the
      chunk-side cascade — have no usable index otherwise, hence this one.
    * **No own ``created_at``.** The turn already carries the time; a source row
      is written in the same transaction as its message, so a second timestamp
      would only be able to disagree with it.
    """

    __tablename__ = CHAT_MESSAGE_SOURCES_TABLE
    __table_args__ = (
        Index("ix_chat_message_sources_chunk_id", "chunk_id"),
    )

    message_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "chat_messages.id",
            name="fk_chat_message_sources_message_id_chat_messages",
            ondelete="CASCADE",
        ),
        primary_key=True,
    )
    chunk_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey(
            "chunks.id",
            name="fk_chat_message_sources_chunk_id_chunks",
            ondelete="CASCADE",
        ),
        primary_key=True,
    )
    #: 1-based position among the chunks supplied to the model; NULL if unranked.
    rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    #: Stage-6 RRF fused score, comparable only within one question.
    hybrid_score: Mapped[float | None] = mapped_column(Double, nullable=True)
    #: Stage-7 cross-encoder logit, comparable only within one question.
    rerank_score: Mapped[float | None] = mapped_column(Double, nullable=True)

    message: Mapped[ChatMessageRecord] = relationship(
        "ChatMessageRecord",
        back_populates="sources",
    )
    # One-directional on purpose: the retrieval pipeline never navigates from a
    # chunk to the chats that cited it, so ``ChunkRecord`` is left untouched.
    # ``passive_deletes="all"`` leaves the delete to the database's CASCADE;
    # without it the ORM would try to null a primary-key column first.
    chunk: Mapped[ChunkRecord] = relationship(
        "ChunkRecord",
        passive_deletes="all",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<ChatMessageSourceRecord message={self.message_id!s} "
            f"chunk={self.chunk_id} rank={self.rank}>"
        )


class QuizRecord(Base):
    """One quiz inside a workspace — the header, not its questions.

    A quiz is generated from the documents of its workspace and then answered;
    this table holds the thing that is named, listed and opened. The questions
    themselves (`questions`, `question_options`), the evidence they cite
    (`quiz_question_sources`) and each run through them (`quiz_attempts`,
    `quiz_attempt_answers`) are separate tables with their own foreign keys.

    Design notes
    ------------
    * **A quiz belongs to a workspace and was created by a user.**
      ``workspace_id`` is what scopes it: a quiz may only draw on, and be read
      in, that workspace. ``created_by`` records the person who generated it —
      the join to ``auth.users``-aligned ``public.users`` means it is the same
      UUID a signed-in request carries in ``sub``, so "my quizzes" is one
      column and an author is always a real account. Both are NOT NULL: a quiz
      with no workspace would have nothing to generate from, and one with no
      author would be unattributed.
    * **``title`` is required.** Unlike a chat session, which is created when
      the composer opens and therefore needs an empty state, a quiz is created
      *after* a topic is chosen — the title is the topic the user picked, and it
      is what a list of quizzes shows. It is a label, not a key: not unique.
    * **``status`` is constrained by the database** to :data:`QUIZ_STATUSES`
      (``draft``, ``active``, ``archived``), so a typo or a stray API value
      cannot store a state nothing understands, and the CHECK is built from the
      same tuple the Python side uses. The default is
      :data:`DEFAULT_QUIZ_STATUS` (``'draft'``): a row that exists is not yet
      answerable. Completion is deliberately not a quiz state — see
      :data:`QUIZ_STATUSES`.
    * **``settings`` is JSONB and holds configuration, not content.**
      ``difficulty``, ``question_count``, ``time_limit_seconds``,
      ``source_document_ids``, ``question_types``, whether explanations or
      citations are required — the knobs a generation call reads and the UI
      shows. The **questions, options and answers are not stored here**: they
      are rows in `questions` / `question_options`, so they can be keyed,
      graded, cited and queried one at a time. A JSONB blob would make every
      one of those a scan and would let a mistyped key silently mean nothing.
      Nullable because a caller may create a quiz before choosing settings, and
      ``{}`` would then claim settings were chosen.
    * **Both foreign keys are ``NO ACTION``, matching ``documents`` and
      ``chat_sessions``.** A quiz is user content: deleting a workspace (or a
      user) that still holds quizzes is refused rather than silently deleting
      generated questions and attempt history. Removing such a workspace stays
      a deliberate two-step, and this table never becomes the thing that wipes
      an authored quiz by accident.
    * **Both foreign keys are indexed.** PostgreSQL does not index foreign
      keys, and the two queries that matter filter on them: the quiz list of a
      workspace (and its cascade/delete check) and "quizzes I created".
    * **Access is membership, not ownership.** ``created_by`` is attribution;
      who may read or write a quiz is decided by ``workspace_members``: the
      creator of the workspace, an ``owner``/``admin`` and an ordinary
      ``member`` all reach the quizzes of the workspace through their
      membership row. There is deliberately **no composite foreign key to
      ``workspace_members``**: that would forbid a quiz whose author was later
      removed from the workspace (the quiz would have to be deleted with them)
      and would stop the workspace creator, who has no membership row unless
      one is written, from making a quiz at all. Policy is applied per request
      by the API; this table records the facts.
    * **``updated_at`` has a server default but no trigger.** It is set on
      insert so the column is never NULL, and a status or settings change
      writes a new value explicitly — the same rule ``documents`` follows, so
      the writer that knows what changed is the one that stamps it.
    """

    __tablename__ = QUIZZES_TABLE
    __table_args__ = (
        CheckConstraint(
            "status IN ("
            + ", ".join(repr(status) for status in QUIZ_STATUSES)
            + ")",
            name="ck_quizzes_status_valid",
        ),
        Index("ix_quizzes_workspace_id", "workspace_id"),
        Index("ix_quizzes_created_by", "created_by"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "workspaces.id",
            name="fk_quizzes_workspace_id_workspaces",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    created_by: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "users.id",
            name="fk_quizzes_created_by_users",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    #: One of :data:`QUIZ_STATUSES`; enforced by ``ck_quizzes_status_valid``.
    status: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        server_default=text(f"'{DEFAULT_QUIZ_STATUS}'"),
    )
    #: Configuration only (difficulty, counts, limits); never questions/answers.
    settings: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    #: Set on insert; a state change writes a new value explicitly (no trigger).
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    workspace: Mapped[WorkspaceRecord] = relationship(
        "WorkspaceRecord",
        back_populates="quizzes",
    )
    creator: Mapped[UserRecord] = relationship(
        "UserRecord",
        back_populates="quizzes",
    )

    # Reverse side of ``QuestionRecord.quiz``; no column, so no DDL.
    # ``cascade="all, delete-orphan"`` matches ``ChatSessionRecord.messages``: a
    # question is the quiz's own content, so it goes with it — and the database
    # does the same through ``fk_questions_quiz_id_quizzes`` when a row is
    # removed without the ORM.
    questions: Mapped[list[QuestionRecord]] = relationship(
        "QuestionRecord",
        back_populates="quiz",
        cascade="all, delete-orphan",
    )

    # Reverse side of ``QuizAttemptRecord.quiz``; no column, so no DDL. No
    # cascade on purpose: attempts are assessment history, so the database
    # refuses to delete a quiz that has been sat (``NO ACTION``) instead of the
    # ORM quietly deleting the record of someone's mark.
    attempts: Mapped[list[QuizAttemptRecord]] = relationship(
        "QuizAttemptRecord",
        back_populates="quiz",
        passive_deletes="all",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<QuizRecord {self.id!s} workspace={self.workspace_id!s} "
            f"status={self.status!r} title={self.title!r}>"
        )


class QuestionRecord(Base):
    """One question of a quiz: its position, its format, its answer and points.

    The text a student reads and the answer they are checked against. Options
    (for a multiple-choice question), the chunks a question was generated from
    and every answer a student gave live in separate tables.

    Design notes
    ------------
    * **``quiz_id`` owns the row.** ``ON DELETE CASCADE``, like
      ``chat_messages.session_id``: a question is not data in its own right, it
      is the content of one quiz. With ``NO ACTION`` a quiz could never be
      deleted until every question was removed by hand, and the questions of a
      deleted quiz are not something to keep.
    * **``(quiz_id, question_order)`` is unique, and that unique index is the
      ``quiz_id`` index.** Two questions cannot occupy position 3 of the same
      quiz — the database refuses the second, so a retry or a double-submitted
      generation cannot leave two "Question 3" rows for the UI to pick between
      arbitrarily. Because a unique constraint on ``(quiz_id, question_order)``
      already indexes ``quiz_id`` as its leading column, no separate
      ``ix_questions_quiz_id`` is created: it would be a duplicate B-tree with
      every insert paying for it again. ``question_order`` must also be
      positive, so positions start at 1 and no caller can invent a zeroth or
      negative question.
    * **``question_type`` is constrained** to :data:`QUESTION_TYPES`, which today
      holds only ``mcq`` — the single format the application actually has
      (``QuizQuestion`` in ``frontend/src/lib/assistant.ts``: a prompt, a list
      of options and one correct option id). Adding a format is a deliberate
      migration, so no row can claim a type nothing can render or grade.
    * **``answer_key`` is JSONB and never holds the question text.** It is the
      machine-readable key for the type, so each format can store the structure
      it needs without a sparse column per format: today
      ``{"correct_option_id": "<option id>"}`` for ``mcq``; a future
      ``short_answer`` could store ``{"accepted": ["..."], "case_sensitive":
      false}`` and a numeric one ``{"value": 0.5, "tolerance": 0.01}``. The
      key is *not* the explanation (``explanation`` is its own column, shown
      after an answer) and it is *not* where options live once that table
      exists — for ``mcq`` the options carry their own ``is_correct`` flag, so
      when a question gains its option rows the flag is the single source of
      truth and ``answer_key`` may stay NULL; the rule is that exactly one place
      holds the truth for a given type.
    * **``answer_key`` must not reach a student before submission.** The table
      cannot enforce that — it is a read-shaped rule, not a write-shaped one.
      The API must never serialize this row wholesale into a pre-submission
      payload: project explicit columns (``id, question_order, question_text,
      question_type, points``) or use a student schema that omits ``answer_key``
      (and ``question_options.is_correct``), and only include the key in the
      grading path or in a post-submission review response. ``SELECT *`` and a
      default ORM load into a response model would leak it.
    * **``explanation`` is separate and nullable.** "Why the answer is this" is
      feedback, not the key: it is prose for a human, it may be long, and the UI
      shows it only after an answer. Keeping it out of ``answer_key`` means the
      key stays a small machine-readable object and the explanation can be
      edited without touching grading.
    * **``points`` defaults to 1 and cannot be negative.** A quiz total is the
      sum of these, and a negative value would let a question subtract from an
      attempt's score — a typo that silently changes a mark. Zero is allowed
      (a survey-style item worth nothing); ``ck_questions_points_non_negative``
      only stops the impossible.
    * **``created_at``** records when the question was written, which is what
      orders a transcript of generation attempts; the quiz's own order is
      ``question_order``, deliberately a plain integer rather than a fractional
      index, so reordering is a deliberate rewrite of the affected positions.
    """

    __tablename__ = QUESTIONS_TABLE
    __table_args__ = (
        UniqueConstraint(
            "quiz_id",
            "question_order",
            name="uq_questions_quiz_id_question_order",
        ),
        CheckConstraint(
            "question_type IN ("
            + ", ".join(repr(qtype) for qtype in QUESTION_TYPES)
            + ")",
            name="ck_questions_question_type_valid",
        ),
        CheckConstraint(
            "question_order >= 1", name="ck_questions_question_order_positive"
        ),
        CheckConstraint("points >= 0", name="ck_questions_points_non_negative"),
        CheckConstraint(
            "length(question_text) > 0", name="ck_questions_question_text_not_blank"
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    quiz_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "quizzes.id",
            name="fk_questions_quiz_id_quizzes",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    #: 1-based position in the quiz; unique per quiz.
    question_order: Mapped[int] = mapped_column(Integer, nullable=False)
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    #: One of :data:`QUESTION_TYPES`; enforced by the CHECK above.
    question_type: Mapped[str] = mapped_column(String(50), nullable=False)
    #: Machine-readable key, shaped per type; never returned pre-submission.
    answer_key: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    #: Feedback shown after answering; prose, not the key.
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    points: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text(str(DEFAULT_QUESTION_POINTS)),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    quiz: Mapped[QuizRecord] = relationship(
        "QuizRecord",
        back_populates="questions",
    )
    # Reverse side of ``QuestionOptionRecord.question``; no column, so no DDL.
    # Delete-orphan, like ``QuizRecord.questions``: an option is the question's
    # content, so it goes with it (the foreign key cascades too).
    options: Mapped[list[QuestionOptionRecord]] = relationship(
        "QuestionOptionRecord",
        back_populates="question",
        cascade="all, delete-orphan",
    )
    # Reverse side of ``QuizQuestionSourceRecord.question``; no column, no DDL.
    # The chunks a question was generated from; delete-orphan so a question's
    # citations go with it, exactly as an answer's does in
    # ``ChatMessageRecord.sources``.
    sources: Mapped[list[QuizQuestionSourceRecord]] = relationship(
        "QuizQuestionSourceRecord",
        back_populates="question",
        cascade="all, delete-orphan",
    )
    # Reverse side of ``QuestionTopicRecord.question``; no column, no DDL.
    # Delete-orphan, like ``options`` and ``sources``: a question owns its topic
    # links, so they go with it (the foreign key cascades too).
    topics: Mapped[list[QuestionTopicRecord]] = relationship(
        "QuestionTopicRecord",
        back_populates="question",
        cascade="all, delete-orphan",
    )
    # Reverse side of ``QuizAttemptAnswerRecord.question``; no column, no DDL.
    # No cascade: an answered question cannot be deleted (``NO ACTION``), so the
    # ORM must not remove or null the answers on its own.
    answers: Mapped[list[QuizAttemptAnswerRecord]] = relationship(
        "QuizAttemptAnswerRecord",
        back_populates="question",
        passive_deletes="all",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<QuestionRecord {self.id!s} quiz={self.quiz_id!s} "
            f"order={self.question_order} type={self.question_type!r}>"
        )


class QuestionOptionRecord(Base):
    """One answer option of a multiple-choice question.

    The choices a student picks from, and which of them is right. Options are a
    *property of some questions*, not of every question: an open-ended or
    descriptive item has none, and nothing here forces one to exist.

    Design notes
    ------------
    * **``question_id`` owns the row.** ``ON DELETE CASCADE``, like
      ``questions.quiz_id``: an option is not data in its own right, it is one
      choice of one question. It must never be the thing that makes a question
      — or the quiz above it — undeletable.
    * **``(question_id, option_order)`` is unique, and that unique index is the
      ``question_id`` index.** Two options cannot both be choice 2 of the same
      question, so a retried insert cannot leave the UI two "B"s to pick
      between. Because the unique index's leading column is ``question_id``,
      no separate ``ix_question_options_question_id`` is created — it would be
      a duplicate B-tree. ``option_order`` must also be positive, so options
      are numbered from 1 and no caller can invent a zeroth or negative choice.
    * **``is_correct`` is a flag on the option, and that is where correctness
      lives.** For a single-answer question the right answer is "the option whose
      flag is true" — no separate answer column, no key to keep in sync. The
      alternative, an ``answer_key`` entry naming an option id, would let the
      two disagree; ``questions.answer_key`` therefore stays NULL for ``mcq``
      once options exist, and is reserved for formats that have no option rows.
    * **One correct option per question, enforced.** The application's only
      format is single-answer multiple choice: the frontend's ``QuizQuestion``
      carries one ``answer: option id`` (``frontend/src/lib/assistant.ts``), so
      a question with two true options would be a question it cannot mark.
      ``uq_question_options_one_correct`` — a partial unique index on
      ``question_id`` ``WHERE is_correct`` — makes the database refuse the
      second true option instead of letting a bad generation create a question
      with two right answers. Multi-select is a real possibility later; enabling
      it is a deliberate migration that drops this index, not an accident of
      inserting one more row. The index also serves the grading lookup ("the
      one correct option of this question").
    * **Zero correct options is allowed at the database level.** During
      generation the options are written before the key is decided, and a
      ``draft`` question may legitimately have none yet; the *business* rule is
      that a question flipped to ``active`` has exactly one, which is a
      publication check, not a column constraint (PostgreSQL cannot express
      "exactly one row per parent" without a trigger or a deferred constraint).
    * **``is_correct`` must not reach a student before submission.** Same rule
      as ``questions.answer_key``: the read path must project explicit columns
      (``id, option_order, option_text``) or use a student schema that omits
      this flag, and include it only in grading or a post-submission review.
      ``SELECT *`` into a pre-submission payload would hand the answer away.
    * **``option_text`` is TEXT and not blank-checked here.** The frontend
      rotates options and keeps their text as-is; an empty option is caught by
      the generator rather than by a constraint, because generation writes
      several rows per question and a hard failure mid-insert would be a worse
      failure mode than an obviously empty choice. (``question_text`` *is*
      checked, because a question with no text is not a question.)
    * **No ``created_at``.** An option is part of a question written in one
      generation step, and ``questions.created_at`` already dates that write; a
      second timestamp could only disagree with it.
    """

    __tablename__ = QUESTION_OPTIONS_TABLE
    __table_args__ = (
        UniqueConstraint(
            "question_id",
            "option_order",
            name="uq_question_options_question_id_option_order",
        ),
        CheckConstraint(
            "option_order >= 1", name="ck_question_options_option_order_positive"
        ),
        # One correct option per question: the application is single-answer.
        Index(
            "uq_question_options_one_correct",
            "question_id",
            unique=True,
            postgresql_where=text("is_correct"),
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    question_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "questions.id",
            name="fk_question_options_question_id_questions",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    option_text: Mapped[str] = mapped_column(Text, nullable=False)
    #: 1-based choice number within the question; unique per question.
    option_order: Mapped[int] = mapped_column(Integer, nullable=False)
    #: The answer, for a single-answer question; never sent pre-submission.
    is_correct: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=text("false"),
    )

    question: Mapped[QuestionRecord] = relationship(
        "QuestionRecord",
        back_populates="options",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<QuestionOptionRecord {self.id!s} question={self.question_id!s} "
            f"order={self.option_order} correct={self.is_correct}>"
        )


class QuizQuestionSourceRecord(Base):
    """The chunks a quiz question was generated from — its citation trail.

    The evidence behind a generated question: which passages of which documents
    the model was given when it wrote the prompt and the right answer. It is the
    quiz counterpart of :class:`ChatMessageSourceRecord`, and deliberately has
    the same shape, so "what was this grounded in" is answered the same way for
    an answer and for a question.

    Design notes
    ------------
    * **The primary key is ``(question_id, chunk_id)``.** A source row is a
      *fact about a pair* — "question Q was generated from chunk C" — not an
      object with its own identity. No surrogate id is invented, and the
      composite key states the rule: a question may not list the same chunk
      twice, because the same passage counted twice is not extra evidence. A
      repeat is a primary-key violation, not a duplicate row for reads to
      de-duplicate.
    * **``chunk_id`` is a ``BIGINT`` referencing ``chunks.id`` — not
      ``chunks.chunk_id``.** ``chunks`` has a ``BIGINT`` surrogate primary key
      and a separate ``VARCHAR(255)`` ``chunk_id`` that is the readable citation
      handle (``document_id:page_number:chunk_index``, unique). The surrogate is
      what belongs here: it is the stable key a join and the cascade use, while
      the citation string is content that can be rebuilt from the chunk's own
      columns. The retriever's
      :class:`~src.retriever.RetrievedChunk` carries the string ``chunk_id``,
      so the writer resolves it through ``uq_chunks_chunk_id`` when it records
      the source.
    * **Nothing about ``chunks`` changes.** Its primary key stays ``bigint``,
      ``embedding`` stays ``VECTOR(384)``, ``search_vector`` stays a generated
      ``TSVECTOR``, and the HNSW and GIN indexes are untouched — this table only
      reads them.
    * **Both foreign keys cascade, and only the association is lost.** A source
      row is a link, not the data on either end. Deleting a question (directly,
      or with its quiz, which ``questions`` already cascades from) drops its
      links and never touches chunks. Deleting a chunk — a re-ingest deletes and
      rewrites a document's chunks — drops the links pointing at it and never
      touches the question or its options. With ``NO ACTION`` ordinary
      re-ingestion would fail while any question still cited an old chunk,
      which would break retrieval rather than protect it. The cost is
      acknowledged: after a re-ingest a question keeps its text but loses the
      row that proved which passage it came from. If provenance must outlive
      re-ingestion, the durable copy is a snapshot (document id, page, quoted
      span) on the question, not a second foreign key.
    * **Only ``ix_quiz_question_sources_chunk_id`` is added.** The primary key
      already indexes ``(question_id, chunk_id)``, and its leading column serves
      every "sources of this question" read and the question-side cascade, so a
      separate ``question_id`` index would be duplicate write cost. Lookups by
      chunk — "which questions did this chunk generate", and the chunk-side
      cascade — have no usable index otherwise.
    * **No own ``created_at``.** The question already carries the time, and a
      source row is written in the same step, so a second timestamp could only
      disagree with it.
    """

    __tablename__ = QUIZ_QUESTION_SOURCES_TABLE
    __table_args__ = (
        Index("ix_quiz_question_sources_chunk_id", "chunk_id"),
    )

    question_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "questions.id",
            name="fk_quiz_question_sources_question_id_questions",
            ondelete="CASCADE",
        ),
        primary_key=True,
    )
    chunk_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey(
            "chunks.id",
            name="fk_quiz_question_sources_chunk_id_chunks",
            ondelete="CASCADE",
        ),
        primary_key=True,
    )

    question: Mapped[QuestionRecord] = relationship(
        "QuestionRecord",
        back_populates="sources",
    )
    # One-directional on purpose: the retrieval pipeline never navigates from a
    # chunk to the questions it generated, so ``ChunkRecord`` stays untouched.
    # ``passive_deletes="all"`` leaves the delete to the database's CASCADE;
    # without it the ORM would try to null a primary-key column first.
    chunk: Mapped[ChunkRecord] = relationship(
        "ChunkRecord",
        passive_deletes="all",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<QuizQuestionSourceRecord question={self.question_id!s} "
            f"chunk={self.chunk_id}>"
        )


class QuizAttemptRecord(Base):
    """One run through a quiz by one user, with its score and timestamps.

    The record of somebody sitting an assessment: when they started, when (and
    whether) they handed it in, and what they scored. The individual answers are
    ``quiz_attempt_answers`` (the next table); this is the header they hang off,
    and the row a history list shows.

    Design notes
    ------------
    * **A quiz can be attempted many times, by many users.** Both foreign keys
      are NOT NULL: an attempt belongs to one quiz and one person. ``quiz_id``
      is what makes "all attempts at this quiz" and a class average possible;
      ``user_id`` makes "my results" one indexed column. Both are recorded
      because a retake is a new row, not an overwrite — keeping every run is the
      point of an assessment table.
    * **``status`` is constrained** to :data:`QUIZ_ATTEMPT_STATUSES`
      (``in_progress``, ``submitted``, ``abandoned``), with a CHECK built from
      that tuple. ``in_progress`` means started with no score yet; ``submitted``
      means the answers are in, even if scoring is still writing; ``abandoned``
      is a run closed deliberately without completion — kept as a record rather
      than deleted. This is not the ingestion vocabulary of
      ``documents.status``: those words describe pipeline work, these describe a
      person sitting a quiz.
    * **Scores are ``NUMERIC(8,2)``, not float.** A mark is an exact decimal
      that someone reads and can dispute; binary floating point cannot
      represent 0.10 exactly, so accumulating points in float makes 8.30 become
      8.299999999999999 and an "equal to full marks" comparison fail for no
      reason. ``numeric(8,2)`` stores two decimal places exactly and allows up
      to 999 999.99 — far beyond any quiz total, while still bounded so a stray
      huge value is rejected rather than silently stored.
    * **``score`` and ``max_score`` are nullable.** ``max_score`` is the sum of
      the quiz's ``questions.points``, which is known as soon as the questions
      are; ``score`` stays NULL until the attempt is submitted or evaluated, so
      "not scored yet" has an honest representation instead of 0, which would
      read as "scored zero". Both are checked non-negative, and ``score`` may
      not exceed ``max_score`` when both are present — a mark above full marks
      is a bug, not a result.
    * **``started_at`` / ``submitted_at`` are the timing.** ``started_at`` is
      NOT NULL with a ``CURRENT_TIMESTAMP`` default, so a run always knows when
      it began. ``submitted_at`` is nullable precisely because an attempt may
      still be in progress; a CHECK keeps it from being earlier than
      ``started_at``. No ``updated_at``: the two timestamps that matter are the
      ones users are shown.
    * **Both foreign keys are ``NO ACTION``, so assessment history is never
      lost by accident.** Deleting a quiz or a user that still has attempts is
      refused; clearing them is a deliberate two-step. A cascade here would let
      removing a quiz silently erase somebody's marks, and removing an account
      destroy every result it ever earned — the opposite of what an assessment
      record is for. (``users.id`` itself still cascades from ``auth.users``,
      so an auth user with attempts is refused too.)
    * **Both foreign keys are indexed.** PostgreSQL does not index foreign
      keys; the two queries that matter are "attempts on this quiz" (average,
      leaderboard, delete check) and "this user's attempts" (their history).
    """

    __tablename__ = QUIZ_ATTEMPTS_TABLE
    __table_args__ = (
        CheckConstraint(
            "status IN ("
            + ", ".join(repr(status) for status in QUIZ_ATTEMPT_STATUSES)
            + ")",
            name="ck_quiz_attempts_status_valid",
        ),
        CheckConstraint(
            "score IS NULL OR score >= 0", name="ck_quiz_attempts_score_non_negative"
        ),
        CheckConstraint(
            "max_score IS NULL OR max_score >= 0",
            name="ck_quiz_attempts_max_score_non_negative",
        ),
        CheckConstraint(
            "score IS NULL OR max_score IS NULL OR score <= max_score",
            name="ck_quiz_attempts_score_within_max",
        ),
        CheckConstraint(
            "submitted_at IS NULL OR submitted_at >= started_at",
            name="ck_quiz_attempts_submitted_not_before_start",
        ),
        Index("ix_quiz_attempts_quiz_id", "quiz_id"),
        Index("ix_quiz_attempts_user_id", "user_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    quiz_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "quizzes.id",
            name="fk_quiz_attempts_quiz_id_quizzes",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "users.id",
            name="fk_quiz_attempts_user_id_users",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    #: One of :data:`QUIZ_ATTEMPT_STATUSES`.
    status: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        server_default=text(f"'{DEFAULT_QUIZ_ATTEMPT_STATUS}'"),
    )
    #: Points earned; NULL until the attempt is submitted or evaluated.
    score: Mapped[Decimal | None] = mapped_column(Numeric(8, 2), nullable=True)
    #: Points the quiz is worth; NULL while it is unknown.
    max_score: Mapped[Decimal | None] = mapped_column(Numeric(8, 2), nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    #: NULL while the attempt is still in progress.
    submitted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    quiz: Mapped[QuizRecord] = relationship(
        "QuizRecord",
        back_populates="attempts",
    )
    user: Mapped[UserRecord] = relationship(
        "UserRecord",
        back_populates="quiz_attempts",
    )
    # Reverse side of ``QuizAttemptAnswerRecord.attempt``; no column, no DDL.
    # Delete-orphan, like ``ChatSessionRecord.messages``: an answer is the
    # attempt's own content, so deleting an attempt deliberately takes its
    # answers with it.
    answers: Mapped[list[QuizAttemptAnswerRecord]] = relationship(
        "QuizAttemptAnswerRecord",
        back_populates="attempt",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<QuizAttemptRecord {self.id!s} quiz={self.quiz_id!s} "
            f"user={self.user_id!s} status={self.status!r} score={self.score}>"
        )


class QuizAttemptAnswerRecord(Base):
    """One answer a student gave in one attempt, and how it was marked.

    The student's own words or selection, plus the grading result. Together with
    ``quiz_attempts`` this is the assessment record: what was asked
    (``questions``), what was answered (here), and what was scored (``is_correct``
    and ``marks_awarded``).

    Design notes
    ------------
    * **``attempt_id`` owns the row.** ``ON DELETE CASCADE``: answers are the
      content of one attempt, so deleting an attempt deliberately (or its whole
      quiz, which is itself refused while attempts exist) takes them with it.
      They must never be the reason an attempt cannot be removed.
    * **``question_id`` is ``NO ACTION``, so answer history is preserved.** This
      is the one asymmetry in the table, and it is deliberate: a question that
      somebody has answered can no longer be deleted, because the column would
      otherwise cascade and silently erase recorded student answers along with
      the only record of what they were answering. Editing a quiz after it has
      been sat is therefore an archive-and-regenerate operation, not a delete;
      the original question and the original answers stay intact.
    * **``(attempt_id, question_id)`` is unique.** A student answers a given
      question once per attempt — a second answer is a correction and replaces
      the first, so the unique key is what makes "one answer per question per
      attempt" true instead of merely intended, and it removes any ambiguity in
      scoring. Because the unique index's leading column is ``attempt_id``, no
      separate ``ix_quiz_attempt_answers_attempt_id`` is created;
      ``ix_quiz_attempt_answers_question_id`` covers the other direction ("every
      attempt's answer to this question" — item analysis, and the delete check).
    * **``submitted_answer`` is JSONB and holds only what the student gave.**
      The shape follows ``questions.question_type``: today ``{"option_id":
      "<uuid>"}`` for ``mcq`` (the frontend's ``answer: option id``); a future
      ``multi_select`` would store ``{"option_ids": ["<uuid>", ...]}`` and a
      descriptive item ``{"text": "..."}``. The **correct** answer is never
      copied in here: it lives on ``question_options.is_correct`` / the
      question's ``answer_key``, and duplicating it would let a submitted answer
      disagree with the key it is graded against. Nullable because an attempt may
      record a skipped question (``NULL`` = nothing given, which is not the same
      as an empty answer).
    * **``is_correct`` and ``marks_awarded`` are nullable because grading is a
      separate step.** A submitted answer exists before it is marked: for an
      objective item a synchronous grader can fill both immediately, but a
      descriptive answer is scored by a model asynchronously, so
      "not yet graded" has to be representable — ``is_correct = false`` would
      claim the student got it wrong. ``marks_awarded`` is ``NUMERIC(8,2)`` for
      the same reason as the attempt's score (an exact decimal a person reads),
      checked non-negative, and partial credit is why it is not a boolean.
    * **Descriptive answers and the AI grader.** The model that marks a free-text
      answer writes ``marks_awarded``, ``is_correct`` and ``updated_at`` when it
      is done; until then all three keep their pre-grading values. Grading
      output that is not a mark — the model name, a rationale, a confidence —
      does not belong in ``submitted_answer`` (that is the student's text). If it
      needs to be stored, it is a deliberate future column or a JSONB
      ``grading`` field on this table, added by its own migration.
    * **``created_at`` / ``updated_at``.** ``created_at`` is when the student
      answered; ``updated_at`` is rewritten explicitly when grading lands (the
      same no-trigger rule as ``quizzes``/``documents``), so "when was this
      marked" is answerable from the row itself.
    """

    __tablename__ = QUIZ_ATTEMPT_ANSWERS_TABLE
    __table_args__ = (
        UniqueConstraint(
            "attempt_id",
            "question_id",
            name="uq_quiz_attempt_answers_attempt_id_question_id",
        ),
        CheckConstraint(
            "marks_awarded IS NULL OR marks_awarded >= 0",
            name="ck_quiz_attempt_answers_marks_non_negative",
        ),
        Index("ix_quiz_attempt_answers_question_id", "question_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    attempt_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "quiz_attempts.id",
            name="fk_quiz_attempt_answers_attempt_id_quiz_attempts",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    question_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "questions.id",
            name="fk_quiz_attempt_answers_question_id_questions",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    #: What the student gave, shaped by the question type; never the key.
    submitted_answer: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    #: NULL until graded; false must not stand in for "not yet marked".
    is_correct: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    #: Points given for this answer; NULL until graded.
    marks_awarded: Mapped[Decimal | None] = mapped_column(Numeric(8, 2), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    #: Rewritten when grading lands; set on insert so it is never NULL.
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    attempt: Mapped[QuizAttemptRecord] = relationship(
        "QuizAttemptRecord",
        back_populates="answers",
    )
    question: Mapped[QuestionRecord] = relationship(
        "QuestionRecord",
        back_populates="answers",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<QuizAttemptAnswerRecord {self.id!s} attempt={self.attempt_id!s} "
            f"question={self.question_id!s} graded={self.is_correct is not None}>"
        )


class TopicRecord(Base):
    """One topic in the study taxonomy, optionally nested under a parent topic.

    The subject matter someone is being assessed on, organised as a tree:
    "Machine learning" contains "Backpropagation", which may contain
    "Vanishing gradients". Mastery, revision schedules and flashcards all hang
    off these rows.

    Design notes
    ------------
    * **Topics are a global taxonomy, not workspace-owned.** There is
      deliberately no ``workspace_id``: a topic is a subject ("Backpropagation"),
      not a thing a user owns, and the frontend already treats them that way —
      ``Topic`` in ``frontend/src/lib/skills.ts`` is ``{ name, subject, code,
      weight, target }`` with no workspace and nothing to share. Per-workspace
      topics would fork "Statistics" into as many rows as there are workspaces,
      which is exactly what mastery comparison and revision scheduling need to
      avoid. Who may *see* a topic is a question for the tables that reference
      it (a mastery row is scoped by workspace and user); the taxonomy itself is
      shared.
    * **``name`` is unique globally, as the design diagram specifies.** Because
      the taxonomy is global, "Backpropagation" is one row no matter who studies
      it, so a second insert is a uniqueness violation rather than a second
      subject that quietly splits the mastery history in two. Names are compared
      case-sensitively (``varchar``); ``users.email`` uses ``citext`` because an
      email address is one identity, whereas topic names are curated by the
      application — if case-insensitive equality is wanted later, ``citext`` or a
      ``lower(name)`` unique index is a deliberate migration.
    * **``parent_topic_id`` is nullable and self-referencing.** NULL means a
      top-level topic. The foreign key points at the same table, so the
      hierarchy is a tree in one table rather than a second "subtopics" table
      and a pair of columns.
    * **A topic cannot be its own parent**, checked by
      ``ck_topics_not_own_parent``. That catches the one-row cycle at the only
      place the database can see it. **Deeper cycles** (A → B → A, or a longer
      loop) are not expressible as a row constraint: they are prevented when the
      parent is set, by walking ancestors with a recursive CTE and refusing the
      update if the topic is already one of them. The model documents that as an
      application rule; a trigger would be the alternative if the table must
      defend itself against writers that bypass the API.
    * **Deleting a topic deletes its branch.** ``ON DELETE CASCADE`` on the
      self-reference: a subtopic has no meaning without its parent — "Vanishing
      gradients" under a deleted "Backpropagation" would silently become a
      top-level topic nobody asked for — so removing a topic removes the subtree
      in one deliberate statement. This is the same reasoning as ``questions``
      under a ``quiz``. Later tables that reference topics (topic mastery,
      flashcards, review schedules) each decide whether history may block this;
      a mastery row with ``NO ACTION`` would refuse the delete instead.
    * **The self-reference is indexed.** PostgreSQL does not index foreign keys,
      and "the children of this topic" — the tree walk — filters on it, as does
      the cascade.
    * **``description`` is optional prose.** A short gloss of the topic for the
      UI; nullable because a topic is usable from its name alone, and TEXT
      because it may be a paragraph.
    """

    __tablename__ = TOPICS_TABLE
    __table_args__ = (
        UniqueConstraint("name", name="uq_topics_name"),
        CheckConstraint(
            "parent_topic_id IS NULL OR parent_topic_id <> id",
            name="ck_topics_not_own_parent",
        ),
        Index("ix_topics_parent_topic_id", "parent_topic_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    #: NULL for a top-level topic; the parent's id for a subtopic.
    parent_topic_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "topics.id",
            name="fk_topics_parent_topic_id_topics",
            ondelete="CASCADE",
        ),
        nullable=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    # Self-referential: ``remote_side`` tells SQLAlchemy which end is the
    # "one" side (the parent row) when both ends are this table.
    parent: Mapped[TopicRecord | None] = relationship(
        "TopicRecord",
        back_populates="children",
        remote_side=[id],
    )
    # ``passive_deletes=True`` lets the database cascade the subtree instead of
    # the ORM loading every descendant first; delete-orphan still covers a child
    # removed from the collection in Python.
    children: Mapped[list[TopicRecord]] = relationship(
        "TopicRecord",
        back_populates="parent",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    # Reverse side of ``TopicMasteryRecord.topic``; no column, so no DDL. No
    # cascade: mastery is a record of a person's performance, so the database
    # refuses to delete a topic that still has mastery rows.
    mastery: Mapped[list[TopicMasteryRecord]] = relationship(
        "TopicMasteryRecord",
        back_populates="topic",
        passive_deletes="all",
    )
    # Reverse side of ``QuestionTopicRecord.topic``; no column, so no DDL.
    # ``passive_deletes="all"`` leaves removal to the database's CASCADE: a
    # link carries no history, so it must never stop a topic being deleted.
    questions: Mapped[list[QuestionTopicRecord]] = relationship(
        "QuestionTopicRecord",
        back_populates="topic",
        passive_deletes="all",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        parent = "-" if self.parent_topic_id is None else str(self.parent_topic_id)
        return f"<TopicRecord {self.id!s} name={self.name!r} parent={parent}>"


class QuestionTopicRecord(Base):
    """The topics a question assesses — a link between ``questions`` and
    ``topics``, not an entity of its own.

    A generated multiple-choice question may target more than one topic ("what
    does backpropagation compute?" is both *Backpropagation* and *Gradients*),
    and a topic is assessed by many questions, so the two tables are joined
    many-to-many through this one.

    Design notes
    ------------
    * **The primary key is ``(question_id, topic_id)``.** A link is a *fact
      about a pair* — "question Q assesses topic T" — so no surrogate id is
      invented, the composite key states that the same topic cannot be attached
      to a question twice, and a repeat is a primary-key violation rather than a
      duplicate row reads must de-duplicate. Nothing else enforces that rule.
    * **Both foreign keys are ``ON DELETE CASCADE``, and only the link is lost.**
      The row is a link; a question and a topic are the data. Deleting a
      question (directly, or with its quiz, which ``questions`` already
      cascades from) drops its topic links, never a topic. Deleting a topic —
      including a whole branch removed by the self-referencing cascade — drops
      the links pointing at it, never a question. ``NO ACTION`` would make a
      topic undeletable while any question mentioned it and would break the
      topic tree's own delete, which is a worse failure than forgetting an
      association.
    * **Only ``ix_question_topics_topic_id`` is added.** The composite primary
      key already indexes ``(question_id, topic_id)``, and its leading column
      serves "the topics of this question" and the question-side cascade, so a
      separate ``question_id`` index would duplicate the left side of that
      B-tree and only add write cost. The reverse lookup — "which questions
      assess this topic", and the topic-side cascade — has no usable index
      otherwise, because PostgreSQL does not index foreign keys.
    * **No timestamps, no weight, no confidence.** The link records membership
      only; the strength of the association (primary versus secondary topic,
      a weight) is not something the application computes today, and inventing a
      column for it would silently claim a policy nobody chose. Mastery stays on
      ``topic_mastery``, where it is scoped by workspace and user rather than by
      question.
    * **Topics are global, question links are not user-scoped.** Who may *see* a
      question is decided by its quiz and workspace, exactly as ``questions``
      already works; this table adds no ownership of its own.
    """

    __tablename__ = QUESTION_TOPICS_TABLE
    __table_args__ = (
        Index("ix_question_topics_topic_id", "topic_id"),
    )

    question_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "questions.id",
            name="fk_question_topics_question_id_questions",
            ondelete="CASCADE",
        ),
        primary_key=True,
    )
    topic_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "topics.id",
            name="fk_question_topics_topic_id_topics",
            ondelete="CASCADE",
        ),
        primary_key=True,
    )

    question: Mapped[QuestionRecord] = relationship(
        "QuestionRecord",
        back_populates="topics",
    )
    topic: Mapped[TopicRecord] = relationship(
        "TopicRecord",
        back_populates="questions",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<QuestionTopicRecord question={self.question_id!s} "
            f"topic={self.topic_id!s}>"
        )


class TopicMasteryRecord(Base):
    """How well one user knows one topic inside one workspace.

    The join of the three things that scope a skill: a person, a workspace and a
    subject. It stores the two numbers the rest of module 5 reads — how much of
    the topic is mastered (0…1) and how much evidence there is for that figure
    (``confidence``) — and it deliberately stores **no formula**.

    Design notes
    ------------
    * **Mastery is per user *and* per workspace.** The same person can be strong
      on "Backpropagation" in a machine-learning workspace and hold a different
      figure in another, because mastery is computed from that workspace's
      material. The user alone would collapse the two; the topic alone would
      collapse every person into one row.
    * **``mastery_score`` is ``NUMERIC(5,4)`` in 0…1, NOT float.** It is a
      normalised proportion, and a proportion compared against thresholds ("has
      this reached 0.8000?") must be exact: binary floating point cannot store
      0.1 or 0.8 precisely, so sums of 0.1 steps drift and an equality test at a
      boundary fails for no reason. ``numeric(5,4)`` holds four decimal places
      exactly — enough resolution for a score whose difference below 0.0001 is
      meaningless — and ``ck_topic_mastery_mastery_score_range`` keeps it inside
      the closed interval so out-of-range values cannot be stored at all.
    * **There is deliberately no mastery formula here, and none is invented.**
      Nothing in the codebase computes mastery today: the quiz tables record
      ``quiz_attempts.score`` / ``max_score`` (exact decimals) and per-answer
      ``marks_awarded``, and ``frontend/src/lib/skills.ts`` derives a 0-100
      display rating from localStorage sessions. How those become a 0…1 mastery
      figure — latest attempt, best attempt, recency-weighted decay, an average
      over answers — is a product decision that belongs to the aggregator that
      writes this row, with its own code and tests. Baking one into a DEFAULT or
      a trigger would silently pick a policy for every caller.
    * **``confidence`` is separate and nullable.** It answers a different
      question — "how much evidence is behind ``mastery_score``" — so a single
      strong attempt and ten consistent ones can report the same mastery with
      different confidence. Nullable because it may simply be unknown until an
      aggregator computes it, and ``0`` would claim "no evidence" as a measured
      fact. Same ``numeric(5,4)`` and the same 0…1 check.
    * **``mastery_score`` defaults to 0**, so a row created the moment a topic is
      attached starts at "nothing mastered" rather than NULL, which is the
      honest reading of a fresh record. A row that is only created once evidence
      exists can set its own value.
    * **One row per (workspace, user, topic).** ``uq_topic_mastery_workspace_
      user_topic`` makes that true in the database: an aggregate that runs twice,
      or two requests racing, produce one row that is updated rather than two
      rows whose values disagree — which would make "my mastery" ambiguous. The
      write is therefore an upsert on this key.
    * **Both ``updated_at`` and the absence of ``created_at``.** The row is a
      running figure, not an event: the only time that matters is when it was
      last recomputed, and it is rewritten explicitly by the aggregator (no
      trigger — the same rule as ``quizzes`` and ``documents``).
    * **All three foreign keys are ``NO ACTION``.** Mastery and confidence are
      the product's record of a person's progress: deleting a workspace, a user
      or a topic that still has mastery rows is refused rather than cascading,
      so a cleanup cannot silently erase someone's progress. Clearing them is a
      deliberate statement. (``users.id`` itself still cascades from
      ``auth.users``, so an auth user with mastery is refused too — the same
      guard as workspaces, documents and attempts.)
    * **Indexes.** The unique key's leading column serves "mastery in this
      workspace" and is not duplicated as its own index. ``user_id`` ("my
      mastery across workspaces") and ``topic_id`` ("everyone's mastery of this
      topic") each need one, because PostgreSQL does not index foreign keys and
      neither column is a prefix of the unique key.
    """

    __tablename__ = TOPIC_MASTERY_TABLE
    __table_args__ = (
        UniqueConstraint(
            "workspace_id",
            "user_id",
            "topic_id",
            name="uq_topic_mastery_workspace_user_topic",
        ),
        CheckConstraint(
            "mastery_score >= 0 AND mastery_score <= 1",
            name="ck_topic_mastery_mastery_score_range",
        ),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0 AND confidence <= 1)",
            name="ck_topic_mastery_confidence_range",
        ),
        Index("ix_topic_mastery_user_id", "user_id"),
        Index("ix_topic_mastery_topic_id", "topic_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "workspaces.id",
            name="fk_topic_mastery_workspace_id_workspaces",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "users.id",
            name="fk_topic_mastery_user_id_users",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    topic_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "topics.id",
            name="fk_topic_mastery_topic_id_topics",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    #: 0…1; written by the mastery aggregator, never computed by the database.
    mastery_score: Mapped[Decimal] = mapped_column(
        Numeric(5, 4),
        nullable=False,
        server_default=text("0"),
    )
    #: 0…1 or NULL; how much evidence stands behind ``mastery_score``.
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(5, 4), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    workspace: Mapped[WorkspaceRecord] = relationship(
        "WorkspaceRecord",
        back_populates="topic_mastery",
    )
    user: Mapped[UserRecord] = relationship(
        "UserRecord",
        back_populates="topic_mastery",
    )
    topic: Mapped[TopicRecord] = relationship(
        "TopicRecord",
        back_populates="mastery",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<TopicMasteryRecord workspace={self.workspace_id!s} "
            f"user={self.user_id!s} topic={self.topic_id!s} "
            f"score={self.mastery_score}>"
        )


class FlashcardRecord(Base):
    """One study card: a prompt (``front_text``) and its answer (``back_text``).

    Optionally traceable to the document chunk it was written from, so a card
    generated by the assistant can show its citation and a hand-written one
    simply has no source.

    Design notes
    ------------
    * **``front_text`` / ``back_text`` are two ``TEXT`` columns**, matching the
      ``Flashcard`` shape the frontend already uses
      (``{ id, front, back, citation }`` in ``frontend/src/lib/assistant.ts``
      and the ``cards`` brief in ``frontend/src/lib/llm.ts``: a short prompt on
      one side, a full-sentence answer on the other). Two columns rather than
      one delimited blob keeps each side addressable — "show the fronts",
      "search the backs" — and ``TEXT`` because neither side has a length bound
      worth enforcing (a back can be a paragraph).
    * **No flashcard generation exists server-side**, so nothing here invents a
      card format or a generator: the table stores cards the API or a person
      writes. Know that cards are currently produced in the browser (local
      ``STUDIO``/``openui`` data), which this table does not import.
    * **``source_chunk_id`` is ``chunks.id``, the BIGINT surrogate.** Never
      ``chunks.chunk_id``: that is the readable ``document_id:page:index``
      citation string, not a key, and joining on it would couple flashcards to
      citation formatting. This mirrors ``chat_message_sources`` /
      ``quiz_question_sources``; a writer holding a ``chunk_id`` resolves it
      through ``uq_chunks_chunk_id`` first.
    * **``source_chunk_id`` is nullable and ``ON DELETE SET NULL``.** A card can
      be written by hand with no source, and re-ingesting or removing a document
      deletes its chunks — that must not sweep away cards a person still wants.
      ``SET NULL`` keeps the card and forgets only where it came from; ``CASCADE``
      would destroy study material as a side effect of a re-index, and
      ``NO ACTION`` would make deleting one chunk fail because a card mentions
      it. The card text is a copy, not a projection of the chunk, so nothing it
      displays is lost.
    * **``workspace_id`` and ``created_by`` are ``NO ACTION``.** A card belongs to
      a workspace and has an author, and deleting either is refused while cards
      remain — the same guard ``documents`` and ``quizzes`` use, so a workspace
      cleanup cannot silently take a user's cards with it.
    * **All three foreign keys are indexed.** PostgreSQL indexes neither
      uniquely-constrained nor foreign-key columns, no unique key prefixes these,
      and each index serves a real query: a workspace's deck, a user's cards, and
      "which cards cite this chunk" (also the lookup ``SET NULL`` needs when a
      chunk is deleted).
    * **``created_at`` only.** A card is an object, not a running figure: when it
      was written is the useful fact, and editing text rewrites ``front_text`` /
      ``back_text`` in place. Revision state lives in ``review_schedule``, one
      row per learner, because a card is shared material while how well *you*
      know it is personal.
    """

    __tablename__ = FLASHCARDS_TABLE
    __table_args__ = (
        Index("ix_flashcards_workspace_id", "workspace_id"),
        Index("ix_flashcards_created_by", "created_by"),
        Index("ix_flashcards_source_chunk_id", "source_chunk_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "workspaces.id",
            name="fk_flashcards_workspace_id_workspaces",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    created_by: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "users.id",
            name="fk_flashcards_created_by_users",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    #: ``chunks.id`` (BIGINT), not the ``chunk_id`` citation string.
    source_chunk_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey(
            "chunks.id",
            name="fk_flashcards_source_chunk_id_chunks",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    front_text: Mapped[str] = mapped_column(Text, nullable=False)
    back_text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    workspace: Mapped[WorkspaceRecord] = relationship(
        "WorkspaceRecord",
        back_populates="flashcards",
    )
    creator: Mapped[UserRecord] = relationship(
        "UserRecord",
        back_populates="flashcards",
    )
    #: ``None`` for a hand-written card, or once its chunk has been deleted.
    source_chunk: Mapped[ChunkRecord | None] = relationship(
        "ChunkRecord",
        back_populates="flashcards",
        passive_deletes="all",
    )

    # Reverse side of ``ReviewScheduleRecord.flashcard``; no column, so no DDL.
    # ``passive_deletes="all"``: ``fk_review_schedule_flashcard_id_flashcards``
    # is ON DELETE CASCADE, so PostgreSQL removes every learner's schedule for
    # a deleted card — a schedule with no card has nothing left to schedule.
    review_schedules: Mapped[list[ReviewScheduleRecord]] = relationship(
        "ReviewScheduleRecord",
        back_populates="flashcard",
        passive_deletes="all",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        source = "-" if self.source_chunk_id is None else str(self.source_chunk_id)
        return f"<FlashcardRecord {self.id!s} source_chunk={source} {self.front_text[:40]!r}>"


class ReviewScheduleRecord(Base):
    """One learner's review state for one card: when to show it, and how often.

    A card (``flashcards``) is shared course material; how well a person knows
    it is not. The same card therefore has one schedule per learner, and the
    unique constraint below is what keeps it at exactly one: two rows for the
    same pair would let "when is this due?" return two answers.

    Design notes
    ------------
    * **The figures are the classic SM-2 vocabulary.** ``ease_factor`` 2.50,
      ``repetitions`` 0, ``lapses`` 0 and ``interval_days`` 0 are the values a
      brand-new card starts with in the widely used SM-2 family of schedulers.
      Storing them by those names means an implementation has a home for the
      numbers it maintains without this table choosing an algorithm for it.
    * **No scheduler exists in this codebase, so none is invented here.**
      Nothing in ``rag/src`` computes an interval; the only related code is the
      browser's ``reviewInterval()`` in ``frontend/src/lib/skills.ts``, which is
      a display heuristic over localStorage topic ratings (shorter gap for a
      weaker rating), not a per-card scheduler and not a value this table could
      adopt without inventing a mapping. The defaults are therefore the neutral
      starting state, and how a review advances them is the writer's decision —
      this table records it rather than smuggling a policy into a DEFAULT or a
      trigger.
    * **``due_at`` is the query key, not a derived column.** It is
      ``TIMESTAMPTZ`` and stored explicitly: "what should I review now" is
      ``due_at <= now()``, which is one indexed range scan, and a scheduler may
      legitimately pull a card forward (a lapse) or push it back (an override)
      by writing this value, which a computed ``created_at + interval`` could
      not express. ``interval_days`` is the *policy's* interval, ``due_at`` the
      *outcome*; keeping both means an audit can compare them without undoing
      arithmetic.
    * **``ease_factor`` is ``NUMERIC(5,2)``, not a float.** Ease is multiplied
      and compared against a floor (SM-2 clamps it at 1.30) and a threshold
      comparison must be exact; binary floating point cannot hold 2.50 exactly.
      ``(5,2)`` allows 999.99, far beyond any real ease value.
    * **The counters cannot go negative and ease cannot be zero or negative.**
      ``ck_review_schedule_interval_days_non_negative``,
      ``ck_review_schedule_repetitions_non_negative``,
      ``ck_review_schedule_lapses_non_negative`` and
      ``ck_review_schedule_ease_factor_positive`` stop a decrement bug or a
      hand-written row from storing a state no scheduler could produce (a
      negative interval would schedule a card in the past forever).
    * **``ON DELETE CASCADE`` on both foreign keys.** This is per-user activity
      state, like ``quiz_attempts``, not the product's record of progress like
      ``topic_mastery``: if the learner is deleted their schedules have no
      owner, and if the card is deleted there is nothing to review. ``NO ACTION``
      would instead make a card undeletable and block an account cleanup.
      ``flashcard_id`` cannot be ``SET NULL`` — it is NOT NULL by design, since
      an unattached schedule would not say what it schedules.
    * **``updated_at`` has a server default but no trigger**, matching
      ``documents`` and ``topic_mastery``: it is set on insert so it is never
      NULL, and each write that advances the schedule records its own instant.
    """

    __tablename__ = REVIEW_SCHEDULE_TABLE
    __table_args__ = (
        # One schedule per learner per card; its leading column is user_id.
        UniqueConstraint(
            "user_id",
            "flashcard_id",
            name="uq_review_schedule_user_flashcard",
        ),
        CheckConstraint(
            "interval_days >= 0",
            name="ck_review_schedule_interval_days_non_negative",
        ),
        CheckConstraint(
            "repetitions >= 0",
            name="ck_review_schedule_repetitions_non_negative",
        ),
        CheckConstraint(
            "lapses >= 0",
            name="ck_review_schedule_lapses_non_negative",
        ),
        CheckConstraint(
            "ease_factor > 0",
            name="ck_review_schedule_ease_factor_positive",
        ),
        # The unique key covers user_id; the card side and the due sweep do not.
        Index("ix_review_schedule_flashcard_id", "flashcard_id"),
        Index("ix_review_schedule_due_at", "due_at"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    flashcard_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "flashcards.id",
            name="fk_review_schedule_flashcard_id_flashcards",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "users.id",
            name="fk_review_schedule_user_id_users",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    #: When the card should next be shown. Written by the scheduler, not
    #: computed from ``created_at``, so an override is expressible.
    due_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    #: Interval the scheduler last chose, in whole days (0 = never reviewed).
    interval_days: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    #: SM-2 ease factor; 2.50 is the standard starting value.
    ease_factor: Mapped[Decimal] = mapped_column(
        Numeric(5, 2), nullable=False, server_default=text("2.50")
    )
    #: Consecutive successful reviews (reset by a lapse in SM-2).
    repetitions: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    #: Times the learner forgot the card; kept for statistics and penalty logic.
    lapses: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    flashcard: Mapped[FlashcardRecord] = relationship(
        "FlashcardRecord",
        back_populates="review_schedules",
        passive_deletes="all",
    )
    user: Mapped[UserRecord] = relationship(
        "UserRecord",
        back_populates="review_schedules",
        passive_deletes="all",
    )

    # Reverse side of ``FlashcardReviewRecord.schedule``; no column, so no DDL.
    # No ORM cascade and ``passive_deletes="all"``: the foreign key is NO ACTION,
    # so the database refuses to delete a schedule that still has history rather
    # than the ORM quietly erasing it (or nulling a NOT NULL column).
    reviews: Mapped[list[FlashcardReviewRecord]] = relationship(
        "FlashcardReviewRecord",
        back_populates="schedule",
        passive_deletes="all",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<ReviewScheduleRecord card={self.flashcard_id!s} "
            f"user={self.user_id!s} due={self.due_at.isoformat()} "
            f"interval={self.interval_days}d ease={self.ease_factor}>"
        )


class FlashcardReviewRecord(Base):
    """One review event: how a learner rated a card, and what it changed.

    The append-only counterpart to ``review_schedule``. The schedule holds the
    *current* state (when the card is next due, its interval, ease and
    counters); this table holds every past rating, one row each, so "how did
    this card get a 41-day interval?" is answerable without trusting a single
    mutable row. Nothing here is updated in place: a review is an event.

    Design notes
    ------------
    * **``rating`` is the SM-2 quality scale, 0…5.** The scheduler this table
      belongs to is the SM-2 family — ``review_schedule`` already stores that
      algorithm's exact state (``ease_factor`` starting at 2.50, ``repetitions``,
      ``lapses``), and SM-2 grades each recall from 0 (blackout) to 5 (perfect).
      No other rating scale exists in this project that a flashcard could use:
      the application's 0-100 numbers are *topic* scores from quiz and interview
      sessions (``frontend/src/lib/skills.ts``), derived in the browser from
      localStorage and not a per-card judgment. So the check is
      ``rating BETWEEN 0 AND 5`` — the standard scale, not an invented one. In
      SM-2 a rating below
      3 is a lapse, which is why ``review_schedule.lapses`` and
      ``repetitions`` move the way they do.
    * **``previous_interval`` / ``next_interval`` are the before/after values of
      ``review_schedule.interval_days`` for this review**, both nullable. They are
      recorded rather than recomputed because the schedule is mutable: once the
      next review advances it, the interval this rating produced is only
      recoverable from this row. NULL means the writer did not record it (a
      first review has nothing to compare against, and a caller may log a rating
      before a scheduler has chosen the next interval) — ``0`` would be a claim
      about the schedule, which is different.
    * **The current state is deliberately not duplicated here.** ``due_at``,
      ``ease_factor``, ``repetitions``, ``lapses`` and the authoritative
      ``interval_days`` stay on ``review_schedule``; copying them into every
      review would let the two disagree and give "what is due?" two answers. A
      review row says what happened; the schedule says where things stand.
    * **``reviewed_at`` is when the learner answered**, not when the row was
      written; ``CURRENT_TIMESTAMP`` is the default so it is correct when the
      writer omits it, and an importer or backfill may set the real instant.
    * **``ON DELETE NO ACTION`` protects history.** Deleting a schedule — or a
      card, whose cascade reaches these rows through ``review_schedule`` — is
      refused while reviews exist, so a cleanup can never silently erase the
      record of what somebody studied. That is the same asymmetry
      ``quiz_attempt_answers`` uses for ``question_id``: the child that is merely
      *content* cascades, the child that is *history* does not. Clearing history
      is therefore an explicit statement, and the ORM confirms it by issuing no
      implicit delete (``passive_deletes="all"`` on the parent side).
    * **No unique constraint, no ``updated`` column.** Two reviews of the same
      card at the same instant are two events, not a duplicate, and a review is
      never edited — the next review is a new row.
    """

    __tablename__ = FLASHCARD_REVIEWS_TABLE
    __table_args__ = (
        CheckConstraint(
            "rating >= 0 AND rating <= 5",
            name="ck_flashcard_reviews_rating_range",
        ),
        CheckConstraint(
            "previous_interval IS NULL OR previous_interval >= 0",
            name="ck_flashcard_reviews_previous_interval_non_negative",
        ),
        CheckConstraint(
            "next_interval IS NULL OR next_interval >= 0",
            name="ck_flashcard_reviews_next_interval_non_negative",
        ),
        Index("ix_flashcard_reviews_schedule_id", "schedule_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    schedule_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "review_schedule.id",
            name="fk_flashcard_reviews_schedule_id_review_schedule",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    #: SM-2 quality, 0 (blackout) … 5 (perfect recall); below 3 is a lapse.
    rating: Mapped[int] = mapped_column(Integer, nullable=False)
    reviewed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    #: ``review_schedule.interval_days`` before this review (NULL if unrecorded).
    previous_interval: Mapped[int | None] = mapped_column(Integer, nullable=True)
    #: The interval this review produced (NULL if no scheduler ran yet).
    next_interval: Mapped[int | None] = mapped_column(Integer, nullable=True)

    schedule: Mapped[ReviewScheduleRecord] = relationship(
        "ReviewScheduleRecord",
        back_populates="reviews",
        passive_deletes="all",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<FlashcardReviewRecord schedule={self.schedule_id!s} "
            f"rating={self.rating} at={self.reviewed_at.isoformat()}>"
        )


class InterviewSessionRecord(Base):
    """One mock-interview sitting: the header its transcript and report hang off.

    A session is a run, not a template: it belongs to one workspace, is owned by
    one user, and may name the uploaded résumé it was built from. It records when
    the run started, when it ended, and where it stands, so a history list is one
    indexed read.

    Design notes
    ------------
    * **``status`` is constrained** to :data:`INTERVIEW_SESSION_STATUSES`
      (``created``, ``in_progress``, ``completed``, ``abandoned``), with a CHECK
      built from that tuple. A session is created before anyone speaks — hence
      the ``created`` default — moves to ``in_progress`` when it starts, and to
      ``completed`` when the report is produced. ``abandoned`` keeps a sitting
      somebody left as a record rather than a row to delete, matching
      ``quiz_attempts.status``. This is not the documents' ingestion vocabulary:
      those words describe pipeline work, these describe a person answering
      questions.
    * **``started_at`` and ``completed_at`` are nullable**, unlike
      ``quiz_attempts.started_at``. A row can exist (``created``) before the first
      question is asked, and NULL is the honest value then — ``CURRENT_TIMESTAMP``
      at insert would claim a start that never happened. ``completed_at`` is NULL
      until the run finishes. ``ck_interview_sessions_completed_not_before_start``
      stops a finish from preceding its start when both are present.
    * **``workspace_id`` is NOT NULL** so every session is scoped to one
      workspace and "this workspace's practice history" needs no nullable branch;
      ``user_id`` is NOT NULL for ownership and "my sessions". Both are indexed:
      PostgreSQL does not index foreign keys, and these are the two filters the
      history views use (plus their delete checks).
    * **``resume_document_id`` is nullable and ``ON DELETE SET NULL``.** A
      session may be built from an uploaded résumé, but not every one is. The
      session is the record and must survive the file: deleting a document that
      an interview used clears this pointer instead of refusing the delete or
      taking the sitting with it. That is the one place a cascade-ish rule is
      right here, and the column is nullable precisely so it can become NULL.
      The reverse direction — a session never deletes a document — is why the
      index on this column exists: PostgreSQL otherwise scans the whole table to
      find the rows to null.
    * **``workspace_id`` and ``user_id`` are ``NO ACTION``.** Deleting a
      workspace or a user that still has sittings is refused rather than
      silently cascading somebody's practice history away, matching
      ``documents`` and ``quiz_attempts``. Clearing them is a deliberate
      two-step. (``users.id`` still cascades from ``auth.users``, so an auth user
      with sessions is refused too.)
    * **``title`` is ``VARCHAR(255)``**, the project's length for a human name
      (``workspaces.name``, ``documents.file_name``), so a listing can render it
      and a stray megabyte string is rejected rather than stored.
    * **``role`` and ``difficulty`` describe the planned run**, as the schema
      diagram shows: the job the interview targets ("Backend Engineer") and the
      level it was built for ("senior"). Both are nullable because a session can
      exist before either is chosen, and neither is constrained to a closed
      vocabulary — nothing in the application defines one, and a typo in a label
      is not a broken row. Per-question difficulty stays on the question, which is
      what a report grades.
    * **``created_at`` / ``updated_at`` have server defaults but no trigger**,
      matching ``documents``: the columns are never NULL, and a state transition
      writes ``updated_at`` explicitly so the writer decides what "updated"
      means.
    """

    __tablename__ = INTERVIEW_SESSIONS_TABLE
    __table_args__ = (
        CheckConstraint(
            "status IN ("
            + ", ".join(repr(status) for status in INTERVIEW_SESSION_STATUSES)
            + ")",
            name="ck_interview_sessions_status_valid",
        ),
        CheckConstraint(
            "completed_at IS NULL OR started_at IS NULL"
            " OR completed_at >= started_at",
            name="ck_interview_sessions_completed_not_before_start",
        ),
        Index("ix_interview_sessions_workspace_id", "workspace_id"),
        Index("ix_interview_sessions_user_id", "user_id"),
        Index("ix_interview_sessions_resume_document_id", "resume_document_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "workspaces.id",
            name="fk_interview_sessions_workspace_id_workspaces",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "users.id",
            name="fk_interview_sessions_user_id_users",
            ondelete="NO ACTION",
        ),
        nullable=False,
    )
    #: Résumé the questions were built from; NULL when the run needs none.
    resume_document_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "documents.id",
            name="fk_interview_sessions_resume_document_id_documents",
            # The sitting outlives the file it was built from.
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    #: Target role the run rehearses (e.g. "Backend Engineer"); NULL if unset.
    role: Mapped[str | None] = mapped_column(String(100), nullable=True)
    #: Planned level of the run (e.g. "senior"); NULL if unset. Per-question
    #: difficulty is ``InterviewQuestionRecord.difficulty``.
    difficulty: Mapped[str | None] = mapped_column(String(50), nullable=True)
    #: One of :data:`INTERVIEW_SESSION_STATUSES`.
    status: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        server_default=text(f"'{DEFAULT_INTERVIEW_SESSION_STATUS}'"),
    )
    #: NULL until the first question is asked.
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    #: NULL until the run finishes.
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    #: When the session row was created (the run's start is ``started_at``).
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    workspace: Mapped[WorkspaceRecord] = relationship(
        "WorkspaceRecord",
        back_populates="interview_sessions",
        passive_deletes="all",
    )
    user: Mapped[UserRecord] = relationship(
        "UserRecord",
        back_populates="interview_sessions",
        passive_deletes="all",
    )
    # One-way on purpose: ``documents`` gains no relationship for this link, and
    # the nullable foreign key is the database's own SET NULL, not ORM cascade.
    resume_document: Mapped[DocumentRecord | None] = relationship(
        "DocumentRecord",
        passive_deletes="all",
    )
    # Reverse side of ``InterviewQuestionRecord.session``; no column, no DDL.
    # Delete-orphan, like ``QuizRecord.questions``: a question is the session's
    # own content, so a deliberately deleted session takes its questions with it
    # (the foreign key cascades in the database too).
    questions: Mapped[list[InterviewQuestionRecord]] = relationship(
        "InterviewQuestionRecord",
        back_populates="session",
        cascade="all, delete-orphan",
    )
    # Reverse side of ``InterviewResponseRecord.session``; no column, no DDL.
    # Delete-orphan: an answer is the session's own content, so a deliberately
    # deleted session takes its answers with it (the foreign key cascades).
    responses: Mapped[list[InterviewResponseRecord]] = relationship(
        "InterviewResponseRecord",
        back_populates="session",
        cascade="all, delete-orphan",
        # ``interview_responses`` has two keys that touch ``session_id``: its own
        # foreign key to this table and the composite one through its question.
        # Both must write the same value, which the database enforces; this only
        # tells the ORM not to treat the overlap as an accident.
        overlaps="question,responses",
    )
    # Reverse side of ``InterviewEvaluationRecord.session``; no column, no DDL.
    # Delete-orphan: an evaluation describes one session, so it goes with that
    # session (the foreign key cascades too). Not a set: a session may be scored
    # more than once, and every run is kept.
    evaluations: Mapped[list[InterviewEvaluationRecord]] = relationship(
        "InterviewEvaluationRecord",
        back_populates="session",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<InterviewSessionRecord {self.id!s} {self.title!r} "
            f"status={self.status!r}>"
        )


class InterviewQuestionRecord(Base):
    """One question asked in an interview session, optionally a follow-up.

    The text the candidate hears, its position in the run, and — when it is a
    follow-up — the question it hangs off. ``interview_sessions`` owns these
    rows; nothing here duplicates the session's own state.

    Design notes
    ------------
    * **Follow-ups are rows, not columns.** ``parent_question_id`` is a nullable
      self-referencing foreign key, so "tell me more about that" is a second row
      pointing at the first. A nullable column cannot express a third level or a
      sibling follow-up, and a JSONB "sub_questions" blob would make "every
      question in this session" a scan instead of a join. ``NO ACTION`` is not
      used: the parent link is ``ON DELETE CASCADE`` because a follow-up only
      means something in the context of the question it answers, so a deleted
      parent takes its follow-ups with it. ``ck_interview_questions_not_own_parent``
      refuses the one-row cycle (a question that is its own follow-up); longer
      chains are the writer's responsibility because a CHECK cannot walk the
      table.
    * **``source_chunk_id`` is the grounding link the schema diagram shows**: the
      passage of the uploaded résumé (or workspace material) the question was
      generated from, stored as ``chunks.id`` — the BIGINT surrogate, never the
      ``chunk_id`` citation string. It is nullable and ``ON DELETE SET NULL``,
      exactly like ``flashcards.source_chunk_id``: a question is not deleted
      because its source passage was, and a hand-written question has no chunk at
      all. Indexed, so the ``SET NULL`` on a chunk delete does not scan the table.
    * **``(session_id, question_order)`` is unique, and that unique index is the
      ``session_id`` index.** Exactly the rule ``questions`` already follows for
      ``(quiz_id, question_order)``: two questions cannot occupy position 3 of
      the same session, so a retry or a double-submitted generation cannot leave
      two "Question 3" rows for the UI to pick between arbitrarily. Because the
      constraint already indexes ``session_id`` as its leading column, no
      separate ``ix_interview_questions_session_id`` is created — it would be a
      duplicate B-tree with every insert paying for it again.
    * **The ordering is flat across the session, follow-ups included.**
      ``question_order`` numbers the questions in the order they were asked, so a
      follow-up occupies its own position rather than sharing its parent's; the
      tree is expressed by ``parent_question_id`` alone. That is what makes the
      unique constraint agree with the product: the order is the transcript
      order, and it must be unambiguous.
    * **``question_order`` is a positive integer**, matching
      ``questions.question_order``: positions start at 1, and a plain integer
      keeps reordering a deliberate rewrite of the affected positions instead of
      a fractional index nothing can explain.
    * **``question_text`` must not be blank**, matching
      ``questions.question_text``: an empty prompt is a generation failure, not a
      question.
    * **``question_type`` and ``difficulty`` carry no CHECK constraint.** Unlike
      ``questions.question_type``, whose closed vocabulary reflects the single
      format the application can render and grade, an interview question is prose:
      nothing in this repository defines its kinds or difficulty levels, so a
      tuple here would invent a vocabulary and turn every new label into a
      migration. They are ``VARCHAR``/``TEXT`` for the same reason
      ``chat_messages.role`` is: the table records what was asked.
    * **``expected_answer`` is nullable prose**, not a grading key. A behavioral
      question has no single right answer, and nothing grades an interview
      offline; the column is what the interviewer model expected to hear, for
      display and for a later report.
    * **``session_id`` is ``ON DELETE CASCADE``**, like ``questions.quiz_id``: a
      question is not data in its own right, it is the content of one session, so
      a deliberately deleted session takes its questions with it rather than
      blocking the delete forever.
    """

    __tablename__ = INTERVIEW_QUESTIONS_TABLE
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "question_order",
            name="uq_interview_questions_session_id_question_order",
        ),
        # Redundant with the primary key on ``id`` alone, but a composite foreign
        # key needs this pair as its target: it is how ``interview_responses``
        # proves its ``session_id`` is the session its question belongs to.
        UniqueConstraint(
            "id",
            "session_id",
            name="uq_interview_questions_id_session_id",
        ),
        CheckConstraint(
            "question_order >= 1",
            name="ck_interview_questions_question_order_positive",
        ),
        CheckConstraint(
            "length(question_text) > 0",
            name="ck_interview_questions_question_text_not_blank",
        ),
        CheckConstraint(
            "parent_question_id IS NULL OR parent_question_id <> id",
            name="ck_interview_questions_not_own_parent",
        ),
        Index("ix_interview_questions_parent_question_id", "parent_question_id"),
        Index("ix_interview_questions_source_chunk_id", "source_chunk_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    session_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "interview_sessions.id",
            name="fk_interview_questions_session_id_interview_sessions",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    #: The question this one follows up on; NULL for a first-level question.
    parent_question_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "interview_questions.id",
            name="fk_interview_questions_parent_question_id_interview_questions",
            ondelete="CASCADE",
        ),
        nullable=True,
    )
    #: ``chunks.id`` (BIGINT), not the ``chunk_id`` citation string: the résumé
    #: or document passage the question was generated from, as the schema diagram
    #: shows. NULL for a question that was not grounded in a chunk.
    source_chunk_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey(
            "chunks.id",
            name="fk_interview_questions_source_chunk_id_chunks",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    #: 1-based position in the session's transcript; unique per session.
    question_order: Mapped[int] = mapped_column(Integer, nullable=False)
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    #: The kind of question (behavioral, technical…); no CHECK by design.
    question_type: Mapped[str] = mapped_column(String(50), nullable=False)
    #: Difficulty label; NULL when the generator does not assign one.
    difficulty: Mapped[str | None] = mapped_column(String(50), nullable=True)
    #: What the interviewer expected to hear; prose, not a grading key.
    expected_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    session: Mapped[InterviewSessionRecord] = relationship(
        "InterviewSessionRecord",
        back_populates="questions",
    )
    # Self-referential many-to-one: the question this one follows up on.
    parent: Mapped[InterviewQuestionRecord | None] = relationship(
        "InterviewQuestionRecord",
        back_populates="follow_ups",
        remote_side="InterviewQuestionRecord.id",
        passive_deletes="all",
    )
    #: ``None`` when the question was not generated from a chunk, or once that
    #: chunk has been deleted. One-way, like nothing else in this table: the
    #: chunk side gains no reverse relationship, and the database owns the SET
    #: NULL, so the ORM issues no per-row update.
    source_chunk: Mapped[ChunkRecord | None] = relationship(
        "ChunkRecord",
        passive_deletes="all",
    )
    # Reverse side of ``parent``; no column, so no DDL. The database cascades, so
    # the ORM issues no per-row delete for a removed parent.
    follow_ups: Mapped[list[InterviewQuestionRecord]] = relationship(
        "InterviewQuestionRecord",
        back_populates="parent",
        passive_deletes="all",
    )
    # Reverse side of ``InterviewResponseRecord.question``; no column, no DDL.
    # Delete-orphan: an answer is the candidate's reply to this question, so a
    # question that is gone cannot leave its answers behind (the FK cascades).
    responses: Mapped[list[InterviewResponseRecord]] = relationship(
        "InterviewResponseRecord",
        back_populates="question",
        cascade="all, delete-orphan",
        # The composite key shares ``session_id`` with the direct session link;
        # see ``InterviewSessionRecord.responses``.
        overlaps="session,responses",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<InterviewQuestionRecord {self.id!s} session={self.session_id!s} "
            f"order={self.question_order} type={self.question_type!r}>"
        )


class InterviewResponseRecord(Base):
    """One answer a candidate gave to one interview question.

    The candidate's own words — typed, transcribed, or both — plus a reference to
    the audio clip they were spoken in. It is the input a report is written from;
    nothing here duplicates the session's state or the question's text.

    Design notes
    ------------
    * **One response per question per session.**
      ``uq_interview_responses_session_id_question_id`` on
      ``(session_id, question_id)`` makes "the answer to question 3" a single row
      the database refuses to duplicate, exactly as ``quiz_attempt_answers``
      makes one answer per question per attempt. An interview is a single pass —
      unlike ``quiz_attempts``, a session is not retaken, so a second answer to
      the same question in one session is a correction that replaces the first,
      not a second attempt. Retakes are a new session.
    * **That unique index is also the ``session_id`` index**, the rule
      ``questions`` and ``interview_questions`` already follow: its leading column
      is ``session_id``, so "every answer in this session" and the session-side
      cascade are served without a duplicate B-tree.
      ``ix_interview_responses_question_id`` covers the other direction ("the
      answer to this question") and the question-side cascade check.
    * **``session_id`` and ``question_id`` are both NOT NULL**, though ``question_id``
      already implies a session. The column is kept because it is the honest scope
      of the unique rule and the filter a transcript read uses. The writer cannot
      be trusted to keep the pair consistent, so the database checks it: the
      composite foreign key ``(question_id, session_id)`` references
      ``interview_questions (id, session_id)``, which makes a response that names
      a session its question does not belong to impossible to insert. The plain
      single-column foreign key on ``question_id`` is gone — the composite one
      already proves the question exists, and a second cascade path would only
      give PostgreSQL two ways to delete the same row.
    * **Both foreign keys are ``ON DELETE CASCADE``.** A response is content: the
      candidate's reply to a question in a session. If either is deleted — and a
      question only goes when its session does, or as a deliberate removal — the
      response has no question to answer and no session to belong to. ``CASCADE``
      also keeps the two paths consistent: with ``NO ACTION`` on the question, a
      session delete would fail, because the question cascade would hit responses
      the session cascade was still holding.
    * **Three nullable content columns, one nullable file reference.**
      ``response_text`` is what the candidate typed; ``transcript`` is what speech
      to text produced for the recording; a run may have either, both (typed text
      plus a transcript), or neither yet (audio recorded, not transcribed). No
      CHECK forces one to be present: an empty answer is a real outcome a report
      should show, and a NOT NULL would make it unrepresentable.
    * **``audio_url`` is a reference, not the audio.** The column holds a URL or an
      object-storage key; PostgreSQL is not a blob store, and a byte array here
      would bloat every backup and row read for a file nothing queries. ``TEXT``
      so a signed URL or a long key is never truncated.
    * **``response_duration_seconds`` is nullable and checked non-negative.**
      NULL means it was not measured (a typed answer has no duration); a negative
      duration is impossible, so ``ck_interview_responses_duration_non_negative``
      rejects it rather than letting it skew an average later.
    * **``created_at``** records when the answer was stored, which is what orders a
      transcript, matching ``interview_questions.created_at``. There is no
      ``updated_at``: a correction replaces the row and gets a new timestamp, so
      "when was this said" stays honest.
    """

    __tablename__ = INTERVIEW_RESPONSES_TABLE
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "question_id",
            name="uq_interview_responses_session_id_question_id",
        ),
        CheckConstraint(
            "response_duration_seconds IS NULL OR response_duration_seconds >= 0",
            name="ck_interview_responses_duration_non_negative",
        ),
        # The pair, not just the question: a response cannot claim a session its
        # question does not belong to. ``CASCADE`` keeps one delete path per row.
        ForeignKeyConstraint(
            ["question_id", "session_id"],
            [
                "interview_questions.id",
                "interview_questions.session_id",
            ],
            name="fk_interview_responses_question_session",
            ondelete="CASCADE",
        ),
        Index("ix_interview_responses_question_id", "question_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    session_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "interview_sessions.id",
            name="fk_interview_responses_session_id_interview_sessions",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    #: ``(question_id, session_id)`` is the composite foreign key in
    #: ``__table_args__``, so this column carries no ``ForeignKey`` of its own.
    question_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    #: What the candidate typed; NULL when the answer arrived as audio only.
    response_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: Speech-to-text output for ``audio_url``; NULL until transcription runs.
    transcript: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: URL or storage key for the recording; the audio itself is not in Postgres.
    audio_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: Length of the recording in whole seconds; NULL when not measured.
    response_duration_seconds: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    session: Mapped[InterviewSessionRecord] = relationship(
        "InterviewSessionRecord",
        back_populates="responses",
        # ``session_id`` is written from this side as well as through
        # ``question``; the composite foreign key keeps the two in step.
        overlaps="question,responses",
    )
    question: Mapped[InterviewQuestionRecord] = relationship(
        "InterviewQuestionRecord",
        back_populates="responses",
        overlaps="session,responses",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<InterviewResponseRecord {self.id!s} session={self.session_id!s} "
            f"question={self.question_id!s}>"
        )


class InterviewEvaluationRecord(Base):
    """One scored evaluation of an interview session.

    The numbers a candidate sees: an overall score with its three dimensions,
    prose feedback, and the JSONB detail a model produced. It is the output side
    of module 6 — ``interview_sessions`` holds the run, ``interview_questions``
    and ``interview_responses`` what was asked and answered, and this is the
    judgement passed on it.

    Design notes
    ------------
    * **``session_id`` is NOT unique, deliberately.** An evaluation is a *run*, not
      a property of the session: re-scoring after a prompt or model change is a
      normal operation, and a unique key would either block it or force the old
      result to be overwritten — destroying the comparison that makes a re-score
      worth doing. Every run is kept as its own row with its own ``created_at``,
      so "the current evaluation" is the newest row for the session and an
      improvement is measurable. A future ``is_current`` flag, if the product
      wants one, is a deliberate migration rather than a constraint that closes
      the door now.
    * **The index on ``session_id`` is what makes that read cheap.** "This
      session's evaluations, newest first" is the only query this table serves,
      and PostgreSQL does not index foreign keys. It is a plain index: nothing is
      unique here.
    * **Scores are ``NUMERIC(5,2)``, not float**, matching ``quiz_attempts.score``:
      a mark is an exact decimal a person reads and can dispute, and binary
      floating point cannot store 87.35 exactly. ``numeric(5,2)`` holds
      0.00…999.99, and ``ck_interview_evaluations_*_score_range`` keeps each score
      inside 0…100, so a 0-1 proportion, a percentage typed as 8700 or a negative
      cannot be stored by mistake.
    * **Every score is nullable.** An evaluation can judge communication before it
      judges problem solving, and a partial run must be storable; ``NULL`` means
      "not scored", which is not the same as 0 — a real score of zero. The CHECKs
      are written ``IS NULL OR …`` so they only constrain values that exist.
    * **``strengths`` / ``improvements`` / ``evaluation_breakdown`` are JSONB and
      nullable.** The shape is the model's, not the schema's: strengths and
      improvements are lists of short strings today, and the breakdown may carry
      per-question or per-dimension detail that changes as the prompt does. JSONB
      (not JSON) is what lets those be queried and indexed later without a
      rewrite. They are kept apart from ``detailed_feedback``, which is the prose
      a person reads — mixing prose into the breakdown would make it unqueryable.
    * **``session_id`` is ``ON DELETE CASCADE``**, matching the rest of the
      module: an evaluation has no meaning without the session it judges, and
      leaving it behind would block deleting a session forever.
    * **``created_at``** records when this run was scored, which is what orders
      re-evaluations and decides which one is current. There is no ``updated_at``:
      re-scoring writes a new row, so a result never silently changes under a
      reader.
    """

    __tablename__ = INTERVIEW_EVALUATIONS_TABLE
    __table_args__ = (
        CheckConstraint(
            "overall_score IS NULL OR (overall_score >= 0 AND overall_score <= 100)",
            name="ck_interview_evaluations_overall_score_range",
        ),
        CheckConstraint(
            "communication_score IS NULL"
            " OR (communication_score >= 0 AND communication_score <= 100)",
            name="ck_interview_evaluations_communication_score_range",
        ),
        CheckConstraint(
            "technical_score IS NULL"
            " OR (technical_score >= 0 AND technical_score <= 100)",
            name="ck_interview_evaluations_technical_score_range",
        ),
        CheckConstraint(
            "problem_solving_score IS NULL"
            " OR (problem_solving_score >= 0 AND problem_solving_score <= 100)",
            name="ck_interview_evaluations_problem_solving_score_range",
        ),
        Index("ix_interview_evaluations_session_id", "session_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    session_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "interview_sessions.id",
            name="fk_interview_evaluations_session_id_interview_sessions",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    #: 0…100; NULL until this dimension has been scored.
    overall_score: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 2), nullable=True
    )
    communication_score: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 2), nullable=True
    )
    technical_score: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 2), nullable=True
    )
    problem_solving_score: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 2), nullable=True
    )
    #: JSONB list of what the candidate did well; shape owned by the evaluator.
    strengths: Mapped[list | dict | None] = mapped_column(JSONB, nullable=True)
    #: JSONB list of what to work on.
    improvements: Mapped[list | dict | None] = mapped_column(JSONB, nullable=True)
    #: Prose feedback shown to the candidate.
    detailed_feedback: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: Per-question / per-dimension detail; flexible by design.
    evaluation_breakdown: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    session: Mapped[InterviewSessionRecord] = relationship(
        "InterviewSessionRecord",
        back_populates="evaluations",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<InterviewEvaluationRecord {self.id!s} "
            f"session={self.session_id!s} overall={self.overall_score}>"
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
