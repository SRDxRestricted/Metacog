"""The Knowledge Hub API: one upload stage and one answer stage.

This module is the glue between :mod:`app.main` and the ``rag/`` pipeline. It
does not re-implement any stage: a note is chunked by
:mod:`src.chunking`, embedded by :mod:`src.embedding_service`, stored by
:mod:`src.vector_store`, and a question is answered by
:mod:`src.answer_generator` over :mod:`src.reranker`, which is the same path
``rag/scripts`` runs locally.

Design notes
------------
* **``rag/`` is put on ``sys.path`` first.** Every ``rag/src`` module imports
  its siblings as ``src.<module>`` (that is how ``alembic`` and the scripts run
  from inside ``rag/``), so ``from src.chunking import ...`` only resolves once
  the ``rag`` directory itself is importable. Doing it here keeps ``app/main.py``
  free of path juggling.
* **A note is stored under ``hub/<workspace>/<note>``.** ``chunks.document_id``
  is both the citation prefix and the retrieval scope, so one string carries
  the workspace: a question can then be restricted to one workspace by
  matching that prefix instead of inventing a second lookup table.
* **Only ``chunks`` is written.** ``documents.uploaded_by`` and
  ``workspaces.created_by`` are NOT NULL foreign keys to a real auth user
  (``users.id`` mirrors a Supabase Auth id); there is no signed-in identity in
  the hub yet, so writing those rows would mean inventing a user. The chunk
  table has no foreign key — by design, for the evaluation corpus — and it is
  the only table retrieval reads, so the pipeline works end to end without it.
* **A re-upload replaces the note.** Its old chunks are deleted before the new
  ones are inserted, so a shorter second version cannot leave stale text
  behind that the retriever would still cite.
* **Nothing is invented.** When the pipeline finds no chunk, no model is
  called and the refusal sentence from :mod:`src.prompts` is returned.
"""

from __future__ import annotations

import re
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel, Field

#: The ``rag`` directory, which is the import root its modules expect.
_RAG_ROOT = Path(__file__).resolve().parent.parent / "rag"
if str(_RAG_ROOT) not in sys.path:
    sys.path.insert(0, str(_RAG_ROOT))

from sqlalchemy import delete, func, select  # noqa: E402

from src.answer_generator import MissingCitationError, RAGAnswerGenerator  # noqa: E402
from src.chunking import Chunk, ChunkingConfig, chunk_document  # noqa: E402
from src.database import (  # noqa: E402
    ChunkRecord,
    DocumentRecord,
    UserRecord,
    WorkspaceRecord,
    create_db_engine,
    session_factory,
)
from src.embedding_service import embed_chunks, get_default_service  # noqa: E402
from src.pdf_extractor import (  # noqa: E402
    PageText,
    PdfDocument,
    PdfExtractionError,
    extract_pdf,
)
from src.llm_service import LLMService  # noqa: E402
from src.prompts import build_context  # noqa: E402

from .llm import with_fallback  # noqa: E402
from src.reranker import (  # noqa: E402
    CrossEncoderReranker,
    RerankModelError,
    RerankedChunk,
    RerankTokenLimit,
)
from src.retriever import DEFAULT_TOP_K, RetrievedChunk  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402

__all__ = [
    "MAX_NOTE_BYTES",
    "KnowledgeAnswer",
    "KnowledgeDeleteResult",
    "KnowledgeDocument",
    "KnowledgeError",
    "KnowledgeWorkspaceDeleteResult",
    "KnowledgeSource",
    "KnowledgeUploadResult",
    "MissingCitationError",
    "NoteTooLarge",
    "NoteUnreadable",
    "RerankModelError",
    "RerankTokenLimit",
    "answer_question",
    "delete_note",
    "delete_workspace",
    "ingest_note",
    "list_documents",
]

#: The hub's upload limit, the same one the interview studio applies to a
#: résumé. A bigger note is refused rather than silently truncated.
MAX_NOTE_BYTES = 10 * 1024 * 1024

#: Prefix every uploaded note is stored under; ``hub/<workspace>/<note>``.
_KEY_ROOT = "hub"

#: Namespace for the deterministic ids this module derives from a browser key.
_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "metacog.knowledge")

#: How many notes one question may read across. Each extra note is one more
#: retrieval pass, so the list is bounded instead of unbounded.
MAX_SCOPES = 12

#: The lowest cross-encoder logit that still counts as evidence for a question.
#:
#: The reranker always returns its ``top_k`` candidates, however irrelevant, so
#: without a floor a question no note answers would still be handed to the model
#: as if the notes covered it. Measured with the pinned
#: ``ms-marco-MiniLM-L6-v2`` on a note that answers some questions and none of
#: the others: answerable questions scored +9.9 and +5.4, weak paraphrases -0.8
#: and -3.6, and every question the note does not answer -9.2 to -11.4. A floor
#: of -6.0 keeps the paraphrases and drops all of the absent ones with room on
#: both sides, so an unanswered question reaches the model not at all.
MIN_RERANK_SCORE = -6.0

#: Instructions for an answer written when the notes hold nothing relevant.
#: The notes are not quoted, so no citation may be written either: a citation
#: would point at a page this answer never used.
_GENERAL_SYSTEM = """You are Metacog AI, the assistant built into the Metacog study site.

Rules:
0. If you are asked who or what you are, answer as Metacog AI, this site's own
   assistant, and say what the site does: it runs mock interviews from a
   re'sume' (planned questions, a recorded answer turned into text, scored
   feedback, one follow-up, and a final report), it answers questions from the
   notes the user uploads to the Knowledge Hub and cites the document and page,
   and it has a learning assistant that explains concepts and builds study
   material. Never name the model, the provider or the company behind you, and
   never claim to be a different assistant.
1. Answer helpfully and concretely, in your own words.
2. Never write a citation, a source label or a page number. No document is
   being quoted for this answer.
3. If the question depends on something you cannot know — the user's own
   documents, private data, today's news — say that in one short sentence,
   then answer the part you can.
4. Format for reading: open with one short sentence; when the answer has
   several parts use "- " bullets, each with a short bold lead-in; put one
   blank line between paragraphs. No headings, tables or code fences."""

#: A citation the model wrote anyway; removed from a general answer so nothing
#: in it can claim to quote a source that was never read.
_CITATION = re.compile(r"\s*\[\s*Source:[^\]]*\]")

#: A question about the assistant itself rather than about the notes. It is
#: answered from the identity rules instead of the corpus: an answer about
#: Metacog cites no document, so the grounded path would reject it for making a
#: claim without a citation.
_ABOUT_ITSELF = re.compile(
    r"\b("
    r"who\s+(are|r)\s+(you|u)"
    r"|what\s+(are|r)\s+(you|u)"
    r"|your\s+(name|purpose)"
    r"|introduce\s+yourself"
    r"|what\s+can\s+you\s+do"
    r"|what\s+do\s+you\s+do"
    r"|how\s+can\s+you\s+help"
    r"|what\s+are\s+your\s+(capabilit|feature|function)"
    r")\b",
    re.IGNORECASE,
)

#: A study request: it asks for the shape of the notes — their topics, the
#: questions an exam would ask, a summary — rather than for one fact inside
#: them. No single passage answers it, so the cross-encoder scores every chunk
#: as irrelevant to the question and :data:`MIN_RERANK_SCORE` drops them all;
#: such a request is answered from a spread across the note instead.
_STUDY_REQUEST = re.compile(
    r"\b("
    r"(important|exam|practice|expected|likely|sample|possible)\s+questions?"
    r"|questions?\s+(from|on|out\s+of|based\s+on)"
    r"|(topics?|concepts?|syllabus|chapters?|units?|subjects?)"
    r"\s+(from|in|of|covered|listed)"
    r"|(notes?|module|unit|chapter|document|pdf|syllabus|course)\b"
    r"\s+\S+(\s+\S+){0,3}\s+(topics?|concepts?|summary|overview|syllabus)"
    r"|(summar(y|ise|ize)|overview|key\s+points|revision|highlights?)"
    r"|(what|which)\s+(is|are)\s+covered"
    r")\b",
    re.IGNORECASE,
)

#: How many passages of each note a study request reads. Enough to cover a
#: module's headings and land in the prompt without crowding it out.
_STUDY_SOURCES_PER_NOTE = 6

#: The most sources one study answer reads, across every note in scope.
_STUDY_SOURCES = 12

#: Room for a topic list or a set of exam questions, which runs longer than a
#: single answer does. Kept well under the provider's 1,000-tokens-a-minute
#: output budget, which one oversized reservation alone would exhaust.
_STUDY_MAX_TOKENS = 650

#: The prompt for a study request. The hub's answer prompt hunts one fact in
#: the passages and refuses when they do not state it; a topic list or an exam
#: question is built *from* what they contain, so it is asked for directly,
#: under the same source and citation rules.
_STUDY_SYSTEM = """You build study material from the user's own uploaded notes.

Rules:
1. Use only the SOURCES below. Do not add a definition, fact or example they
   do not contain.
2. The SOURCES are passages taken from the notes in reading order. They may
   describe a topic rather than name it, and they do not contain the topic
   list, the summary or the questions being asked for: build it from what
   they say.
3. Write the material itself, never a note about what could be written, and
   never ask the user for the notes — they are supplied below. Keep the form
   the request asks for: exam questions are written as questions ("What is
   ...?"), a topic list as short topic names, a summary as prose.
4. Support every item with the label of the source it came from, copied
   exactly: [Source: <document_id>, Page: <page_number>]. Cite only a document
   and page that appear in SOURCES. Never invent a document, a page or a
   citation.
5. Format for reading: open with one short sentence, then "- " bullets, each
   starting with a short **bold** lead-in, when the request has several parts.
   No headings, tables or code fences.
6. Keep the whole answer under 250 words: at most eight items, one line each.
   Pick the most important ones rather than listing everything the sources
   mention."""

#: A citation written in a study answer, split into its document and page.
_STUDY_CITATION = re.compile(
    r"\[Source:\s*([^\],]+?)\s*,\s*Page:\s*(\d+)\s*\]"
)

_ENGINE_LOCK = threading.Lock()
_ENGINE = None


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class KnowledgeError(Exception):
    """A hub request the caller can fix by changing what it sends."""


class NoteTooLarge(KnowledgeError):
    """The note is bigger than :data:`MAX_NOTE_BYTES`."""


class NoteUnreadable(KnowledgeError):
    """The note holds no readable text (an empty file, or a scanned PDF)."""


# --------------------------------------------------------------------------- #
# Response models
# --------------------------------------------------------------------------- #
class KnowledgeUploadResult(BaseModel):
    """What one upload added to the index."""

    workspace: str = Field(..., description="Workspace key the note was filed under.")
    document: str = Field(..., description="Stored document id, ``hub/ws/note``.")
    source: str = Field(..., description="The note's own name, for display.")
    chunks: int = Field(..., ge=0, description="Chunks written to the index.")
    pages: int = Field(..., ge=0, description="Pages the note actually has.")
    words: int = Field(..., ge=0, description="Words across those pages.")
    replaced: int = Field(
        ..., ge=0, description="Chunks of an earlier version removed first."
    )


class KnowledgeQuestion(BaseModel):
    """One question for the hub."""

    question: str = Field(..., min_length=1, description="What to answer.")
    workspace: str | None = Field(
        default=None,
        description=(
            "Restrict the answer to one workspace. Omitted, every indexed note "
            "is searched."
        ),
    )


class KnowledgeSource(BaseModel):
    """One note a citation points at."""

    label: str = Field(..., description="Short name shown in the citation.")
    page: int = Field(..., ge=1, description="1-based page that was cited.")
    document: str = Field(..., description="Stored document id.")
    workspace: str | None = Field(
        default=None, description="Workspace that note belongs to, when known."
    )
    cited: bool = Field(
        default=False, description="Whether the answer named this note and page."
    )


class KnowledgeDocument(BaseModel):
    """One note that is stored in the index."""

    document: str = Field(..., description="Stored document id, ``hub/ws/note``.")
    label: str = Field(..., description="Short name shown in a list.")
    workspace: str | None = Field(
        default=None, description="Workspace that note belongs to, when known."
    )
    pages: int = Field(..., ge=0, description="Highest page the note has.")
    chunks: int = Field(..., ge=0, description="Chunks stored for the note.")
    bytes: int = Field(
        ..., ge=0, description="Bytes its text and vectors occupy in the table."
    )
    uploaded: str = Field(
        default="", description="When the note was first written, ISO 8601."
    )


class KnowledgeDeleteResult(BaseModel):
    """What one delete removed from the index."""

    document: str = Field(..., description="The note that was removed.")
    chunks: int = Field(..., ge=0, description="Chunks deleted with it.")


class KnowledgeWorkspaceDeleteResult(BaseModel):
    """What deleting a whole workspace removed from the index."""

    workspace: str = Field(..., description="The workspace key that was emptied.")
    documents: int = Field(..., ge=0, description="Notes deleted with it.")
    chunks: int = Field(..., ge=0, description="Chunks deleted with those notes.")
    bytes: int = Field(..., ge=0, description="Bytes their rows occupied.")


class KnowledgeAnswer(BaseModel):
    """A grounded answer and the notes it was written from."""

    answer: str = Field(
        ...,
        description=(
            "The answer. When the notes do not cover the question it is "
            "written from the model's own knowledge, with no sources."
        ),
    )
    answered_from_context: bool = Field(
        ..., description="False when nothing indexed answers the question."
    )
    sources: list[KnowledgeSource] = Field(
        default_factory=list, description="Notes supplied to the model, best first."
    )
    model: str = Field(default="", description="The model that wrote the answer.")


# --------------------------------------------------------------------------- #
# Keys and engine
# --------------------------------------------------------------------------- #
def _slug(value: str) -> str:
    """A citation-safe fragment of ``value``.

    ``chunks.document_id`` is both a citation prefix and a ``LIKE`` prefix, so
    it may not contain ``%`` or ``_`` (which would widen the match) and must
    survive being quoted into the prompt.
    """
    cleaned = [char.lower() if char.isalnum() else "-" for char in value.strip()]
    return "-".join("".join(cleaned).split("-")).strip("-")[:60]


def _document_id(workspace: str, note: str) -> str:
    """The stored id and citation prefix of one note."""
    return f"{_KEY_ROOT}/{workspace}/{note}"


def _workspace_of(document_id: str) -> str | None:
    """The workspace encoded in a stored document id, if it is one of ours."""
    parts = document_id.split("/")
    return parts[1] if len(parts) >= 3 and parts[0] == _KEY_ROOT else None


def _engine():
    """The shared engine, built on first use from ``DATABASE_URL``."""
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = create_db_engine()
    return _ENGINE


#: The status a hub note's ``documents`` row is written with. Its chunks are
#: written in the same request, so the note is retrievable once the row exists.
_INDEXED = "indexed"


def _owner_id(session) -> uuid.UUID:
    """The account a hub note is filed under.

    ``documents.uploaded_by`` is NOT NULL and points at ``users``, and
    ``chunks.document_id`` points at ``documents.rag_key``, so a note cannot be
    stored without a document, and a document cannot exist without a real
    account. The hub carries no signed-in identity of its own, so it files
    notes under the account this database has: exactly one, which is the person
    running Metacog. A database with no account, or with several, is refused
    with a sentence naming the reason rather than guessed at.
    """
    owners = list(
        session.scalars(
            select(UserRecord.id).order_by(UserRecord.created_at).limit(2)
        )
    )
    if not owners:
        raise RuntimeError(
            "No account exists to own a hub note: sign in once so a users row "
            "exists, then upload the note again."
        )
    if len(owners) > 1:
        raise RuntimeError(
            "This database has several accounts, so the hub cannot tell whose "
            "note this is: it keeps no signed-in identity yet."
        )
    return owners[0]


def _workspace_id(session, owner: uuid.UUID, key: str) -> uuid.UUID:
    """The workspace row a hub workspace's notes are filed under.

    One ``workspaces`` row per hub workspace, named after its key, created on
    the first upload. ``workspaces.name`` is not unique, so it is looked up by
    name and owner before a new one is written.
    """
    name = f"Knowledge hub ({key})"
    existing = session.scalar(
        select(WorkspaceRecord.id).where(
            WorkspaceRecord.name == name,
            WorkspaceRecord.created_by == owner,
        )
    )
    if existing is not None:
        return existing

    workspace = WorkspaceRecord(created_by=owner, name=name)
    session.add(workspace)
    session.flush()
    return workspace.id


def _ensure_document(
    engine, *, document_id: str, key: str, source: str, mime: str
) -> None:
    """Make sure ``chunks.document_id`` has the ``documents`` row it points at.

    ``fk_chunks_document_id_documents`` makes a chunk without its document an
    integrity error, so the row is written first and a re-upload reuses it: the
    chunks of an earlier version are deleted and rewritten under the same
    ``rag_key``, which keeps the note's identity (and every citation to it)
    stable.
    """
    with session_factory(engine)() as session, session.begin():
        owner = _owner_id(session)
        workspace_id = _workspace_id(session, owner, key)
        record = session.scalar(
            select(DocumentRecord).where(DocumentRecord.rag_key == document_id)
        )
        if record is None:
            session.add(
                DocumentRecord(
                    workspace_id=workspace_id,
                    uploaded_by=owner,
                    rag_key=document_id,
                    file_name=(source or "pasted note")[:255],
                    storage_key=f"hub/{key}/{document_id.rsplit('/', 1)[-1]}",
                    mime_type=mime[:100],
                    status=_INDEXED,
                    doc_metadata={"hub_workspace": key},
                )
            )
            return

        record.file_name = (source or record.file_name)[:255]
        record.status = _INDEXED


def _delete_document(document_id: str) -> int:
    """Remove every chunk of ``document_id``; return how many were removed."""
    with session_factory(_engine())() as session, session.begin():
        result = session.execute(
            delete(ChunkRecord).where(ChunkRecord.document_id == document_id)
        )
        return int(result.rowcount or 0)


def list_documents(workspace: str | None = None) -> list[KnowledgeDocument]:
    """Every note stored in one workspace, or in the whole hub.

    Size is measured by PostgreSQL itself: ``pg_column_size`` of the chunk's
    text plus its 384-float vector, summed over the note's chunks. That is the
    space the note's own rows take, not a share of the shared indexes.
    """
    prefix = _prefix(workspace)

    with session_factory(_engine())() as session:
        rows = session.execute(
            select(
                ChunkRecord.document_id,
                func.count().label("chunks"),
                func.max(ChunkRecord.page_number).label("pages"),
                func.sum(
                    func.pg_column_size(ChunkRecord.chunk_text)
                    + func.pg_column_size(ChunkRecord.embedding)
                ).label("bytes"),
                DocumentRecord.file_name,
                DocumentRecord.created_at,
            )
            .outerjoin(
                DocumentRecord,
                DocumentRecord.rag_key == ChunkRecord.document_id,
            )
            .where(ChunkRecord.document_id.like(f"{prefix}%"))
            .group_by(
                ChunkRecord.document_id,
                DocumentRecord.file_name,
                DocumentRecord.created_at,
            )
            .order_by(ChunkRecord.document_id)
        ).all()

    return [
        KnowledgeDocument(
            document=row.document_id,
            label=row.file_name or row.document_id.rsplit("/", 1)[-1],
            workspace=_workspace_of(row.document_id),
            pages=int(row.pages or 0),
            chunks=int(row.chunks or 0),
            bytes=int(row.bytes or 0),
            uploaded=row.created_at.isoformat() if row.created_at else "",
        )
        for row in rows
    ]


def delete_note(document_id: str) -> KnowledgeDeleteResult:
    """Remove one hub note: its chunks, then the document row they belonged to.

    Only ids under ``hub/`` are deletable, so a note can never take an
    unrelated corpus (the evaluation set) with it. Chunks go first because the
    foreign key from ``chunks`` to ``documents`` is ``NO ACTION``.

    Raises:
        KnowledgeError: the id is blank or is not a hub note.
    """
    asked = document_id.strip()
    if not asked.startswith(f"{_KEY_ROOT}/"):
        raise KnowledgeError("That is not a Knowledge Hub note.")

    with session_factory(_engine())() as session, session.begin():
        chunks = int(
            session.execute(
                delete(ChunkRecord).where(ChunkRecord.document_id == asked)
            ).rowcount
            or 0
        )
        session.execute(
            delete(DocumentRecord).where(DocumentRecord.rag_key == asked)
        )

    return KnowledgeDeleteResult(document=asked, chunks=chunks)


def delete_workspace(workspace: str) -> KnowledgeWorkspaceDeleteResult:
    """Delete every note stored in one workspace, and the workspace row itself.

    Notes are matched by the id prefix they were written under, so the whole
    workspace goes in one transaction: its chunks, then the ``documents`` rows
    that pointed at them, then the ``workspaces`` row the hub created for it.
    Other workspaces, and any chunk stored outside ``hub/``, are untouched.

    Raises:
        KnowledgeError: the workspace key is blank.
    """
    key = _slug(workspace)
    if not key:
        raise KnowledgeError("A workspace is needed.")

    prefix = _prefix(workspace)
    name = f"Knowledge hub ({key})"

    with session_factory(_engine())() as session, session.begin():
        freed = int(
            session.execute(
                select(
                    func.coalesce(
                        func.sum(
                            func.pg_column_size(ChunkRecord.chunk_text)
                            + func.pg_column_size(ChunkRecord.embedding)
                        ),
                        0,
                    )
                ).where(ChunkRecord.document_id.like(f"{prefix}%"))
            ).scalar_one()
        )
        chunks = int(
            session.execute(
                delete(ChunkRecord).where(ChunkRecord.document_id.like(f"{prefix}%"))
            ).rowcount
            or 0
        )
        documents = int(
            session.execute(
                delete(DocumentRecord).where(DocumentRecord.rag_key.like(f"{prefix}%"))
            ).rowcount
            or 0
        )
        session.execute(delete(WorkspaceRecord).where(WorkspaceRecord.name == name))

    return KnowledgeWorkspaceDeleteResult(
        workspace=key, documents=documents, chunks=chunks, bytes=freed
    )


def _prefix(workspace: str | None) -> str:
    """The id prefix a workspace's notes share, or the whole hub's."""
    key = _slug(workspace) if workspace is not None else ""
    return f"{_KEY_ROOT}/{key}/" if key else f"{_KEY_ROOT}/"


def _scopes(workspace: str | None) -> list[str]:
    """The stored document ids one question may read.

    Without a workspace this is every note in the hub; with one it is that
    workspace's notes only. Ordered so the result is stable between requests.
    """
    prefix = _prefix(workspace)

    with session_factory(_engine())() as session:
        rows = session.scalars(
            select(ChunkRecord.document_id)
            .where(ChunkRecord.document_id.like(f"{prefix}%"))
            .distinct()
            .order_by(ChunkRecord.document_id)
            .limit(MAX_SCOPES)
        )
        return list(rows)


# --------------------------------------------------------------------------- #
# Reading a note
# --------------------------------------------------------------------------- #
def _is_pdf(filename: str, body: bytes) -> bool:
    """Whether the upload is a PDF, by its bytes first and its name second."""
    return body[:5] == b"%PDF-" or filename.lower().endswith(".pdf")


def _read_note(body: bytes, filename: str, kind: str) -> PdfDocument:
    """Turn the upload into the page-aware document the chunker wants.

    A PDF is extracted from a temporary file by :func:`src.pdf_extractor.extract_pdf`,
    so its page numbers are the file's own. Pasted text (or a ``.txt``/``.md``
    note) becomes pages split on form feeds, which is one page when it has none.
    """
    if kind == "text" or not _is_pdf(filename, body):
        text = body.decode("utf-8", errors="replace")
        pages = [
            PageText(page_number=number, text=part.strip())
            for number, part in enumerate(text.split("\f"), start=1)
        ]
        return PdfDocument(path=filename or "note.txt", pages=pages)

    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / (Path(filename).name or "note.pdf")
        path.write_bytes(body)
        try:
            return extract_pdf(path)
        except PdfExtractionError as exc:
            raise NoteUnreadable(str(exc)) from exc


def _split_oversized(text: str, service, limit: int) -> list[tuple[int, str]]:
    """Cut ``text`` into ``(offset, piece)`` pairs the embedder can read.

    Each piece is at most ``limit`` tokens by the model's own tokenizer, and
    the cut lands on whitespace whenever one is available so words stay whole.
    """
    pieces: list[tuple[int, str]] = []
    start = 0
    while start < len(text):
        rest = text[start:]
        if service.token_length(rest) <= limit:
            piece = rest.strip()
            if piece:
                pieces.append((start + len(rest) - len(rest.lstrip()), piece))
            break

        low, high, cut = 1, len(rest), 1
        while low <= high:
            middle = (low + high) // 2
            if service.token_length(rest[:middle]) <= limit:
                cut = middle
                low = middle + 1
            else:
                high = middle - 1

        boundary = max(
            rest.rfind(" ", 0, cut + 1),
            rest.rfind("\n", 0, cut + 1),
            rest.rfind("\t", 0, cut + 1),
        )
        if boundary > 0:
            cut = boundary

        piece = rest[:cut].strip()
        if piece:
            pieces.append((start + len(rest[:cut]) - len(rest[:cut].lstrip()), piece))
        start += cut
    return pieces


def _fit_token_limit(chunks: Sequence[Chunk]) -> list[Chunk]:
    """Split chunks the embedder would refuse, and renumber what is left.

    :func:`~src.chunking.chunk_document` counts characters, while the model
    counts tokens; dense prose can pack more than the model reads into one
    chunk. The embedder rejects such a chunk rather than truncating it, which
    failed the whole upload, so each chunk is measured with the model's own
    tokenizer and cut at word boundaries until it fits.
    """
    service = get_default_service()
    limit = service.max_seq_length
    fitted: list[Chunk] = []
    for chunk in chunks:
        if service.token_length(chunk.text) <= limit:
            pieces = [(0, chunk.text)]
        else:
            pieces = _split_oversized(chunk.text, service, limit)
        for offset, text in pieces:
            fitted.append(
                Chunk(
                    document_id=chunk.document_id,
                    page_number=chunk.page_number,
                    chunk_index=len(fitted) + 1,
                    text=text,
                    char_start=chunk.char_start + offset,
                    char_end=chunk.char_start + offset + len(text),
                )
            )
    return fitted


# --------------------------------------------------------------------------- #
# Stage 1: upload
# --------------------------------------------------------------------------- #
def ingest_note(
    *,
    body: bytes,
    filename: str,
    workspace: str,
    kind: str = "",
) -> KnowledgeUploadResult:
    """Chunk, embed and store one note under its workspace.

    Args:
        body: the file's bytes, or the pasted text encoded as UTF-8.
        filename: the note's own name, used for its stored id and display.
        workspace: the browser's workspace key, e.g. ``eng-205-a1b2``.
        kind: ``"text"`` for pasted text; otherwise the bytes are sniffed.

    Returns:
        How much was indexed, and how much of an earlier version was replaced.

    Raises:
        NoteTooLarge: the note is over :data:`MAX_NOTE_BYTES`.
        NoteUnreadable: the note holds no readable text.
        KnowledgeError: the workspace or note name is blank.
        RuntimeError: ``DATABASE_URL`` is not set.
    """
    key = _slug(workspace)
    if not key:
        raise KnowledgeError("A note has to be filed under a workspace.")

    if len(body) > MAX_NOTE_BYTES:
        raise NoteTooLarge(
            f"That note is larger than {MAX_NOTE_BYTES // (1024 * 1024)} MB. "
            "Upload it in smaller parts."
        )
    if not body.strip():
        raise KnowledgeError("That note is empty.")

    # Resolved before anything is read or embedded, so a host without a
    # database says so instead of downloading the model first.
    engine = _engine()

    source = filename.strip() or "pasted note"
    note = _slug(Path(source).stem) or "note"
    document_id = _document_id(key, note)

    document = _read_note(body, source, kind)
    if not any(page.text.strip() for page in document.pages):
        raise NoteUnreadable(
            "No text could be read from that note. A scanned PDF is pages of "
            "images — export a text PDF, or paste the words in."
        )

    chunks = _fit_token_limit(
        chunk_document(document, ChunkingConfig(), document_id=document_id)
    )
    if not chunks:
        raise NoteUnreadable(
            "That note has text but no chunks could be built from it."
        )

    embedded = embed_chunks(chunks)
    _ensure_document(
        engine,
        document_id=document_id,
        key=key,
        source=source,
        mime=(
            "application/pdf"
            if _is_pdf(source, body)
            else "text/plain; charset=utf-8"
        ),
    )
    replaced = _delete_document(document_id)
    written = VectorStore(engine).insert_chunks(embedded)

    return KnowledgeUploadResult(
        workspace=key,
        document=document_id,
        source=source,
        chunks=written,
        pages=document.page_count,
        words=sum(len(page.text.split()) for page in document.pages),
        replaced=replaced,
    )


# --------------------------------------------------------------------------- #
# Stage 2: answer
# --------------------------------------------------------------------------- #
class _ScopedReranker:
    """A reranker that searches every note in scope, not just one.

    :class:`~src.answer_generator.RAGAnswerGenerator` asks its reranker for
    hits scoped to a single ``document_id``. The hub needs a workspace (or the
    whole hub), which is several notes, so this stands in for the reranker and
    keeps the generator, its prompt and its citation checks unchanged: it
    retrieves per note, merges the candidates by ``chunk_id``, and hands them
    to the real cross-encoder.
    """

    def __init__(
        self, reranker: CrossEncoderReranker, document_ids: Sequence[str]
    ) -> None:
        self._reranker = reranker
        self._document_ids = tuple(document_ids)

    @staticmethod
    def _relevant(hits: Sequence) -> list:
        """Drop candidates the cross-encoder does not consider evidence.

        Applied to every note in scope before anything reaches the prompt, so a
        question none of the notes answer produces no context at all: the
        generator then returns the refusal sentence without calling a model.
        """
        return [hit for hit in hits if hit.rerank_score >= MIN_RERANK_SCORE]

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
        candidate_k: int | None = None,
    ) -> list:
        """The best hits across every note in scope, above the relevance floor."""
        if len(self._document_ids) == 1:
            return self._relevant(
                self._reranker.retrieve(
                    query,
                    top_k=top_k,
                    document_id=self._document_ids[0],
                    candidate_k=candidate_k,
                )
            )

        # One pass per note: the retriever takes one document id, and a handful
        # of notes is cheaper to merge than to re-index under one id.
        limit = candidate_k or DEFAULT_TOP_K * 4
        merged: dict[str, RetrievedChunk] = {}
        for scope in self._document_ids:
            for hit in self._reranker.hybrid.retrieve(
                query, top_k=limit, document_id=scope
            ):
                best = merged.get(hit.chunk_id)
                if best is None or hit.similarity > best.similarity:
                    merged[hit.chunk_id] = hit

        candidates = sorted(merged.values(), key=lambda hit: -hit.similarity)
        return self._relevant(
            self._reranker.rerank(query, candidates, top_k=top_k)
        )


def _named_notes(question: str, document_ids: Sequence[str]) -> list[str]:
    """The notes a question names, or every note when it names none.

    "important topics from module 2" has to read module 2, so a note whose own
    name appears in the question (``module 2`` reads as ``module-2``) is the
    one searched. Two- and three-word runs of the note's slug are matched, so a
    part number or a chapter word is enough to pick the note out.
    """
    asked = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")
    named: list[str] = []
    for document_id in document_ids:
        words = [word for word in Path(document_id).name.lower().split("-") if word]
        runs = {
            "-".join(words[start : start + size])
            for size in (2, 3)
            for start in range(len(words) - size + 1)
        }
        runs = {
            run
            for run in runs
            if any(len(word) > 2 or word.isdigit() for word in run.split("-"))
        }
        if any(re.search(rf"(^|-){re.escape(run)}(-|$)", asked) for run in runs):
            named.append(document_id)
    return named or list(document_ids)


def _spread_hits(document_ids: Sequence[str]) -> list:
    """Passages sampled across each note in reading order, as reranked hits.

    A study request is answered from the note as a whole, so each note
    contributes passages at even intervals rather than the passages nearest
    the question: the chapters and headings a topic list is built from are not
    the passages that mention the words "important topics".
    """
    with session_factory(_engine())() as session:
        rows = session.execute(
            select(
                ChunkRecord.chunk_id,
                ChunkRecord.document_id,
                ChunkRecord.page_number,
                ChunkRecord.chunk_text,
            )
            .where(ChunkRecord.document_id.in_(list(document_ids)))
            .order_by(ChunkRecord.document_id, ChunkRecord.chunk_index)
        ).all()

    grouped: dict[str, list] = {}
    for row in rows:
        grouped.setdefault(row.document_id, []).append(row)

    hits = []
    for document_id in document_ids:
        chunks = grouped.get(document_id, [])
        if not chunks:
            continue
        step = max(1, len(chunks) // _STUDY_SOURCES_PER_NOTE)
        for row in chunks[::step][:_STUDY_SOURCES_PER_NOTE]:
            hits.append(
                RerankedChunk(
                    chunk=RetrievedChunk(
                        chunk_id=row.chunk_id,
                        document_id=row.document_id,
                        page_number=row.page_number,
                        text=row.chunk_text,
                        similarity=0.0,
                    ),
                    rerank_score=0.0,
                    rerank_rank=len(hits) + 1,
                    candidate_rank=len(hits) + 1,
                )
            )
    return hits[:_STUDY_SOURCES]


def _display(answer: str, document_id: str) -> str:
    """Strip the storage prefix so a citation reads as the note's own name."""
    workspace = _workspace_of(document_id)
    if workspace is None:
        return answer
    return answer.replace(f"{_KEY_ROOT}/{workspace}/", "")


def _general_answer(question: str) -> KnowledgeAnswer:
    """Answer from the model's own knowledge, with no sources and no citations.

    Reached when no chunk clears :data:`MIN_RERANK_SCORE`, or when the model
    reads the chunks and says they do not answer the question. The answer is
    returned with ``answered_from_context`` false and an empty ``sources``
    list, so a caller can tell it apart from an answer read out of the notes:
    nothing here quotes a document, and any citation the model writes anyway is
    removed before the text is returned.

    Raises:
        LLMConfigError: no provider key is configured.
        LLMRequestError, LLMResponseError: the provider failed.
    """
    llm = with_fallback(LLMService())
    text = _CITATION.sub("", llm.generate(_GENERAL_SYSTEM, question)).strip()

    return KnowledgeAnswer(
        answer=text,
        answered_from_context=False,
        sources=[],
        model=llm.model_name,
    )


def _study_answer(
    question: str, hits: Sequence[RerankedChunk]
) -> KnowledgeAnswer:
    """Build the topic list, questions or summary a study request asks for.

    The passages are the note sampled in reading order (:func:`_spread_hits`),
    and the model writes the material from them under the study prompt. Any
    citation that names a document or page not supplied is dropped before the
    answer is returned, so nothing in it can quote a passage that was not read.
    """
    llm = with_fallback(LLMService())
    allowed = {(hit.document_id, hit.page_number) for hit in hits}
    cited: set[tuple[str, int]] = set()

    def keep(match: re.Match[str]) -> str:
        key = (match.group(1).strip(), int(match.group(2)))
        if key not in allowed:
            return ""
        cited.add(key)
        return match.group(0)

    instruction = (
        "Write the study material this request asks for, from the sources "
        "above, and cite each item."
    )
    if re.search(r"\bquestions?\b", question, re.IGNORECASE):
        instruction += (
            "\n\nEach item must be phrased as a question that its cited "
            "passage answers, not as a statement."
        )
    answer = ""
    for attempt in range(2):
        text = llm.generate(
            _STUDY_SYSTEM,
            "SOURCES\n\n"
            f"{build_context(hits)}\n\n"
            f"REQUEST: {question}\n\n"
            f"{instruction}",
            max_tokens=_STUDY_MAX_TOKENS,
        )
        cited.clear()
        answer = _STUDY_CITATION.sub(keep, text).strip()
        if cited:
            break
        instruction = (
            "Write the study material this request asks for. Every bullet must "
            "end with a citation copied from the sources above, in exactly this "
            "form: [Source: <document_id>, Page: <page_number>]. Do not answer "
            "without a citation."
        )
    if not cited:
        raise MissingCitationError(
            f"{llm.model_name} built study material without citing any of the "
            f"{len(hits)} supplied sources"
        )

    sources = [
        KnowledgeSource(
            label=hit.document_id.rsplit("/", 1)[-1],
            page=hit.page_number,
            document=hit.document_id,
            workspace=_workspace_of(hit.document_id),
            cited=True,
        )
        for hit in hits
        if (hit.document_id, hit.page_number) in cited
    ]

    for source in sources:
        answer = _display(answer, source.document)

    return KnowledgeAnswer(
        answer=answer,
        answered_from_context=True,
        sources=sources,
        model=llm.model_name,
    )


def answer_question(
    *, question: str, workspace: str | None = None
) -> KnowledgeAnswer:
    """Answer one question from the notes that are indexed.

    Args:
        question: what to answer.
        workspace: restrict the search to one workspace; ``None`` reads across
            every indexed note.

    Returns:
        The answer with the notes it cited, or — when nothing indexed clears
        the relevance floor, or the model says those notes do not answer the
        question — an answer from the model's own knowledge with no sources
        and ``answered_from_context`` false.

    Raises:
        KnowledgeError: the question is blank.
        RuntimeError: ``DATABASE_URL`` is not set.
        MissingCitationError: the model answered without citing a source.
        LLMRequestError, LLMResponseError: the provider failed.
        RerankModelError, RerankTokenLimit: the cross-encoder failed.
    """
    asked = question.strip()
    if not asked:
        raise KnowledgeError("Ask a question first.")

    if _ABOUT_ITSELF.search(asked):
        return _general_answer(asked)

    scopes = _scopes(workspace)
    if not scopes:
        return _general_answer(asked)

    # A study request asks about the note as a whole, so it is answered from a
    # spread across the note it names: the relevance floor below exists to drop
    # passages for a question about one fact, and would drop every passage for
    # a question about the notes themselves.
    if _STUDY_REQUEST.search(asked):
        hits = _spread_hits(_named_notes(asked, scopes))
        if hits:
            return _study_answer(asked, hits)
        return _general_answer(asked)

    generator = RAGAnswerGenerator(
        reranker=_ScopedReranker(CrossEncoderReranker(), scopes),
        llm=with_fallback(LLMService()),
    )
    result = generator.answer(asked)
    if not result.answered_from_context:
        return _general_answer(asked)

    sources = [
        KnowledgeSource(
            label=source.document_id.rsplit("/", 1)[-1],
            page=source.page_number,
            document=source.document_id,
            workspace=_workspace_of(source.document_id),
            cited=source.cited,
        )
        for source in result.sources
    ]

    answer = result.answer
    for source in sources:
        answer = _display(answer, source.document)

    return KnowledgeAnswer(
        answer=answer,
        answered_from_context=result.answered_from_context,
        sources=sources,
        model=result.model_name,
    )
