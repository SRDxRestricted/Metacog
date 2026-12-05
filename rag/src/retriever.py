"""Semantic retrieval — stage 5 of the Metacog RAG pipeline.

Turns a natural-language question into the ``k`` stored chunks whose MiniLM
vectors point most nearly in the same direction as the question's own vector.
It retrieves text and scores; keyword search, hybrid fusion, reranking and
answer generation belong to later stages.

The whole stage is one round trip::

    "how do neural nets learn?"
              │  EmbeddingService.embed_query  (the same model as ingestion)
              ▼
        384-dim query vector
              │
              ▼
    SELECT chunk_id, document_id, page_number, chunk_text,
           1 - (embedding <=> $1) AS similarity
    FROM chunks
    WHERE document_id = $2              -- only with document_id filtering
    ORDER BY embedding <=> $1           -- served by the HNSW cosine index
    LIMIT $3
              │
              ▼
    [RetrievedChunk(chunk_id, document_id, page_number, text, similarity), ...]

Design notes
------------
* **The query is embedded by the existing service.** The retriever takes any
  object with ``embed_query(text)`` (in practice
  :class:`~src.embedding_service.EmbeddingService`, whose model cache is
  module-level), so the query vector is produced by the exact model and
  normalisation used at ingestion. No second ``SentenceTransformer`` is
  loaded and no embedding logic is repeated here; a fake embedder can be
  injected in tests.
* **``<=>`` is cosine *distance*, smallest first.** pgvector's ``<=>`` returns
  ``1 - cosine_similarity``, in ``[0, 2]``: 0 for identical directions, 1 for
  perpendicular, 2 for opposite. So the query orders by the distance
  ascending and the reported ``similarity`` is ``1 - distance``, in
  ``[-1, 1]``. Because ingestion stores unit-length vectors, this is the same
  ranking as the dot product, but it stays correct for any stored norm.
* **The ``ORDER BY`` is what makes the HNSW index usable.** PostgreSQL can
  satisfy ``ORDER BY embedding <=> $1 LIMIT k`` from
  ``ix_chunks_embedding_hnsw`` (built with ``vector_cosine_ops`` in stage 4)
  without scanning or sorting the table, and then stop after ``k`` rows. The
  distance expression is therefore written once and used verbatim in both the
  ``SELECT`` and the ``ORDER BY`` so the planner sees the index's operator
  form.
* **One statement, bound parameters.** The query vector, ``LIMIT`` and the
  optional document id are bind parameters, never interpolated into SQL, so
  the statement is safe (the query text cannot alter the SQL), plan-cacheable
  and costs a single round trip. The vector is bound once and reused by the
  ``ORDER BY``.
* **``top_k`` is applied by the database.** ``LIMIT`` is pushed into the
  query, so PostgreSQL returns ``k`` rows instead of the whole table being
  filtered in Python. ``top_k`` is capped at :data:`MAX_TOP_K` so a typo
  cannot ask for a full-table result set.
* **The document scope is a ``WHERE`` clause.** Filtering by ``document_id``
  happens in SQL, before ``LIMIT``, which keeps the result set at ``k`` rows
  of the chosen document rather than ``k`` rows overall that are then
  discarded in Python. pgvector post-filters HNSW candidates by default
  (``hnsw.ef_search``, 40); for a large corpus where one document is a small
  fraction of the rows, raise ``ef_search`` or enable ``hnsw.iterative_scan``
  on the session if a filtered query returns fewer than ``k`` rows.
* **Only what callers need is selected.** The projection is the five
  requested fields — no ``embedding`` column is transferred, which keeps the
  response small (384 floats per row saved) and the row mapping trivial.
* **Ordering is total in practice, but ties are not broken.** Rows come back
  in ascending distance, i.e. descending relevance. Two chunks at exactly the
  same distance keep whatever order PostgreSQL returns them in; adding a
  secondary sort key would force a sort and defeat the index's ``LIMIT``
  pushdown, so it is deliberately left out.
* **Invalid input fails before the database is touched.** A blank query would
  embed into a meaningless vector and a non-positive ``top_k`` would make
  ``LIMIT`` ill-defined, so both raise instead. Validation runs in
  :meth:`Retriever.retrieve` before the embedder or the engine is used.

Example
-------
>>> from src.database import create_db_engine
>>> from src.retriever import Retriever
>>> from src.vector_store import VectorStore
>>> retriever = Retriever(VectorStore(create_db_engine()))
>>> for hit in retriever.retrieve("what is a corpus?", top_k=3):
...     print(f"{hit.similarity:.3f}", hit.document_id, hit.page_number, hit.text[:60])
0.612 handbook 4 A corpus is a collection of documents used as the ...
0.487 handbook 5 Corpora are usually tokenised and deduplicated ...
0.402 handbook 12 The retrieval index is built over the corpus ...
>>> retriever.retrieve("what is a corpus?", document_id="handbook", top_k=3)
[...only chunks from "handbook"...]
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from pydantic import BaseModel, Field
from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from src.database import ChunkRecord
from src.embedding_service import (
    EMBEDDING_DIMENSION,
    EmbeddingService,
    get_default_service,
)
from src.vector_store import VectorStore

__all__ = [
    "DEFAULT_TOP_K",
    "MAX_TOP_K",
    "QueryEmbedder",
    "RetrievedChunk",
    "Retriever",
]

#: Chunks returned when the caller does not ask for a specific count.
DEFAULT_TOP_K = 5

#: Upper bound on ``top_k``. A larger value is almost certainly a mistake and
#: would turn one question into a full-table result set.
MAX_TOP_K = 100


class QueryEmbedder(Protocol):
    """The one thing the retriever needs from an embedding service.

    :class:`~src.embedding_service.EmbeddingService` satisfies it; tests use a
    deterministic stand-in instead of loading the model.
    """

    def embed_query(self, query: str) -> Sequence[float]:
        """Return the embedding of ``query``."""
        ...


class RetrievedChunk(BaseModel):
    """One search hit: the chunk's citation metadata and its relevance.

    ``similarity`` is the score the result list was ordered by, in
    ``[-1, 1]``: cosine similarity for semantic retrieval (derived from
    pgvector's ``<=>`` distance as ``1 - distance``, not stored), a normalized
    text-search rank for keyword retrieval, and the reciprocal-rank-fusion
    score for hybrid retrieval. The three are only comparable *within* one
    list, never across methods.

    The last three fields are filled in by hybrid retrieval (stage 6) to keep
    the per-branch provenance; they stay ``None`` for a plain semantic result,
    which is why the stage-5 API is unchanged.
    """

    model_config = {"frozen": True}

    chunk_id: str = Field(..., description="Citation handle: document:page:index.")
    document_id: str = Field(..., description="Document the chunk came from.")
    page_number: int = Field(..., ge=1, description="1-based source page.")
    text: str = Field(..., description="The chunk's text.")
    similarity: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Score this result was ordered by, in [-1, 1]; higher is "
        "more relevant. Cosine similarity for semantic retrieval, a "
        "normalized text-search rank for keyword retrieval, and the "
        "reciprocal-rank-fusion score for hybrid retrieval.",
    )
    semantic_similarity: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Cosine similarity to the query when the chunk came back "
        "from semantic search; ``None`` for a keyword-only hit.",
    )
    semantic_rank: int | None = Field(
        default=None,
        ge=1,
        description="1-based position in the semantic result list, when the "
        "chunk was found by it.",
    )
    keyword_rank: int | None = Field(
        default=None,
        ge=1,
        description="1-based position in the keyword result list, when the "
        "chunk was found by it.",
    )


class Retriever:
    """Rank stored chunks against a natural-language query."""

    def __init__(
        self,
        store: VectorStore | None = None,
        embedder: QueryEmbedder | None = None,
        *,
        default_top_k: int = DEFAULT_TOP_K,
    ) -> None:
        """Wire the retriever to a vector store and an embedding service.

        Args:
            store: provides the database engine; defaults to
                :class:`~src.vector_store.VectorStore` on ``DATABASE_URL``.
            embedder: produces the query vector; defaults to the shared
                :func:`~src.embedding_service.get_default_service`.
            default_top_k: hits returned when ``top_k`` is not given.

        Raises:
            ValueError: ``default_top_k`` is outside ``1..MAX_TOP_K``.
        """
        self.default_top_k = self._resolve_top_k(default_top_k)
        self.store = store or VectorStore()
        self.embedder = embedder or get_default_service()

    # -- public API --------------------------------------------------------- #
    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return the ``top_k`` chunks most similar to ``query``.

        Args:
            query: natural-language question or phrase.
            top_k: how many hits to return (default:
                :attr:`default_top_k`, normally 5); ``1..MAX_TOP_K``.
            document_id: restrict the search to one document.

        Returns:
            Hits ordered by descending similarity — nearest first. Empty when
            the table (or the chosen document) has no chunks, or when nothing
            matches; that is not an error.

        Raises:
            TypeError: ``query``/``top_k``/``document_id`` has the wrong type.
            ValueError: the query or document id is blank, ``top_k`` is out of
                range, or the embedding is not 384-dimensional.
            TokenLimitExceeded: the query is longer than the model reads.
        """
        self._check_query(query)
        limit = self._resolve_top_k(top_k, default=self.default_top_k)
        scope = self._check_document_id(document_id)
        vector = self._embed(query)

        statement = self._build_search_statement(
            vector, top_k=limit, document_id=scope
        )
        with Session(self.store.engine) as session:
            rows = session.execute(statement).all()
        return [self._to_result(row) for row in rows]

    # -- validation --------------------------------------------------------- #
    @staticmethod
    def _check_query(query: str) -> None:
        """Reject a non-string or blank query before embedding it."""
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        if not query.strip():
            raise ValueError("query is blank; nothing to retrieve")

    @staticmethod
    def _resolve_top_k(
        top_k: int | None, *, default: int = DEFAULT_TOP_K, name: str = "top_k"
    ) -> int:
        """Validate ``top_k`` and apply ``default`` when it is ``None``.

        ``bool`` is rejected explicitly: ``True`` is an ``int`` in Python and
        would otherwise silently become ``LIMIT 1``. ``default``/``name`` let
        stage 6 reuse the same rules for its candidate count without
        re-deriving them; the two-argument call still means "default 5".
        """
        if top_k is None:
            return default
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError(f"{name} must be an int, got {type(top_k).__name__}")
        if top_k < 1:
            raise ValueError(f"{name} must be >= 1, got {top_k}")
        if top_k > MAX_TOP_K:
            raise ValueError(f"{name} must be <= {MAX_TOP_K}, got {top_k}")
        return top_k

    @staticmethod
    def _check_document_id(document_id: str | None) -> str | None:
        """Reject a blank document id; ``None`` means "all documents"."""
        if document_id is None:
            return None
        if not isinstance(document_id, str):
            raise TypeError(
                f"document_id must be a str or None, got "
                f"{type(document_id).__name__}"
            )
        if not document_id.strip():
            raise ValueError("document_id must be a non-empty string or None")
        return document_id

    # -- embedding ---------------------------------------------------------- #
    def _embed(self, query: str) -> list[float]:
        """Embed ``query`` with the shared service and check the width."""
        vector = [float(value) for value in self.embedder.embed_query(query)]
        if len(vector) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"query embedding has {len(vector)} dimensions, expected "
                f"{EMBEDDING_DIMENSION}"
            )
        return vector

    # -- SQL ---------------------------------------------------------------- #
    @staticmethod
    def _build_search_statement(
        query_vector: Sequence[float],
        *,
        top_k: int,
        document_id: str | None = None,
    ) -> Select:
        """The single SELECT behind :meth:`retrieve`.

        The vector, ``LIMIT`` and document filter are bind parameters. The
        distance expression is reused in the ``ORDER BY`` so PostgreSQL sees
        ``ORDER BY embedding <=> $1`` — the form the HNSW index serves.
        """
        distance = ChunkRecord.embedding.cosine_distance(list(query_vector))
        statement = select(
            ChunkRecord.chunk_id,
            ChunkRecord.document_id,
            ChunkRecord.page_number,
            ChunkRecord.chunk_text,
            distance.label("cosine_distance"),
        )
        if document_id is not None:
            statement = statement.where(ChunkRecord.document_id == document_id)
        return statement.order_by(distance).limit(top_k)

    @staticmethod
    def _to_result(row: Any) -> RetrievedChunk:
        """Map one result row, converting cosine distance to similarity."""
        return RetrievedChunk(
            chunk_id=row.chunk_id,
            document_id=row.document_id,
            page_number=row.page_number,
            text=row.chunk_text,
            similarity=_similarity(row.cosine_distance),
        )


def _similarity(distance: float) -> float:
    """Cosine similarity from ``<=>`` distance, clamped to ``[-1, 1]``.

    The clamp only absorbs float32 rounding at the ends (a self-match comes
    back as ``-1.19e-08`` on some builds), never real values.
    """
    return max(-1.0, min(1.0, 1.0 - float(distance)))
