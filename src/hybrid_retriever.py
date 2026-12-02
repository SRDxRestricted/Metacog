"""Hybrid retrieval — stage 6 of the Metacog RAG pipeline.

Answers a question with both searches the corpus supports and merges their
result lists by *rank*, not by score::

    "how do neural nets learn?"
               │
               ├── semantic ── Retriever.retrieve ──────────┐
               │      pgvector ``<=>`` + HNSW               │
               │      [chunk 7, chunk 2, chunk 19, ...]     │
               │                                            │
               └── keyword ─── KeywordRetriever.search ─────┤
                      tsvector ``@@`` + GIN                 │
                      [chunk 2, chunk 11, chunk 7, ...]     │
                                                            ▼
                          reciprocal rank fusion, k = 60
                          score(c) = Σ 1 / (60 + rank(c))
                                                            │
                                                            ▼
                          [RetrievedChunk, ...], best first

Design notes
------------
* **Two retrievers, two indexes, one ranking.** Each branch has its own
  strength: the vector branch finds paraphrases ("how do nets learn?" ≈
  "backpropagation"), the keyword branch finds rare exact tokens (error codes,
  names, acronyms) that a 384-dimensional MiniLM vector blurs. Neither is a
  superset of the other, so both run and the results are merged.
* **The semantic branch is the stage-5 :class:`~src.retriever.Retriever`,
  unchanged and delegated to.** Its ``<=>`` ordering, HNSW index use, embedding
  model, token-limit checking and validation therefore stay exactly as they
  were; nothing about the semantic API changed, and no second
  ``SentenceTransformer`` is loaded.
* **Keyword search is PostgreSQL native.** ``chunk_text`` is exposed as the
  generated ``tsvector`` column ``search_vector`` (migration ``0002``), queried
  with ``websearch_to_tsquery`` and ``@@``, ranked with ``ts_rank_cd`` and
  served by a GIN index. No BM25 index is built in Python and no additional
  infrastructure is introduced.
* **``websearch_to_tsquery`` is the parser.** Unlike ``to_tsquery`` it accepts
  arbitrary user input — quoted phrases, ``or``, ``-excluded`` — and never
  raises a syntax error, which matters because the input is a question typed by
  a person. Its words are stemmed by the ``english`` dictionary, so
  "networks" matches "network". Terms it is given without an operator are
  **ANDed**, as in web search: a chunk must contain all of the question's
  content words, and ``or`` between words broadens the match. That strictness
  is why the semantic branch exists alongside this one, and a keyword list that
  comes back empty simply contributes nothing to the fusion.
* **Scores are never compared across methods.** Cosine similarity lives in
  ``[-1, 1]``, ``ts_rank_cd`` is an unbounded cover-density rank; adding or
  averaging them would let one method's scale dominate the other. RRF uses only
  positions: a chunk at rank ``r`` in a list contributes ``1 / (k + r)``, so
  each method votes for *order*, and a chunk found by both outranks a chunk
  found by only one — which is the behaviour the fusion is for.
* **``k`` (default 60) softens the vote.** It comes from the RRF paper: a small
  ``k`` makes the top of each list dominate, a large ``k`` flattens the
  differences. ``k`` must be positive (``1`` is allowed, ``0`` would divide by
  ``rank`` in a way that makes rank 1 infinitely important).
* **Candidates are wider than the answer.** ``candidate_k`` (default 20) rows
  are fetched from *each* method, then fused and cut to ``top_k`` (default 5),
  because a chunk that is only 8th in both lists can still win the fusion.
  Both counts reuse :meth:`Retriever._resolve_top_k`, so they share the
  ``1..MAX_TOP_K`` range and the same bool/float rejection.
* **The result type is stage 5's.** :class:`~src.retriever.RetrievedChunk` is
  returned with all its metadata; ``similarity`` carries the fused score, and
  the optional ``semantic_similarity`` / ``semantic_rank`` / ``keyword_rank``
  fields record which branch found the chunk and where, so a caller can audit
  the fusion instead of trusting one number.
* **An empty branch is normal.** A question that only the vector branch
  matches, or only the keyword branch, still produces a fused list; both empty
  gives ``[]``. A stop-word-only keyword query is not an error either —
  ``websearch_to_tsquery`` returns an empty query, which matches nothing.

Example
-------
>>> from src.database import create_db_engine
>>> from src.hybrid_retriever import HybridRetriever
>>> from src.vector_store import VectorStore
>>> hybrid = HybridRetriever(VectorStore(create_db_engine()))
>>> for hit in hybrid.retrieve("how do neural networks learn?", top_k=3):
...     print(f"{hit.similarity:.5f}", hit.semantic_rank, hit.keyword_rank,
...           hit.text[:50])
0.03279 1 1 Neural networks learn by backpropagating gradients ...
0.01613 2 None Deep learning stacks many such layers ...
0.01587 None 2 Gradient descent updates each weight ...
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from sqlalchemy import Integer, Select, cast, func, literal, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from src.database import TSVECTOR_CONFIG, ChunkRecord
from src.retriever import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    QueryEmbedder,
    RetrievedChunk,
    Retriever,
)
from src.vector_store import VectorStore

__all__ = [
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_RRF_K",
    "MAX_RRF_K",
    "HybridRetriever",
    "KeywordRetriever",
    "reciprocal_rank_fusion",
]

#: The ``k`` of ``1 / (k + rank)``. 60 is the value from the RRF paper
#: (Cormack et al., 2009) and the usual default.
DEFAULT_RRF_K = 60

#: Largest accepted ``k``. Far above any useful value, so it only stops a typo.
MAX_RRF_K = 1000

#: Rows fetched from *each* method before fusion. Fusion cuts to ``top_k``
#: afterwards, so this only has to be comfortably wider than ``top_k``.
DEFAULT_CANDIDATE_K = 20

#: ``ts_rank_cd`` normalization bitmask 32 = ``rank / (rank + 1)``. It makes
#: the keyword score land in ``[0, 1)`` and keeps it monotone in the rank, so a
#: keyword hit satisfies :class:`RetrievedChunk`'s bounds without a clamp.
TS_RANK_NORMALIZATION = 32


# --------------------------------------------------------------------------- #
# Reciprocal rank fusion
# --------------------------------------------------------------------------- #
def _resolve_rrf_k(rrf_k: int | None, *, default: int = DEFAULT_RRF_K) -> int:
    """Validate ``k`` (``None`` means ``default``)."""
    if rrf_k is None:
        return default
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int):
        raise TypeError(f"rrf_k must be an int, got {type(rrf_k).__name__}")
    if rrf_k < 1:
        raise ValueError(f"rrf_k must be >= 1, got {rrf_k}")
    if rrf_k > MAX_RRF_K:
        raise ValueError(f"rrf_k must be <= {MAX_RRF_K}, got {rrf_k}")
    return rrf_k


def reciprocal_rank_fusion(
    rankings: Sequence[Iterable[str]], *, k: int = DEFAULT_RRF_K
) -> list[tuple[str, float]]:
    """Fuse ranked id lists into one ranking, by rank only.

    Every list votes with ``1 / (k + position)`` for each id it contains, so
    an item that two methods agree on accumulates both votes and moves up,
    while an item only one method found keeps a single vote. Raw scores are
    never read: the lists may come from measures with completely different
    scales.

    Args:
        rankings: one iterable of ``chunk_id`` strings per method, best first.
            An id may appear in several lists (it is then fused); it may not
            repeat within one list.
        k: the RRF constant, ``1..MAX_RRF_K``; larger values flatten the
            advantage of the top of each list.

    Returns:
        ``(chunk_id, score)`` pairs, highest score first. Equal scores are
        ordered by best position, then by ``chunk_id``, so the order is total
        and reproducible.

    Raises:
        TypeError: ``rankings`` or one of its lists is a ``str`` (which would
            be iterated character by character), or an id is not a string.
        ValueError: an id is blank, an id repeats inside one list, or ``k`` is
            out of range.
    """
    if isinstance(rankings, str):
        raise TypeError("rankings must be a sequence of id lists, not a str")
    rrf_k = _resolve_rrf_k(k)

    scores: dict[str, float] = {}
    best_position: dict[str, int] = {}

    for index, ranking in enumerate(rankings):
        if isinstance(ranking, str):
            raise TypeError(
                f"ranking {index} must be a sequence of chunk ids, not a str"
            )
        seen: set[str] = set()
        for position, chunk_id in enumerate(ranking, start=1):
            if not isinstance(chunk_id, str):
                raise TypeError(
                    f"ranking {index} has a {type(chunk_id).__name__} at "
                    f"position {position}; chunk ids must be strings"
                )
            if not chunk_id:
                raise ValueError(
                    f"ranking {index} has a blank chunk id at position {position}"
                )
            if chunk_id in seen:
                raise ValueError(
                    f"ranking {index} lists chunk_id {chunk_id!r} more than once"
                )
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + position)
            best_position.setdefault(chunk_id, position)

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], best_position[item[0]], item[0]),
    )


# --------------------------------------------------------------------------- #
# Keyword retrieval
# --------------------------------------------------------------------------- #
def _tsquery(query: str) -> Any:
    """A ``tsquery`` for ``query``, parsed and stemmed by PostgreSQL.

    The configuration is cast explicitly: an untyped bind parameter would make
    PostgreSQL resolve ``websearch_to_tsquery`` ambiguously instead of picking
    the ``(regconfig, text)`` overload.
    """
    return func.websearch_to_tsquery(
        cast(literal(TSVECTOR_CONFIG), postgresql.REGCONFIG), query
    )


def _text_similarity(rank: float) -> float:
    """Clamp a normalized text-search rank into ``[0, 1]``."""
    return max(0.0, min(1.0, float(rank)))


class KeywordRetriever:
    """PostgreSQL full-text search over ``chunk_text``."""

    def __init__(
        self,
        store: VectorStore | None = None,
        *,
        default_top_k: int = DEFAULT_TOP_K,
    ) -> None:
        """Wire the keyword retriever to a store (default: ``DATABASE_URL``)."""
        self.default_top_k = Retriever._resolve_top_k(default_top_k)
        self.store = store or VectorStore()

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return the ``top_k`` chunks whose lexemes best match ``query``.

        Ranking is ``ts_rank_cd`` (cover density: nearby matched terms score
        higher), normalized to ``[0, 1)`` and reported as ``similarity``. A
        chunk is only returned when it contains a lexeme of the query, so an
        unrelated corpus simply yields ``[]``.

        Args:
            query: words to look for; quoting, ``or`` and ``-word`` follow
                web-search syntax, and plain words are ANDed (every content
                word must appear in the chunk).
            top_k: hits to return (default: :attr:`default_top_k`).
            document_id: restrict the search to one document.

        Raises:
            TypeError: ``query``/``top_k``/``document_id`` has the wrong type.
            ValueError: the query or document id is blank, or ``top_k`` is out
                of range.
        """
        Retriever._check_query(query)
        limit = Retriever._resolve_top_k(top_k, default=self.default_top_k)
        scope = Retriever._check_document_id(document_id)

        statement = self._build_search_statement(
            query, top_k=limit, document_id=scope
        )
        with Session(self.store.engine) as session:
            rows = session.execute(statement).all()
        return [self._to_result(row) for row in rows]

    @staticmethod
    def _build_search_statement(
        query: str, *, top_k: int, document_id: str | None = None
    ) -> Select:
        """The single SELECT behind :meth:`search`.

        ``@@`` is the GIN-indexable match operator; the query text is a bind
        parameter, so it can never alter the statement. ``LIMIT`` is pushed
        into SQL like the semantic branch's, so only ``k`` rows come back.
        """
        tsquery = _tsquery(query)
        rank = func.ts_rank_cd(
            ChunkRecord.search_vector,
            tsquery,
            cast(literal(TS_RANK_NORMALIZATION), Integer),
        ).label("text_rank")
        statement = select(
            ChunkRecord.chunk_id,
            ChunkRecord.document_id,
            ChunkRecord.page_number,
            ChunkRecord.chunk_text,
            rank,
        ).where(ChunkRecord.search_vector.op("@@")(tsquery))
        if document_id is not None:
            statement = statement.where(ChunkRecord.document_id == document_id)
        return statement.order_by(rank.desc()).limit(top_k)

    @staticmethod
    def _to_result(row: Any) -> RetrievedChunk:
        """Map one result row; keyword hits carry no semantic information."""
        return RetrievedChunk(
            chunk_id=row.chunk_id,
            document_id=row.document_id,
            page_number=row.page_number,
            text=row.chunk_text,
            similarity=_text_similarity(row.text_rank),
            keyword_rank=None,
        )


# --------------------------------------------------------------------------- #
# Hybrid retrieval
# --------------------------------------------------------------------------- #
class HybridRetriever:
    """Semantic and keyword retrieval, merged by reciprocal rank fusion."""

    def __init__(
        self,
        store: VectorStore | None = None,
        embedder: QueryEmbedder | None = None,
        *,
        default_top_k: int = DEFAULT_TOP_K,
        default_candidate_k: int = DEFAULT_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        """Build both branches over one store.

        Args:
            store: provides the database engine; defaults to
                :class:`~src.vector_store.VectorStore` on ``DATABASE_URL``.
            embedder: query embedder for the semantic branch; defaults to the
                shared :class:`~src.embedding_service.EmbeddingService`.
            default_top_k: hits returned when ``top_k`` is not given.
            default_candidate_k: rows taken from *each* branch before fusion.
            rrf_k: the RRF constant, ``1..MAX_RRF_K``.

        Raises:
            ValueError: a default is outside its range.
            TypeError: a default has the wrong type.
        """
        self.default_top_k = Retriever._resolve_top_k(default_top_k)
        self.default_candidate_k = Retriever._resolve_top_k(
            default_candidate_k,
            default=DEFAULT_CANDIDATE_K,
            name="default_candidate_k",
        )
        self.rrf_k = _resolve_rrf_k(rrf_k)
        self.store = store or VectorStore()
        # The semantic half is exactly stage 5: same class, same defaults.
        self.semantic = Retriever(
            self.store, embedder, default_top_k=self.default_top_k
        )
        self.keyword = KeywordRetriever(self.store)

    # -- public API --------------------------------------------------------- #
    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
        candidate_k: int | None = None,
        rrf_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Return the ``top_k`` best chunks for ``query`` after fusion.

        Args:
            query: natural-language question or phrase.
            top_k: hits to return (default: :attr:`default_top_k`, normally 5).
            document_id: restrict both branches to one document.
            candidate_k: rows fetched from each branch before fusion (default:
                :attr:`default_candidate_k`).
            rrf_k: override the RRF constant for this call.

        Returns:
            Hits ordered by descending fused score. ``similarity`` is that
            fused score; ``semantic_similarity``/``semantic_rank`` and
            ``keyword_rank`` say which branch found a chunk. Empty when
            neither branch matches — that is not an error.

        Raises:
            TypeError: an argument has the wrong type.
            ValueError: the query or document id is blank, or a count/``k`` is
                out of range.
            TokenLimitExceeded: the query is longer than the model reads.
        """
        Retriever._check_query(query)
        limit = Retriever._resolve_top_k(top_k, default=self.default_top_k)
        candidates = Retriever._resolve_top_k(
            candidate_k, default=self.default_candidate_k, name="candidate_k"
        )
        k = self.rrf_k if rrf_k is None else _resolve_rrf_k(rrf_k)
        scope = Retriever._check_document_id(document_id)

        semantic_hits = self.semantic.retrieve(
            query, top_k=candidates, document_id=scope
        )
        keyword_hits = self.keyword.search(
            query, top_k=candidates, document_id=scope
        )
        return self._fuse(
            semantic_hits, keyword_hits, limit=limit, rrf_k=k
        )

    # -- fusion ------------------------------------------------------------- #
    @staticmethod
    def _fuse(
        semantic_hits: Sequence[RetrievedChunk],
        keyword_hits: Sequence[RetrievedChunk],
        *,
        limit: int,
        rrf_k: int,
    ) -> list[RetrievedChunk]:
        """Merge two ranked lists into at most ``limit`` fused hits.

        Rank positions come from the order of each list, so the lists must be
        sorted best-first (both retrievers guarantee that). The fused score is
        the RRF sum; the per-branch facts are attached where they exist.
        """
        semantic_by_id = {hit.chunk_id: hit for hit in semantic_hits}
        keyword_by_id = {hit.chunk_id: hit for hit in keyword_hits}

        fused = reciprocal_rank_fusion(
            [
                [hit.chunk_id for hit in semantic_hits],
                [hit.chunk_id for hit in keyword_hits],
            ],
            k=rrf_k,
        )

        semantic_position = {
            chunk_id: position
            for position, chunk_id in enumerate(semantic_by_id, start=1)
        }
        keyword_position = {
            chunk_id: position
            for position, chunk_id in enumerate(keyword_by_id, start=1)
        }

        results: list[RetrievedChunk] = []
        for chunk_id, score in fused[:limit]:
            source = semantic_by_id.get(chunk_id) or keyword_by_id[chunk_id]
            semantic_hit = semantic_by_id.get(chunk_id)
            results.append(
                RetrievedChunk(
                    chunk_id=source.chunk_id,
                    document_id=source.document_id,
                    page_number=source.page_number,
                    text=source.text,
                    similarity=min(1.0, score),
                    semantic_similarity=(
                        None if semantic_hit is None else semantic_hit.similarity
                    ),
                    semantic_rank=semantic_position.get(chunk_id),
                    keyword_rank=keyword_position.get(chunk_id),
                )
            )
        return results
