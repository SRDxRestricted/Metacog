"""Cross-encoder reranking — stage 7 of the Metacog RAG pipeline.

Re-orders the candidate chunks that stage 6 hybrid retrieval returns by
reading every ``(query, chunk)`` pair with one cross-encoder pass instead of
comparing two independent vectors::

    "why is the dot product divided by sqrt(d_k)?"
                      │
                      ▼
    HybridRetriever.retrieve(candidate_k=20)      -- stage 6, unchanged
                      │  [chunk 7, chunk 2, chunk 19, ...]   (RRF order)
                      ▼
    CrossEncoder.predict([(query, chunk.text), ...])   -- one batch
                      │  [ -4.13,  9.58,  -6.31, ... ]       (logits)
                      ▼
    sort by score, cut to top_k
                      │
                      ▼
    [RerankedChunk, ...], best first

Design notes
------------
* **Two-stage retrieval: recall first, precision second.** A bi-encoder
  (stage 3's MiniLM) embeds the query and every chunk *separately*, so chunk
  vectors can be indexed and searched in milliseconds — but the query never
  attends to the chunk, and a 384-dimensional dot product is a coarse
  relevance signal. A cross-encoder puts the query and one chunk in the
  *same* input sequence, so every query token attends to every chunk token;
  it is markedly better at ordering, and markedly too slow to run over a
  corpus: one forward pass per pair, so it only ever sees the ~20 candidates
  that the hybrid stage already shortlisted.
* **Stage 5 and stage 6 are consumed, not modified.** The reranker holds a
  :class:`~src.hybrid_retriever.HybridRetriever` and calls its public
  ``retrieve`` with ``top_k=candidate_k`` and the same ``document_id``
  scope; no fusion, SQL or embedding code is touched, so their measured
  baselines stay exactly as reported.
* **The cross-encoder is a different model from the embedding model.** The
  pinned :data:`RERANK_MODEL_NAME` reads pairs; ``all-MiniLM-L6-v2`` encodes
  single texts. They have separate classes and separate caches, so a
  reranker can never load or change the embedding model, and
  ``EmbeddingService`` cannot see a cross-encoder.
* **The model is loaded once and is configurable.** ``CrossEncoder``
  construction costs ~90 MB of RAM and a few seconds, so instances are
  cached at module level behind a lock, keyed by ``(model_name, device)``,
  and loaded lazily; ``model_name``, ``device`` and ``batch_size`` are
  constructor arguments. Only the first reranking call touches the network
  (or the local cache).
* **Cross-encoder scores are logits, not similarities.** They are unbounded
  (around ``-11`` … ``11`` for the pinned model), so they are reported as
  :attr:`RerankedChunk.rerank_score` — never as ``similarity``, which
  :class:`~src.retriever.RetrievedChunk` bounds to ``[-1, 1]``. A score is
  only comparable to other scores of the *same* query.
* **Metadata and citations are carried, not rebuilt.** Each result wraps the
  hybrid hit that was reranked, so ``chunk_id``, ``document_id``,
  ``page_number``, ``text`` and the hybrid score are the stage-6 values.
  :attr:`RerankedChunk.candidate_rank` records where the chunk was before
  reranking and :attr:`RerankedChunk.rerank_rank` where it ended up, so a
  caller can audit a promotion instead of trusting one number.
* **The order is total and reproducible.** Results sort by descending score
  with ties kept in the hybrid order (a stable sort of the candidate list),
  so two identical runs cannot disagree.
* **Over-long pairs are rejected, never truncated.** ``ms-marco-MiniLM``
  reads at most 512 tokens per pair and would silently drop the tail of a
  long chunk. Each pair is therefore measured with the model's own
  tokenizer before anything is scored, and one over the limit raises
  :class:`RerankTokenLimit` naming the chunk, its token count and the
  limit — the same policy as stage 3's ``TokenLimitExceeded``. Nothing is
  scored in that batch, so no ordering is ever produced from text the model
  did not read.
* **Empty candidates are normal, model failures are not.** An empty
  shortlist returns ``[]`` without touching the model. A failing model call
  raises :class:`RerankModelError` (a ``RuntimeError``) that keeps the
  original exception as its cause, rather than returning an unexplained
  ordering; a model that returns the wrong number of scores raises the same
  error instead of zipping silently.
* **Validation is stage 5's.** Blank queries, wrong types (``True``/``False``
  included for counts), and out-of-range ``top_k``/``candidate_k`` raise
  before the database or the model is used, through
  :class:`~src.retriever.Retriever`'s own checks.

Example
-------
>>> from src.database import create_db_engine
>>> from src.hybrid_retriever import HybridRetriever
>>> from src.reranker import CrossEncoderReranker
>>> from src.vector_store import VectorStore
>>> store = VectorStore(create_db_engine())
>>> reranker = CrossEncoderReranker(HybridRetriever(store))
>>> for hit in reranker.retrieve("how is layer norm computed?", top_k=3):
...     print(f"{hit.rerank_score:+.3f}", hit.candidate_rank, hit.rerank_rank,
...           hit.chunk_id, hit.text[:40])
+9.578 4 1 handbook:87:2 Layer norm rescales the hidden vector ...
-4.131 1 2 handbook:12:3 Each sublayer adds its input back ...
-6.310 2 3 handbook:19:1 Layer normalisation uses the mean and ...
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, Field, computed_field

from src.hybrid_retriever import DEFAULT_CANDIDATE_K, HybridRetriever
from src.retriever import DEFAULT_TOP_K, RetrievedChunk, Retriever

__all__ = [
    "DEFAULT_RERANK_BATCH_SIZE",
    "DEFAULT_RERANK_DEVICE",
    "RERANK_MODEL_NAME",
    "CrossEncoderReranker",
    "CrossEncoderScorer",
    "PairScorer",
    "RerankModelError",
    "RerankTokenLimit",
    "RerankedChunk",
    "get_default_scorer",
]

#: The cross-encoder this stage is pinned to: an MS MARCO passage reranker
#: with one relevance label, 6 layers and ~23M parameters — small enough for
#: CPU-only inference, and trained on exactly the task this stage performs.
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

#: Where the cross-encoder runs; the whole project is CPU-only.
DEFAULT_RERANK_DEVICE = "cpu"

#: Pairs scored per forward batch. Only affects speed and peak memory.
DEFAULT_RERANK_BATCH_SIZE = 32


class RerankTokenLimit(ValueError):
    """A pair the cross-encoder would silently cut, so it is rejected instead.

    Carries the facts (:attr:`label`, :attr:`token_count`, :attr:`max_tokens`)
    so a caller can report which chunk is too long without parsing the
    message. It is still a ``ValueError``, so existing handlers keep working.
    """

    def __init__(
        self,
        *,
        label: str,
        token_count: int,
        max_tokens: int,
        model_name: str = RERANK_MODEL_NAME,
    ) -> None:
        self.label = label
        self.token_count = token_count
        self.max_tokens = max_tokens
        self.model_name = model_name
        super().__init__(
            f"{label} is {token_count} tokens as a query/chunk pair, but "
            f"{model_name} reads at most {max_tokens}; the remaining "
            f"{token_count - max_tokens} would be silently dropped, so it is "
            f"rejected instead of truncated. Use a smaller ChunkingConfig and "
            f"rerank again."
        )


class RerankModelError(RuntimeError):
    """The cross-encoder failed to score the pairs it was given.

    A wrapper, never a replacement: the original exception stays available
    as ``__cause__``, so a debugging caller still sees the real error.
    """

    def __init__(self, message: str, *, model_name: str = RERANK_MODEL_NAME) -> None:
        self.model_name = model_name
        super().__init__(f"{model_name}: {message}")


class PairScorer(Protocol):
    """The three things the reranker needs from a cross-encoder.

    :class:`CrossEncoderScorer` satisfies it around a
    ``sentence_transformers.CrossEncoder``; tests use a deterministic
    stand-in instead of loading the model.
    """

    model_name: str
    max_length: int

    def token_length(self, query: str, text: str) -> int:
        """Tokens the model would read for the pair, special tokens included."""
        ...

    def predict(
        self, pairs: Sequence[tuple[str, str]], *, batch_size: int | None = None
    ) -> Sequence[float]:
        """Relevance score for each pair, in input order; higher is better."""
        ...


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
class RerankedChunk(BaseModel):
    """One reranked hit: the hybrid hit it came from plus its cross-encoder score.

    ``chunk`` is the stage-6 result itself, unchanged, so the citation
    metadata (``document_id``, ``page_number``, ``chunk_id``, ``text``) and the
    hybrid score travel with the reranking instead of being rebuilt here.
    """

    model_config = {"frozen": True}

    chunk: RetrievedChunk = Field(
        ..., description="The hybrid hit that was reranked; carries its citation."
    )
    rerank_score: float = Field(
        ...,
        description="Cross-encoder logit for (query, chunk), unbounded; higher "
        "is more relevant. Comparable only within one query, and never to a "
        "cosine similarity.",
    )
    rerank_rank: int = Field(
        ..., ge=1, description="1-based position in the reranked list."
    )
    candidate_rank: int = Field(
        ..., ge=1, description="1-based position the chunk had before reranking."
    )

    @computed_field(description="Citation handle: document:page:index.")
    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @computed_field(description="Document the chunk came from.")
    @property
    def document_id(self) -> str:
        return self.chunk.document_id

    @computed_field(description="1-based source page.")
    @property
    def page_number(self) -> int:
        return self.chunk.page_number

    @computed_field(description="The chunk's text.")
    @property
    def text(self) -> str:
        return self.chunk.text

    @computed_field(description="Score stage 6 ordered this chunk by.")
    @property
    def hybrid_score(self) -> float:
        return self.chunk.similarity


# --------------------------------------------------------------------------- #
# The sentence-transformers adapter
# --------------------------------------------------------------------------- #
def _scores_from(raw: Any, *, model_name: str) -> list[float]:
    """Flatten a ``CrossEncoder.predict`` result into one score per pair.

    ``predict`` returns ``(n,)`` for the usual single-label model; a two-label
    model returns ``(n, 2)`` raw logits, which are turned into the relevance
    class's probability (softmax over the pair) so that the ordering is still
    "higher means more relevant".
    """
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim == 1:
        values = array
    elif array.ndim == 2 and array.shape[1] == 1:
        values = array[:, 0]
    elif array.ndim == 2 and array.shape[1] == 2:
        shifted = array - array.max(axis=1, keepdims=True)
        weights = np.exp(shifted)
        values = (weights / weights.sum(axis=1, keepdims=True))[:, 1]
    else:
        raise RerankModelError(
            f"returned scores with shape {array.shape}; expected one score "
            f"per pair",
            model_name=model_name,
        )
    return [float(value) for value in values]


class CrossEncoderScorer:
    """A ``sentence_transformers.CrossEncoder`` behind :class:`PairScorer`."""

    def __init__(self, model: Any, *, model_name: str = RERANK_MODEL_NAME) -> None:
        self.model = model
        self.model_name = model_name

    @property
    def max_length(self) -> int:
        """Tokens the model reads per pair; a longer pair would be cut."""
        return int(self.model.max_seq_length)

    def token_length(self, query: str, text: str) -> int:
        """Tokens of the pair *before* truncation, special tokens included.

        ``truncation=False`` matters: with truncation on, this would report
        the limit for every over-long pair and hide the very case that is
        rejected. ``verbose=False`` silences the tokenizer's own warning.
        """
        encoded = self.model.tokenizer(
            query, text, truncation=False, verbose=False
        )
        return len(encoded["input_ids"])

    def predict(
        self, pairs: Sequence[tuple[str, str]], *, batch_size: int | None = None
    ) -> list[float]:
        """Score every pair with one batched forward pass."""
        raw = self.model.predict(
            list(pairs),
            batch_size=batch_size or DEFAULT_RERANK_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return _scores_from(raw, model_name=self.model_name)


# --------------------------------------------------------------------------- #
# Scorer cache
# --------------------------------------------------------------------------- #
_SCORER_LOCK = threading.Lock()
_SCORER_CACHE: dict[tuple[str, str], CrossEncoderScorer] = {}


def get_default_scorer(
    model_name: str = RERANK_MODEL_NAME, device: str = DEFAULT_RERANK_DEVICE
) -> CrossEncoderScorer:
    """The shared scorer for ``(model_name, device)``, loaded on first use.

    The lock is held across the load: two threads racing on a cold cache
    would otherwise both download and both keep an instance, doubling memory.
    """
    key = (model_name, device)
    with _SCORER_LOCK:
        scorer = _SCORER_CACHE.get(key)
        if scorer is None:
            from sentence_transformers import CrossEncoder

            scorer = CrossEncoderScorer(
                CrossEncoder(model_name, device=device), model_name=model_name
            )
            _SCORER_CACHE[key] = scorer
        return scorer


# --------------------------------------------------------------------------- #
# Reranking
# --------------------------------------------------------------------------- #
class CrossEncoderReranker:
    """Stage-6 candidates, re-ordered by a cross-encoder (stage 7)."""

    def __init__(
        self,
        hybrid: HybridRetriever | None = None,
        scorer: PairScorer | None = None,
        *,
        model_name: str = RERANK_MODEL_NAME,
        device: str = DEFAULT_RERANK_DEVICE,
        batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
        default_top_k: int = DEFAULT_TOP_K,
        default_candidate_k: int = DEFAULT_CANDIDATE_K,
    ) -> None:
        """Wire the reranker to a hybrid retriever and a cross-encoder.

        Args:
            hybrid: the stage-6 retriever that supplies candidates; defaults
                to :class:`~src.hybrid_retriever.HybridRetriever` on
                ``DATABASE_URL``. It is never re-created per query, so the
                embedding model and its cache are reused.
            scorer: the cross-encoder; defaults to the shared scorer for
                ``(model_name, device)``, loaded on first reranking call.
            model_name: cross-encoder to load when ``scorer`` is not given.
            device: where that model runs (CPU by default).
            batch_size: pairs per forward batch.
            default_top_k: hits returned when ``top_k`` is not given.
            default_candidate_k: candidates taken from stage 6 before
                reranking (default: :data:`DEFAULT_CANDIDATE_K`, 20).

        Raises:
            ValueError: ``batch_size``, ``default_top_k`` or
                ``default_candidate_k`` is out of range.
            TypeError: one of them has the wrong type.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError(
                f"batch_size must be an int, got {type(batch_size).__name__}"
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.default_top_k = Retriever._resolve_top_k(default_top_k)
        self.default_candidate_k = Retriever._resolve_top_k(
            default_candidate_k,
            default=DEFAULT_CANDIDATE_K,
            name="default_candidate_k",
        )
        self.batch_size = batch_size
        self.model_name = model_name
        self.device = device
        self.hybrid = hybrid or HybridRetriever()
        self._scorer = scorer

    @property
    def scorer(self) -> PairScorer:
        """The cross-encoder, loaded on first access (never twice)."""
        if self._scorer is None:
            self._scorer = get_default_scorer(self.model_name, self.device)
        return self._scorer

    # -- public API --------------------------------------------------------- #
    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
        candidate_k: int | None = None,
    ) -> list[RerankedChunk]:
        """Return the ``top_k`` best chunks for ``query``, reranked.

        Args:
            query: natural-language question or phrase.
            top_k: hits to return (default: :attr:`default_top_k`, normally 5).
            document_id: restrict both stages to one document.
            candidate_k: candidates taken from stage 6 (default:
                :attr:`default_candidate_k`); should be wider than ``top_k``,
                because reranking can promote a chunk that fusion ranked low.

        Returns:
            Hits ordered by descending cross-encoder score, ``rerank_rank``
            counting from 1, each wrapping its stage-6 hit. Empty when stage 6
            finds nothing — that is not an error.

        Raises:
            TypeError: an argument has the wrong type.
            ValueError: the query or document id is blank, or a count is out
                of range.
            RerankTokenLimit: a pair is longer than the model reads.
            RerankModelError: the model failed to score the pairs.
            TokenLimitExceeded: the query is longer than the embedding model
                reads (raised by stage 5, before reranking).
        """
        Retriever._check_query(query)
        limit = Retriever._resolve_top_k(top_k, default=self.default_top_k)
        candidates = Retriever._resolve_top_k(
            candidate_k, default=self.default_candidate_k, name="candidate_k"
        )
        scope = Retriever._check_document_id(document_id)

        hits = self.hybrid.retrieve(
            query, top_k=candidates, document_id=scope
        )
        return self.rerank(query, hits, top_k=limit)

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RerankedChunk]:
        """Score ready-made candidates and return the best ``top_k``.

        Separate from :meth:`retrieve` so a caller can rerank results it
        already has (or a test can supply them) without a database.

        Raises:
            TypeError: the query or a candidate has the wrong type.
            ValueError: the query is blank or ``top_k`` is out of range.
            RerankTokenLimit: a pair is longer than the model reads.
            RerankModelError: the model failed to score the pairs.
        """
        Retriever._check_query(query)
        limit = Retriever._resolve_top_k(top_k, default=self.default_top_k)

        if isinstance(candidates, (str, bytes)):
            raise TypeError(
                "candidates must be a sequence of RetrievedChunk, not a "
                f"{type(candidates).__name__}"
            )
        hits = list(candidates)
        for index, hit in enumerate(hits):
            if not isinstance(hit, RetrievedChunk):
                raise TypeError(
                    f"candidate at index {index} must be a RetrievedChunk, "
                    f"got {type(hit).__name__}"
                )
        if not hits:
            return []

        pairs = [(query, hit.text) for hit in hits]
        self._check_token_limits(pairs, hits, query)
        scores = self._score(pairs)
        return self._order(hits, scores, limit)

    # -- steps --------------------------------------------------------------- #
    def _check_token_limits(
        self,
        pairs: Sequence[tuple[str, str]],
        hits: Sequence[RetrievedChunk],
        query: str,
    ) -> None:
        """Reject an over-long pair before any of them is scored."""
        scorer = self.scorer
        max_tokens = scorer.max_length
        for hit, (pair_query, text) in zip(hits, pairs):
            count = scorer.token_length(pair_query, text)
            if count > max_tokens:
                raise RerankTokenLimit(
                    label=f"chunk {hit.chunk_id}",
                    token_count=count,
                    max_tokens=max_tokens,
                    model_name=scorer.model_name,
                )

    def _score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Run the cross-encoder once and check it scored every pair."""
        scorer = self.scorer
        try:
            raw = scorer.predict(pairs, batch_size=self.batch_size)
        except RerankModelError:
            raise
        except Exception as exc:  # noqa: BLE001 - wrapped, never swallowed
            raise RerankModelError(
                f"failed to score {len(pairs)} query/chunk pairs: {exc}",
                model_name=scorer.model_name,
            ) from exc

        scores = [float(score) for score in raw]
        if len(scores) != len(pairs):
            raise RerankModelError(
                f"returned {len(scores)} scores for {len(pairs)} pairs",
                model_name=scorer.model_name,
            )
        return scores

    @staticmethod
    def _order(
        hits: Sequence[RetrievedChunk], scores: Sequence[float], limit: int
    ) -> list[RerankedChunk]:
        """Sort by descending score, ties kept in the stage-6 order.

        ``sorted`` is stable and the candidate positions are unique, so the
        order is total without a further tie-breaker; the hybrid order is
        the tie-break, because that is the evidence fusion already found.
        """
        candidates = [
            (position, hit, score)
            for position, (hit, score) in enumerate(zip(hits, scores), start=1)
        ]
        candidates.sort(key=lambda item: -item[2])
        return [
            RerankedChunk(
                chunk=hit,
                rerank_score=score,
                rerank_rank=rank,
                candidate_rank=position,
            )
            for rank, (position, hit, score) in enumerate(
                candidates[:limit], start=1
            )
        ]
