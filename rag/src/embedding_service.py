"""Embedding generation — stage 3 of the Metacog RAG ingestion pipeline.

Turns :class:`~src.chunking.Chunk` objects into vectors while keeping the
chunk's metadata attached, and embeds user queries through the same model. It
stops before storage, retrieval and generation.

Design notes
------------
* **One model instance per ``(model_name, device)``.** Loading
  ``all-MiniLM-L6-v2`` costs ~90 MB of RAM, so a second load per service
  object (or per request) would multiply memory for no benefit. Models are
  cached at module level behind a lock, so two :class:`EmbeddingService`
  objects with the same configuration share one loaded model.
* **The model is loaded lazily.** Importing this module, or calling
  :meth:`EmbeddingService.embed_chunks` with no chunks, never touches the
  network. Only the first real embedding call downloads/loads weights.
* **Metadata is carried, not copied.** :class:`EmbeddedChunk` holds the whole
  source :class:`~src.chunking.Chunk`, so ``document_id``, ``page_number``,
  ``chunk_index``, ``char_start``/``char_end`` and ``chunk_id`` travel with
  the vector by construction. Stage 4 can therefore write a vector row and
  still cite the exact page and character offsets it came from.
* **Vectors are unit-length by default** (``normalize=True``). MiniLM is
  trained with cosine similarity, and on unit vectors cosine similarity is
  just the dot product — which is also what pgvector's cosine index wants.
  ``True`` here removes a whole class of "similarity looks wrong" bugs later.
* **Invalid input is rejected, not silently embedded.** Blank text would
  produce a meaningless vector (the model still returns 384 numbers), so it
  raises instead. A wrong type raises ``TypeError`` naming the index, so a
  caller passing page text instead of chunks finds out immediately.
* **Token limits are checked, not truncated.** ``all-MiniLM-L6-v2`` reads at
  most 256 tokens and silently drops the rest, so every chunk and query is
  measured with the model's own tokenizer *before* it is encoded. One over
  the limit raises :class:`TokenLimitExceeded` naming its ``chunk_id``, token
  count and the limit, and nothing is encoded, so no vector ever describes
  text the model did not read. Chunk geometry is left alone: the fix is a
  smaller :class:`~src.chunking.ChunkingConfig`, not a silent edit here.
* **Output order is input order.** ``encode`` preserves order and results are
  zipped back onto the source chunks, so ``vectors[i]`` always belongs to
  ``chunks[i]``.

Example
-------
>>> from src.pdf_extractor import extract_pdf
>>> from src.chunking import TextChunker
>>> from src.embedding_service import embed_chunks, embed_query, cosine_similarity
>>> chunks = TextChunker().chunk_document(extract_pdf("data/handbook.pdf"))
>>> vectors = embed_chunks(chunks)                      # downloads on first use
>>> vectors[0].chunk_id, len(vectors[0].embedding)
('handbook:1:1', 384)
>>> cosine_similarity(embed_query("what is a corpus?"), vectors[0].embedding)
0.41...
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from pydantic import BaseModel, Field, computed_field, model_validator

from src.chunking import Chunk

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids a slow import
    from sentence_transformers import SentenceTransformer

__all__ = [
    "EMBEDDING_DIMENSION",
    "EMBEDDING_MODEL_NAME",
    "Embedding",
    "EmbeddedChunk",
    "EmbeddingService",
    "TokenLimitExceeded",
    "cosine_similarity",
    "embed_chunks",
    "embed_query",
    "get_default_service",
]

#: The embedding model this pipeline is pinned to.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

#: Vector width of :data:`EMBEDDING_MODEL_NAME`, matching ``EMBEDDING_DIM``.
EMBEDDING_DIMENSION = 384

#: A single embedding, as plain floats so it survives JSON and a DB round-trip.
Embedding: TypeAlias = tuple[float, ...]

#: The CPU runs everything here; ``EMBEDDING_DEVICE`` in ``.env`` is the knob.
DEFAULT_DEVICE = "cpu"


class TokenLimitExceeded(ValueError):
    """A text the model would silently cut short, so it is rejected instead.

    Carries the facts (:attr:`label`, :attr:`token_count`, :attr:`max_tokens`)
    so a caller can report which chunk is too large without parsing the
    message. It is still a ``ValueError``, so existing handlers keep working.
    """

    def __init__(
        self,
        *,
        label: str,
        token_count: int,
        max_tokens: int,
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.label = label
        self.token_count = token_count
        self.max_tokens = max_tokens
        self.model_name = model_name
        super().__init__(
            f"{label} is {token_count} tokens, but {model_name} reads at most "
            f"{max_tokens}; the remaining {token_count - max_tokens} would be "
            f"silently dropped, so it is rejected instead of truncated. "
            f"Shorten the text and embed it again."
        )


# --------------------------------------------------------------------------- #
# Model cache
# --------------------------------------------------------------------------- #
_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], "SentenceTransformer"] = {}


def _model_dimension(model: "SentenceTransformer") -> int:
    """Vector width of ``model``, via the current or the older accessor.

    sentence-transformers 6.x renamed ``get_sentence_embedding_dimension`` to
    ``get_embedding_dimension``; the old name still works but warns.
    """
    getter = getattr(model, "get_embedding_dimension", None)
    if getter is None:  # pragma: no cover - sentence-transformers < 6
        getter = model.get_sentence_embedding_dimension
    return int(getter())


def _load_model(model_name: str, device: str) -> "SentenceTransformer":
    """Return the shared model for ``(model_name, device)``, loading once.

    The lock is held across the load: two threads racing on a cold cache would
    otherwise both download and both keep an instance, doubling memory.
    """
    key = (model_name, device)
    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(key)
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device=device)
            _MODEL_CACHE[key] = model
        return model


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
class EmbeddedChunk(BaseModel):
    """A chunk and its embedding, with the chunk's provenance intact."""

    model_config = {"frozen": True}

    chunk: Chunk = Field(
        ..., description="The source chunk; carries all citation metadata."
    )
    embedding: tuple[float, ...] = Field(
        ...,
        description=f"{EMBEDDING_DIMENSION}-dimensional unit-length vector of "
        "``chunk.text``, in the model's order.",
    )

    @model_validator(mode="after")
    def _right_width(self) -> "EmbeddedChunk":
        if len(self.embedding) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"embedding has {len(self.embedding)} dimensions, expected "
                f"{EMBEDDING_DIMENSION}"
            )
        return self

    @computed_field(description="Vector width; always 384 for this model.")
    @property
    def dimension(self) -> int:
        return len(self.embedding)

    # Convenience pass-throughs, so callers need not reach into ``.chunk``.
    @computed_field(description="Citation handle of the source chunk.")
    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @computed_field(description="1-based source page of the chunk.")
    @property
    def page_number(self) -> int:
        return self.chunk.page_number

    @computed_field(description="Identifier of the source document.")
    @property
    def document_id(self) -> str:
        return self.chunk.document_id


# --------------------------------------------------------------------------- #
# Vector helpers
# --------------------------------------------------------------------------- #
def _as_vector(vector: "Sequence[float] | np.ndarray", name: str) -> np.ndarray:
    """Validate a 1-D, non-empty, finite vector and return it as float64."""
    array = np.asarray(vector, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains a non-finite value (NaN or inf)")
    return array


def cosine_similarity(
    left: "Sequence[float] | np.ndarray", right: "Sequence[float] | np.ndarray"
) -> float:
    """Cosine similarity of two vectors, in ``[-1, 1]``.

    Computed on the raw vectors, so it stays correct whether or not the
    embeddings were normalised (``dims`` must match).
    """
    a = _as_vector(left, "left")
    b = _as_vector(right, "right")
    if a.shape != b.shape:
        raise ValueError(f"dimension mismatch: {a.size} != {b.size}")

    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return float(np.dot(a, b) / denominator)


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #
class EmbeddingService:
    """Generate embeddings for chunks and queries with one shared model."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        *,
        device: str = DEFAULT_DEVICE,
        batch_size: int = 32,
        normalize: bool = True,
        expected_dimension: int | None = EMBEDDING_DIMENSION,
        show_progress_bar: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if expected_dimension is not None and expected_dimension < 1:
            raise ValueError(
                f"expected_dimension must be >= 1, got {expected_dimension}"
            )

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize = normalize
        self.expected_dimension = expected_dimension
        self.show_progress_bar = show_progress_bar

    # -- model ------------------------------------------------------------- #
    @property
    def model(self) -> "SentenceTransformer":
        """The shared model, loaded on first access."""
        model = _load_model(self.model_name, self.device)
        dimension = _model_dimension(model)
        if self.expected_dimension is not None and dimension != self.expected_dimension:
            raise ValueError(
                f"{self.model_name} produces {dimension}-dimensional vectors, "
                f"expected {self.expected_dimension}"
            )
        return model

    @property
    def dimension(self) -> int:
        """Vector width the model produces (384 for the pinned model)."""
        return _model_dimension(self.model)

    @property
    def max_seq_length(self) -> int:
        """Maximum tokens the model reads; anything longer is rejected."""
        return int(self.model.max_seq_length)

    @property
    def tokenizer(self):
        """The model's tokenizer, for measuring text length in tokens."""
        return self.model.tokenizer

    def token_length(self, text: str) -> int:
        """Token count of ``text``, including the special tokens.

        Compare against :attr:`max_seq_length`: a greater count would make
        the model silently ignore the tail of the text.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        return len(self.tokenizer(text, add_special_tokens=True)["input_ids"])

    def check_token_limit(self, text: str, *, label: str) -> int:
        """Return ``text``'s token count; raise if the model would cut it.

        The count comes from the model's own tokenizer and is compared with
        the limit its ``encode`` applies (``max_seq_length``), so a text that
        passes here is embedded in full. ``label`` names the text in the
        error — a ``chunk_id`` for a chunk, ``"query"`` for a query.
        """
        count = self.token_length(text)
        max_tokens = self.max_seq_length
        if count > max_tokens:
            raise TokenLimitExceeded(
                label=label,
                token_count=count,
                max_tokens=max_tokens,
                model_name=self.model_name,
            )
        return count

    # -- embeddings --------------------------------------------------------- #
    def embed_texts(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[Embedding]:
        """Embed raw texts in input order; ``[]`` in, ``[]`` out.

        Every text is type-checked, blank-checked and measured against the
        model's token limit before anything is encoded, so bad input fails
        the whole call instead of leaving a partially embedded batch.
        """
        if isinstance(texts, str):
            raise TypeError("embed_texts expects a sequence of strings, not a str")

        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(
                    f"text at index {index} must be a str, got {type(text).__name__}"
                )
            if not text.strip():
                raise ValueError(f"text at index {index} is blank; nothing to embed")

        if not texts:
            return []

        for index, text in enumerate(texts):
            self.check_token_limit(text, label=f"text at index {index}")

        return self._encode(texts, batch_size=batch_size)

    def _encode(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[Embedding]:
        """Encode already-validated texts; the only ``model.encode`` call."""
        vectors = self.model.encode(
            list(texts),
            batch_size=batch_size or self.batch_size,
            show_progress_bar=self.show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise RuntimeError(
                f"model returned shape {vectors.shape} for {len(texts)} texts"
            )
        return [tuple(float(value) for value in row) for row in vectors]

    def embed_query(self, query: str) -> Embedding:
        """Embed one user query, independently of any document batch.

        No document state is used: the query is embedded against the same
        model, so its vector lives in the same space as the chunk vectors.
        A query is measured against the same token limit as a chunk and is
        rejected rather than truncated when it is too long.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        if not query.strip():
            raise ValueError("query is blank; nothing to embed")
        self.check_token_limit(query, label="query")
        return self._encode([query])[0]

    def embed_chunks(
        self, chunks: Sequence[Chunk], *, batch_size: int | None = None
    ) -> list[EmbeddedChunk]:
        """Embed chunks, returning metadata-preserving results in order.

        A chunk over the model's token limit raises
        :class:`TokenLimitExceeded` naming its ``chunk_id``; it is never
        shortened, and no chunk in the batch is encoded before the check.
        """
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, Chunk):
                raise TypeError(
                    f"item at index {index} must be a Chunk, got "
                    f"{type(chunk).__name__}"
                )
            if not chunk.text.strip():
                raise ValueError(
                    f"chunk {chunk.chunk_id} has blank text; nothing to embed"
                )

        if not chunks:
            return []

        # Measure every chunk before encoding any, naming the one that does
        # not fit: an oversized chunk never reaches the model, and a batch is
        # never left half embedded.
        for chunk in chunks:
            self.check_token_limit(chunk.text, label=f"chunk {chunk.chunk_id}")

        vectors = self._encode(
            [chunk.text for chunk in chunks], batch_size=batch_size
        )
        return [
            EmbeddedChunk(chunk=chunk, embedding=vector)
            for chunk, vector in zip(chunks, vectors)
        ]


# --------------------------------------------------------------------------- #
# Shared default service
# --------------------------------------------------------------------------- #
_DEFAULT_SERVICE: EmbeddingService | None = None
_DEFAULT_SERVICE_LOCK = threading.Lock()


def get_default_service() -> EmbeddingService:
    """The process-wide default service, created on first use.

    Because the model itself is cached, this shares one loaded model with any
    explicitly constructed :class:`EmbeddingService` that uses the defaults.
    """
    global _DEFAULT_SERVICE
    if _DEFAULT_SERVICE is None:
        with _DEFAULT_SERVICE_LOCK:
            if _DEFAULT_SERVICE is None:
                _DEFAULT_SERVICE = EmbeddingService()
    return _DEFAULT_SERVICE


def embed_chunks(chunks: Sequence[Chunk]) -> list[EmbeddedChunk]:
    """Module-level shortcut for ``get_default_service().embed_chunks(...)``."""
    return get_default_service().embed_chunks(chunks)


def embed_query(query: str) -> Embedding:
    """Module-level shortcut for ``get_default_service().embed_query(...)``."""
    return get_default_service().embed_query(query)
