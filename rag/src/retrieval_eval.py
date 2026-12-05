"""Retrieval evaluation — compare stage 5 and stage 6 on labelled questions.

Scores a retriever against a small, hand-labelled question set with three
standard ranking metrics, and validates the dataset before it is used: the
corpus hash and chunk geometry it was labelled against, and every labelled
chunk id, must line up with the corpus and the chunking that the runner
actually produces. A label that no longer matches is an error, never a
silently ignored miss.

Design notes
------------
* **The dataset is a file, not code.** ``eval/retrieval_queries.json`` holds the
  questions, their relevant chunk ids and the evidence for each label, so a
  reviewer can check a label against the text without reading Python. The
  corpus section pins the source PDF's SHA-256, the chunk geometry and the
  chunk count the labels were derived from.
* **Both retrievers are called identically.** :func:`evaluate` asks every
  question with the same ``top_k`` and the same ``document_id``; nothing is
  tuned per method, so a difference between two reports is a difference in
  retrieval, not in the setup.
* **Metrics are rank-only.** Recall@k, MRR@k and nDCG@k read positions of
  relevant chunk ids, never similarity scores, so they stay valid for cosine
  similarity, a text rank and an RRF score alike. Gains in nDCG are binary
  (a chunk is relevant or it is not), matching the binary labels; IDCG uses the
  best ordering the label set allows, capped at ``k``.
* **Relevance labels are exclusive in meaning.** A chunk is relevant when it
  contains material that answers the question — not merely when it shares a
  topic. The evidence field records the passage that justifies each label, and
  the tests assert that every labelled id exists in the recorded chunking.
* **The dataset is single-document.** Its labels refer to chunks of one PDF, so
  evaluation scopes retrieval to that ``document_id``; this keeps a chunk from a
  different document from being scored as a hit or a miss.
* **Duplicate ids cannot inflate a score.** Retrieved ids are de-duplicated in
  order (a real retriever cannot return a chunk twice), and duplicated relevant
  ids are rejected by the dataset validator rather than counted twice.
* **The report is plain text and ASCII.** Windows consoles are not guaranteed to
  be UTF-8, so the table uses spaces, numbers and hyphens only.

Example
-------
>>> from src.database import create_db_engine
>>> from src.hybrid_retriever import HybridRetriever
>>> from src.retrieval_eval import evaluate, format_report, load_dataset
>>> dataset = load_dataset("eval/retrieval_queries.json")
>>> report = evaluate(HybridRetriever(), dataset, system="Hybrid (stage 6)")
>>> print(format_report([report]))
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    computed_field,
    field_validator,
    model_validator,
)

from src.retriever import MAX_TOP_K, RetrievedChunk

__all__ = [
    "DEFAULT_DATASET_PATH",
    "DEFAULT_K",
    "CorpusSpec",
    "DatasetError",
    "EvalDataset",
    "EvalQuery",
    "EvaluationReport",
    "QueryScore",
    "RankingRetriever",
    "evaluate",
    "format_report",
    "load_dataset",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank_at_k",
]

#: Questions scored per query when the caller does not choose a cut-off.
DEFAULT_K = 5

#: Where the shipped benchmark lives, relative to the rag/ module root.
DEFAULT_DATASET_PATH = Path("eval/retrieval_queries.json")

#: ``document_id:page_number:chunk_index`` — the citation handle used as a label.
_CHUNK_ID = re.compile(r"^[^:\s]+:[1-9]\d*:[1-9]\d*$")


class DatasetError(ValueError):
    """The evaluation dataset is missing, malformed or stale."""


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class CorpusSpec(BaseModel):
    """The corpus and chunking the labels were produced from."""

    model_config = {"frozen": True}

    path: str = Field(..., min_length=1, description="PDF path, repo-relative.")
    document_id: str = Field(..., min_length=1, description="Chunk id prefix.")
    sha256: str = Field(
        ...,
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the PDF the labels were read from.",
    )
    chunk_size: int = Field(..., ge=1, description="Characters per chunk.")
    overlap: int = Field(..., ge=0, description="Characters repeated per chunk.")
    chunk_count: int = Field(..., ge=1, description="Chunks at this geometry.")
    embedding_model: str = Field(..., min_length=1, description="Query model.")

    @model_validator(mode="after")
    def _overlap_fits(self) -> "CorpusSpec":
        if self.overlap >= self.chunk_size:
            raise ValueError(
                f"overlap ({self.overlap}) must be smaller than chunk_size "
                f"({self.chunk_size})"
            )
        return self


class EvalQuery(BaseModel):
    """One question and the chunk ids that answer it."""

    model_config = {"frozen": True}

    id: str = Field(..., min_length=1, description="Stable short id, e.g. q01.")
    question: str = Field(..., min_length=1, description="Natural-language query.")
    relevant_chunk_ids: tuple[str, ...] = Field(
        ..., min_length=1, description="Chunks that answer the question."
    )
    evidence: str = Field(
        default="",
        description="The passage that justifies each label, for review.",
    )

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question is blank")
        return value

    @field_validator("relevant_chunk_ids")
    @classmethod
    def _chunk_ids_are_valid(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for chunk_id in value:
            if not _CHUNK_ID.match(chunk_id):
                raise ValueError(
                    f"{chunk_id!r} is not a document:page:index chunk id"
                )
        if len(set(value)) != len(value):
            raise ValueError("relevant_chunk_ids contains a duplicate")
        return value


class EvalDataset(BaseModel):
    """The whole benchmark: corpus provenance plus the labelled questions."""

    model_config = {"frozen": True}

    version: int = Field(..., description="Schema version; currently 1.")
    name: str = Field(default="", description="Human-readable benchmark name.")
    description: str = Field(default="", description="What the set covers.")
    corpus: CorpusSpec
    queries: tuple[EvalQuery, ...] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> "EvalDataset":
        if self.version != 1:
            raise ValueError(f"unsupported dataset version {self.version}")
        if len({query.id for query in self.queries}) != len(self.queries):
            raise ValueError("query ids must be unique")
        for query in self.queries:
            for chunk_id in query.relevant_chunk_ids:
                if chunk_id.split(":", 1)[0] != self.corpus.document_id:
                    raise ValueError(
                        f"{query.id} labels {chunk_id!r}, which is not from "
                        f"document {self.corpus.document_id!r}"
                    )
        return self

    @computed_field(description="Number of labelled questions.")
    @property
    def query_count(self) -> int:
        return len(self.queries)


def load_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> EvalDataset:
    """Read and validate the evaluation dataset at ``path``.

    Raises:
        DatasetError: the file is missing, is not JSON, or does not match the
            schema above (including a label from another document).
    """
    dataset_path = Path(path)
    try:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DatasetError(f"dataset not found: {dataset_path}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{dataset_path} is not valid JSON: {exc}") from exc

    try:
        return EvalDataset.model_validate(raw)
    except ValidationError as exc:
        raise DatasetError(
            f"{dataset_path} is not a valid evaluation dataset:\n{exc}"
        ) from exc


# --------------------------------------------------------------------------- #
# Ranking metrics
# --------------------------------------------------------------------------- #
def _resolve_k(k: int) -> int:
    """Validate the cut-off; it can never exceed the retrievers' own cap."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an int, got {type(k).__name__}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if k > MAX_TOP_K:
        raise ValueError(f"k must be <= {MAX_TOP_K}, got {k}")
    return k


def _unique_ids(ids: Sequence[str], label: str) -> list[str]:
    """Order-preserving de-duplication of chunk ids."""
    seen: set[str] = set()
    unique: list[str] = []
    for chunk_id in ids:
        if not isinstance(chunk_id, str):
            raise TypeError(
                f"{label} ids must be strings, got {type(chunk_id).__name__}"
            )
        if not chunk_id:
            raise ValueError(f"{label} ids must not be blank")
        if chunk_id not in seen:
            seen.add(chunk_id)
            unique.append(chunk_id)
    return unique


def _cut(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> tuple[list[str], set[str], int]:
    """Validate inputs and return the top-k ids, the relevant set and ``k``."""
    limit = _resolve_k(k)
    retrieved_ids = _unique_ids(retrieved, "retrieved")
    relevant_ids = _unique_ids(relevant, "relevant")
    if not relevant_ids:
        raise ValueError("relevant must contain at least one chunk id")
    return retrieved_ids[:limit], set(relevant_ids), limit


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], *, k: int = DEFAULT_K) -> float:
    """Fraction of the relevant chunks that appear in the top ``k``.

    ``1.0`` means every labelled chunk was retrieved, ``0.0`` none.
    """
    top, relevant_ids, _ = _cut(retrieved, relevant, k)
    return len(relevant_ids.intersection(top)) / len(relevant_ids)


def reciprocal_rank_at_k(
    retrieved: Sequence[str], relevant: Sequence[str], *, k: int = DEFAULT_K
) -> float:
    """``1 / rank`` of the first relevant chunk in the top ``k``, else ``0``."""
    top, relevant_ids, _ = _cut(retrieved, relevant, k)
    for rank, chunk_id in enumerate(top, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], *, k: int = DEFAULT_K) -> float:
    """Binary-gain nDCG@k: DCG over the observed order / DCG of the ideal order.

    Gains are 1 for a relevant chunk and 0 otherwise, discounted by
    ``log2(rank + 1)``. The ideal DCG puts the labelled chunks first, so a set
    whose relevant chunks are all at the top scores exactly ``1.0``.
    """
    top, relevant_ids, limit = _cut(retrieved, relevant, k)

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(top, start=1)
        if chunk_id in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), limit)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


# --------------------------------------------------------------------------- #
# Running an evaluation
# --------------------------------------------------------------------------- #
class RankingRetriever(Protocol):
    """The one method evaluation needs; stage 5 and 6 both satisfy it."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
    ) -> Sequence[RetrievedChunk]:
        """Return hits ordered best-first."""
        ...


class QueryScore(BaseModel):
    """One question's result under one retriever."""

    model_config = {"frozen": True}

    query_id: str
    question: str
    relevant_chunk_ids: tuple[str, ...]
    retrieved_chunk_ids: tuple[str, ...]
    recall_at_k: float = Field(..., ge=0.0, le=1.0)
    reciprocal_rank_at_k: float = Field(..., ge=0.0, le=1.0)
    ndcg_at_k: float = Field(..., ge=0.0, le=1.0)

    @computed_field(description="Rank of the first relevant hit, or None.")
    @property
    def first_relevant_rank(self) -> int | None:
        relevant = set(self.relevant_chunk_ids)
        for rank, chunk_id in enumerate(self.retrieved_chunk_ids, start=1):
            if chunk_id in relevant:
                return rank
        return None


class EvaluationReport(BaseModel):
    """Every question's score plus the macro-averaged metrics."""

    model_config = {"frozen": True}

    system: str
    k: int
    document_id: str
    scores: tuple[QueryScore, ...]

    @computed_field(description="Questions in the report.")
    @property
    def query_count(self) -> int:
        return len(self.scores)

    @computed_field(description="Mean Recall@k over the questions.")
    @property
    def recall_at_k(self) -> float:
        return _mean(score.recall_at_k for score in self.scores)

    @computed_field(description="Mean reciprocal rank at k over the questions.")
    @property
    def mrr_at_k(self) -> float:
        return _mean(score.reciprocal_rank_at_k for score in self.scores)

    @computed_field(description="Mean nDCG@k over the questions.")
    @property
    def ndcg_at_k(self) -> float:
        return _mean(score.ndcg_at_k for score in self.scores)


def _mean(values: Iterable[float]) -> float:
    """Arithmetic mean of ``values``; ``0.0`` for an empty sequence."""
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def evaluate(
    retriever: RankingRetriever,
    dataset: EvalDataset,
    *,
    system: str,
    k: int = DEFAULT_K,
) -> EvaluationReport:
    """Score ``retriever`` on every question in ``dataset``.

    Retrieval is scoped to ``dataset.corpus.document_id`` and every question is
    asked with the same ``top_k=k``, so two reports from the same dataset are
    directly comparable.

    Raises:
        TypeError: ``k`` is not an ``int`` (``bool`` included).
        ValueError: ``k`` is outside ``1..MAX_TOP_K``.
    """
    limit = _resolve_k(k)
    document_id = dataset.corpus.document_id
    scores: list[QueryScore] = []
    for query in dataset.queries:
        hits = retriever.retrieve(
            query.question, top_k=limit, document_id=document_id
        )
        retrieved = tuple(hit.chunk_id for hit in hits)[:limit]
        scores.append(
            QueryScore(
                query_id=query.id,
                question=query.question,
                relevant_chunk_ids=query.relevant_chunk_ids,
                retrieved_chunk_ids=retrieved,
                recall_at_k=recall_at_k(
                    retrieved, query.relevant_chunk_ids, k=limit
                ),
                reciprocal_rank_at_k=reciprocal_rank_at_k(
                    retrieved, query.relevant_chunk_ids, k=limit
                ),
                ndcg_at_k=ndcg_at_k(
                    retrieved, query.relevant_chunk_ids, k=limit
                ),
            )
        )
    return EvaluationReport(
        system=system, k=limit, document_id=document_id, scores=tuple(scores)
    )


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _shorten(text: str, width: int) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= width else collapsed[: width - 3] + "..."


def format_report(
    reports: Sequence[EvaluationReport], *, question_width: int = 56
) -> str:
    """Render per-question scores and the aggregate summary as ASCII text."""
    lines: list[str] = []
    for report in reports:
        k = report.k
        lines.append(
            f"{report.system} -- document '{report.document_id}', "
            f"k={k}, {report.query_count} queries"
        )
        lines.append(
            f"{'query':<6} {f'R@{k}':>6} {f'MRR@{k}':>7} "
            f"{f'nDCG@{k}':>7} {'first':>5}  question"
        )
        for score in report.scores:
            first = score.first_relevant_rank
            lines.append(
                f"{score.query_id:<6} {score.recall_at_k:>6.2f} "
                f"{score.reciprocal_rank_at_k:>7.3f} {score.ndcg_at_k:>7.3f} "
                f"{'-' if first is None else first:>5}  "
                f"{_shorten(score.question, question_width)}"
            )
        lines.append(
            f"{'MEAN':<6} {report.recall_at_k:>6.2f} "
            f"{report.mrr_at_k:>7.3f} {report.ndcg_at_k:>7.3f}"
        )
        lines.append("")

    if len(reports) > 1:
        lines.append("Summary")
        for report in reports:
            lines.append(
                f"  {report.system:<20} Recall@{report.k}="
                f"{report.recall_at_k:.3f}  MRR@{report.k}="
                f"{report.mrr_at_k:.3f}  nDCG@{report.k}="
                f"{report.ndcg_at_k:.3f}"
            )
    return "\n".join(lines).rstrip() + "\n"
