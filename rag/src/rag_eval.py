"""End-to-end RAG evaluation — stage 9 of the Metacog pipeline.

Scores the whole answer path (stage 6 retrieval, stage 7 reranking, stage 8
generation) against a hand-labelled question set, with deterministic,
rule-based checks::

    eval/generation_queries.json
        question + answerability + expected_answer + supporting_chunk_ids
        + key_points + focus_terms
                  │
                  ▼
    PipelineAnswerRunner.run(question)      -- stage 8, unchanged
                  │  GeneratedAnswer + the reranked hits + per-stage timings
                  ▼
    score_query()  -- lexical checks, no judge model
        faithfulness          claims supported by the supplied chunks
        answer relevance      question focus terms present in the answer
        citation precision    the cited page supports the sentence citing it
        citation coverage     the labelled supporting pages were cited
        key-point coverage    the hand-written key terms appear in the answer
        refusal correctness   refused exactly when the question is unanswerable
                  │
                  ▼
    RagEvaluationReport  -- per-question rows, aggregates, failure tags, latency

Design notes
------------
* **Labels are hand-written, never generated.** ``eval/generation_queries.json``
  holds the question, the expected answer, the chunk ids that answer it, short
  key points, the question's focus terms and the evidence passage. Every
  supporting chunk id was checked against the chunk text at the recorded
  geometry (500/100 characters, 287 chunks, the same corpus the stage-5/6/7
  benchmark uses), and the corpus hash and chunk count are validated by the
  runner before anything is scored. Existing retrieval labels are untouched:
  this is a second dataset, not a rewrite of ``retrieval_queries.json``.
* **Answerability is labelled, not inferred.** A question is ``answerable``,
  ``partially_answerable`` (the corpus answers only part of it, and the
  missing part is recorded) or ``unanswerable`` (nothing in the corpus
  supports an answer). Unanswerable questions carry no supporting chunks or
  key points, so a refusal can be scored exactly.
* **Every metric is deterministic and rule-based.** No judge model is used, so
  two runs on the same answers give the same numbers and no evaluation spends
  API tokens or varies with a model. The checks are lexical: tokens are
  lower-cased, split, stop-worded and crudely stemmed, and a claim is
  "supported" when at least :data:`CLAIM_SUPPORT_THRESHOLD` of its content
  tokens occur in the supplied context. That measures overlap, not entailment
  — a paraphrase with different vocabulary is under-credited, and a claim
  assembled from context words in the wrong order is over-credited. The README
  states this limitation; the metrics are comparable across runs of this
  pipeline, not interchangeable with an NLI or LLM-judge score.
* **Faithfulness reads the supplied context, not the whole corpus.** Claims
  are the answer's sentences (citations stripped), and support is measured
  against the chunks that were actually given to the model, so an answer that
  cites a fact the model was never shown scores as unsupported.
* **Citation precision is page-level and sentence-level.** The pipeline cites
  ``document_id`` and ``page_number``, so each ``[Source: ...]`` is attributed
  to the sentence that contains it, and the sentence must overlap the supplied
  chunk text of that page. A citation of a page that was not supplied is
  impossible by then (stage 8 removes it) but still counts as unsupported if
  one appears.
* **Citation coverage uses the labelled pages.** Supporting chunk ids are
  mapped to ``(document_id, page_number)`` pairs, because that is the citation
  granularity the pipeline can express; a page counts as covered when any
  verified citation names it.
* **Refusal accuracy is two-sided.** An answerable question that is refused is
  an incorrect refusal; an unanswerable question that is answered is a missed
  refusal. Both are counted separately so a permissive system cannot look good
  by never refusing, or a timid one by always refusing.
* **Latency is measured per stage from one pass.** The runner wraps the hybrid
  retriever, the reranker and the language model in transparent timing
  proxies; the generator itself is untouched, so the decomposition comes from
  the same single answer call: retrieval is the hybrid time, reranking is the
  reranker time minus the hybrid time inside it, generation is the model call,
  and total is the whole ``answer()`` call including prompt building and
  citation checks.
* **Failures are classified, not just counted.** ``retrieval_miss`` means a
  labelled chunk was never supplied (the reranker cannot fix recall);
  ``generation_gap`` means the supporting chunks were supplied but the answer
  missed a key point; ``unsupported_claim``, ``citation_error``,
  ``citation_gap``, ``incorrect_refusal``, ``missed_refusal`` and
  ``generation_error`` cover the remaining modes. A question can carry several
  tags.
* **The runner is injectable.** :func:`evaluate_answers` only calls
  ``runner.run(...)`` and scores what comes back, so tests script the answers
  and the context instead of loading models or calling the API.

Example
-------
>>> from src.llm_service import LLMService
>>> from src.hybrid_retriever import HybridRetriever
>>> from src.rag_eval import (
...     PipelineAnswerRunner, evaluate_answers, format_report,
...     load_generation_dataset,
... )
>>> dataset = load_generation_dataset("eval/generation_queries.json")
>>> runner = PipelineAnswerRunner(HybridRetriever(), LLMService())
>>> report = evaluate_answers(runner, dataset, system="RAG (stages 6-8)")
>>> print(format_report(report))
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from time import perf_counter, sleep
from typing import Literal, Protocol

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    computed_field,
    field_validator,
    model_validator,
)

from src.answer_generator import (
    CITATION_PATTERN,
    GeneratedAnswer,
    MissingCitationError,
    RAGAnswerGenerator,
)
from src.hybrid_retriever import DEFAULT_CANDIDATE_K, HybridRetriever
from src.llm_service import (
    LLMRequestError,
    LLMResponseError,
    TextGenerator,
)
from src.reranker import (
    DEFAULT_RERANK_BATCH_SIZE,
    RERANK_MODEL_NAME,
    CrossEncoderReranker,
    RerankedChunk,
)
from src.prompts import INSUFFICIENT_CONTEXT_ANSWER
from src.retrieval_eval import (
    CorpusSpec,
    DatasetError,
    EvalDataset,
    EvalQuery,
)
from src.retriever import DEFAULT_TOP_K, MAX_TOP_K, Retriever, RetrievedChunk

__all__ = [
    "CLAIM_SUPPORT_THRESHOLD",
    "DEFAULT_GENERATION_DATASET_PATH",
    "FAILURE_TAGS",
    "KEY_POINT_SUPPORT_THRESHOLD",
    "MIN_CLAIM_TOKENS",
    "AnswerRun",
    "Answerability",
    "CitationCheck",
    "GenerationDataset",
    "GenerationQuery",
    "PipelineAnswerRunner",
    "QueryEvaluation",
    "RagEvaluationReport",
    "TimedHybridRetriever",
    "TimedLLM",
    "TimedReranker",
    "as_retrieval_dataset",
    "content_tokens",
    "evaluate_answers",
    "format_report",
    "load_generation_dataset",
    "score_query",
    "split_claims",
    "split_sentences",
    "support_ratio",
    "tokenize",
]

#: Where the shipped answer benchmark lives, relative to the rag/ module root.
DEFAULT_GENERATION_DATASET_PATH = Path("eval/generation_queries.json")

#: Share of a claim's content tokens that must occur in the context for the
#: claim to count as supported. Lexical overlap, not entailment.
CLAIM_SUPPORT_THRESHOLD = 0.6

#: Share of a hand-written key point's tokens that must occur in the answer.
KEY_POINT_SUPPORT_THRESHOLD = 0.7

#: A claim shorter than this many content tokens ("Yes.") is not scored.
MIN_CLAIM_TOKENS = 3

#: Every failure tag the report can emit, in reporting order.
FAILURE_TAGS = (
    "generation_error",
    "empty_retrieval",
    "retrieval_miss",
    "generation_gap",
    "unsupported_claim",
    "citation_error",
    "citation_gap",
    "incorrect_refusal",
    "missed_refusal",
)

#: Words that carry no evidence; they never count towards support.
STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because
    been before being below between both but by can could did do does doing
    down during each few for from further had has have having he her here hers
    herself him himself his how i if in into is it its itself just me more most
    my myself no nor not now of off on once only or other our ours ourselves
    out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up
    very was we were what when where which while who whom why will with would
    you your yours yourself yourselves""".split()
)

_CHUNK_ID = re.compile(r"^[^:\s]+:[1-9]\d*:[1-9]\d*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_STEMS = ("ing", "ed", "es", "s")

Answerability = Literal["answerable", "partially_answerable", "unanswerable"]


# --------------------------------------------------------------------------- #
# Text analysis (deterministic, no model)
# --------------------------------------------------------------------------- #
def _stem(word: str) -> str:
    """Crude suffix stripping, so "recomputing" and "recomputed" agree.

    It is deliberately not a real stemmer: it only needs to make the frequent
    inflectional forms of a word compare equal. ``ss`` is left alone so
    "loss" does not become "los", and a stem shorter than three characters is
    rejected so "cars" still differs from "car" only by the plural.
    """
    for suffix in _STEMS:
        if not word.endswith(suffix):
            continue
        if suffix == "s" and word.endswith("ss"):
            continue
        stem = word[: -len(suffix)]
        if len(stem) >= 3:
            return stem
    return word


def tokenize(text: str) -> list[str]:
    """Lower-cased, stemmed tokens of ``text``, punctuation dropped.

    Raises:
        TypeError: ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    return [_stem(word) for word in re.findall(r"[a-z0-9]+", text.lower())]


def content_tokens(text: str) -> list[str]:
    """Tokens of ``text`` without stop words or single characters."""
    return [
        token
        for token in tokenize(text)
        if token not in STOPWORDS and len(token) > 1
    ]


def support_ratio(claim: str, context: str) -> float:
    """Share of ``claim``'s content tokens that occur in ``context``.

    ``1.0`` when the claim has no content tokens (nothing to support).
    """
    claim_tokens = content_tokens(claim)
    if not claim_tokens:
        return 1.0
    return _support_ratio_tokens(claim_tokens, set(content_tokens(context)))


def _support_ratio_tokens(
    claim_tokens: Sequence[str], context_tokens: set[str]
) -> float:
    """Share of ``claim_tokens`` present in an already-tokenised context."""
    return sum(1 for token in claim_tokens if token in context_tokens) / len(
        claim_tokens
    )


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into non-blank sentences (citations kept)."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    parts = (part.strip() for part in _SENTENCE_END.split(text))
    return [part for part in parts if part]


def _is_refusal_sentence(text: str) -> bool:
    """Whether ``text`` is the stage-8 refusal sentence.

    The refusal is not a factual claim about the corpus, so it is never
    counted against faithfulness even when it is appended to a real answer
    (``partially_answerable`` questions often get both).
    """
    return " ".join(text.lower().split()).rstrip(".") == " ".join(
        INSUFFICIENT_CONTEXT_ANSWER.lower().split()
    ).rstrip(".")


def split_claims(text: str) -> list[str]:
    """The answer's claims: sentences without citations worth scoring.

    A sentence is dropped when it carries fewer than :data:`MIN_CLAIM_TOKENS`
    content tokens (which removes list markers and bare citations) or when it
    is the stage-8 refusal sentence, which asserts nothing about the corpus.
    """
    claims: list[str] = []
    for sentence in split_sentences(CITATION_PATTERN.sub("", text)):
        if _is_refusal_sentence(sentence):
            continue
        if len(content_tokens(sentence)) >= MIN_CLAIM_TOKENS:
            claims.append(sentence)
    return claims


def _chunk_page(chunk_id: str) -> tuple[str, int]:
    """``(document_id, page_number)`` of a ``document:page:index`` chunk id."""
    document_id, page, _ = chunk_id.split(":")
    return document_id, int(page)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class GenerationQuery(BaseModel):
    """One question, its answerability label and the material to score it."""

    model_config = {"frozen": True}

    id: str = Field(..., min_length=1, description="Stable short id, e.g. g01.")
    question: str = Field(..., min_length=1, description="Natural-language question.")
    answerability: Answerability = Field(
        ..., description="Whether the corpus can answer all, part or none of it."
    )
    expected_answer: str = Field(
        default="",
        description="Hand-written reference answer; blank for unanswerable.",
    )
    supporting_chunk_ids: tuple[str, ...] = Field(
        default=(),
        description="Chunks that contain the labelled answer.",
    )
    key_points: tuple[str, ...] = Field(
        default=(),
        description="Short hand-written facts a correct answer must contain.",
    )
    focus_terms: tuple[str, ...] = Field(
        default=(),
        description="Terms the answer must mention to address the question.",
    )
    evidence: str = Field(
        default="", description="The passage that justifies the labels."
    )
    missing_part: str = Field(
        default="",
        description="For a partially answerable question: what the corpus "
        "does not cover.",
    )

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question is blank")
        return value

    @field_validator("supporting_chunk_ids")
    @classmethod
    def _chunk_ids_are_valid(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for chunk_id in value:
            if not _CHUNK_ID.match(chunk_id):
                raise ValueError(
                    f"{chunk_id!r} is not a document:page:index chunk id"
                )
        if len(set(value)) != len(value):
            raise ValueError("supporting_chunk_ids contains a duplicate")
        return value

    @model_validator(mode="after")
    def _labels_match_answerability(self) -> "GenerationQuery":
        if self.answerability == "unanswerable":
            if self.supporting_chunk_ids:
                raise ValueError(
                    f"{self.id}: an unanswerable question cannot have "
                    f"supporting chunk ids"
                )
            if self.key_points or self.expected_answer.strip():
                raise ValueError(
                    f"{self.id}: an unanswerable question cannot have key "
                    f"points or an expected answer"
                )
            if self.missing_part.strip():
                raise ValueError(
                    f"{self.id}: only a partially answerable question can "
                    f"have a missing part"
                )
            return self
        if not self.supporting_chunk_ids:
            raise ValueError(
                f"{self.id}: an answerable question needs supporting chunk ids"
            )
        if not self.key_points:
            raise ValueError(
                f"{self.id}: an answerable question needs hand-written key "
                f"points"
            )
        if not self.expected_answer.strip():
            raise ValueError(
                f"{self.id}: an answerable question needs an expected answer"
            )
        if self.answerability == "partially_answerable" and not (
            self.missing_part.strip()
        ):
            raise ValueError(
                f"{self.id}: a partially answerable question needs a "
                f"missing_part label"
            )
        if self.answerability == "answerable" and self.missing_part.strip():
            raise ValueError(
                f"{self.id}: a fully answerable question cannot have a "
                f"missing part"
            )
        return self

    @computed_field(description="Whether a refusal is the correct behaviour.")
    @property
    def expects_refusal(self) -> bool:
        return self.answerability == "unanswerable"


class GenerationDataset(BaseModel):
    """The answer benchmark: corpus provenance plus labelled questions."""

    model_config = {"frozen": True}

    version: int = Field(..., description="Schema version; currently 1.")
    name: str = Field(default="", description="Human-readable benchmark name.")
    description: str = Field(default="", description="What the set covers.")
    corpus: CorpusSpec
    queries: tuple[GenerationQuery, ...] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> "GenerationDataset":
        if self.version != 1:
            raise ValueError(f"unsupported dataset version {self.version}")
        if len({query.id for query in self.queries}) != len(self.queries):
            raise ValueError("query ids must be unique")
        for query in self.queries:
            for chunk_id in query.supporting_chunk_ids:
                if chunk_id.split(":", 1)[0] != self.corpus.document_id:
                    raise ValueError(
                        f"{query.id} labels {chunk_id!r}, which is not from "
                        f"document {self.corpus.document_id!r}"
                    )
        kinds = {query.answerability for query in self.queries}
        missing = {
            "answerable",
            "partially_answerable",
            "unanswerable",
        } - kinds
        if missing:
            raise ValueError(
                f"dataset must include every answerability kind; missing "
                f"{sorted(missing)}"
            )
        return self

    @computed_field(description="Number of labelled questions.")
    @property
    def query_count(self) -> int:
        return len(self.queries)

    @computed_field(description="Questions per answerability kind.")
    @property
    def answerability_counts(self) -> dict[str, int]:
        counts = {kind: 0 for kind in (
            "answerable",
            "partially_answerable",
            "unanswerable",
        )}
        for query in self.queries:
            counts[query.answerability] += 1
        return counts


def load_generation_dataset(
    path: str | Path = DEFAULT_GENERATION_DATASET_PATH,
) -> GenerationDataset:
    """Read and validate the answer benchmark at ``path``.

    Raises:
        DatasetError: the file is missing, is not JSON, or does not match the
            schema (including labels from another document and a label set
            that contradicts its answerability kind).
    """
    dataset_path = Path(path)
    try:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DatasetError(f"dataset not found: {dataset_path}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{dataset_path} is not valid JSON: {exc}") from exc

    try:
        return GenerationDataset.model_validate(raw)
    except ValidationError as exc:
        raise DatasetError(
            f"{dataset_path} is not a valid generation dataset:\n{exc}"
        ) from exc


def as_retrieval_dataset(dataset: GenerationDataset) -> EvalDataset:
    """The labelled subset, as a stage-5/6/7 ``EvalDataset``.

    Unanswerable questions carry no supporting chunks, so they cannot be
    scored by recall/MRR/nDCG; they are left out. The result is what the
    retrieval baselines run over, so the comparison uses this benchmark's
    labels and nothing else.

    Raises:
        DatasetError: no question in ``dataset`` has supporting chunks.
    """
    queries = tuple(
        EvalQuery(
            id=query.id,
            question=query.question,
            relevant_chunk_ids=query.supporting_chunk_ids,
            evidence=query.evidence,
        )
        for query in dataset.queries
        if query.supporting_chunk_ids
    )
    if not queries:
        raise DatasetError(
            "the dataset has no question with supporting chunks; there is "
            "nothing for a retrieval baseline to score"
        )
    return EvalDataset(
        version=1,
        name=dataset.name,
        description=(
            f"{dataset.description} (labelled subset for retrieval metrics)"
        ).strip(),
        corpus=dataset.corpus,
        queries=queries,
    )


# --------------------------------------------------------------------------- #
# Scoring one answer
# --------------------------------------------------------------------------- #
class CitationCheck(BaseModel):
    """One citation occurrence and whether its page supports its sentence."""

    model_config = {"frozen": True}

    document_id: str
    page_number: int = Field(..., ge=1)
    claim: str = Field(..., description="The sentence the citation belongs to.")
    chunk_ids: tuple[str, ...] = Field(
        ..., description="Supplied chunks on the cited page; empty if none."
    )
    supported: bool = Field(
        ..., description="Whether the cited page's text supports the claim."
    )
    overlap: float = Field(
        ..., ge=0.0, le=1.0, description="Share of the claim's tokens on the page."
    )


class AnswerRun(BaseModel):
    """One question answered by the pipeline, with the context and timings."""

    model_config = {"frozen": True}

    answer: GeneratedAnswer | None = Field(
        default=None, description="The generated answer, or None on error."
    )
    hits: tuple[RerankedChunk, ...] = Field(
        default=(), description="The chunks supplied to the model, in order."
    )
    retrieval_seconds: float | None = Field(
        default=None, ge=0.0, description="Stage-6 time for this question."
    )
    rerank_seconds: float | None = Field(
        default=None, ge=0.0, description="Stage-7 time, hybrid excluded."
    )
    generation_seconds: float | None = Field(
        default=None, ge=0.0, description="Language-model time."
    )
    total_seconds: float = Field(
        ..., ge=0.0, description="Whole answer() call, prompt and checks included."
    )
    error: str | None = Field(
        default=None, description="Answer-generation failure, if there was one."
    )


class QueryEvaluation(BaseModel):
    """One question's answer, its metrics and the failures it shows."""

    model_config = {"frozen": True}

    query_id: str
    question: str
    answerability: Answerability
    expected_answer: str
    missing_part: str
    supporting_chunk_ids: tuple[str, ...]
    retrieved_chunk_ids: tuple[str, ...]
    cited_chunk_ids: tuple[str, ...]
    answer: str
    refused: bool
    error: str | None

    claims: tuple[str, ...]
    unsupported_claims: tuple[str, ...]
    faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    key_point_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    missing_key_points: tuple[str, ...]
    missing_supporting_chunk_ids: tuple[str, ...]
    citation_checks: tuple[CitationCheck, ...]
    refusal_correct: bool

    failures: tuple[str, ...]
    retrieval_seconds: float | None
    rerank_seconds: float | None
    generation_seconds: float | None
    total_seconds: float

    @computed_field(description="Whether any failure tag was raised.")
    @property
    def passed(self) -> bool:
        return not self.failures


def _mean_optional(values: Iterable[float | None]) -> float | None:
    """Mean of the non-``None`` values, or ``None`` when all are ``None``."""
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _citation_checks(
    text: str, hits: Sequence[RerankedChunk]
) -> tuple[CitationCheck, ...]:
    """Attribute every citation to its sentence and check the cited page."""
    pages: dict[tuple[str, int], list[str]] = {}
    chunk_ids: dict[tuple[str, int], list[str]] = {}
    for hit in hits:
        key = (hit.document_id, hit.page_number)
        pages.setdefault(key, []).append(hit.text)
        chunk_ids.setdefault(key, []).append(hit.chunk_id)

    checks: list[CitationCheck] = []
    for sentence in split_sentences(text):
        matches = list(CITATION_PATTERN.finditer(sentence))
        if not matches:
            continue
        claim = CITATION_PATTERN.sub("", sentence).strip()
        claim_tokens = content_tokens(claim)
        for match in matches:
            document_id = match.group("document").strip()
            page_number = int(match.group("page"))
            key = (document_id, page_number)
            page_text = pages.get(key)
            if page_text is None or not claim_tokens:
                overlap = 0.0
            else:
                overlap = _support_ratio_tokens(
                    claim_tokens, set(content_tokens(" ".join(page_text)))
                )
            checks.append(
                CitationCheck(
                    document_id=document_id,
                    page_number=page_number,
                    claim=claim,
                    chunk_ids=tuple(chunk_ids.get(key, ())),
                    supported=overlap >= CLAIM_SUPPORT_THRESHOLD,
                    overlap=overlap,
                )
            )
    return tuple(checks)


def score_query(query: GenerationQuery, run: AnswerRun) -> QueryEvaluation:
    """Score one answered question with the deterministic checks.

    The answer, the context it was given and the timings all come from
    ``run``; nothing here retrieves, generates or consults the database.
    """
    if run.error is not None or run.answer is None:
        return QueryEvaluation(
            query_id=query.id,
            question=query.question,
            answerability=query.answerability,
            expected_answer=query.expected_answer,
            missing_part=query.missing_part,
            supporting_chunk_ids=query.supporting_chunk_ids,
            retrieved_chunk_ids=(),
            cited_chunk_ids=(),
            answer="",
            refused=False,
            error=run.error or "the pipeline returned no answer",
            claims=(),
            unsupported_claims=(),
            faithfulness=None,
            answer_relevance=None,
            citation_precision=None,
            citation_coverage=None,
            key_point_coverage=None,
            missing_key_points=query.key_points,
            missing_supporting_chunk_ids=query.supporting_chunk_ids,
            citation_checks=(),
            refusal_correct=False,
            failures=("generation_error",),
            retrieval_seconds=run.retrieval_seconds,
            rerank_seconds=run.rerank_seconds,
            generation_seconds=run.generation_seconds,
            total_seconds=run.total_seconds,
        )

    answer = run.answer
    refused = not answer.answered_from_context
    hits_by_id = {hit.chunk_id: hit for hit in run.hits}
    supplied_ids = tuple(source.chunk_id for source in answer.sources)
    supplied_hits = [
        hits_by_id[chunk_id] for chunk_id in supplied_ids if chunk_id in hits_by_id
    ]
    context_text = "\n".join(hit.text for hit in supplied_hits)
    context_tokens = set(content_tokens(context_text))

    # A refusal makes no factual claim, so faithfulness does not apply to it:
    # scoring its boilerplate against the context would report a failure for
    # exactly the behaviour the system is supposed to show.
    claims = [] if refused else split_claims(answer.answer)
    supported_claims: list[str] = []
    unsupported_claims: list[str] = []
    for claim in claims:
        ratio = _support_ratio_tokens(content_tokens(claim), context_tokens)
        if ratio >= CLAIM_SUPPORT_THRESHOLD:
            supported_claims.append(claim)
        else:
            unsupported_claims.append(claim)
    faithfulness = len(supported_claims) / len(claims) if claims else None

    citation_checks = _citation_checks(answer.answer, supplied_hits)
    if citation_checks:
        citation_precision = sum(
            1 for check in citation_checks if check.supported
        ) / len(citation_checks)
    else:
        citation_precision = None

    supporting_pages = {_chunk_page(chunk_id) for chunk_id in query.supporting_chunk_ids}
    cited_pages = {
        (check.document_id, check.page_number) for check in citation_checks
    }
    citation_coverage = (
        len(supporting_pages & cited_pages) / len(supporting_pages)
        if supporting_pages and not refused
        else None
    )

    answer_tokens = set(content_tokens(answer.answer))
    if refused:
        answer_relevance = None if query.expects_refusal else 0.0
        key_point_coverage = None if query.expects_refusal else 0.0
        missing_key_points = query.key_points
    else:
        focus = [term for term in query.focus_terms if content_tokens(term)]
        answer_relevance = (
            sum(
                1
                for term in focus
                if set(content_tokens(term)) <= answer_tokens
            )
            / len(focus)
            if focus
            else None
        )
        covered = [
            point
            for point in query.key_points
            if _support_ratio_tokens(content_tokens(point), answer_tokens)
            >= KEY_POINT_SUPPORT_THRESHOLD
        ]
        key_point_coverage = (
            len(covered) / len(query.key_points) if query.key_points else None
        )
        missing_key_points = tuple(
            point for point in query.key_points if point not in covered
        )

    missing_supporting = tuple(
        chunk_id
        for chunk_id in query.supporting_chunk_ids
        if chunk_id not in supplied_ids
    )

    failures: list[str] = []
    if query.expects_refusal and not refused:
        failures.append("missed_refusal")
    if not query.expects_refusal and refused:
        failures.append("incorrect_refusal")
    if not query.expects_refusal and not supplied_ids:
        failures.append("empty_retrieval")
    if missing_supporting:
        failures.append("retrieval_miss")
    if (
        not refused
        and not query.expects_refusal
        and not missing_supporting
        and key_point_coverage is not None
        and key_point_coverage < 1.0
    ):
        failures.append("generation_gap")
    if unsupported_claims:
        failures.append("unsupported_claim")
    if citation_precision is not None and citation_precision < 1.0:
        failures.append("citation_error")
    if citation_coverage is not None and citation_coverage < 1.0:
        failures.append("citation_gap")

    return QueryEvaluation(
        query_id=query.id,
        question=query.question,
        answerability=query.answerability,
        expected_answer=query.expected_answer,
        missing_part=query.missing_part,
        supporting_chunk_ids=query.supporting_chunk_ids,
        retrieved_chunk_ids=supplied_ids,
        cited_chunk_ids=tuple(
            source.chunk_id for source in answer.sources if source.cited
        ),
        answer=answer.answer,
        refused=refused,
        error=None,
        claims=tuple(claims),
        unsupported_claims=tuple(unsupported_claims),
        faithfulness=faithfulness,
        answer_relevance=answer_relevance,
        citation_precision=citation_precision,
        citation_coverage=citation_coverage,
        key_point_coverage=key_point_coverage,
        missing_key_points=missing_key_points,
        missing_supporting_chunk_ids=missing_supporting,
        citation_checks=citation_checks,
        refusal_correct=(refused == query.expects_refusal),
        failures=tuple(failures),
        retrieval_seconds=run.retrieval_seconds,
        rerank_seconds=run.rerank_seconds,
        generation_seconds=run.generation_seconds,
        total_seconds=run.total_seconds,
    )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
class RagEvaluationReport(BaseModel):
    """Every question's evaluation plus the aggregates the benchmark reports."""

    model_config = {"frozen": True}

    system: str
    model_name: str
    k: int
    candidate_k: int
    document_id: str
    results: tuple[QueryEvaluation, ...]

    @computed_field(description="Questions in the report.")
    @property
    def query_count(self) -> int:
        return len(self.results)

    @computed_field(description="Mean faithfulness over answers with claims.")
    @property
    def faithfulness(self) -> float | None:
        return _mean_optional(result.faithfulness for result in self.results)

    @computed_field(description="Mean answer relevance over scored answers.")
    @property
    def answer_relevance(self) -> float | None:
        return _mean_optional(result.answer_relevance for result in self.results)

    @computed_field(description="Mean citation precision over cited answers.")
    @property
    def citation_precision(self) -> float | None:
        return _mean_optional(
            result.citation_precision for result in self.results
        )

    @computed_field(description="Mean citation coverage over answerable questions.")
    @property
    def citation_coverage(self) -> float | None:
        return _mean_optional(result.citation_coverage for result in self.results)

    @computed_field(description="Mean key-point coverage over answered questions.")
    @property
    def key_point_coverage(self) -> float | None:
        return _mean_optional(
            result.key_point_coverage for result in self.results
        )

    @computed_field(description="Share of questions with the right refusal behaviour.")
    @property
    def refusal_accuracy(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for result in self.results if result.refusal_correct) / len(
            self.results
        )

    @computed_field(description="Answerable questions the system refused.")
    @property
    def incorrect_refusals(self) -> int:
        return sum(
            1 for result in self.results if "incorrect_refusal" in result.failures
        )

    @computed_field(description="Unanswerable questions the system answered.")
    @property
    def missed_refusals(self) -> int:
        return sum(
            1 for result in self.results if "missed_refusal" in result.failures
        )

    @computed_field(description="Questions per answerability kind.")
    @property
    def answerability_counts(self) -> dict[str, int]:
        counts = {kind: 0 for kind in (
            "answerable",
            "partially_answerable",
            "unanswerable",
        )}
        for result in self.results:
            counts[result.answerability] += 1
        return counts

    @computed_field(description="Questions carrying each failure tag.")
    @property
    def failure_counts(self) -> dict[str, int]:
        counts = {tag: 0 for tag in FAILURE_TAGS}
        for result in self.results:
            for tag in result.failures:
                counts[tag] = counts.get(tag, 0) + 1
        return counts

    @computed_field(description="Questions with no failure tag.")
    @property
    def passed(self) -> int:
        return sum(1 for result in self.results if result.passed)

    @computed_field(description="Mean stage-6 retrieval time per question.")
    @property
    def mean_retrieval_seconds(self) -> float | None:
        return _mean_optional(result.retrieval_seconds for result in self.results)

    @computed_field(description="Mean stage-7 reranking time per question.")
    @property
    def mean_rerank_seconds(self) -> float | None:
        return _mean_optional(result.rerank_seconds for result in self.results)

    @computed_field(description="Mean language-model time per question.")
    @property
    def mean_generation_seconds(self) -> float | None:
        return _mean_optional(result.generation_seconds for result in self.results)

    @computed_field(description="Mean whole answer call per question.")
    @property
    def mean_total_seconds(self) -> float:
        if not self.results:
            return 0.0
        return sum(result.total_seconds for result in self.results) / len(
            self.results
        )


def evaluate_answers(
    runner: "AnswerRunner",
    dataset: GenerationDataset,
    *,
    system: str,
    k: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
) -> RagEvaluationReport:
    """Run ``runner`` over every question and score the answers.

    Args:
        runner: anything satisfying :class:`AnswerRunner`; the real one is
            :class:`PipelineAnswerRunner`, tests script the answers.
        dataset: the validated answer benchmark.
        system: name of the evaluated system, for the report.
        k: reranked chunks used as context per question (``1..MAX_TOP_K``).
        candidate_k: candidates taken from stage 6 before reranking.

    Returns:
        The per-question evaluations and their aggregates.

    Raises:
        TypeError: ``k``/``candidate_k`` is not an int (``bool`` included).
        ValueError: either count is outside ``1..MAX_TOP_K``.
    """
    limit = Retriever._resolve_top_k(k)
    candidates = Retriever._resolve_top_k(
        candidate_k, default=DEFAULT_CANDIDATE_K, name="candidate_k"
    )
    document_id = dataset.corpus.document_id

    results: list[QueryEvaluation] = []
    for query in dataset.queries:
        run = runner.run(
            query.question,
            document_id=document_id,
            top_k=limit,
            candidate_k=candidates,
        )
        results.append(score_query(query, run))

    return RagEvaluationReport(
        system=system,
        model_name=runner.model_name,
        k=limit,
        candidate_k=candidates,
        document_id=document_id,
        results=tuple(results),
    )


# --------------------------------------------------------------------------- #
# Running the real pipeline
# --------------------------------------------------------------------------- #
class AnswerRunner(Protocol):
    """The one method evaluation needs; tests return scripted answers."""

    model_name: str

    def run(
        self,
        question: str,
        *,
        document_id: str | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
    ) -> AnswerRun:
        """Answer one question and report its context, timings and status."""
        ...


class TimedHybridRetriever:
    """``HybridRetriever`` behind a stopwatch; the algorithm is untouched."""

    def __init__(self, hybrid: HybridRetriever) -> None:
        self.inner = hybrid
        self.last_seconds: float | None = None

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        started = perf_counter()
        try:
            return self.inner.retrieve(
                query, top_k=top_k, document_id=document_id
            )
        finally:
            self.last_seconds = perf_counter() - started


class TimedReranker:
    """``CrossEncoderReranker`` behind a stopwatch, keeping the last hits."""

    def __init__(
        self, reranker: CrossEncoderReranker, hybrid: TimedHybridRetriever
    ) -> None:
        self.inner = reranker
        self.hybrid = hybrid
        self.last_seconds: float | None = None
        self.last_hits: tuple[RerankedChunk, ...] = ()

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
        candidate_k: int | None = None,
    ) -> list[RerankedChunk]:
        started = perf_counter()
        try:
            hits = self.inner.retrieve(
                query,
                top_k=top_k,
                document_id=document_id,
                candidate_k=candidate_k,
            )
        finally:
            self.last_seconds = perf_counter() - started
        self.last_hits = tuple(hits)
        return hits

    @property
    def rerank_only_seconds(self) -> float | None:
        """Reranking time with the hybrid retrieval nested inside it removed."""
        if self.last_seconds is None:
            return None
        return max(0.0, self.last_seconds - (self.hybrid.last_seconds or 0.0))


class TimedLLM:
    """A ``TextGenerator`` behind a stopwatch."""

    def __init__(self, llm: TextGenerator) -> None:
        self.inner = llm
        self.model_name = llm.model_name
        self.last_seconds: float | None = None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        started = perf_counter()
        try:
            return self.inner.generate(
                system_prompt,
                user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        finally:
            self.last_seconds = perf_counter() - started


class PipelineAnswerRunner:
    """Runs stage 8 unchanged and measures stages 6, 7 and 8 separately."""

    def __init__(
        self,
        hybrid: HybridRetriever,
        llm: TextGenerator,
        *,
        rerank_model: str = RERANK_MODEL_NAME,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
        retries: int = 0,
        retry_backoff: float = 5.0,
    ) -> None:
        """Wire the instrumented pipeline.

        Args:
            hybrid: the stage-6 retriever, used as-is.
            llm: the stage-8 language model (``LLMService`` or a stand-in).
            rerank_model: cross-encoder for stage 7.
            candidate_k: candidates reranked per question.
            batch_size: pairs per cross-encoder forward pass.
            retries: how many times a rate-limited (HTTP 429) question is
                retried; a benchmark over a free tier would otherwise lose
                questions to the token-per-minute limit.
            retry_backoff: seconds before the first retry, doubled each time.

        Raises:
            TypeError: ``retries``/``retry_backoff`` has the wrong type.
            ValueError: either is negative.
        """
        if isinstance(retries, bool) or not isinstance(retries, int):
            raise TypeError(
                f"retries must be an int, got {type(retries).__name__}"
            )
        if retries < 0:
            raise ValueError(f"retries must be >= 0, got {retries}")
        if isinstance(retry_backoff, bool) or not isinstance(
            retry_backoff, (int, float)
        ):
            raise TypeError(
                f"retry_backoff must be a number, got "
                f"{type(retry_backoff).__name__}"
            )
        if float(retry_backoff) < 0.0:
            raise ValueError(
                f"retry_backoff must be >= 0, got {retry_backoff}"
            )
        self.retries = retries
        self.retry_backoff = float(retry_backoff)
        self.timed_hybrid = TimedHybridRetriever(hybrid)
        self.timed_reranker = TimedReranker(
            CrossEncoderReranker(
                self.timed_hybrid,
                model_name=rerank_model,
                batch_size=batch_size,
                default_candidate_k=candidate_k,
            ),
            self.timed_hybrid,
        )
        self.timed_llm = TimedLLM(llm)
        self.model_name = self.timed_llm.model_name
        self.last_attempts = 1
        self.generator = RAGAnswerGenerator(
            self.timed_reranker,  # type: ignore[arg-type]
            self.timed_llm,
            default_candidate_k=candidate_k,
        )

    def run(
        self,
        question: str,
        *,
        document_id: str | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
    ) -> AnswerRun:
        """Answer one question; a generation failure becomes an ``AnswerRun``.

        A failing model call or an answer without a verifiable citation is
        recorded on the run (``error``) instead of aborting the benchmark, so
        one bad question cannot hide the other results. A rate-limited call
        (HTTP 429) is retried up to ``retries`` times with exponential
        backoff; the whole answer call is repeated, so the reported total time
        includes any wait. Retrieval and database failures are not caught: if
        the pipeline is broken, the run stops.
        """
        started = perf_counter()
        answer: GeneratedAnswer | None = None
        error: BaseException | None = None
        attempts = 0
        while True:
            attempts += 1
            self.timed_hybrid.last_seconds = None
            self.timed_reranker.last_seconds = None
            self.timed_reranker.last_hits = ()
            self.timed_llm.last_seconds = None
            try:
                answer = self.generator.answer(
                    question,
                    document_id=document_id,
                    top_k=top_k,
                    candidate_k=candidate_k,
                )
                error = None
            except (
                MissingCitationError,
                LLMRequestError,
                LLMResponseError,
            ) as exc:
                answer = None
                error = exc

            rate_limited = (
                isinstance(error, LLMRequestError) and error.status == 429
            )
            if not rate_limited or attempts > self.retries:
                break
            sleep(self.retry_backoff * (2 ** (attempts - 1)))

        retrieval_seconds = self.timed_hybrid.last_seconds
        rerank_total = self.timed_reranker.last_seconds
        self.last_attempts = attempts
        return AnswerRun(
            answer=answer,
            hits=self.timed_reranker.last_hits,
            retrieval_seconds=retrieval_seconds,
            rerank_seconds=(
                None
                if rerank_total is None
                else max(0.0, rerank_total - (retrieval_seconds or 0.0))
            ),
            generation_seconds=self.timed_llm.last_seconds,
            total_seconds=perf_counter() - started,
            error=None if error is None else f"{type(error).__name__}: {error}",
        )


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _shorten(text: str, width: int) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= width else collapsed[: width - 3] + "..."


def _score(value: float | None) -> str:
    return "  -" if value is None else f"{value:.2f}"


def format_report(
    report: RagEvaluationReport, *, question_width: int = 42
) -> str:
    """Render per-question rows, aggregates and failures as ASCII text."""
    lines = [
        f"{report.system} -- model '{report.model_name}', document "
        f"'{report.document_id}', k={report.k}, candidate_k="
        f"{report.candidate_k}, {report.query_count} questions",
        f"{'query':<6} {'kind':<4} {'faith':>5} {'relev':>5} {'citP':>5} "
        f"{'citC':>5} {'keyP':>5} {'ref':>3} {'sec':>6}  failures",
    ]
    kinds = {
        "answerable": "A",
        "partially_answerable": "P",
        "unanswerable": "U",
    }
    for result in report.results:
        lines.append(
            f"{result.query_id:<6} {kinds[result.answerability]:<4} "
            f"{_score(result.faithfulness):>5} "
            f"{_score(result.answer_relevance):>5} "
            f"{_score(result.citation_precision):>5} "
            f"{_score(result.citation_coverage):>5} "
            f"{_score(result.key_point_coverage):>5} "
            f"{'ok' if result.refusal_correct else 'no':>3} "
            f"{result.total_seconds:>6.2f}  {','.join(result.failures) or '-'}"
        )

    def mean(values: Iterable[float | None]) -> str:
        return _score(_mean_optional(values))

    lines.append(
        f"{'MEAN':<6} {'':<4} {mean(r.faithfulness for r in report.results):>5} "
        f"{mean(r.answer_relevance for r in report.results):>5} "
        f"{mean(r.citation_precision for r in report.results):>5} "
        f"{mean(r.citation_coverage for r in report.results):>5} "
        f"{mean(r.key_point_coverage for r in report.results):>5} "
        f"{report.passed:>3}/{report.query_count}"
    )
    lines.append("")
    lines.append(f"Aggregates ({report.query_count} questions)")
    lines.append(
        f"  faithfulness          {_score(report.faithfulness)}  "
        f"(claims supported by the supplied chunks)"
    )
    lines.append(
        f"  answer relevance      {_score(report.answer_relevance)}  "
        f"(focus terms present in the answer)"
    )
    lines.append(
        f"  citation precision    {_score(report.citation_precision)}  "
        f"(cited pages that support their sentence)"
    )
    lines.append(
        f"  citation coverage     {_score(report.citation_coverage)}  "
        f"(labelled supporting pages cited)"
    )
    lines.append(
        f"  key-point coverage    {_score(report.key_point_coverage)}  "
        f"(hand-written key terms present)"
    )
    lines.append(
        f"  refusal accuracy      {report.refusal_accuracy:.2f}  "
        f"({report.incorrect_refusals} incorrect, "
        f"{report.missed_refusals} missed)"
    )
    lines.append(f"  questions with no failure: {report.passed}/{report.query_count}")
    lines.append("")
    lines.append("Failures")
    for tag in FAILURE_TAGS:
        lines.append(f"  {tag:<18} {report.failure_counts[tag]:>3}")
    lines.append("")
    lines.append("Latency (mean per question, seconds)")
    lines.append(f"  retrieval             {_seconds(report.mean_retrieval_seconds)}")
    lines.append(f"  reranking             {_seconds(report.mean_rerank_seconds)}")
    lines.append(f"  generation            {_seconds(report.mean_generation_seconds)}")
    lines.append(f"  total response        {report.mean_total_seconds:.3f}")
    lines.append("")
    lines.append("Questions")
    for result in report.results:
        lines.append(
            f"  {result.query_id} [{kinds[result.answerability]}] "
            f"{_shorten(result.question, question_width)}"
        )
        if result.error:
            lines.append(f"        error: {result.error}")
            continue
        if result.answer:
            lines.append(f"        answer: {_shorten(result.answer, 96)}")
        if result.missing_supporting_chunk_ids:
            lines.append(
                f"        missing chunks: "
                f"{', '.join(result.missing_supporting_chunk_ids)}"
            )
        if result.missing_key_points and not result.refused:
            lines.append(
                f"        missed key points: {'; '.join(result.missing_key_points)}"
            )
    return "\n".join(lines).rstrip() + "\n"


def _seconds(value: float | None) -> str:
    return "    -" if value is None else f"{value:.3f}"
