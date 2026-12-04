"""Grounded answer generation — stage 8 of the Metacog RAG pipeline.

Turns a question into an answer that is written from the retrieved chunks and
cites them, by running the pipeline the earlier stages measured and sending
the top chunks to the language model::

    "how is layer norm computed?"
               │
               ▼
    CrossEncoderReranker.retrieve(candidate_k=20)   -- stages 6 + 7, unchanged
               │  [chunk 4, chunk 2, chunk 7, ...]   (reranked order)
               ▼
    build_context + build_user_prompt              -- src/prompts.py
               │  (1) [Source: handbook, Page: 4] …
               ▼
    LLMService.generate(system, user)              -- stage 8, src/llm_service.py
               │  "Layer norm rescales … [Source: handbook, Page: 4]"
               ▼
    citations checked against the supplied chunks
               │
               ▼
    GeneratedAnswer(question, answer, sources, …)

Design notes
------------
* **The earlier stages are consumed, not modified.** The generator holds a
  :class:`~src.reranker.CrossEncoderReranker` and calls its public
  ``retrieve`` with the same ``top_k``, ``candidate_k`` and ``document_id``
  scope; no retrieval, fusion or reranking code is touched, so their
  measured baselines stay exactly as reported.
* **Only the top reranked chunks are context.** The model sees the chunks in
  the order stage 7 ranked them, each labelled with its own citation, so a
  citation it writes can be checked against what it was actually given.
* **Grounding is a refusal, not an invention.** The prompt tells the model to
  reply with :data:`~src.prompts.INSUFFICIENT_CONTEXT_ANSWER` when the
  sources do not answer the question, and that answer is returned as
  ``answered_from_context=False``. Empty retrieval returns the same sentence
  with no sources and **no model call** — there is no canned or fabricated
  answer anywhere.
* **Citations are verified before they are returned.** Every
  ``[Source: document_id, Page: page_number]`` in the answer is matched
  against the supplied sources: a citation that names a document or page that
  was not supplied is removed from the text and listed in
  :attr:`GeneratedAnswer.unverified_citations`, and a source the answer cites
  is marked :attr:`AnswerSource.cited`. An answer that makes a claim with no
  verifiable citation raises :class:`MissingCitationError` instead of being
  returned as if it were grounded.
* **Metadata and scores travel, not rebuilt.** Each
  :class:`AnswerSource` wraps the stage-7 scores (the fused
  ``retrieval_score`` and the cross-encoder ``rerank_score``) and the
  citation metadata, so a caller can audit which chunk produced which
  sentence.
* **Prompts are separate from the logic.** The instructions, the citation
  label and the context formatting live in ``src/prompts.py``; this module
  only decides what to retrieve, what to send and how to verify the result.
* **Failures are typed, never answered around.** A missing key raises
  :class:`~src.llm_service.LLMConfigError` at construction, and a failed or
  malformed completion propagates the service's
  :class:`~src.llm_service.LLMRequestError` /
  :class:`~src.llm_service.LLMResponseError`; the generator never falls
  back to an invented answer.
* **The language model is injectable.** ``llm`` only has to satisfy
  :class:`~src.llm_service.TextGenerator`, so unit tests use a scripted
  stand-in and never make a real API call.

Example
-------
>>> from src.answer_generator import RAGAnswerGenerator
>>> generator = RAGAnswerGenerator()          # stage 6 + 7 + the LLM API
>>> result = generator.answer("how is layer norm computed?")
>>> print(result.answer)
Layer norm rescales each hidden vector by its mean and variance …
>>> [(source.rank, source.page_number, source.cited) for source in result.sources]
[(1, 4, True), (2, 7, False)]

>>> generator.answer("what is a KV cache?", document_id="handbook", top_k=3)
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field, computed_field

from src.hybrid_retriever import DEFAULT_CANDIDATE_K
from src.llm_service import LLMResponseError, LLMService, TextGenerator
from src.prompts import (
    INSUFFICIENT_CONTEXT_ANSWER,
    build_context,
    build_system_prompt,
    build_user_prompt,
)
from src.reranker import CrossEncoderReranker, RerankedChunk
from src.retriever import DEFAULT_TOP_K, Retriever

__all__ = [
    "CITATION_PATTERN",
    "AnswerSource",
    "GeneratedAnswer",
    "MissingCitationError",
    "RAGAnswerGenerator",
]

#: The citation the prompt asks for, ``[Source: <document_id>, Page: <page>]``.
#: A document id may contain any character but ``,``, ``]`` and a newline.
CITATION_PATTERN = re.compile(
    r"\[\s*Source:\s*(?P<document>[^,\]\n]+?)\s*,\s*Page:\s*(?P<page>\d+)\s*\]"
)

#: A citation the answer used, as ``(document_id, page_number)``.
CitationKey = tuple[str, int]


class MissingCitationError(RuntimeError):
    """The model answered, but cited nothing it was actually given.

    A grounded answer has to name its source, so this is an error rather than
    an answer strung together from context the reader cannot check.
    """


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
class AnswerSource(BaseModel):
    """One chunk supplied to the model, with its scores and citation state."""

    model_config = {"frozen": True}

    chunk_id: str = Field(..., description="Citation handle: document:page:index.")
    document_id: str = Field(..., description="Document the chunk came from.")
    page_number: int = Field(..., ge=1, description="1-based source page.")
    retrieval_score: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="The stage-6 fused score (``hybrid_score``) the chunk was "
        "shortlisted by; comparable only within this question.",
    )
    rerank_score: float = Field(
        ...,
        description="The stage-7 cross-encoder logit; higher is more relevant "
        "and it is comparable only within this question.",
    )
    rank: int = Field(
        ..., ge=1, description="1-based position among the supplied sources."
    )
    cited: bool = Field(
        default=False,
        description="Whether the answer cited this document and page.",
    )


class GeneratedAnswer(BaseModel):
    """A grounded answer, the sources it was written from, and their scores.

    ``answer`` is the model's text with every citation kept that names a
    supplied source, or :data:`~src.prompts.INSUFFICIENT_CONTEXT_ANSWER`.
    """

    model_config = {"frozen": True}

    question: str = Field(..., description="The question that was asked.")
    answer: str = Field(
        ...,
        description="The model's answer with verified citations, or the "
        "refusal sentence when the context was insufficient.",
    )
    sources: tuple[AnswerSource, ...] = Field(
        ...,
        description="The chunks supplied to the model, in reranked order.",
    )
    answered_from_context: bool = Field(
        ...,
        description="``False`` when the model said the sources do not answer "
        "the question (including an empty retrieval).",
    )
    unverified_citations: tuple[str, ...] = Field(
        default=(),
        description="Citations the answer wrote that named a document or page "
        "that was not supplied, removed from ``answer``.",
    )
    model_name: str = Field(..., description="The model that wrote the answer.")

    @computed_field(description="The top source's stage-6 score, or None.")
    @property
    def retrieval_score(self) -> float | None:
        return self.sources[0].retrieval_score if self.sources else None

    @computed_field(description="The top source's stage-7 score, or None.")
    @property
    def rerank_score(self) -> float | None:
        return self.sources[0].rerank_score if self.sources else None


# --------------------------------------------------------------------------- #
# Citation handling
# --------------------------------------------------------------------------- #
def _normalize(text: str) -> str:
    """Lower-cased, single-spaced text without a trailing period."""
    return re.sub(r"\s+", " ", text).strip().rstrip(".").lower()


def _is_insufficient(text: str) -> bool:
    """Whether ``text`` is the refusal sentence stage 8 asks the model for."""
    return _normalize(text) == _normalize(INSUFFICIENT_CONTEXT_ANSWER)


def _tidy(text: str) -> str:
    """Tidy the gaps a removed citation leaves behind."""
    lines = [
        re.sub(r"[ \t]{2,}", " ", line).rstrip() for line in text.splitlines()
    ]
    cleaned = re.sub(r" +([.,;:!?])", r"\1", "\n".join(lines))
    return cleaned.strip()


def _verify_citations(
    answer: str, sources: Sequence[AnswerSource]
) -> tuple[str, list[CitationKey], list[str]]:
    """Keep citations of supplied sources; drop and report the rest.

    Returns:
        ``(text, cited, removed)`` — the answer text with only verified
        citations, the ``(document_id, page_number)`` keys it cited, and the
        citation text that was removed because no such source was supplied.
    """
    allowed = {(source.document_id, source.page_number) for source in sources}
    cited: list[CitationKey] = []
    removed: list[str] = []

    def replace(match: re.Match[str]) -> str:
        key = (match.group("document").strip(), int(match.group("page")))
        if key in allowed:
            cited.append(key)
            return match.group(0)
        removed.append(match.group(0))
        return ""

    return _tidy(CITATION_PATTERN.sub(replace, answer)), cited, removed


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #
class RAGAnswerGenerator:
    """Answer a question from the chunks stages 6 and 7 find for it."""

    def __init__(
        self,
        reranker: CrossEncoderReranker | None = None,
        llm: TextGenerator | None = None,
        *,
        default_top_k: int = DEFAULT_TOP_K,
        default_candidate_k: int = DEFAULT_CANDIDATE_K,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        """Wire answer generation to the stage-7 reranker and a language model.

        Args:
            reranker: supplies the reranked chunks; defaults to
                :class:`~src.reranker.CrossEncoderReranker` over a stage-6
                retriever on ``DATABASE_URL``, reusing its cached models.
            llm: the language model; defaults to the shared
                :func:`~src.llm_service.get_default_service`.
            default_top_k: context chunks when ``top_k`` is not given.
            default_candidate_k: candidates taken from stage 6 before
                reranking when ``candidate_k`` is not given (20).
            temperature: sampling temperature passed to the model; defaults
                to the service's own ``LLM_TEMPERATURE``.
            max_tokens: answer length budget passed to the model; defaults
                to the service's own ``LLM_MAX_TOKENS``.

        Raises:
            ValueError: a default is outside its range.
            TypeError: a default has the wrong type.
            LLMConfigError: no API key is configured for the default model.
        """
        self.default_top_k = Retriever._resolve_top_k(default_top_k)
        self.default_candidate_k = Retriever._resolve_top_k(
            default_candidate_k,
            default=DEFAULT_CANDIDATE_K,
            name="default_candidate_k",
        )
        self.reranker = reranker or CrossEncoderReranker()
        self.llm = llm or LLMService()
        self.temperature = temperature
        self.max_tokens = max_tokens

    # -- public API ---------------------------------------------------------- #
    def answer(
        self,
        question: str,
        *,
        document_id: str | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
    ) -> GeneratedAnswer:
        """Answer ``question`` from the chunks stages 6 and 7 find for it.

        Args:
            question: natural-language question.
            document_id: restrict retrieval to one document.
            top_k: context chunks (default: :attr:`default_top_k`, normally
                5).
            candidate_k: candidates taken from stage 6 before reranking
                (default: :attr:`default_candidate_k`, 20).

        Returns:
            A :class:`GeneratedAnswer` with the answer, its sources and their
            scores. When retrieval finds nothing, the answer is
            :data:`~src.prompts.INSUFFICIENT_CONTEXT_ANSWER` with no
            sources and no model call.

        Raises:
            TypeError: an argument has the wrong type.
            ValueError: the question or document id is blank, or a count is
                out of range.
            MissingCitationError: the model answered without citing a
                supplied source.
            LLMRequestError: the model request failed or timed out.
            LLMResponseError: the model's response is not a usable answer.
        """
        Retriever._check_query(question)
        limit = Retriever._resolve_top_k(top_k, default=self.default_top_k)
        candidates = Retriever._resolve_top_k(
            candidate_k, default=self.default_candidate_k, name="candidate_k"
        )

        hits = self.reranker.retrieve(
            question,
            top_k=limit,
            document_id=document_id,
            candidate_k=candidates,
        )
        if not hits:
            return GeneratedAnswer(
                question=question,
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                sources=(),
                answered_from_context=False,
                model_name=self.llm.model_name,
            )

        sources = tuple(
            _answer_source(hit, rank)
            for rank, hit in enumerate(hits, start=1)
        )
        raw = self.llm.generate(
            build_system_prompt(),
            build_user_prompt(question, build_context(hits)),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        cleaned, cited, removed = _verify_citations(raw, sources)
        if not cleaned:
            raise LLMResponseError(
                f"{self.llm.model_name} answered only with citations that "
                f"were not supplied ({', '.join(removed)})"
            )
        answered = not _is_insufficient(cleaned)
        if answered and not cited:
            raise MissingCitationError(
                f"{self.llm.model_name} answered without citing any of the "
                f"{len(sources)} supplied sources; expected "
                "'[Source: <document_id>, Page: <page_number>]'"
            )

        supplied = set(cited)
        return GeneratedAnswer(
            question=question,
            answer=cleaned,
            sources=tuple(
                source.model_copy(
                    update={
                        "cited": (
                            source.document_id,
                            source.page_number,
                        )
                        in supplied
                    }
                )
                for source in sources
            ),
            answered_from_context=answered,
            unverified_citations=tuple(removed),
            model_name=self.llm.model_name,
        )


def _answer_source(hit: RerankedChunk, rank: int) -> AnswerSource:
    """One supplied chunk: the stage-7 hit with its own scores and rank."""
    return AnswerSource(
        chunk_id=hit.chunk_id,
        document_id=hit.document_id,
        page_number=hit.page_number,
        retrieval_score=hit.hybrid_score,
        rerank_score=hit.rerank_score,
        rank=rank,
    )
