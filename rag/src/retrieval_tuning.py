"""Retrieval tuning experiments — stage 10 of the Metacog RAG pipeline.

Turns the stage-9 failure analysis into measured, one-variable-at-a-time
retrieval experiments. Stage 5 (:class:`~src.retriever.Retriever`), stage 6
(:class:`~src.hybrid_retriever.HybridRetriever`,
:class:`~src.hybrid_retriever.KeywordRetriever`) and stage 7
(:class:`~src.reranker.CrossEncoderReranker`) are **not modified**; this module
adds the variants the tuning script compares against them.

What the six stage-9 ``retrieval_miss`` questions showed
--------------------------------------------------------
Running the pipeline over the labelled questions and asking where each labelled
supporting chunk was ranked (``scripts/tune_retrieval.py --diagnose``, 287
chunks at 500/100, ``k = 100``) gave three distinct causes:

* **The strict keyword branch is effectively dead.** ``websearch_to_tsquery``
  ANDs every content word of the question, so a chunk must contain all of
  them. At ``candidate_k = 20`` that returned **0 rows for 18 of the 20**
  benchmark questions (the other two returned 1), so stage 6 fused a semantic
  list with an empty one. Questions carry content words the answer passage
  never uses — \"differ\" (g01), \"problem\" (g03), \"contain\" and
  \"besides\" (g04, p02), \"change\" (g06), \"pretrain\" (g07) — and every
  one of them can veto the whole keyword list.
* **The right chunks exist but rank past 5.** Semantically the labelled
  chunks were found at ranks 1–9 for g01, g03, g06 and p02, so candidate
  depth or reranking had to promote them; g01's ``sample:11:86`` sat at
  rank 9, and reranking actually *demoted* g03's ``sample:20:162`` from 3 to
  7.
* **g07 is an embedding failure.** Its three labelled chunks
  (``sample:25:205``, ``:206``, ``:208``) ranked 83, 54 and 68 semantically
  and none was in the 40-item fused pool: \"loss function\", \"cross-entropy\"
  and \"one-hot\" are exact terms a bi-encoder blurs, which is exactly what a
  working keyword branch is for.

Experiments
-----------
Each variant changes **one** variable; everything else keeps its stage-5/6/7
defaults:

* :class:`WeightedHybridRetriever` — RRF weights (``semantic_weight`` /
  ``keyword_weight``), and the keyword branch being swappable so
  :class:`RelaxedKeywordRetriever` can be measured as a branch.
* :class:`RelaxedKeywordRetriever` — the strict AND query, relaxed to OR
  (``mode="or"``) or only when the strict query finds nothing
  (``mode="fallback"``).
* :class:`PrfHybridRetriever` — pseudo-relevance-feedback query expansion:
  the keyword branch is re-queried with the most frequent terms of the
  first-pass top chunks (``expansion_terms``/``expansion_docs``).
* :func:`word_chunks` — word-window chunking (~1.3 model tokens per word)
  for the chunk-size diagnostic, plus :func:`evidence_overlap` to measure it,
  because the stage-5 labels are chunk ids and cannot score a new geometry.

Design notes
------------
* **Weights multiply the RRF vote, they do not change the scale.**
  ``score = w_s / (k + rank_s) + w_k / (k + rank_k)`` keeps fusion rank-only;
  a weight of ``1.0`` each reproduces stage 6 exactly (asserted by the
  tests), and ``WeightedHybridRetriever`` with one branch's candidates is
  how a single-retriever ranking is expressed. Both weights zero is
  rejected: it would fuse nothing.
* **A replaced keyword branch is still a :class:`KeywordRetriever`.** The
  branch only has to answer ``search`` with the same signature and ordering,
  and ``WeightedHybridRetriever`` validates the type, so a caller cannot
  silently fuse a list from something that does not do keyword search.
* **The OR query keeps caller syntax.** Only plain words are joined with
  ``or``; quoting, ``or`` and ``-word`` already typed by the caller are left
  where they are, so ``websearch_to_tsquery`` still parses the same way and a
  one-word query is not rewritten at all.
* **Fallback is strict-first.** ``mode="fallback"`` issues the strict query
  and only broadens when it returns nothing, so the branches that already
  work keep their precision; ``mode="or"`` always broadens and is measured
  as the 'ideal' of the relaxed branch.
* **Expansion terms are the top-chunk topic words.** Terms come from the
  first-pass fused chunks (pseudo-relevance feedback), are lower-cased,
  length ≥ :data:`MIN_EXPANSION_TERM_LENGTH`, not stop words and not already
  in the question, and are ranked by document frequency, then frequency,
  then alphabetically. Nothing is random, no model is called, and an empty
  expansion set leaves the keyword list untouched.
* **The expanded query is ``strict OR terms``**, so ``websearch_to_tsquery``
  keeps every strict match and adds chunks containing an expansion term;
  strict matches still rank first in the merged list, so precision is not
  traded away blindly.
* **Word windows are an approximation of tokens, documented as such.**
  Chunk offsets must stay character-based to keep citations verifiable, and
  mapping wordpiece tokens back to characters is not stable, so a window of
  100 words is used as ~130 model tokens.
* **Evidence overlap is a diagnostic, not the benchmark metric.** The stage-9
  labels are chunk ids at 500/100; a different geometry shifts every id, so
  the labelled chunk's *text* is compared with the retrieved text instead
  (share of its content words found in one retrieved chunk). It checks
  whether the answer passage is still reachable and never replaces
  Recall@5/MRR@5/nDCG@5, so geometry is not adopted without a
  stage-5-comparable score.

Example
-------
>>> from src.database import create_db_engine
>>> from src.retrieval_tuning import (
...     PrfHybridRetriever, RelaxedKeywordRetriever,
...     WeightedHybridRetriever,
... )
>>> from src.vector_store import VectorStore
>>> store = VectorStore(create_db_engine())
>>> relaxed = RelaxedKeywordRetriever(store, mode="or")
>>> hybrid = WeightedHybridRetriever(
...     store, keyword=relaxed, semantic_weight=2.0
... )
>>> for hit in hybrid.retrieve("What is RMSNorm?", top_k=3):
...     print(f"{hit.similarity:.5f}", hit.semantic_rank, hit.keyword_rank,
...           hit.text[:50])
0.03279 1 2 RMSNorm rescales a vector by the root-mean-square ...
>>> PrfHybridRetriever(store).retrieve("What loss is used?", top_k=3)[0].page_number
25
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy.orm import Session

from src.chunking import Chunk
from src.hybrid_retriever import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RRF_K,
    MAX_RRF_K,
    HybridRetriever,
    KeywordRetriever,
)
from src.pdf_extractor import PdfDocument
from src.retriever import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    RetrievedChunk,
    Retriever,
)
from src.vector_store import VectorStore

__all__ = [
    "DEFAULT_EXPANSION_DOCS",
    "DEFAULT_EXPANSION_TERMS",
    "MAX_EXPANSION_TERMS",
    "MAX_FUSION_WEIGHT",
    "MIN_EXPANSION_TERM_LENGTH",
    "RELAXED_KEYWORD_MODES",
    "PrfHybridRetriever",
    "RelaxedKeywordRetriever",
    "WeightedHybridRetriever",
    "evidence_overlap",
    "select_expansion_terms",
    "weighted_reciprocal_rank_fusion",
    "word_chunks",
]

#: Chunks the first pass donates expansion terms (pseudo-relevance feedback).
DEFAULT_EXPANSION_DOCS = 5

#: Expansion terms added to the keyword query per question.
DEFAULT_EXPANSION_TERMS = 3

#: Upper bound on expansion terms; a longer list is almost certainly a typo.
MAX_EXPANSION_TERMS = 20

#: Words shorter than this are not expansion candidates ("one", "hot", "sum").
MIN_EXPANSION_TERM_LENGTH = 5

#: Largest accepted fusion weight. A larger one would let one branch's top
#: hits outvote the other branch's entire list many times over.
MAX_FUSION_WEIGHT = 5.0

#: Relaxed keyword modes: always OR, or OR only when the strict query is empty.
RELAXED_KEYWORD_MODES = ("fallback", "or")

#: English stop words for expansion and overlap; deliberately local, so the
#: retrieval tuning stage does not depend on the answer-evaluation stage.
_STOPWORDS = frozenset(
    """
    a about after again against all also an and any are as at be because been
    before being between both but by can could did do does doing done during
    each few for from further had has have having he her here hers him his how
    i if in into is it its itself just me more most much must my no nor not
    now of off on once only or other our out over own same she should so some
    such than that the their them then there these they this those through
    thus to too under until up very was we were what when where which while
    who whom why will with would you your
    """.split()
)

#: One lower-cased word: a letter first, then letters and digits.
_TERM = re.compile(r"[A-Za-z][A-Za-z0-9]*")

#: A non-space run, which is one word in the source text.
_WORD = re.compile(r"\S+")


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def _resolve_weight(weight: float, name: str) -> float:
    """Validate one RRF weight, ``0..MAX_FUSION_WEIGHT`` (``0`` mutes a list)."""
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(weight).__name__}")
    value = float(weight)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {weight}")
    if value < 0.0:
        raise ValueError(f"{name} must be >= 0, got {weight}")
    if value > MAX_FUSION_WEIGHT:
        raise ValueError(f"{name} must be <= {MAX_FUSION_WEIGHT}, got {weight}")
    return value


def _resolve_rrf_k(k: int) -> int:
    """Validate the RRF constant; the bounds are stage 6's."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an int, got {type(k).__name__}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if k > MAX_RRF_K:
        raise ValueError(f"k must be <= {MAX_RRF_K}, got {k}")
    return k


def _resolve_count(value: int, name: str, *, default: int, maximum: int) -> int:
    """Validate a positive count (``None`` means ``default``)."""
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    if value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _check_ids(ranking: Sequence[str], label: str) -> list[str]:
    """Validate one ranked id list: strings, non-blank, no repeats."""
    ids: list[str] = []
    seen: set[str] = set()
    for position, chunk_id in enumerate(ranking, start=1):
        if not isinstance(chunk_id, str):
            raise TypeError(
                f"{label} has a {type(chunk_id).__name__} at position "
                f"{position}; chunk ids must be strings"
            )
        if not chunk_id:
            raise ValueError(f"{label} has a blank chunk id at position {position}")
        if chunk_id in seen:
            raise ValueError(f"{label} lists chunk_id {chunk_id!r} more than once")
        seen.add(chunk_id)
        ids.append(chunk_id)
    return ids


# --------------------------------------------------------------------------- #
# Weighted reciprocal rank fusion
# --------------------------------------------------------------------------- #
def weighted_reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    weights: Sequence[float],
    *,
    k: int = DEFAULT_RRF_K,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists, each list voting with its own RRF weight.

    A chunk at position ``r`` in list ``i`` contributes
    ``weights[i] / (k + r)``, so a weight scales one method's vote without
    changing another method's scale (scores are still never compared). Equal
    weights of ``1.0`` reproduce
    :func:`~src.hybrid_retriever.reciprocal_rank_fusion` exactly. A list
    with weight ``0.0`` is ignored entirely, which is how a single-method
    ranking is expressed.

    Args:
        rankings: one ranked id list per method, best first; an id may
            appear in several lists but not twice in one.
        weights: one non-negative finite weight per list, each at most
            :data:`MAX_FUSION_WEIGHT`.
        k: the RRF constant, ``1..MAX_RRF_K``.

    Returns:
        ``(chunk_id, score)`` pairs, highest first; ties are broken by the
        best position, then by ``chunk_id``, so the order is total.

    Raises:
        TypeError: ``rankings`` or ``weights`` is a ``str``, or an id or
            weight has the wrong type.
        ValueError: the counts disagree, a weight is out of range, or an id
            is blank or repeated inside one list.
    """
    if isinstance(rankings, str):
        raise TypeError("rankings must be a sequence of id lists, not a str")
    lists = list(rankings)
    if isinstance(weights, str):
        raise TypeError("weights must be a sequence of numbers, not a str")
    weight_list = list(weights)
    if len(lists) != len(weight_list):
        raise ValueError(
            f"{len(lists)} rankings but {len(weight_list)} weights; every "
            f"list needs exactly one weight"
        )
    rrf_k = _resolve_rrf_k(k)
    checked = [
        _resolve_weight(weight, f"weights[{index}]")
        for index, weight in enumerate(weight_list)
    ]

    scores: dict[str, float] = {}
    best_position: dict[str, int] = {}

    for index, ranking in enumerate(lists):
        weight = checked[index]
        if isinstance(ranking, str):
            raise TypeError(
                f"ranking {index} must be a sequence of chunk ids, not a str"
            )
        if weight == 0.0:
            # Muted list: validated, but it may not vote or be ranked.
            _check_ids(ranking, f"ranking {index}")
            continue
        for position, chunk_id in enumerate(
            _check_ids(ranking, f"ranking {index}"), start=1
        ):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (
                rrf_k + position
            )
            best_position.setdefault(chunk_id, position)

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], best_position[item[0]], item[0]),
    )


def _fuse_weighted(
    semantic_hits: Sequence[RetrievedChunk],
    keyword_hits: Sequence[RetrievedChunk],
    *,
    limit: int,
    rrf_k: int,
    semantic_weight: float,
    keyword_weight: float,
) -> list[RetrievedChunk]:
    """Merge two stage-5/6 hit lists into at most ``limit`` weighted hits.

    This mirrors ``HybridRetriever._fuse`` exactly, except that each list's
    vote is scaled by its weight, so an unweighted call is the stage-6 result.
    """
    semantic_by_id = {hit.chunk_id: hit for hit in semantic_hits}
    keyword_by_id = {hit.chunk_id: hit for hit in keyword_hits}

    fused = weighted_reciprocal_rank_fusion(
        [
            [hit.chunk_id for hit in semantic_hits],
            [hit.chunk_id for hit in keyword_hits],
        ],
        [semantic_weight, keyword_weight],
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


class WeightedHybridRetriever(HybridRetriever):
    """Stage 6 hybrid retrieval with per-branch RRF weights.

    With ``semantic_weight=keyword_weight=1.0`` (the defaults) the result is
    exactly stage 6's: same branches, same order, same fused scores. The
    keyword branch can be swapped for an experiment
    (:class:`RelaxedKeywordRetriever`, for instance) without touching
    stage 6's classes.
    """

    def __init__(
        self,
        store: VectorStore | None = None,
        embedder: object | None = None,
        *,
        default_top_k: int = DEFAULT_TOP_K,
        default_candidate_k: int = DEFAULT_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
        semantic_weight: float = 1.0,
        keyword_weight: float = 1.0,
        keyword: KeywordRetriever | None = None,
    ) -> None:
        """Build both branches and validate the fusion weights.

        Args:
            store: provides the database engine (stage 6's default otherwise).
            embedder: query embedder for the semantic branch.
            default_top_k: hits returned when ``top_k`` is not given.
            default_candidate_k: rows taken from each branch before fusion.
            rrf_k: the RRF constant, ``1..MAX_RRF_K``.
            semantic_weight: weight of the semantic branch's vote.
            keyword_weight: weight of the keyword branch's vote.
            keyword: keyword branch to fuse instead of the default
                :class:`~src.hybrid_retriever.KeywordRetriever`; it must be
                one, so the fused list is still keyword search results.

        Raises:
            TypeError: a weight is not a number, or ``keyword`` is not a
                :class:`~src.hybrid_retriever.KeywordRetriever`.
            ValueError: a weight is outside ``0..MAX_FUSION_WEIGHT`` or both
                weights are zero.
        """
        super().__init__(
            store,
            embedder,  # type: ignore[arg-type]
            default_top_k=default_top_k,
            default_candidate_k=default_candidate_k,
            rrf_k=rrf_k,
        )
        self.semantic_weight = _resolve_weight(
            semantic_weight, "semantic_weight"
        )
        self.keyword_weight = _resolve_weight(keyword_weight, "keyword_weight")
        if self.semantic_weight == 0.0 and self.keyword_weight == 0.0:
            raise ValueError(
                "semantic_weight and keyword_weight are both 0; the fusion "
                "would rank nothing"
            )
        if keyword is not None:
            if not isinstance(keyword, KeywordRetriever):
                raise TypeError(
                    f"keyword must be a KeywordRetriever, got "
                    f"{type(keyword).__name__}"
                )
            self.keyword = keyword

    def _fuse(  # type: ignore[override]
        self,
        semantic_hits: Sequence[RetrievedChunk],
        keyword_hits: Sequence[RetrievedChunk],
        *,
        limit: int,
        rrf_k: int,
    ) -> list[RetrievedChunk]:
        """Fuse the branches with :attr:`semantic_weight`/``keyword_weight``."""
        return _fuse_weighted(
            semantic_hits,
            keyword_hits,
            limit=limit,
            rrf_k=rrf_k,
            semantic_weight=self.semantic_weight,
            keyword_weight=self.keyword_weight,
        )


# --------------------------------------------------------------------------- #
# Relaxed keyword retrieval
# --------------------------------------------------------------------------- #
def _relaxed_query_text(query: str) -> str:
    """``query`` with its plain words joined by ``or``.

    Only words are joined; punctuation and any operator the caller typed stay
    in place, and a one-word query is returned unchanged, so
    ``websearch_to_tsquery`` parses it the same way it parses user input.
    """
    words = [word for word in query.split() if any(ch.isalnum() for ch in word)]
    if len(words) < 2:
        return query
    return " or ".join(words)


class RelaxedKeywordRetriever(KeywordRetriever):
    """Stage 6 keyword retrieval with the strict AND query relaxed to OR.

    The strict query requires *every* content word of the question in one
    chunk, which returned nothing for 18 of the 20 benchmark questions, so
    the keyword branch of stage 6 never cast a vote. The relaxed query is
    ``word or word ...``: ``ts_rank_cd`` still ranks chunks that match more
    words higher, so the order stays relevance-ordered, but a chunk no longer
    has to contain every question word to be found.
    """

    def __init__(
        self,
        store: VectorStore | None = None,
        *,
        default_top_k: int = DEFAULT_TOP_K,
        mode: str = "fallback",
    ) -> None:
        """Build the relaxed branch.

        Args:
            store: provides the database engine.
            default_top_k: hits returned when ``top_k`` is not given.
            mode: ``"fallback"`` broadens only when the strict query finds
                nothing (precision first); ``"or"`` always broadens.

        Raises:
            ValueError: ``mode`` is not one of
                :data:`RELAXED_KEYWORD_MODES`.
        """
        if mode not in RELAXED_KEYWORD_MODES:
            raise ValueError(
                f"mode must be one of {RELAXED_KEYWORD_MODES}, got {mode!r}"
            )
        super().__init__(store, default_top_k=default_top_k)
        self.mode = mode

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return ``top_k`` chunks matching the strict or the relaxed query.

        ``mode="fallback"`` runs the strict query first and only relaxes when
        it returns no rows; ``mode="or"`` runs the relaxed query directly.
        The validation, statement and row mapping are stage 6's own.

        Raises:
            TypeError: ``query``/``top_k``/``document_id`` has the wrong
                type.
            ValueError: the query or document id is blank, or ``top_k`` is
                out of range.
        """
        Retriever._check_query(query)
        limit = Retriever._resolve_top_k(top_k, default=self.default_top_k)
        scope = Retriever._check_document_id(document_id)

        if self.mode == "or":
            return self._search_with(
                _relaxed_query_text(query), top_k=limit, document_id=scope
            )
        hits = self._search_with(query, top_k=limit, document_id=scope)
        if hits:
            return hits
        relaxed = _relaxed_query_text(query)
        if relaxed == query:
            # A one-word query has nothing to relax; do not run it twice.
            return hits
        return self._search_with(
            relaxed, top_k=limit, document_id=scope
        )

    def _search_with(
        self, text: str, *, top_k: int, document_id: str | None
    ) -> list[RetrievedChunk]:
        """Run stage 6's statement for ``text`` and map its rows."""
        statement = self._build_search_statement(
            text, top_k=top_k, document_id=document_id
        )

        with Session(self.store.engine) as session:
            rows = session.execute(statement).all()
        return [self._to_result(row) for row in rows]


# --------------------------------------------------------------------------- #
# Query expansion (pseudo-relevance feedback)
# --------------------------------------------------------------------------- #
def _terms_of(text: str) -> list[str]:
    """Lower-cased words of ``text`` that start with a letter."""
    return [match.group(0).lower() for match in _TERM.finditer(text)]


def select_expansion_terms(
    question: str,
    texts: Sequence[str],
    *,
    limit: int = DEFAULT_EXPANSION_TERMS,
) -> tuple[str, ...]:
    """The ``limit`` best expansion terms from the first-pass chunk texts.

    A term must be a lower-cased word of at least
    :data:`MIN_EXPANSION_TERM_LENGTH` characters, must not be a stop word and
    must not already occur in the question. Candidates are ranked by document
    frequency (how many of ``texts`` contain it), then by total frequency,
    then alphabetically, so the result is deterministic and needs no model.

    Args:
        question: the original question, whose words are excluded.
        texts: the first-pass chunks' texts (pseudo-relevance feedback).
        limit: how many terms to return, ``1..MAX_EXPANSION_TERMS``.

    Returns:
        The chosen terms, best first; empty when nothing qualifies.

    Raises:
        TypeError: ``question``/a text has the wrong type, or ``texts`` is a
            ``str``.
        ValueError: the question is blank, or ``limit`` is out of range.
    """
    if not isinstance(question, str):
        raise TypeError(f"question must be a str, got {type(question).__name__}")
    if not question.strip():
        raise ValueError("question is blank; there is nothing to expand")
    count = _resolve_count(
        limit, "limit", default=DEFAULT_EXPANSION_TERMS, maximum=MAX_EXPANSION_TERMS
    )
    if isinstance(texts, str):
        raise TypeError("texts must be a sequence of chunk texts, not a str")

    asked = set(_terms_of(question))
    document_frequency: dict[str, int] = {}
    total_frequency: dict[str, int] = {}

    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError(
                f"text {index} must be a str, got {type(text).__name__}"
            )
        seen: set[str] = set()
        for term in _terms_of(text):
            if len(term) < MIN_EXPANSION_TERM_LENGTH:
                continue
            if term in _STOPWORDS or term in asked:
                continue
            total_frequency[term] = total_frequency.get(term, 0) + 1
            if term not in seen:
                seen.add(term)
                document_frequency[term] = document_frequency.get(term, 0) + 1

    ranked = sorted(
        document_frequency,
        key=lambda term: (
            -document_frequency[term],
            -total_frequency[term],
            term,
        ),
    )
    return tuple(ranked[:count])


def _merge_hits(
    first: Sequence[RetrievedChunk], second: Sequence[RetrievedChunk]
) -> list[RetrievedChunk]:
    """``first``, then the ``second`` hits it does not already contain."""
    merged = list(first)
    seen = {hit.chunk_id for hit in merged}
    for hit in second:
        if hit.chunk_id not in seen:
            seen.add(hit.chunk_id)
            merged.append(hit)
    return merged


class PrfHybridRetriever(HybridRetriever):
    """Stage 6 hybrid retrieval with pseudo-relevance-feedback expansion.

    One fused first pass over ``expansion_docs`` chunks selects
    ``expansion_terms`` topic words (:func:`select_expansion_terms`), which
    are appended to the keyword query as alternatives
    (``strict OR term``), so the keyword branch can find a chunk that talks
    about the topic without repeating the question's wording. The semantic
    branch and the fusion are unchanged.
    """

    def __init__(
        self,
        store: VectorStore | None = None,
        embedder: object | None = None,
        *,
        default_top_k: int = DEFAULT_TOP_K,
        default_candidate_k: int = DEFAULT_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
        expansion_terms: int = DEFAULT_EXPANSION_TERMS,
        expansion_docs: int = DEFAULT_EXPANSION_DOCS,
    ) -> None:
        """Build the stage-6 branches plus the expansion settings.

        Args:
            store: provides the database engine.
            embedder: query embedder for the semantic branch.
            default_top_k: hits returned when ``top_k`` is not given.
            default_candidate_k: rows taken from each branch before fusion.
            rrf_k: the RRF constant, ``1..MAX_RRF_K``.
            expansion_terms: terms added to the keyword query.
            expansion_docs: first-pass chunks the terms are read from.

        Raises:
            TypeError: a count has the wrong type.
            ValueError: a count is out of range.
        """
        super().__init__(
            store,
            embedder,  # type: ignore[arg-type]
            default_top_k=default_top_k,
            default_candidate_k=default_candidate_k,
            rrf_k=rrf_k,
        )
        self.expansion_terms = _resolve_count(
            expansion_terms,
            "expansion_terms",
            default=DEFAULT_EXPANSION_TERMS,
            maximum=MAX_EXPANSION_TERMS,
        )
        self.expansion_docs = _resolve_count(
            expansion_docs,
            "expansion_docs",
            default=DEFAULT_EXPANSION_DOCS,
            maximum=MAX_TOP_K,
        )

    def retrieve(  # type: ignore[override]
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
        candidate_k: int | None = None,
        rrf_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Return the ``top_k`` best chunks after expansion and fusion.

        The first pass is the ordinary stage-6 fusion; the expansion only
        changes the keyword query of the second fusion. Both branches are
        asked with the same ``candidate_k`` and the same document scope.

        Raises:
            TypeError: an argument has the wrong type.
            ValueError: a query, id or count is out of range.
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

        first_pass = self._fuse(
            semantic_hits, keyword_hits, limit=self.expansion_docs, rrf_k=k
        )
        terms = select_expansion_terms(
            query,
            [hit.text for hit in first_pass],
            limit=self.expansion_terms,
        )
        if terms:
            expanded = f"{query} or {' or '.join(terms)}"
            keyword_hits = _merge_hits(
                keyword_hits,
                self.keyword.search(
                    expanded, top_k=candidates, document_id=scope
                ),
            )
        return self._fuse(semantic_hits, keyword_hits, limit=limit, rrf_k=k)


# --------------------------------------------------------------------------- #
# Word-window chunking (chunk-size diagnostic)
# --------------------------------------------------------------------------- #
def word_chunks(
    document: PdfDocument,
    *,
    words_per_chunk: int = 100,
    overlap_words: int = 20,
    document_id: str | None = None,
) -> list[Chunk]:
    """Chunk each page into windows of ``words_per_chunk`` words.

    A word is a non-space run, so offsets are still exact character offsets
    into the page text and a citation can be verified, unlike wordpiece
    token windows whose offsets are not stable. The last window of a page may
    be shorter than ``words_per_chunk``; a blank page contributes no chunks.

    Args:
        document: the extracted PDF.
        words_per_chunk: words per chunk (a window of blank lines never
            happens: a word includes a line break).
        overlap_words: words repeated between consecutive windows,
            ``0..words_per_chunk - 1``.
        document_id: chunk id prefix (default: the file stem).

    Returns:
        Chunks in reading order, ``chunk_index`` 1-based across the document.

    Raises:
        TypeError: an argument has the wrong type.
        ValueError: ``words_per_chunk < 1`` or ``overlap_words`` is not
            smaller than it, i.e. the windows would not advance.
    """
    if not isinstance(document, PdfDocument):
        raise TypeError(
            f"document must be a PdfDocument, got {type(document).__name__}"
        )
    if isinstance(words_per_chunk, bool) or not isinstance(words_per_chunk, int):
        raise TypeError(
            f"words_per_chunk must be an int, got "
            f"{type(words_per_chunk).__name__}"
        )
    if words_per_chunk < 1:
        raise ValueError(f"words_per_chunk must be >= 1, got {words_per_chunk}")
    if isinstance(overlap_words, bool) or not isinstance(overlap_words, int):
        raise TypeError(
            f"overlap_words must be an int, got {type(overlap_words).__name__}"
        )
    if not 0 <= overlap_words < words_per_chunk:
        raise ValueError(
            f"overlap_words must be between 0 and {words_per_chunk - 1}, "
            f"got {overlap_words}"
        )

    doc_id = document_id or Path(document.path).stem or "document"
    step = words_per_chunk - overlap_words
    chunks: list[Chunk] = []

    for page in document.pages:
        spans = [match.span() for match in _WORD.finditer(page.text or "")]
        for start in range(0, len(spans), step):
            remaining = len(spans) - start
            # A tail that only repeats the previous window is not a chunk.
            if start > 0 and remaining <= overlap_words:
                break
            window = spans[start : start + words_per_chunk]
            if not window:
                break
            char_start, char_end = window[0][0], window[-1][1]
            chunks.append(
                Chunk(
                    document_id=doc_id,
                    page_number=page.page_number,
                    chunk_index=len(chunks) + 1,
                    text=page.text[char_start:char_end],
                    char_start=char_start,
                    char_end=char_end,
                )
            )
            if remaining <= words_per_chunk:
                break
    return chunks


# --------------------------------------------------------------------------- #
# Evidence overlap (chunk-geometry diagnostic)
# --------------------------------------------------------------------------- #
def _content_terms(text: str) -> set[str]:
    """Content words of ``text``: lower-cased, ``>= 3`` characters, no stops."""
    return {
        term
        for term in _terms_of(text)
        if len(term) >= 3 and term not in _STOPWORDS
    }


def evidence_overlap(reference: str, retrieved: Sequence[str]) -> float:
    """Best share of ``reference``'s content words found in one retrieved text.

    Used to ask whether a labelled chunk's passage is still reachable after a
    chunk-geometry change, which shifts every chunk id and so cannot be
    scored by Recall@5 against the stage-5 labels. ``1.0`` means one
    retrieved chunk contains every content word of the reference.

    Args:
        reference: the labelled chunk's text.
        retrieved: the retrieved chunks' texts.

    Returns:
        The best ratio, in ``[0, 1]``; ``0.0`` for a blank reference.

    Raises:
        TypeError: a text is not a ``str``.
    """
    if not isinstance(reference, str):
        raise TypeError(
            f"reference must be a str, got {type(reference).__name__}"
        )
    if isinstance(retrieved, str):
        raise TypeError("retrieved must be a sequence of texts, not a str")

    wanted = _content_terms(reference)
    if not wanted:
        return 0.0

    best = 0.0
    for index, text in enumerate(retrieved):
        if not isinstance(text, str):
            raise TypeError(
                f"retrieved text {index} must be a str, got "
                f"{type(text).__name__}"
            )
        best = max(best, len(wanted & _content_terms(text)) / len(wanted))
    return best
