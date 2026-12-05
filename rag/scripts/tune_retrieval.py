"""Run the stage-10 retrieval-tuning experiments.

One variable at a time, over the labelled datasets, against the stage-5, stage-6
and stage-7 baselines which stay untouched:

    ../.venv/Scripts/python scripts/tune_retrieval.py
    ../.venv/Scripts/python scripts/tune_retrieval.py --diagnose
    ../.venv/Scripts/python scripts/tune_retrieval.py --geometry
    ../.venv/Scripts/python scripts/tune_retrieval.py --stage9 --variant "Hybrid relaxed keyword (or)"

Every mode verifies the corpus and the labels, ingests the corpus at the
recorded chunk geometry if the database does not hold it yet, and then:

* the default run asks every experiment the same questions with the same
  ``top_k`` and prints Recall@5, Recall@10, MRR@5, nDCG@5 and the per-question
  time, plus the difference against the stage-6 baseline. The 11 labelled
  questions of the answer benchmark are scored the same way, which is the
  subset the stage-9 ``retrieval_miss`` questions live in.
* ``--diagnose`` prints where each labelled supporting chunk was ranked by
  every method (semantic, strict and relaxed keyword, hybrid at 20/40/60,
  reranked at depth 20/60), and how many rows the strict keyword query
  returned, which is the root-cause table for the stage-9 misses.
* ``--geometry`` compares chunk geometries. A new geometry shifts every
  chunk id, so the stage-5 labels cannot score it; the labelled chunk's text
  is compared with the retrieved text instead (evidence overlap), and the
  mode says plainly that the result is a diagnostic, not a Recall@5 score.
* ``--stage9`` reruns the answer benchmark for the baseline and the chosen
  hybrid variant with one model, one prompt and one candidate count, and
  prints both reports so an answer-quality regression is visible.

The tuning variants live in ``src/retrieval_tuning.py``; nothing here changes
stage 5, 6 or 7, and the labelled datasets are only read.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Running a script puts scripts/ on sys.path, not the module root (rag/).
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import sqlalchemy as sa  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from scripts.evaluate_retrieval import (  # noqa: E402
    _repo_path,
    _safe_url,
    corpus_chunks,
    ensure_ingested,
)
from src.chunking import Chunk, ChunkingConfig, TextChunker  # noqa: E402
from src.database import ChunkRecord, create_db_engine  # noqa: E402
from src.embedding_service import (  # noqa: E402
    TokenLimitExceeded,
    get_default_service,
)
from src.hybrid_retriever import (  # noqa: E402
    DEFAULT_CANDIDATE_K,
    HybridRetriever,
    KeywordRetriever,
)
from src.llm_service import LLMService  # noqa: E402
from src.pdf_extractor import (  # noqa: E402
    PdfExtractionError,
    extract_pdf,
)
from src.rag_eval import (  # noqa: E402
    PipelineAnswerRunner,
    as_retrieval_dataset,
    evaluate_answers,
    format_report,
    load_generation_dataset,
)
from src.retrieval_eval import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    DEFAULT_K,
    DatasetError,
    EvalDataset,
    EvaluationReport,
    evaluate,
    load_dataset,
)
from src.reranker import (  # noqa: E402
    DEFAULT_RERANK_BATCH_SIZE,
    RERANK_MODEL_NAME,
    CrossEncoderReranker,
)
from src.retrieval_tuning import (  # noqa: E402
    PrfHybridRetriever,
    RelaxedKeywordRetriever,
    WeightedHybridRetriever,
    evidence_overlap,
    word_chunks,
)
from src.retriever import MAX_TOP_K, Retriever  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402

#: The adopted variant the stage-9 rerun answers with.
DEFAULT_STAGE9_VARIANT = "Hybrid relaxed keyword (or)"

#: The geometries the chunk-size diagnostic compares (label, kind, size, overlap).
GEOMETRIES = (
    ("300/60 chars", "chars", 300, 60),
    ("800/160 chars", "chars", 800, 160),
    ("64/13 words (~165 tokens)", "words", 64, 13),
    ("100/20 words (~258 tokens)", "words", 100, 20),
)


# --------------------------------------------------------------------------- #
# The experiments
# --------------------------------------------------------------------------- #
def _warm_up(
    store: VectorStore,
    embedder: object,
    dataset: EvalDataset,
    args: argparse.Namespace,
) -> None:
    """Load both models before anything is timed.

    The first embedding and the first cross-encoder call pay the model load
    (a few seconds on CPU); timing it would make the first reported variant
    look slower than the rest for no algorithmic reason.
    """
    question = dataset.queries[0].question
    scope = dict(document_id=dataset.corpus.document_id, top_k=1)
    Retriever(store, embedder).retrieve(question, **scope)
    _reranker(HybridRetriever(store, embedder), 1, args).retrieve(
        question, **scope
    )


def _reranker(
    hybrid: HybridRetriever, depth: int, args: argparse.Namespace
) -> CrossEncoderReranker:
    """A stage-7 reranker over ``hybrid`` that looks ``depth`` candidates deep."""
    return CrossEncoderReranker(
        hybrid,
        model_name=args.rerank_model,
        default_candidate_k=depth,
        batch_size=args.rerank_batch_size,
    )


def build_hybrid_variants(
    store: VectorStore, embedder: object
) -> list[tuple[str, HybridRetriever]]:
    """The hybrid-level variants, in report order, one variable each.

    These are the variants the stage-9 rerun can answer with: the runner adds
    the reranker itself. Every one keeps stage 6's other defaults.
    """
    return [
        ("Hybrid (stage 6)", HybridRetriever(store, embedder)),
        (
            "Hybrid cand40",
            HybridRetriever(store, embedder, default_candidate_k=40),
        ),
        (
            "Hybrid cand60",
            HybridRetriever(store, embedder, default_candidate_k=60),
        ),
        ("Hybrid rrf20", HybridRetriever(store, embedder, rrf_k=20)),
        ("Hybrid rrf100", HybridRetriever(store, embedder, rrf_k=100)),
        (
            "Hybrid semantic weight 2",
            WeightedHybridRetriever(store, embedder, semantic_weight=2.0),
        ),
        (
            "Hybrid relaxed keyword (or)",
            WeightedHybridRetriever(
                store,
                embedder,
                keyword=RelaxedKeywordRetriever(store, mode="or"),
            ),
        ),
        (
            "Hybrid relaxed keyword (fallback)",
            WeightedHybridRetriever(
                store,
                embedder,
                keyword=RelaxedKeywordRetriever(store, mode="fallback"),
            ),
        ),
        (
            "Hybrid + PRF expansion",
            PrfHybridRetriever(store, embedder),
        ),
    ]


def build_experiments(
    store: VectorStore, embedder: object, args: argparse.Namespace
) -> list[tuple[str, object]]:
    """The stage-5 baseline, the hybrid variants and the reranked variants."""
    base = HybridRetriever(store, embedder)
    deep40 = HybridRetriever(store, embedder, default_candidate_k=40)
    deep60 = HybridRetriever(store, embedder, default_candidate_k=60)
    return [
        ("Semantic (stage 5)", Retriever(store, embedder)),
        ("Hybrid (stage 6)", base),
        ("Hybrid + reranker (stage 7)", _reranker(base, 20, args)),
        ("Hybrid cand40", deep40),
        ("Hybrid cand60", deep60),
        ("Hybrid + reranker cand40", _reranker(deep40, 40, args)),
        ("Hybrid + reranker cand60", _reranker(deep60, 60, args)),
        *[
            (name, retriever)
            for name, retriever in build_hybrid_variants(store, embedder)
            if name not in {"Hybrid (stage 6)", "Hybrid cand40", "Hybrid cand60"}
        ],
    ]


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def _score(
    retriever: object, dataset: EvalDataset, name: str, k: int
) -> tuple[EvaluationReport, float]:
    """One report and the mean seconds per question of this pass."""
    started = time.perf_counter()
    report = evaluate(retriever, dataset, system=name, k=k)  # type: ignore[arg-type]
    seconds = (time.perf_counter() - started) / dataset.query_count
    return report, seconds


def _full(report: EvaluationReport) -> int:
    """Questions whose labelled chunks were all retrieved within ``k``."""
    return sum(1 for score in report.scores if score.recall_at_k >= 1.0)


def run_experiments(
    store: VectorStore,
    embedder: object,
    dataset: EvalDataset,
    overlap: EvalDataset,
    args: argparse.Namespace,
) -> int:
    """Score every experiment on both labelled sets and print the tables."""
    rows: list[tuple[str, EvaluationReport, EvaluationReport, EvaluationReport, float]] = []
    for name, retriever in build_experiments(store, embedder, args):
        narrow, seconds = _score(retriever, dataset, name, args.k)
        wide, _ = _score(retriever, dataset, name, args.wide_k)
        subset, _ = _score(retriever, overlap, name, args.k)
        rows.append((name, narrow, wide, subset, seconds))

    baseline = next(
        row for row in rows if row[0] == "Hybrid (stage 6)"
    )
    k = args.k
    print(
        f"Experiments ({dataset.query_count} questions, one variable at a "
        f"time; d columns are against Hybrid (stage 6))"
    )
    print(
        f"{'variant':<34} {f'R@{k}':>6} {f'R@{args.wide_k}':>7} "
        f"{f'MRR@{k}':>7} {f'nDCG@{k}':>8} "
        f"{f'MRR@{args.wide_k}':>8} {'s/q':>6} "
        f"{'dR@' + str(k):>7} {f'dR@{args.wide_k}':>8}"
    )
    for name, narrow, wide, _, seconds in rows:
        print(
            f"{name:<34} {narrow.recall_at_k:>6.2f} "
            f"{wide.recall_at_k:>7.2f} {narrow.mrr_at_k:>7.3f} "
            f"{narrow.ndcg_at_k:>8.3f} {wide.mrr_at_k:>8.3f} "
            f"{seconds:>6.2f} "
            f"{narrow.recall_at_k - baseline[1].recall_at_k:>+7.2f} "
            f"{wide.recall_at_k - baseline[2].recall_at_k:>+8.2f}"
        )

    print()
    print(
        f"The {overlap.query_count} labelled answer-benchmark questions "
        f"(the subset the stage-9 retrieval misses live in)"
    )
    print(
        f"{'variant':<34} {f'R@{k}':>6} {f'full@{k}':>7} "
        f"{f'dR@{k}':>7} fails@5"
    )
    for name, _, _, subset, _ in rows:
        failures = sum(
            1
            for score in subset.scores
            if score.recall_at_k < 1.0
        )
        print(
            f"{name:<34} {subset.recall_at_k:>6.2f} "
            f"{_full(subset):>7d} "
            f"{subset.recall_at_k - baseline[3].recall_at_k:>+7.2f} "
            f"{failures:>5d}"
        )

    if args.json:
        payload = {
            "dataset": str(_repo_path(args.dataset)),
            "corpus": dataset.corpus.model_dump(),
            "k": args.k,
            "wide_k": args.wide_k,
            "reranker": {
                "model": args.rerank_model,
                "batch_size": args.rerank_batch_size,
            },
            "variants": [
                {
                    "name": name,
                    "retrieval": narrow.model_dump(),
                    "wide": wide.model_dump(),
                    "generation_overlap": subset.model_dump(),
                    "seconds_per_question": seconds,
                }
                for name, narrow, wide, subset, seconds in rows
            ],
        }
        Path(args.json).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nJSON written to {args.json}")
    return 0


# --------------------------------------------------------------------------- #
# Root-cause diagnosis
# --------------------------------------------------------------------------- #
def _ranks(ids: list[str], labelled: tuple[str, ...]) -> str:
    """The 1-based rank of each labelled id, ``-`` when it did not rank."""
    parts = [
        "-" if chunk_id not in ids else str(ids.index(chunk_id) + 1)
        for chunk_id in labelled
    ]
    return "/".join(parts)


def run_diagnose(
    store: VectorStore,
    embedder: object,
    dataset: EvalDataset,
    overlap: EvalDataset,
    args: argparse.Namespace,
) -> int:
    """Print where each labelled chunk ranked and how wide each branch was."""
    semantic = Retriever(store, embedder)
    hybrid20 = HybridRetriever(store, embedder)
    hybrid40 = HybridRetriever(store, embedder, default_candidate_k=40)
    hybrid60 = HybridRetriever(store, embedder, default_candidate_k=60)
    rerank20 = _reranker(hybrid20, 20, args)
    rerank60 = _reranker(hybrid60, 60, args)
    relaxed = WeightedHybridRetriever(
        store, embedder, keyword=RelaxedKeywordRetriever(store, mode="or")
    )
    strict_keyword = KeywordRetriever(store)
    relaxed_keyword = RelaxedKeywordRetriever(store, mode="or")

    questions = [
        (query.id, query.question, query.relevant_chunk_ids)
        for query in dataset.queries
    ] + [
        (query.id, query.question, query.relevant_chunk_ids)
        for query in overlap.queries
    ]

    print(
        f"Root-cause table ({len(questions)} labelled questions, "
        f"k={MAX_TOP_K}, candidate depth 60 for the wide lists)"
    )
    print(
        f"{'id':<5} {'strict':>6} {'or':>4}  "
        "ranks: semantic | keyword | or | hybrid20 | hybrid40 | hybrid60 | "
        "rerank20 | rerank60"
    )
    for query_id, question, labelled in questions:
        scope = dict(document_id=dataset.corpus.document_id)
        strict = strict_keyword.search(question, top_k=MAX_TOP_K, **scope)
        widened = relaxed_keyword.search(question, top_k=MAX_TOP_K, **scope)
        lists = [
            [hit.chunk_id for hit in semantic.retrieve(question, top_k=MAX_TOP_K, **scope)],
            [hit.chunk_id for hit in strict],
            [hit.chunk_id for hit in widened],
            [hit.chunk_id for hit in hybrid20.retrieve(question, top_k=MAX_TOP_K, **scope)],
            [hit.chunk_id for hit in hybrid40.retrieve(question, top_k=MAX_TOP_K, **scope)],
            [hit.chunk_id for hit in hybrid60.retrieve(question, top_k=MAX_TOP_K, **scope)],
            [hit.chunk_id for hit in rerank20.retrieve(question, top_k=MAX_TOP_K, **scope)],
            [hit.chunk_id for hit in rerank60.retrieve(question, top_k=MAX_TOP_K, **scope)],
        ]
        print(
            f"{query_id:<5} {len(strict):>6} {len(widened):>4}  "
            + " | ".join(_ranks(ids, labelled) for ids in lists)
        )

    print()
    print(
        "A strict count of 0 means the AND query returned no rows at all, so "
        "stage 6 fused the semantic list with an empty one."
    )
    print(
        "The 'or' column is the relaxed keyword list, which can only widen "
        "the branch, and 'rerank' lists are cut to the fused pool."
    )
    return 0


# --------------------------------------------------------------------------- #
# Chunk-geometry diagnostic
# --------------------------------------------------------------------------- #
def _measure_geometry(
    store: VectorStore,
    retriever: Retriever,
    dataset: EvalDataset,
    document_id: str,
    k: int,
) -> tuple[float, float]:
    """Mean evidence overlap at ``k`` and the mean seconds per question."""
    ratios: list[float] = []
    started = time.perf_counter()
    for query in dataset.queries:
        hits = retriever.retrieve(
            query.question, top_k=k, document_id=document_id
        )
        texts = [hit.text for hit in hits]
        for chunk_id in query.relevant_chunk_ids:
            chunk = store.get_chunk(chunk_id)
            ratios.append(evidence_overlap(chunk.chunk.text, texts))
    seconds = (time.perf_counter() - started) / dataset.query_count
    return sum(ratios) / len(ratios), seconds


def _chunks_for(
    geometry: tuple[str, str, int, int],
    document,
    document_id: str,
) -> list[Chunk]:
    """Chunk ``document`` at one of :data:`GEOMETRIES`."""
    _, kind, size, overlap = geometry
    if kind == "chars":
        return TextChunker(
            ChunkingConfig(chunk_size=size, overlap=overlap)
        ).chunk_document(document, document_id=document_id)
    return word_chunks(
        document,
        words_per_chunk=size,
        overlap_words=overlap,
        document_id=document_id,
    )


def run_geometry(
    store: VectorStore,
    embedder: object,
    dataset: EvalDataset,
    corpus_path: Path,
    chunks: list[Chunk],
    args: argparse.Namespace,
) -> int:
    """Compare chunk geometries with the evidence-overlap diagnostic."""
    document = extract_pdf(corpus_path)
    retriever = Retriever(store, embedder)
    base_id = dataset.corpus.document_id
    base_overlap, base_seconds = _measure_geometry(
        store, retriever, dataset, base_id, args.k
    )

    print(
        "Chunk-geometry diagnostic (evidence overlap, not Recall@5: a new "
        "geometry shifts every chunk id)"
    )
    print(
        f"{'geometry':<30} {'chunks':>6} {'chars':>6} "
        f"{'recovered@' + str(args.k):>11} {'s/q':>6}"
    )
    print(
        f"{'dataset (' + str(dataset.corpus.chunk_size) + '/' + str(dataset.corpus.overlap) + ' chars)':<30} "
        f"{len(chunks):>6} "
        f"{sum(len(chunk.text) for chunk in chunks) / len(chunks):>6.0f} "
        f"{base_overlap:>11.2f} {base_seconds:>6.2f}"
    )

    alternates: list[str] = []
    for geometry in GEOMETRIES:
        label, kind, size, _ = geometry
        alt_id = f"{base_id}-{kind[0]}{size}"
        alternates.append(alt_id)
        alt_chunks = _chunks_for(geometry, document, alt_id)
        try:
            ensure_ingested(store, alt_chunks, document_id=alt_id, reset=True)
        except TokenLimitExceeded as exc:
            # The embedding model's own limit rejects the geometry outright.
            print(f"{label:<30} not ingestible: {exc}")
            continue
        overlap, seconds = _measure_geometry(
            store, retriever, dataset, alt_id, args.k
        )
        print(
            f"{label:<30} {len(alt_chunks):>6} "
            f"{sum(len(chunk.text) for chunk in alt_chunks) / len(alt_chunks):>6.0f} "
            f"{overlap:>11.2f} {seconds:>6.2f}"
        )

    if args.keep:
        print(f"\nAlternate chunks kept: {', '.join(alternates)}")
    else:
        with store.engine.begin() as connection:
            connection.execute(
                sa.delete(ChunkRecord).where(
                    ChunkRecord.document_id.in_(alternates)
                )
            )
        print("\nAlternate chunks deleted (pass --keep to keep them).")

    print(
        "\nNot adopted: the stage-5/6/7 labels are chunk ids at "
        f"{dataset.corpus.chunk_size}/{dataset.corpus.overlap}, so this "
        "diagnostic cannot show a Recall@5 change; changing the geometry "
        "would make the existing benchmark unscoreable."
    )
    return 0


# --------------------------------------------------------------------------- #
# Stage-9 rerun
# --------------------------------------------------------------------------- #
def run_stage9(
    store: VectorStore, embedder: object, args: argparse.Namespace
) -> int:
    """Answer the stage-9 questions with the baseline and the chosen variant."""
    dataset = load_generation_dataset(_repo_path(args.generation_dataset))
    variants = dict(build_hybrid_variants(store, embedder))
    if args.variant not in variants:
        print(
            f"error: unknown --variant {args.variant!r}; choose one of: "
            + ", ".join(repr(name) for name in variants),
            file=sys.stderr,
        )
        return 2

    reports = []
    for name, hybrid in (
        ("Baseline (stages 6-8)", HybridRetriever(store, embedder)),
        (f"Adopted: {args.variant}", variants[args.variant]),
    ):
        runner = PipelineAnswerRunner(
            hybrid,
            LLMService(),
            candidate_k=args.candidate_k,
            retries=args.retries,
            retry_backoff=args.retry_backoff,
        )
        print(f"Running {name} ...", flush=True)
        started = time.perf_counter()
        report = evaluate_answers(runner, dataset, system=name)
        print(f"  {time.perf_counter() - started:.1f} s", flush=True)
        reports.append(report)

    print()
    for report in reports:
        print(format_report(report), end="")
        print()

    baseline, adopted = reports
    print()
    print("Answer quality (the same questions, model, prompt and candidate count)")
    print(f"{'metric':<22} {'baseline':>9} {'adopted':>9} {'delta':>8}")
    for label, before, after in (
        ("Faithfulness", baseline.faithfulness, adopted.faithfulness),
        ("Answer relevance", baseline.answer_relevance, adopted.answer_relevance),
        ("Citation precision", baseline.citation_precision, adopted.citation_precision),
        ("Citation coverage", baseline.citation_coverage, adopted.citation_coverage),
        ("Key-point coverage", baseline.key_point_coverage, adopted.key_point_coverage),
        ("Refusal accuracy", baseline.refusal_accuracy, adopted.refusal_accuracy),
    ):
        if before is None or after is None:
            print(f"{label:<22} {'-':>9} {'-':>9} {'-':>8}")
            continue
        print(
            f"{label:<22} {before:>9.3f} {after:>9.3f} "
            f"{after - before:>+8.3f}"
        )
    print()
    print(
        f"{'failures':<22} {sum(baseline.failure_counts.values()):>9d} "
        f"{sum(adopted.failure_counts.values()):>9d} "
        f"{sum(adopted.failure_counts.values()) - sum(baseline.failure_counts.values()):>+8d}"
    )
    print()
    print(f"Baseline failures: {baseline.failure_counts}")
    print(f"Adopted failures : {adopted.failure_counts}")

    if args.json:
        payload = {
            "dataset": str(_repo_path(args.generation_dataset)),
            "variant": args.variant,
            "candidate_k": args.candidate_k,
            "reports": [report.model_dump() for report in reports],
        }
        Path(args.json).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nJSON written to {args.json}")
    return 0


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare stage-5/6/7 retrieval baselines with one-variable "
        "tuning experiments on the labelled questions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  ../.venv/Scripts/python scripts/tune_retrieval.py\n"
            "  ../.venv/Scripts/python scripts/tune_retrieval.py --diagnose\n"
            "  ../.venv/Scripts/python scripts/tune_retrieval.py --geometry\n"
            "  ../.venv/Scripts/python scripts/tune_retrieval.py --stage9 \\\n"
            "      --variant 'Hybrid relaxed keyword (or)'\n"
        ),
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET_PATH),
        help="labelled retrieval set (default: eval/retrieval_queries.json)",
    )
    parser.add_argument(
        "--generation-dataset",
        default="eval/generation_queries.json",
        help="labelled answer set, whose labelled subset is scored too "
        "(default: eval/generation_queries.json)",
    )
    parser.add_argument(
        "--corpus",
        default=None,
        help="PDF to ingest instead of the dataset's recorded path",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="database to ingest/evaluate against (default: DATABASE_URL)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"cut-off for every metric (default: {DEFAULT_K})",
    )
    parser.add_argument(
        "--wide-k",
        type=int,
        default=10,
        help="second cut-off for Recall/MRR/nDCG (default: 10)",
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        default=None,
        help="also write the results as JSON",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="require the corpus to be stored already; never embed it",
    )
    parser.add_argument(
        "--reset-document",
        action="store_true",
        help="delete this document's stored chunks before ingesting",
    )
    parser.add_argument(
        "--rerank-model",
        default=RERANK_MODEL_NAME,
        help=f"cross-encoder for stage 7 (default: {RERANK_MODEL_NAME})",
    )
    parser.add_argument(
        "--rerank-batch-size",
        type=int,
        default=DEFAULT_RERANK_BATCH_SIZE,
        help=f"pairs per cross-encoder batch (default: "
        f"{DEFAULT_RERANK_BATCH_SIZE})",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="print the root-cause rank table instead of the experiments",
    )
    parser.add_argument(
        "--geometry",
        action="store_true",
        help="run the chunk-size / token-chunking diagnostic",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="keep the alternate-geometry chunks in the database",
    )
    parser.add_argument(
        "--stage9",
        action="store_true",
        help="rerun the answer benchmark for the baseline and --variant",
    )
    parser.add_argument(
        "--variant",
        default=DEFAULT_STAGE9_VARIANT,
        help=f"hybrid variant for --stage9 (default: "
        f"{DEFAULT_STAGE9_VARIANT!r})",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help=f"candidates stage 9 reranks per question (default: "
        f"{DEFAULT_CANDIDATE_K})",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="retries for a rate-limited (HTTP 429) question (default: 2)",
    )
    parser.add_argument(
        "--retry-backoff",
        type=float,
        default=5.0,
        help="seconds before the first retry, doubled each time (default: 5)",
    )
    args = parser.parse_args(argv)
    for name, value in (
        ("--k", args.k),
        ("--wide-k", args.wide_k),
        ("--candidate-k", args.candidate_k),
        ("--rerank-batch-size", args.rerank_batch_size),
    ):
        if not 1 <= value <= MAX_TOP_K:
            parser.error(f"{name} must be between 1 and {MAX_TOP_K}")
    if args.retries < 0:
        parser.error("--retries must be >= 0")
    if args.retry_backoff < 0:
        parser.error("--retry-backoff must be >= 0")
    if not args.rerank_model.strip():
        parser.error("--rerank-model must be a non-empty model name")
    if args.diagnose and args.geometry:
        parser.error("--diagnose and --geometry are separate runs")
    if args.diagnose and args.stage9:
        parser.error("--diagnose and --stage9 are separate runs")
    if args.geometry and args.stage9:
        parser.error("--geometry and --stage9 are separate runs")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the selected mode; returns the process exit code."""
    args = _parse_args(argv)
    try:
        dataset_path = _repo_path(args.dataset)
        dataset = load_dataset(dataset_path)
        overlap = as_retrieval_dataset(
            load_generation_dataset(_repo_path(args.generation_dataset))
        )
        corpus_path = _repo_path(args.corpus or dataset.corpus.path)
        chunks = corpus_chunks(dataset, corpus_path)

        engine = create_db_engine(args.database_url)
        store = VectorStore(engine)
        stored, inserted = ensure_ingested(
            store,
            chunks,
            document_id=dataset.corpus.document_id,
            reset=args.reset_document,
            skip_ingest=args.skip_ingest,
        )
        embedder = get_default_service()
        _warm_up(store, embedder, dataset, args)

        print(f"Dataset  : {dataset_path} ({dataset.query_count} questions)")
        print(
            f"Subset   : {overlap.query_count} labelled answer-benchmark "
            f"questions"
        )
        print(
            f"Corpus   : {corpus_path} ({len(chunks)} chunks at "
            f"{dataset.corpus.chunk_size}/{dataset.corpus.overlap})"
        )
        print(
            f"Database : {_safe_url(str(engine.url))} -- {stored} chunks for "
            f"'{dataset.corpus.document_id}' ({inserted} inserted)"
        )
        print(f"Reranker : {args.rerank_model}")
        print()

        if args.stage9:
            return run_stage9(store, embedder, args)
        if args.geometry:
            return run_geometry(
                store, embedder, dataset, corpus_path, chunks, args
            )
        if args.diagnose:
            return run_diagnose(store, embedder, dataset, overlap, args)
        return run_experiments(store, embedder, dataset, overlap, args)
    except (
        DatasetError,
        PdfExtractionError,
        TokenLimitExceeded,
        RuntimeError,
        SQLAlchemyError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
