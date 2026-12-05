"""Run the end-to-end RAG benchmark: stages 6, 7 and 8, with stage-5/6/7 baselines.

The script is the reproducible entry point for ``eval/generation_queries.json``:
it verifies the corpus against the dataset, ingests it at the recorded chunk
geometry if the database does not hold it yet, asks every labelled question
through the existing answer pipeline, scores the answers with the deterministic
checks in :mod:`src.rag_eval`, and prints the per-question rows, aggregates,
failure tags and per-stage latency. It also runs the stage-5, stage-6 and
stage-7 retrievers over the same labelled subset, so an end-to-end answer score
can be read next to the retrieval baseline it inherits.

    ../.venv/Scripts/python scripts/evaluate_rag.py

Nothing here changes retrieval, reranking or answer generation: the pipeline
is constructed from the same classes with their own defaults, and the
instrumentation is a set of transparent timing wrappers.

The corpus (``data/sample.pdf``) is git-ignored, like everything under
``data/``. If it is missing, place the PDF the dataset was labelled on (its
SHA-256 is in the dataset) at the recorded path, or pass ``--corpus``.

The language model needs a key: set ``LLM_API_KEY`` (or ``GROQ_API_KEY``) in
the environment or in ``.env``. ``--llm-model`` overrides ``LLM_MODEL``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Running a script puts scripts/ on sys.path, not the module root (rag/).
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for entry in (REPO_ROOT, SCRIPTS_DIR):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

# The ingestion helpers (corpus verification, idempotent ingest, system
# construction) already live in the retrieval benchmark; importing them keeps
# one implementation of "make sure this document is stored".
import evaluate_retrieval as retrieval_benchmark  # noqa: E402

from src.embedding_service import (  # noqa: E402
    TokenLimitExceeded,
    get_default_service,
)
from src.hybrid_retriever import DEFAULT_CANDIDATE_K, HybridRetriever  # noqa: E402
from src.llm_service import (  # noqa: E402
    DEFAULT_LLM_MODEL,
    LLMConfigError,
    LLMService,
)
from src.pdf_extractor import PdfExtractionError  # noqa: E402
from src.rag_eval import (  # noqa: E402
    DEFAULT_GENERATION_DATASET_PATH,
    PipelineAnswerRunner,
    as_retrieval_dataset,
    evaluate_answers,
    format_report,
    load_generation_dataset,
)
from src.reranker import RERANK_MODEL_NAME  # noqa: E402
from src.retrieval_eval import (  # noqa: E402
    DEFAULT_K,
    DatasetError,
    evaluate,
)
from src.retriever import MAX_TOP_K  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the complete RAG pipeline (retrieval, reranking "
        "and answer generation) on a hand-labelled question set.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  ../.venv/Scripts/python scripts/evaluate_rag.py\n"
            "  ../.venv/Scripts/python scripts/evaluate_rag.py --skip-ingest "
            "--json rag_results.json\n"
            "  ../.venv/Scripts/python scripts/evaluate_rag.py --k 3 --candidate-k 30\n"
            "  ../.venv/Scripts/python scripts/evaluate_rag.py --no-baselines\n"
        ),
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_GENERATION_DATASET_PATH),
        help="labelled answer set (default: eval/generation_queries.json)",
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
        help=f"reranked chunks used as context per question (default: {DEFAULT_K})",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help="candidates stage 7 reranks per question (default: "
        f"{DEFAULT_CANDIDATE_K})",
    )
    parser.add_argument(
        "--rerank-model",
        default=RERANK_MODEL_NAME,
        help=f"cross-encoder for stage 7 (default: {RERANK_MODEL_NAME})",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="chat model for stage 8 (default: LLM_MODEL, then "
        f"{DEFAULT_LLM_MODEL})",
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        default=None,
        help="also write every per-question result and aggregate as JSON",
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
    parser.add_argument(
        "--no-baselines",
        action="store_true",
        help="skip the stage-5/6/7 retrieval comparison",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.k <= MAX_TOP_K:
        parser.error(f"--k must be between 1 and {MAX_TOP_K}")
    if not 1 <= args.candidate_k <= MAX_TOP_K:
        parser.error(f"--candidate-k must be between 1 and {MAX_TOP_K}")
    if not args.rerank_model.strip():
        parser.error("--rerank-model must be a non-empty model name")
    if args.llm_model is not None and not args.llm_model.strip():
        parser.error("--llm-model must be a non-empty model name")
    if args.retries < 0:
        parser.error("--retries must be >= 0")
    if args.retry_backoff < 0:
        parser.error("--retry-backoff must be >= 0")
    return args


def _print_retrieval_baselines(reports: list[object]) -> None:
    print("Retrieval baselines (same labelled questions, k cut-off)")
    for report in reports:
        print(
            f"  {report.system:<30} Recall@{report.k}={report.recall_at_k:.3f}  "
            f"MRR@{report.k}={report.mrr_at_k:.3f}  "
            f"nDCG@{report.k}={report.ndcg_at_k:.3f}"
        )


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark; returns the process exit code."""
    args = _parse_args(argv)
    try:
        dataset_path = retrieval_benchmark._repo_path(args.dataset)
        dataset = load_generation_dataset(dataset_path)
        corpus_path = retrieval_benchmark._repo_path(
            args.corpus or dataset.corpus.path
        )
        retrieval_view = as_retrieval_dataset(dataset)
        chunks = retrieval_benchmark.corpus_chunks(retrieval_view, corpus_path)

        engine = retrieval_benchmark.create_db_engine(args.database_url)
        store = VectorStore(engine)
        stored, inserted = retrieval_benchmark.ensure_ingested(
            store,
            chunks,
            document_id=dataset.corpus.document_id,
            reset=args.reset_document,
            skip_ingest=args.skip_ingest,
        )

        embedder = get_default_service()
        llm = LLMService(model=args.llm_model)
        runner = PipelineAnswerRunner(
            HybridRetriever(store, embedder),
            llm,
            rerank_model=args.rerank_model,
            candidate_k=args.candidate_k,
            retries=args.retries,
            retry_backoff=args.retry_backoff,
        )

        baseline_reports = []
        if not args.no_baselines:
            for name, retriever in retrieval_benchmark.build_systems(
                store,
                embedder,
                rerank=True,
                rerank_model=args.rerank_model,
                candidate_k=args.candidate_k,
            ):
                baseline_reports.append(
                    evaluate(retriever, retrieval_view, system=name, k=args.k)
                )
    except (
        DatasetError,
        PdfExtractionError,
        TokenLimitExceeded,
        LLMConfigError,
        RuntimeError,
        SQLAlchemyError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    counts = dataset.answerability_counts
    print(f"Dataset  : {dataset_path} ({dataset.query_count} questions: "
          f"{counts['answerable']} answerable, "
          f"{counts['partially_answerable']} partial, "
          f"{counts['unanswerable']} unanswerable)")
    print(
        f"Corpus   : {corpus_path} ({len(chunks)} chunks at "
        f"{dataset.corpus.chunk_size}/{dataset.corpus.overlap})"
    )
    print(
        f"Database : "
        f"{retrieval_benchmark._safe_url(str(engine.url))} -- {stored} chunks "
        f"for '{dataset.corpus.document_id}' ({inserted} inserted)"
    )
    print(f"Embedder : {dataset.corpus.embedding_model}")
    print(f"Reranker : {args.rerank_model} (candidate_k={args.candidate_k})")
    print(
        f"LLM      : {llm.model_name} at {llm.base_url} "
        f"(temperature={llm.temperature:g}, max_tokens={llm.max_tokens}, "
        f"retries={args.retries} backoff={args.retry_backoff:g}s)"
    )
    print()

    started = time.perf_counter()
    report = evaluate_answers(
        runner,
        dataset,
        system="RAG answer generation (stages 6-8)",
        k=args.k,
        candidate_k=args.candidate_k,
    )
    answer_seconds = time.perf_counter() - started

    print(format_report(report), end="")
    print(
        f"\nWall clock: {answer_seconds:.2f} s for "
        f"{report.query_count} questions "
        f"({answer_seconds / report.query_count:.2f} s/question)"
    )

    if baseline_reports:
        print()
        _print_retrieval_baselines(baseline_reports)

    if args.json:
        payload = {
            "dataset": str(dataset_path),
            "corpus": dataset.corpus.model_dump(),
            "llm": {
                "model": llm.model_name,
                "base_url": llm.base_url,
                "temperature": llm.temperature,
                "max_tokens": llm.max_tokens,
            },
            "reranker": {
                "model": args.rerank_model,
                "candidate_k": args.candidate_k,
            },
            "generation": report.model_dump(),
            "retrieval_baselines": [
                baseline.model_dump() for baseline in baseline_reports
            ],
        }
        Path(args.json).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nJSON written to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
