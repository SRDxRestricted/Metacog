"""Run the retrieval benchmark: stage 5, stage 6 and optionally stage 7.

The script is the reproducible entry point for ``eval/retrieval_queries.json``:
it verifies the corpus and the labels, ingests the corpus at the recorded chunk
geometry if the database does not hold it yet, runs every system over the same
questions and prints the per-question and aggregate metrics. The systems are
stage 5 semantic retrieval, stage 6 hybrid retrieval and, unless
``--no-rerank`` is given, stage 7 hybrid retrieval reranked by a
cross-encoder.

    ../.venv/Scripts/python scripts/evaluate_retrieval.py

The corpus (`data/sample.pdf`) is git-ignored, like everything under `data/`.
If it is missing, place the PDF the dataset was labelled on (its SHA-256 is in
the dataset) at the recorded path, or pass `--corpus` pointing at it.

Nothing here changes retrieval behaviour: stage 5 and stage 6 are constructed
with their own defaults, and stage 7 wraps an unmodified stage-6 retriever, so
all three are asked with the same `top_k` and the same document scope. The
only stage-7 setting this script chooses is the candidate count
(``--candidate-k``, default 20).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

# Running a script puts scripts/ on sys.path, not the module root (rag/).
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import sqlalchemy as sa  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from src.chunking import Chunk, ChunkingConfig, TextChunker  # noqa: E402
from src.database import ChunkRecord, create_db_engine  # noqa: E402
from src.embedding_service import (  # noqa: E402
    TokenLimitExceeded,
    embed_chunks,
    get_default_service,
)
from src.hybrid_retriever import DEFAULT_CANDIDATE_K, HybridRetriever  # noqa: E402
from src.pdf_extractor import PdfExtractionError, extract_pdf  # noqa: E402
from src.retrieval_eval import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    DEFAULT_K,
    DatasetError,
    EvalDataset,
    evaluate,
    format_report,
    load_dataset,
)
from src.reranker import RERANK_MODEL_NAME, CrossEncoderReranker  # noqa: E402
from src.retriever import MAX_TOP_K, Retriever  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402


def _repo_path(value: str | Path) -> Path:
    """Resolve a dataset/corpus path; relative paths are repo-relative."""
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, read in blocks so a large PDF stays out of memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def corpus_chunks(dataset: EvalDataset, corpus_path: Path) -> list[Chunk]:
    """Check the dataset against the PDF, then chunk it as the dataset records.

    Raises:
        DatasetError: the PDF is missing or is not the file the labels were read
            from, the chunking produces a different number of chunks, or a
            labelled chunk id does not exist in that chunking.
    """
    if not corpus_path.is_file():
        raise DatasetError(
            f"corpus PDF not found: {corpus_path}\n"
            f"The dataset was labelled on the file with sha256 "
            f"{dataset.corpus.sha256}. Place that file at "
            f"{dataset.corpus.path!r} or point --corpus at it."
        )

    actual = sha256_of(corpus_path)
    if actual != dataset.corpus.sha256:
        raise DatasetError(
            f"{corpus_path} is not the corpus the labels were read from: "
            f"sha256 {actual} != {dataset.corpus.sha256}"
        )

    chunker = TextChunker(
        ChunkingConfig(
            chunk_size=dataset.corpus.chunk_size,
            overlap=dataset.corpus.overlap,
        )
    )
    chunks = chunker.chunk_document(
        extract_pdf(corpus_path), document_id=dataset.corpus.document_id
    )

    if len(chunks) != dataset.corpus.chunk_count:
        raise DatasetError(
            f"chunking {corpus_path} at "
            f"{dataset.corpus.chunk_size}/{dataset.corpus.overlap} produced "
            f"{len(chunks)} chunks, but the dataset records "
            f"{dataset.corpus.chunk_count}"
        )

    available = {chunk.chunk_id for chunk in chunks}
    missing = sorted(
        {
            chunk_id
            for query in dataset.queries
            for chunk_id in query.relevant_chunk_ids
        }
        - available
    )
    if missing:
        raise DatasetError(
            f"{len(missing)} labelled chunk ids do not exist in this chunking: "
            f"{missing[:5]}"
        )
    return chunks


def ensure_ingested(
    store: VectorStore,
    chunks: list[Chunk],
    *,
    document_id: str,
    reset: bool = False,
    skip_ingest: bool = False,
) -> tuple[int, int]:
    """Make sure the database holds exactly this numbered chunking.

    Returns ``(stored, inserted)``. The corpus is inserted only when the
    document is empty; rows from a different chunking are never mixed with it,
    because that would make the benchmark depend on leftover data.

    Raises:
        RuntimeError: the table is missing, ingestion was skipped, or the
            document holds rows from another chunking.
    """
    with store.engine.begin() as connection:
        if connection.scalar(sa.text("SELECT to_regclass('chunks')")) is None:
            raise RuntimeError(
                "the chunks table does not exist; run "
                "`../.venv/Scripts/python -m alembic upgrade head` first"
            )
        if reset:
            connection.execute(
                sa.delete(ChunkRecord).where(
                    ChunkRecord.document_id == document_id
                )
            )

    expected = len(chunks)
    stored = store.count_chunks(document_id=document_id)
    if stored == expected:
        return stored, 0
    if skip_ingest:
        raise RuntimeError(
            f"--skip-ingest was given, but document {document_id!r} holds "
            f"{stored} chunks and the dataset expects {expected}"
        )
    if stored:
        raise RuntimeError(
            f"document {document_id!r} already holds {stored} chunks from a "
            f"different chunking (expected {expected}); re-run with "
            f"--reset-document to replace them"
        )

    written = store.insert_chunks(embed_chunks(chunks))
    return store.count_chunks(document_id=document_id), written


def _safe_url(url: str) -> str:
    """Render a database URL without its password."""
    try:
        return make_url(url).render_as_string(hide_password=True)
    except Exception:  # noqa: BLE001 - display only
        return "<database URL>"


def build_systems(
    store: VectorStore,
    embedder: object,
    *,
    rerank: bool = True,
    rerank_model: str = RERANK_MODEL_NAME,
    candidate_k: int = DEFAULT_CANDIDATE_K,
) -> list[tuple[str, object]]:
    """The systems to compare, in report order.

    Stage 5 and stage 6 are built with their own defaults, exactly as in the
    previous benchmark. Stage 7 wraps that same stage-6 object, so it consumes
    the hybrid ranking instead of re-deriving it; nothing in either retriever
    changes.
    """
    semantic = Retriever(store, embedder)
    hybrid = HybridRetriever(store, embedder)
    systems: list[tuple[str, object]] = [
        ("Semantic (stage 5)", semantic),
        ("Hybrid (stage 6)", hybrid),
    ]
    if rerank:
        systems.append(
            (
                "Hybrid + reranker (stage 7)",
                CrossEncoderReranker(
                    hybrid,
                    model_name=rerank_model,
                    default_candidate_k=candidate_k,
                ),
            )
        )
    return systems


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare stage 5 semantic retrieval with stage 6 hybrid "
        "retrieval on a labelled question set.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  ../.venv/Scripts/python scripts/evaluate_retrieval.py\n"
            "  ../.venv/Scripts/python scripts/evaluate_retrieval.py --k 3 --json results.json\n"
            "  ../.venv/Scripts/python scripts/evaluate_retrieval.py --skip-ingest\n"
            "  ../.venv/Scripts/python scripts/evaluate_retrieval.py --no-rerank\n"
        ),
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET_PATH),
        help="labelled question set (default: eval/retrieval_queries.json)",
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
        "--json",
        metavar="PATH",
        default=None,
        help="also write the per-question results as JSON",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="require the corpus to be stored already; never embed it",
    )
    parser.add_argument(
        "--rerank-model",
        default=RERANK_MODEL_NAME,
        help=f"cross-encoder for stage 7 (default: {RERANK_MODEL_NAME})",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help="candidates stage 7 reranks per question (default: "
        f"{DEFAULT_CANDIDATE_K})",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="skip stage 7; run stages 5 and 6 only",
    )
    parser.add_argument(
        "--reset-document",
        action="store_true",
        help="delete this document's stored chunks before ingesting",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.k <= MAX_TOP_K:
        parser.error(f"--k must be between 1 and {MAX_TOP_K}")
    if not 1 <= args.candidate_k <= MAX_TOP_K:
        parser.error(f"--candidate-k must be between 1 and {MAX_TOP_K}")
    if not args.rerank_model.strip():
        parser.error("--rerank-model must be a non-empty model name")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark; returns the process exit code."""
    args = _parse_args(argv)
    try:
        dataset_path = _repo_path(args.dataset)
        dataset = load_dataset(dataset_path)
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
        systems = build_systems(
            store,
            embedder,
            rerank=not args.no_rerank,
            rerank_model=args.rerank_model,
            candidate_k=args.candidate_k,
        )
        reports = []
        timings: list[float] = []
        for name, retriever in systems:
            started = time.perf_counter()
            reports.append(
                evaluate(retriever, dataset, system=name, k=args.k)
            )
            timings.append(time.perf_counter() - started)
    except (
        DatasetError,
        PdfExtractionError,
        TokenLimitExceeded,
        RuntimeError,
        SQLAlchemyError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"Dataset  : {dataset_path} ({dataset.query_count} questions)")
    print(
        f"Corpus   : {corpus_path} ({len(chunks)} chunks at "
        f"{dataset.corpus.chunk_size}/{dataset.corpus.overlap})"
    )
    print(
        f"Database : {_safe_url(str(engine.url))} -- {stored} chunks for "
        f"'{dataset.corpus.document_id}' ({inserted} inserted)"
    )
    print(f"Embedder : {dataset.corpus.embedding_model}")
    print(
        "Reranker : disabled (--no-rerank)"
        if args.no_rerank
        else f"Reranker : {args.rerank_model} "
        f"(candidate_k={args.candidate_k})"
    )
    print()
    print(format_report(reports), end="")

    print()
    print(f"Timing (one pass over {dataset.query_count} questions, CPU)")
    for report, seconds in zip(reports, timings):
        print(
            f"  {report.system:<30} {seconds:7.2f} s  "
            f"{seconds / dataset.query_count:6.3f} s/question"
        )

    if args.json:
        payload = {
            "dataset": str(dataset_path),
            "corpus": dataset.corpus.model_dump(),
            "k": args.k,
            "reranker": (
                None
                if args.no_rerank
                else {
                    "model": args.rerank_model,
                    "candidate_k": args.candidate_k,
                }
            ),
            "systems": [report.model_dump() for report in reports],
        }
        Path(args.json).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nJSON written to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
