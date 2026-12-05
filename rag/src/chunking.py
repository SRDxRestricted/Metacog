"""Recursive text chunking — stage 2 of the Metacog RAG ingestion pipeline.

Takes :class:`~src.pdf_extractor.PdfDocument` and turns it into ordered,
citation-ready :class:`Chunk` objects. It stops before embeddings, storage and
generation.

Design notes
------------
* **A chunk never spans pages.** Splitting is done one page at a time, so every
  chunk carries exactly one ``page_number``. A question answered from a chunk
  can therefore be cited to one specific page, which would be ambiguous if a
  chunk straddled a page break.
* **Chunks are contiguous slices of the page text.** ``char_start`` /
  ``char_end`` are 0-based offsets into the page text, so
  ``document.pages[i].text[chunk.char_start:chunk.char_end].strip()``
  reproduces ``chunk.text`` exactly — the citation can be verified, not just
  trusted.
* **Boundaries are tried strongest first.** Paragraph break, then sentence
  end, then word boundary, then (only for a word longer than the whole window)
  a hard cut. A weaker boundary is used only when no stronger one fits inside
  the window, which keeps chunks semantically whole where the text allows it.
* **No empty or redundant chunks.** Whitespace-only windows are skipped, and
  every cut lands past the previous chunk's last character, so a chunk always
  carries new text instead of re-emitting the overlap. A repeated section in
  the source is kept — it is real text at a different offset — rather than
  silently deduplicated.
* **Overlap starts on a word boundary.** The recorded overlap is a maximum, not
  a promise: the start is nudged forward to the next word so a chunk never
  opens with half a word.
* **Page numbers are 1-based** (as citations refer to them); ``chunk_index`` is
  1-based and runs across the whole document, so it identifies a chunk
  uniquely together with ``document_id``.

Example
-------
>>> from src.chunking import ChunkingConfig, TextChunker
>>> from src.pdf_extractor import extract_pdf
>>> doc = extract_pdf("data/handbook.pdf")
>>> chunks = TextChunker(ChunkingConfig(chunk_size=800, overlap=150)).chunk_document(doc)
>>> chunks[0].chunk_id
'handbook:1:1'
>>> chunks[0].page_number
1
"""

from __future__ import annotations

import bisect
import re
from pathlib import Path

from pydantic import BaseModel, Field, computed_field, model_validator

from src.pdf_extractor import PageText, PdfDocument

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "ChunkingConfig",
    "Chunk",
    "TextChunker",
    "chunk_document",
]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
#: Default character window of one chunk — the single source of truth.
#: ``.env.example``'s ``CHUNK_SIZE`` mirrors it (see
#: ``tests/test_config_consistency.py``), so the two cannot drift apart.
DEFAULT_CHUNK_SIZE = 1000

#: Default number of characters repeated between chunks, matching
#: ``ChunkOverlap`` in ``.env.example``.
DEFAULT_CHUNK_OVERLAP = 150


class ChunkingConfig(BaseModel):
    """Tunable chunk geometry.

    ``chunk_size`` is a ceiling: a chunk may come out shorter when a paragraph
    or sentence boundary arrives early, but never longer. ``overlap`` repeats
    the tail of a chunk at the start of the next one so a sentence split across
    a boundary is still fully visible to the retriever.

    The field defaults are :data:`DEFAULT_CHUNK_SIZE` and
    :data:`DEFAULT_CHUNK_OVERLAP`, which are what ``.env.example`` documents.
    """

    model_config = {"frozen": True}

    chunk_size: int = Field(
        DEFAULT_CHUNK_SIZE,
        ge=1,
        description="Maximum characters per chunk.",
    )
    overlap: int = Field(
        DEFAULT_CHUNK_OVERLAP,
        ge=0,
        description="Maximum characters repeated from the end of the previous "
        "chunk at the start of the next one.",
    )

    @model_validator(mode="after")
    def _overlap_fits(self) -> "ChunkingConfig":
        if self.overlap >= self.chunk_size:
            raise ValueError(
                f"overlap ({self.overlap}) must be smaller than chunk_size "
                f"({self.chunk_size}); otherwise chunks would not advance"
            )
        return self

    @property
    def min_chunk_size(self) -> int:
        """How short a chunk may be before a weaker boundary is preferred.

        Half a window keeps paragraphs from being emitted as fragments; the
        overlap plus one guarantees forward progress when the overlap is
        larger than that.
        """
        return max(self.overlap + 1, self.chunk_size // 2)


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
class Chunk(BaseModel):
    """One retrievable unit of text, tied to the page it came from."""

    document_id: str = Field(
        ..., min_length=1, description="Stable identifier of the source document."
    )
    page_number: int = Field(
        ..., ge=1, description="1-based page the chunk was taken from."
    )
    chunk_index: int = Field(
        ...,
        ge=1,
        description="1-based position of the chunk within the document, in "
        "reading order.",
    )
    text: str = Field(
        ..., min_length=1, description="Chunk text, stripped, no page-mixed content."
    )
    char_start: int = Field(
        ...,
        ge=0,
        description="0-based offset of the chunk's first character in its page "
        "text.",
    )
    char_end: int = Field(
        ...,
        ge=0,
        description="0-based offset just past the chunk's last character in its "
        "page text.",
    )

    @computed_field(description="Number of characters in ``text``.")
    @property
    def char_count(self) -> int:
        return len(self.text)

    @computed_field(description="Number of whitespace-separated words in ``text``.")
    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @computed_field(
        description="Citation handle: ``document_id:page_number:chunk_index``."
    )
    @property
    def chunk_id(self) -> str:
        return f"{self.document_id}:{self.page_number}:{self.chunk_index}"


# --------------------------------------------------------------------------- #
# Boundary detection
# --------------------------------------------------------------------------- #
# A blank line: the strongest boundary, and how PyMuPDF separates paragraphs.
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
# Terminal punctuation (optionally followed by a closing quote/bracket) and
# whitespace. PDFs hard-wrap lines, so this also matches the end of a sentence.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])[\"'\u201d\u2019)\]]*\s+")
# Any run of whitespace: the end of a word, however the line wrapped.
_WORD_BREAK = re.compile(r"\s+")


class _Breakpoints:
    """Cut positions for one page, strongest boundary class first.

    Positions are character offsets where a chunk may end; the whitespace at
    that offset stays with the following chunk and is stripped on emit.
    """

    __slots__ = ("_by_strength",)

    def __init__(self, text: str) -> None:
        self._by_strength = (
            [match.start() for match in _PARAGRAPH_BREAK.finditer(text)],
            [match.start() for match in _SENTENCE_BREAK.finditer(text)],
            [match.start() for match in _WORD_BREAK.finditer(text)],
        )

    def split_at(self, floor: int, limit: int) -> int:
        """Last boundary in ``(floor, limit]``, preferring the strongest class.

        Falls back to ``limit`` when no boundary fits, which is the hard cut
        for a single token longer than the chunk window.
        """
        for positions in self._by_strength:
            index = bisect.bisect_right(positions, limit) - 1
            if index >= 0 and positions[index] > floor:
                return positions[index]
        return limit


def _overlap_start(text: str, end: int, overlap: int) -> int:
    """Start offset for the chunk after the one ending at ``end``.

    The overlap is a maximum: the start is moved forward to the next word so a
    chunk never begins mid-word, and is clamped so it always precedes ``end``.
    """
    if overlap <= 0:
        return end

    start = max(0, end - overlap)
    # Mid-word: step forward to the end of the partial word we landed in.
    if start > 0 and not text[start - 1].isspace() and not text[start].isspace():
        while start < end and not text[start].isspace():
            start += 1
    # Skip the whitespace the cut landed on.
    while start < end and text[start].isspace():
        start += 1
    return start if start < end else end


# --------------------------------------------------------------------------- #
# Chunker
# --------------------------------------------------------------------------- #
class TextChunker:
    """Split page text into overlapping, boundary-aligned chunks."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()

    def chunk_document(
        self, document: PdfDocument, *, document_id: str | None = None
    ) -> list[Chunk]:
        """Chunk every page of ``document`` in reading order.

        Pages with no text (scanned or blank) contribute no chunks rather than
        failing the document; they are already reported by
        ``document.pages_needing_ocr``.
        """
        doc_id = document_id or _document_id_from_path(document.path)
        chunks: list[Chunk] = []
        for page in document.pages:
            chunks.extend(
                self.chunk_page(
                    page, document_id=doc_id, start_index=len(chunks) + 1
                )
            )
        return chunks

    def chunk_page(
        self, page: PageText, *, document_id: str, start_index: int = 1
    ) -> list[Chunk]:
        """Chunk one page's text, numbering from ``start_index``."""
        return self.chunk_text(
            page.text,
            document_id=document_id,
            page_number=page.page_number,
            start_index=start_index,
        )

    def chunk_text(
        self,
        text: str,
        *,
        document_id: str,
        page_number: int = 1,
        start_index: int = 1,
    ) -> list[Chunk]:
        """Chunk raw text as if it were one page.

        Convenience entry point for text from a non-PDF source; the result has
        the same shape as :meth:`chunk_document` output.
        """
        if page_number < 1:
            raise ValueError(f"page_number must be >= 1, got {page_number}")
        if start_index < 1:
            raise ValueError(f"start_index must be >= 1, got {start_index}")
        if not text or not text.strip():
            return []

        config = self.config
        breakpoints = _Breakpoints(text)
        length = len(text)
        chunks: list[Chunk] = []

        start = 0
        previous_end = 0

        while start < length:
            target = min(start + config.chunk_size, length)
            if target >= length:
                end = length
            else:
                # The cut must clear the minimum fill and land past the previous
                # chunk's end, so this chunk always carries new text.
                floor = max(previous_end, start + config.min_chunk_size)
                end = breakpoints.split_at(floor, target)
                if end <= start:  # defensive: never stall
                    end = target

            raw = text[start:end]
            stripped = raw.strip()
            emitted_end = end
            if stripped:
                # Leading whitespace belongs to the previous chunk; offsets are
                # measured on the stripped text so they reproduce it exactly.
                lead = len(raw) - len(raw.lstrip())
                chunk_start = start + lead
                emitted_end = chunk_start + len(stripped)
                chunks.append(
                    Chunk(
                        document_id=document_id,
                        page_number=page_number,
                        chunk_index=start_index + len(chunks),
                        text=stripped,
                        char_start=chunk_start,
                        char_end=emitted_end,
                    )
                )

            previous_end = emitted_end
            if end >= length:
                break
            # Overlap is measured from the last character actually emitted, so
            # the shared region is real text rather than boundary whitespace.
            start = _overlap_start(text, emitted_end, config.overlap)

        return chunks


def chunk_document(
    document: PdfDocument,
    config: ChunkingConfig | None = None,
    *,
    document_id: str | None = None,
) -> list[Chunk]:
    """Module-level shortcut for ``TextChunker(config).chunk_document(...)``."""
    return TextChunker(config).chunk_document(document, document_id=document_id)


def _document_id_from_path(path: str) -> str:
    """Default identifier: the file stem, e.g. ``data/handbook.pdf`` -> ``handbook``."""
    stem = Path(path).stem
    return stem or Path(path).name or "document"
