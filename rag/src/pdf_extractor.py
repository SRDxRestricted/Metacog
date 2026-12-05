"""PDF text extraction — stage 1 of the Metacog RAG ingestion pipeline.

This module does one job: turn a PDF file into structured, page-numbered text.
It stops before chunking, embedding, persistence and prompting; downstream
stages consume :class:`PdfDocument` and never touch PyMuPDF again.

Design notes
------------
* **One source of truth per page.** Only ``text`` is stored; character counts,
  the OCR flags and the document totals are computed properties, so a field
  can never disagree with the text it describes.
* **Page numbers are 1-based**, matching how citations refer to pages:
  ``pages[0].page_number == 1``.
* **Extraction is best-effort per page.** One blank (image-only) page never
  fails the whole document; it is reported through ``needs_ocr`` instead.
* **Failures are typed.** Every recoverable problem raises a subclass of
  :class:`PdfExtractionError`, so callers can catch the base class for a
  generic "this document could not be ingested" path or handle one case
  specifically.
* **Only real PDFs are accepted.** PyMuPDF also has text and HTML readers, so
  the document type is checked after opening instead of trusting the extension.

Example
-------
>>> from src.pdf_extractor import extract_pdf
>>> doc = extract_pdf("data/handbook.pdf")
>>> doc.page_count
12
>>> doc.pages[0].page_number
1
>>> doc.pages_needing_ocr          # 1-based page numbers that look scanned
[]
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field, computed_field

__all__ = [
    "PdfExtractionError",
    "PdfNotFoundError",
    "InvalidPdfError",
    "EmptyPdfError",
    "EncryptedPdfError",
    "PageText",
    "PdfDocument",
    "extract_pdf",
]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class PdfExtractionError(Exception):
    """Base class for every recoverable failure raised by :func:`extract_pdf`."""


class PdfNotFoundError(PdfExtractionError):
    """The path does not exist, or it exists but is not a regular file."""


class InvalidPdfError(PdfExtractionError):
    """The file exists but PyMuPDF cannot open it as a PDF (corrupt or not a PDF)."""


class EmptyPdfError(PdfExtractionError):
    """The file holds no content: zero bytes, or a well-formed PDF with no pages."""


class EncryptedPdfError(PdfExtractionError):
    """The PDF is password protected and no valid password was supplied."""


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
class PageText(BaseModel):
    """One page's text, plus values derived from it."""

    page_number: int = Field(
        ..., ge=1, description="1-based page number as a reader would cite it."
    )
    text: str = Field(
        ...,
        description="Page text with surrounding whitespace stripped and control "
        "characters removed; internal line breaks are preserved so layout-aware "
        "chunking stays possible.",
    )

    @computed_field(description="Number of characters in ``text``.")
    @property
    def char_count(self) -> int:
        return len(self.text)

    @computed_field(
        description="True when the page yielded no text — typically a scanned or "
        "image-only page that needs OCR before it is usable."
    )
    @property
    def needs_ocr(self) -> bool:
        return not self.text


class PdfDocument(BaseModel):
    """Structured result of extracting one PDF."""

    path: str = Field(..., description="Path the document was read from.")
    pages: list[PageText] = Field(
        default_factory=list, description="Per-page results, ordered by page number."
    )
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="Non-empty PDF metadata fields (title, author, subject, ...).",
    )

    @computed_field(description="Total number of pages.")
    @property
    def page_count(self) -> int:
        return len(self.pages)

    @computed_field(description="Sum of ``char_count`` over all pages.")
    @property
    def total_chars(self) -> int:
        return sum(page.char_count for page in self.pages)

    @computed_field(
        description="1-based page numbers with no extractable text, in order."
    )
    @property
    def pages_needing_ocr(self) -> list[int]:
        return [page.page_number for page in self.pages if page.needs_ocr]

    @computed_field(
        description="True when every page lacks extractable text, i.e. the file is "
        "almost certainly a pure scan and needs OCR as a whole."
    )
    @property
    def is_scanned(self) -> bool:
        return bool(self.pages) and all(page.needs_ocr for page in self.pages)


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
def extract_pdf(path: str | Path, *, password: str | None = None) -> PdfDocument:
    """Extract text page by page from the PDF at ``path``.

    Parameters
    ----------
    path:
        Path to a PDF file. ``~`` is expanded; a missing path or a directory
        raises :class:`PdfNotFoundError`.
    password:
        Optional user password for encrypted PDFs.

    Returns
    -------
    PdfDocument
        Structured per-page text, aggregate counts and OCR hints.

    Raises
    ------
    PdfNotFoundError
        Path missing or not a regular file.
    InvalidPdfError
        File present but not openable as a PDF (corrupt, truncated, not a PDF).
    EmptyPdfError
        Zero-byte file, or a valid PDF container with zero pages.
    EncryptedPdfError
        Password required and missing/incorrect.
    """
    pdf_path = Path(path).expanduser()

    # is_file() is False for both a missing path and a directory, so this one
    # check covers "missing" and "not a PDF file" before PyMuPDF sees anything.
    if not pdf_path.is_file():
        raise PdfNotFoundError(f"PDF not found or not a file: {pdf_path}")

    try:
        document = pymupdf.open(pdf_path)
    except pymupdf.EmptyFileError as exc:
        # A 0-byte file is empty rather than corrupt; keep those separate.
        raise EmptyPdfError(f"PDF file is empty (0 bytes): {pdf_path}") from exc
    except Exception as exc:  # PyMuPDF raises several unrelated exception types
        raise InvalidPdfError(f"Could not open {pdf_path} as a PDF: {exc}") from exc

    try:
        # PyMuPDF selects a reader from the file's content, so a .txt or .html
        # file opens as a document with "pages". This module only accepts PDFs.
        if not document.is_pdf:
            raise InvalidPdfError(f"File is not a PDF: {pdf_path}")

        if document.needs_pass:
            if not password:
                raise EncryptedPdfError(
                    f"PDF is password protected, no password given: {pdf_path}"
                )
            # A wrong password leaves the document locked, so report that as
            # "encrypted" rather than letting page access fail obscurely.
            if not document.authenticate(password):
                raise EncryptedPdfError(f"PDF password is incorrect: {pdf_path}")

        if document.page_count == 0:
            # A file MuPDF had to repair and still could not read one page from
            # is damaged (usually truncated), not an intentionally empty PDF.
            if document.is_repaired:
                raise InvalidPdfError(
                    f"PDF is damaged and yielded no readable pages: {pdf_path}"
                )
            raise EmptyPdfError(f"PDF contains no pages: {pdf_path}")

        raw_metadata = document.metadata or {}
        return PdfDocument(
            path=str(pdf_path),
            pages=[
                _extract_page(page, page_number)
                for page_number, page in enumerate(document, start=1)
            ],
            # PyMuPDF fills unused metadata slots with "" and some with None.
            metadata={
                key: value
                for key, value in raw_metadata.items()
                if isinstance(value, str) and value.strip()
            },
        )
    finally:
        # Always release the file handle, including on the error paths above.
        document.close()


# Maths and symbol fonts sometimes hand back C0 control codes in place of
# punctuation glyphs (\x12 for a bracket, say). They are invisible, never real
# document text, and a literal NUL breaks Postgres text columns downstream.
# Tab and newline are kept so structure survives.
_CONTROL_CHARS = {code: None for code in range(0x20) if code not in (0x09, 0x0A)}


def _extract_page(page: pymupdf.Page, page_number: int) -> PageText:
    """Read one page's text.

    ``"text"`` is PyMuPDF's plain-text mode: reading order, no styling. An
    image-only or blank page yields an empty string, which is our OCR signal.
    """
    text = page.get_text("text").translate(_CONTROL_CHARS).strip()
    return PageText(page_number=page_number, text=text)
