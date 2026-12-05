"""Unit tests for :mod:`src.pdf_extractor`.

Run from the rag/ module root:

    ../.venv/Scripts/python -m unittest discover -s tests -t . -v

Fixtures are generated on the fly with PyMuPDF, so no binary files are needed.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pymupdf

from src.pdf_extractor import (
    EmptyPdfError,
    EncryptedPdfError,
    InvalidPdfError,
    PdfNotFoundError,
    extract_pdf,
)

def build_zero_page_pdf() -> bytes:
    """A well-formed PDF whose page tree is empty.

    PyMuPDF refuses to save a document with zero pages, so this is assembled by
    hand. The xref table matters: without it MuPDF has to repair the file, and a
    repaired document with no readable pages counts as damaged, not empty.
    """
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objects:
        offsets.append(len(out))
        out += obj
    xref_at = len(out)
    out += b"xref\n0 3\n0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += b"trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n"
    out += f"{xref_at}\n%%EOF\n".encode()
    return bytes(out)


class PdfExtractorTests(unittest.TestCase):
    """Each test writes its own PDF into a throwaway directory."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def make_pdf(
        self,
        name: str,
        pages: list[str | None],
        *,
        metadata: dict[str, str] | None = None,
    ) -> Path:
        """Create a PDF; each item is one page's text, or ``None`` for a blank page."""
        path = self.tmp / name
        doc = pymupdf.open()
        try:
            for content in pages:
                page = doc.new_page()
                if content:
                    page.insert_text((72, 72), content, fontsize=12)
            if metadata:
                doc.set_metadata(metadata)
            doc.save(path)
        finally:
            doc.close()
        return path

    # -- happy path -------------------------------------------------------- #
    def test_extracts_text_page_by_page(self) -> None:
        path = self.make_pdf(
            "text.pdf", ["First page text", "Second page text", "Third page text"]
        )

        result = extract_pdf(path)

        self.assertEqual(result.path, str(path))
        self.assertEqual(result.page_count, 3)
        self.assertEqual([p.page_number for p in result.pages], [1, 2, 3])
        self.assertEqual(
            [p.text for p in result.pages],
            ["First page text", "Second page text", "Third page text"],
        )
        self.assertEqual(result.pages[0].char_count, len("First page text"))
        self.assertEqual(result.total_chars, sum(len(p.text) for p in result.pages))
        self.assertEqual(result.pages_needing_ocr, [])
        self.assertFalse(result.is_scanned)

    def test_captures_non_empty_metadata(self) -> None:
        path = self.make_pdf(
            "meta.pdf", ["Body"], metadata={"title": "Handbook", "author": "Ada"}
        )

        metadata = extract_pdf(path).metadata

        self.assertEqual(metadata["title"], "Handbook")
        self.assertEqual(metadata["author"], "Ada")
        self.assertNotIn("", metadata.values())

    # -- pages without text ------------------------------------------------ #
    def test_blank_page_is_flagged_for_ocr(self) -> None:
        path = self.make_pdf(
            "mixed.pdf", ["Readable page", None, "Another readable page"]
        )

        result = extract_pdf(path)

        blank = result.pages[1]
        self.assertEqual(blank.page_number, 2)
        self.assertEqual(blank.text, "")
        self.assertTrue(blank.needs_ocr)
        # Only the blank page is reported, and numbering stays intact.
        self.assertEqual(result.pages_needing_ocr, [2])
        self.assertEqual([p.page_number for p in result.pages], [1, 2, 3])
        self.assertFalse(result.is_scanned)

    def test_all_blank_pages_marks_document_as_scanned(self) -> None:
        result = extract_pdf(self.make_pdf("scan.pdf", [None, None]))

        self.assertTrue(result.is_scanned)
        self.assertEqual(result.pages_needing_ocr, [1, 2])
        self.assertEqual(result.total_chars, 0)

    def test_control_characters_are_stripped(self) -> None:
        # Symbol fonts can yield raw C0 codes; a NUL would also break Postgres.
        result = extract_pdf(self.make_pdf("controls.pdf", ["before\x00\x01\x12after"]))

        self.assertEqual(result.pages[0].text, "beforeafter")

    # -- failure handling -------------------------------------------------- #
    def test_missing_path_or_directory_is_not_found(self) -> None:
        for path in (self.tmp / "does_not_exist.pdf", self.tmp):
            with self.subTest(path=path), self.assertRaises(PdfNotFoundError):
                extract_pdf(path)

    def test_unusable_documents_raise_typed_errors(self) -> None:
        cases = {
            "not_a_pdf.pdf": (b"plain text, definitely not a PDF", InvalidPdfError),
            "empty_file.pdf": (b"", EmptyPdfError),
            "zero_pages.pdf": (build_zero_page_pdf(), EmptyPdfError),
            # Dropping the xref/trailer leaves a file MuPDF repairs into no pages.
            "truncated.pdf": (build_zero_page_pdf().split(b"xref")[0], InvalidPdfError),
        }

        for name, (content, expected) in cases.items():
            path = self.tmp / name
            path.write_bytes(content)
            with self.subTest(name=name), self.assertRaises(expected):
                extract_pdf(path)

    def test_non_pdf_files_are_rejected(self) -> None:
        # PyMuPDF's own text and HTML readers would otherwise return "pages".
        files = {"notes.txt": b"hello", "page.html": b"<html><body>hi</body></html>"}
        for name, content in files.items():
            path = self.tmp / name
            path.write_bytes(content)
            with self.subTest(name=name), self.assertRaises(InvalidPdfError):
                extract_pdf(path)

    def test_encrypted_pdf_requires_correct_password(self) -> None:
        path = self.tmp / "encrypted.pdf"
        doc = pymupdf.open()
        try:
            doc.new_page().insert_text((72, 72), "Confidential", fontsize=12)
            doc.save(
                path,
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw="owner",
                user_pw="secret",
            )
        finally:
            doc.close()

        for password in (None, "wrong"):
            with self.subTest(password=password), self.assertRaises(EncryptedPdfError):
                extract_pdf(path, password=password)
        self.assertEqual(
            extract_pdf(path, password="secret").pages[0].text, "Confidential"
        )


if __name__ == "__main__":
    unittest.main()
