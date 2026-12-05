"""Unit tests for :mod:`src.chunking`.

Run from the rag/ module root:

    ../.venv/Scripts/python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from src.chunking import ChunkingConfig, TextChunker, chunk_document
from src.pdf_extractor import PageText, PdfDocument

LONG_TEXT = " ".join(f"Sentence number {i} carries some payload text." for i in range(120))


def make_document(pages: list[str], path: str = "data/report.pdf") -> PdfDocument:
    """Build a PdfDocument from page strings, numbered 1..n."""
    return PdfDocument(
        path=path,
        pages=[
            PageText(page_number=number, text=text)
            for number, text in enumerate(pages, start=1)
        ],
    )


class ChunkingConfigTests(unittest.TestCase):
    def test_rejects_overlap_not_smaller_than_chunk_size(self) -> None:
        for overlap in (500, 501):
            with self.subTest(overlap=overlap), self.assertRaises(ValidationError):
                ChunkingConfig(chunk_size=500, overlap=overlap)

    def test_rejects_non_positive_chunk_size(self) -> None:
        with self.assertRaises(ValidationError):
            ChunkingConfig(chunk_size=0, overlap=0)


class ShortTextTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self) -> None:
        text = "A single short sentence."
        chunks = TextChunker(ChunkingConfig(chunk_size=500, overlap=100)).chunk_text(
            text, document_id="doc"
        )

        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(chunk.text, text)
        self.assertEqual(chunk.document_id, "doc")
        self.assertEqual(chunk.page_number, 1)
        self.assertEqual(chunk.chunk_index, 1)
        self.assertEqual((chunk.char_start, chunk.char_end), (0, len(text)))
        self.assertEqual(chunk.chunk_id, "doc:1:1")
        self.assertEqual(chunk.word_count, 4)

    def test_short_page_in_document_stays_whole(self) -> None:
        chunks = chunk_document(
            make_document(["tiny page"]), ChunkingConfig(chunk_size=400, overlap=50)
        )

        self.assertEqual([c.text for c in chunks], ["tiny page"])


class LongTextTests(unittest.TestCase):
    def test_long_text_splits_within_size_limit_and_covers_every_word(self) -> None:
        config = ChunkingConfig(chunk_size=300, overlap=0)
        chunks = TextChunker(config).chunk_text(LONG_TEXT, document_id="long")

        self.assertGreater(len(chunks), 5)
        self.assertEqual([c.chunk_index for c in chunks], list(range(1, len(chunks) + 1)))
        for chunk in chunks:
            self.assertLessEqual(chunk.char_count, config.chunk_size)
        # No overlap and no dropped words: the chunks reassemble the source.
        self.assertEqual(
            " ".join(" ".join(c.text.split()) for c in chunks).split(),
            LONG_TEXT.split(),
        )

    def test_paragraph_boundaries_are_preferred(self) -> None:
        paragraphs = [
            f"Paragraph {i}: " + " ".join(["alpha beta gamma delta epsilon."] * 4)
            for i in range(6)
        ]
        text = "\n\n".join(paragraphs)
        chunks = TextChunker(ChunkingConfig(chunk_size=600, overlap=0)).chunk_text(
            text, document_id="paras"
        )

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            # Whole paragraphs only: each chunk starts and ends on one.
            self.assertTrue(chunk.text.startswith("Paragraph "))
            self.assertTrue(chunk.text.endswith("epsilon."))

    def test_sentence_boundaries_are_preferred(self) -> None:
        chunks = TextChunker(ChunkingConfig(chunk_size=180, overlap=0)).chunk_text(
            LONG_TEXT, document_id="sentences"
        )

        for chunk in chunks[:-1]:
            self.assertTrue(
                chunk.text.endswith("."), f"cut mid-sentence: {chunk.text!r}"
            )

    def test_word_longer_than_chunk_is_hard_split(self) -> None:
        # No whitespace to break on, so the window limit is the only option.
        text = "a" * 450
        chunks = TextChunker(ChunkingConfig(chunk_size=100, overlap=0)).chunk_text(
            text, document_id="word"
        )

        self.assertEqual([c.char_count for c in chunks], [100, 100, 100, 100, 50])
        self.assertEqual("".join(c.text for c in chunks), text)

    def test_offsets_reproduce_chunk_text_from_the_page(self) -> None:
        page_text = LONG_TEXT + "\n\n" + LONG_TEXT
        chunks = TextChunker(ChunkingConfig(chunk_size=250, overlap=60)).chunk_text(
            page_text, document_id="offsets"
        )

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(
                page_text[chunk.char_start : chunk.char_end].strip(), chunk.text
            )


class OverlapTests(unittest.TestCase):
    def test_chunks_overlap_and_advance(self) -> None:
        config = ChunkingConfig(chunk_size=200, overlap=50)
        chunks = TextChunker(config).chunk_text(LONG_TEXT, document_id="overlap")

        self.assertGreater(len(chunks), 3)
        for previous, current in zip(chunks, chunks[1:]):
            shared = previous.char_end - current.char_start
            self.assertGreater(shared, 0, "chunks do not overlap")
            self.assertLessEqual(shared, config.overlap)
            # Overlap is real text, not just whitespace.
            self.assertGreater(
                len(LONG_TEXT[current.char_start : previous.char_end].strip()), 0
            )
            # The next chunk still starts after the previous one (progress).
            self.assertGreater(current.char_start, previous.char_start)
            self.assertGreater(current.char_end, previous.char_end)

    def test_overlap_text_starts_on_a_word(self) -> None:
        chunks = TextChunker(ChunkingConfig(chunk_size=220, overlap=70)).chunk_text(
            LONG_TEXT, document_id="words"
        )

        words = set(LONG_TEXT.split())
        for chunk in chunks:
            self.assertIn(chunk.text.split()[0], words)

    def test_zero_overlap_does_not_repeat_text(self) -> None:
        chunks = TextChunker(ChunkingConfig(chunk_size=180, overlap=0)).chunk_text(
            LONG_TEXT, document_id="no-overlap"
        )

        for previous, current in zip(chunks, chunks[1:]):
            # Ranges may only be separated by the whitespace the cut landed on.
            self.assertGreaterEqual(current.char_start, previous.char_end)
            self.assertEqual(
                LONG_TEXT[previous.char_end : current.char_start].strip(), ""
            )


class DuplicateAndEmptyTests(unittest.TestCase):
    def test_empty_input_returns_no_chunks(self) -> None:
        chunker = TextChunker()
        for text in ("", "   ", "\n\n\t \n"):
            with self.subTest(text=text):
                self.assertEqual(chunker.chunk_text(text, document_id="empty"), [])

    def test_document_without_pages_returns_no_chunks(self) -> None:
        self.assertEqual(chunk_document(PdfDocument(path="empty.pdf")), [])

    def test_blank_pages_contribute_no_chunks(self) -> None:
        document = make_document(["has text", "", "   "])

        chunks = chunk_document(document)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].page_number, 1)

    def test_no_empty_or_overlap_only_chunks(self) -> None:
        text = LONG_TEXT + "\n\n" + LONG_TEXT
        chunks = TextChunker(ChunkingConfig(chunk_size=150, overlap=60)).chunk_text(
            text, document_id="dupes"
        )

        self.assertGreater(len(chunks), 3)
        for chunk in chunks:
            self.assertTrue(chunk.text.strip())
        for previous, current in zip(chunks, chunks[1:]):
            # Every chunk adds text beyond the previous chunk's last character,
            # so none is just a re-emission of the overlap.
            self.assertGreater(
                len(text[previous.char_end : current.char_end].strip()), 0
            )


class DocumentTests(unittest.TestCase):
    def test_page_numbers_survive_chunking_across_pages(self) -> None:
        pages = [
            "Page one discusses apples and orchards. " * 6,
            "Page two discusses bananas and plantations. " * 6,
            "Page three discusses cherries.",
        ]
        document = make_document(pages)

        chunks = chunk_document(
            document,
            ChunkingConfig(chunk_size=150, overlap=30),
            document_id="handbook",
        )

        self.assertEqual([c.chunk_index for c in chunks], list(range(1, len(chunks) + 1)))
        self.assertEqual({c.page_number for c in chunks}, {1, 2, 3})
        for chunk in chunks:
            self.assertEqual(chunk.document_id, "handbook")
            page_text = pages[chunk.page_number - 1]
            # Each chunk is a slice of its own page — never of another page.
            self.assertEqual(
                page_text[chunk.char_start : chunk.char_end].strip(), chunk.text
            )
            self.assertIn(chunk.text, page_text)
        # Content from one page never leaks into a chunk labelled with another.
        for chunk in chunks:
            if chunk.page_number != 2:
                self.assertNotIn("bananas", chunk.text)
            if chunk.page_number != 3:
                self.assertNotIn("cherries", chunk.text)

    def test_default_document_id_comes_from_path_stem(self) -> None:
        document = make_document(["some text"], path="data/handbook.pdf")

        chunks = chunk_document(document)

        self.assertEqual(chunks[0].document_id, "handbook")


if __name__ == "__main__":
    unittest.main()
