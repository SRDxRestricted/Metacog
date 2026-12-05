"""Checks that ``.env.example`` and the code agree on the RAG defaults.

``src/chunking.ChunkingConfig`` is the single source of truth for chunk
geometry; ``.env.example`` documents the same numbers for deployment. This
test fails as soon as the two drift apart, so a reader of the template can
trust it and a change to one default cannot silently miss the other.

It reads only the template (never ``.env``) and imports no model, so it is
fast and needs no network.

    ../.venv/Scripts/python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import unittest
from pathlib import Path

from src.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkingConfig,
)
from src.embedding_service import EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME

# The template and the venv stay at the repository root, two levels up.
ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"


def env_values(path: Path = ENV_EXAMPLE) -> dict[str, str]:
    """Parse ``KEY=value`` lines of an env template, comments excluded."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


class ChunkingDefaultTests(unittest.TestCase):
    def test_config_defaults_are_the_named_constants(self) -> None:
        config = ChunkingConfig()

        self.assertEqual(config.chunk_size, DEFAULT_CHUNK_SIZE)
        self.assertEqual(config.overlap, DEFAULT_CHUNK_OVERLAP)

    def test_env_example_documents_the_same_chunk_geometry(self) -> None:
        values = env_values()

        self.assertEqual(int(values["CHUNK_SIZE"]), DEFAULT_CHUNK_SIZE)
        self.assertEqual(int(values["CHUNK_OVERLAP"]), DEFAULT_CHUNK_OVERLAP)


class EmbeddingDefaultTests(unittest.TestCase):
    def test_env_example_documents_the_same_model(self) -> None:
        values = env_values()

        self.assertEqual(values["EMBEDDING_MODEL"], EMBEDDING_MODEL_NAME)
        self.assertEqual(int(values["EMBEDDING_DIM"]), EMBEDDING_DIMENSION)


if __name__ == "__main__":
    unittest.main()
