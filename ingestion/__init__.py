"""Matrix documentation ingestion pipeline.

Offline (build-time) code that turns the pinned Matrix Specification into a
retrieval corpus. It fetches the rendered v1.19 specification pages listed in
``data/sources.yaml``, extracts and normalizes their content, chunks it in a
heading-aware way, and indexes the chunks into a persistent ChromaDB store using
embeddings served by Ollama.

The pipeline stages, in order:

``sources`` -> ``fetch`` -> ``html_extract`` -> ``normalize`` -> ``chunk`` ->
``embed`` / ``index``, orchestrated by :mod:`ingestion.pipeline`.
"""

from ingestion.models import (
    MatrixChunk,
    MatrixChunkMetadata,
    SourceDocument,
)
from ingestion.sources import SourceManifest, SourcePage, SpecSource

__all__ = [
    "MatrixChunk",
    "MatrixChunkMetadata",
    "SourceDocument",
    "SourceManifest",
    "SourcePage",
    "SpecSource",
]
