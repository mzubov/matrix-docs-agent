"""Stage 5 — build and persist the ChromaDB vector index.

Embeds the chunks (via :mod:`ingestion.embed`) and writes them to a persistent,
embedded ChromaDB store under ``data/index/`` — no separate vector-store container is
required. The same persisted directory and collection are reopened by the agent at
query time via :func:`load_index`. Chunk metadata is stored alongside the vectors to
support corpus / api_family / room_version filtering and source citations.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from ingestion.embed import build_embeddings
from ingestion.models import MatrixChunk, MatrixChunkMetadata

log = logging.getLogger(__name__)

#: Environment variable shared with the agent service and compose.
CHROMA_PERSIST_DIR_ENV = "CHROMA_PERSIST_DIR"
DEFAULT_PERSIST_DIR = Path("data/index")

#: Collection name inside the Chroma store.
COLLECTION_NAME = "matrix-spec"


def _resolve_persist_dir(persist_dir: Path | None) -> Path:
    if persist_dir is not None:
        return persist_dir
    return Path(os.environ.get(CHROMA_PERSIST_DIR_ENV, str(DEFAULT_PERSIST_DIR)))


def _flatten_metadata(meta: MatrixChunkMetadata) -> dict[str, str | int | bool]:
    """Project chunk metadata onto Chroma-compatible scalar values.

    Chroma only accepts ``str``/``int``/``float``/``bool`` metadata values, so the
    ``heading_path`` list is joined into a breadcrumb and ``None`` fields are dropped.
    """
    flat: dict[str, str | int | bool] = {
        "spec_version": meta.spec_version,
        "corpus": meta.corpus,
        "page": meta.page,
        "kind": meta.kind,
        "heading_path": " > ".join(meta.heading_path),
        "source_url": meta.source_url,
        "content_hash": meta.content_hash,
    }
    optional = {
        "api_family": meta.api_family,
        "http_method": meta.http_method,
        "http_path": meta.http_path,
        "event_type": meta.event_type,
        "room_version": meta.room_version,
        "source_path": meta.source_path,
    }
    flat.update({key: value for key, value in optional.items() if value is not None})
    return flat


def _to_document(chunk: MatrixChunk) -> Document:
    return Document(
        page_content=chunk.text,
        metadata=_flatten_metadata(chunk.metadata),
    )


def _open_store(persist_dir: Path, embeddings: Embeddings) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )


def build_index(
    chunks: list[MatrixChunk],
    persist_dir: Path | None = None,
    embeddings: Embeddings | None = None,
    *,
    batch_size: int = 128,
) -> Path:
    """Embed `chunks` and persist them to a Chroma store; return the store path.

    Documents are added with their deterministic ``chunk_id`` as the Chroma id, so
    re-running upserts in place rather than duplicating.
    """
    persist_dir = _resolve_persist_dir(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    embeddings = embeddings or build_embeddings()

    store = _open_store(persist_dir, embeddings)
    total = len(chunks)
    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        store.add_documents(
            [_to_document(chunk) for chunk in batch],
            ids=[chunk.chunk_id for chunk in batch],
        )
        log.info("indexed %d/%d chunks", min(start + batch_size, total), total)

    return persist_dir


def load_index(
    persist_dir: Path | None = None,
    embeddings: Embeddings | None = None,
) -> Chroma:
    """Reopen the persisted Chroma store for querying (agent read path)."""
    persist_dir = _resolve_persist_dir(persist_dir)
    embeddings = embeddings or build_embeddings()
    return _open_store(persist_dir, embeddings)
