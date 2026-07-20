"""Tests for the Chroma index build/read (offline, fake embeddings)."""

from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import Embeddings

from ingestion.index import build_index, load_index
from ingestion.models import MatrixChunk, MatrixChunkMetadata


def _chunk(chunk_id: str, text: str) -> MatrixChunk:
    return MatrixChunk(
        chunk_id=chunk_id,
        text=text,
        metadata=MatrixChunkMetadata(
            spec_version="v1.19",
            corpus="core",
            page="client-server-api",
            api_family="client-server",
            heading_path=["Client-Server API", "Events", "Syncing"],
            kind="endpoint",
            http_method="GET",
            http_path="/_matrix/client/v3/sync",
            source_url="https://spec.matrix.org/v1.19/client-server-api/#sync",
            content_hash="deadbeefdeadbeef",
        ),
    )


def test_build_and_query(tmp_path: Path, fake_embeddings: Embeddings) -> None:
    chunks = [
        _chunk("v1.19:client-server-api:0001:0", "How to synchronise events with the server."),
        _chunk("v1.19:client-server-api:0002:0", "How to send a message to a room."),
    ]
    persist_dir = build_index(chunks, tmp_path, fake_embeddings)
    assert (persist_dir / "chroma.sqlite3").exists()

    store = load_index(tmp_path, fake_embeddings)
    stored = store.get()
    assert set(stored["ids"]) == {c.chunk_id for c in chunks}

    hits = store.similarity_search("synchronise events", k=1)
    assert len(hits) == 1
    # heading_path is flattened to a breadcrumb string for Chroma.
    assert hits[0].metadata["heading_path"] == "Client-Server API > Events > Syncing"
    assert hits[0].metadata["source_url"].endswith("#sync")
    assert "room_version" not in hits[0].metadata  # None fields dropped


def test_reindex_is_idempotent(tmp_path: Path, fake_embeddings: Embeddings) -> None:
    chunks = [_chunk("v1.19:client-server-api:0001:0", "Some content.")]
    build_index(chunks, tmp_path, fake_embeddings)
    build_index(chunks, tmp_path, fake_embeddings)  # same ids -> upsert, no duplication
    assert len(load_index(tmp_path, fake_embeddings).get()["ids"]) == 1
