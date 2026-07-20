"""Tests for `chunk_documents` — SourceDocument records -> MatrixChunk records."""

from __future__ import annotations

from ingestion.chunk import MAX_CHARS, chunk_documents
from ingestion.models import SourceDocument


def _document(content: str, document_id: str = "v1.19:client-server-api:0001") -> SourceDocument:
    return SourceDocument(
        document_id=document_id,
        corpus="core",
        api_family="client-server",
        spec_version="v1.19",
        page="client-server-api",
        title="Syncing",
        heading_path=["Client-Server API", "Events", "Syncing"],
        kind="endpoint",
        http_method="GET",
        http_path="/_matrix/client/v3/sync",
        content=content,
        source_url="https://spec.matrix.org/v1.19/client-server-api/#sync",
        content_hash="deadbeefdeadbeef",
    )


def test_small_document_is_one_chunk() -> None:
    doc = _document("A short section body.")
    chunks = chunk_documents([doc])

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "v1.19:client-server-api:0001:0"
    # Breadcrumb prefix, then the body.
    assert chunk.text.startswith("v1.19 · Client-Server API > Events > Syncing\n\n")
    assert chunk.text.endswith("A short section body.")
    # Metadata carried through, including the endpoint fields.
    assert chunk.metadata.kind == "endpoint"
    assert chunk.metadata.http_path == "/_matrix/client/v3/sync"
    assert chunk.metadata.source_url.endswith("#sync")


def test_large_document_splits_into_prefixed_chunks() -> None:
    body = "\n\n".join(f"Paragraph number {i} with some filler text." for i in range(400))
    assert len(body) > MAX_CHARS
    doc = _document(body)

    chunks = chunk_documents([doc])

    assert len(chunks) > 1
    # Sequential, stable chunk ids.
    assert [c.chunk_id for c in chunks] == [f"{doc.document_id}:{i}" for i in range(len(chunks))]
    # Every chunk is breadcrumb-prefixed and carries identical metadata.
    for chunk in chunks:
        assert chunk.text.startswith("v1.19 · Client-Server API > Events > Syncing\n\n")
        assert chunk.metadata.content_hash == doc.content_hash
    # Chunk bodies respect the character target (plus prefix + overlap slack).
    assert max(len(c.text) for c in chunks) < MAX_CHARS + 600
