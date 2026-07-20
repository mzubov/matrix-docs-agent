"""Smoke tests for the ingestion scaffolding.

These verify the package imports, the models construct, and the pinned manifest
parses. Full pipeline behavior is covered when the stages are implemented.
"""

from __future__ import annotations

from pathlib import Path

import ingestion
from ingestion.models import MatrixChunk, MatrixChunkMetadata, SourceDocument
from ingestion.sources import DEFAULT_MANIFEST_PATH, SourceManifest, load_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_public_exports() -> None:
    assert {"SourceDocument", "SourceManifest", "MatrixChunk"} <= set(ingestion.__all__)


def test_models_construct() -> None:
    doc = SourceDocument(
        document_id="v1.19:client-server-api:sync",
        corpus="core",
        api_family="client-server",
        spec_version="v1.19",
        page="client-server-api",
        title="GET /_matrix/client/v3/sync",
        heading_path=["Client-Server API", "Syncing"],
        content="...",
        source_url="https://spec.matrix.org/v1.19/client-server-api/#get_matrixclientv3sync",
        content_hash="deadbeef",
    )
    assert doc.corpus == "core"

    chunk = MatrixChunk(
        chunk_id=f"{doc.document_id}:0",
        text="Client-Server API > Syncing\n\n...",
        metadata=MatrixChunkMetadata(
            spec_version="v1.19",
            corpus="core",
            page="client-server-api",
            api_family="client-server",
            heading_path=doc.heading_path,
            source_url=doc.source_url,
            content_hash=doc.content_hash,
        ),
    )
    assert chunk.metadata.page == "client-server-api"


def test_manifest_parses() -> None:
    manifest = load_manifest(REPO_ROOT / DEFAULT_MANIFEST_PATH)
    assert isinstance(manifest, SourceManifest)
    assert manifest.spec.git_ref == "v1.19"

    corpora = {page.corpus for page in manifest.pages}
    assert corpora == {"core", "room_versions", "cryptography"}

    # Room-version pages carry their version; v1..v12 are all present.
    room_versions = {p.room_version for p in manifest.pages if p.room_version}
    assert room_versions == {str(v) for v in range(1, 13)}
