"""Normalized document and chunk models for the ingestion pipeline.

The pipeline owns these small Pydantic records rather than leaking LangChain's
``Document`` type through every stage. ``SourceDocument`` objects are converted to
LangChain documents only immediately before chunking/indexing, keeping the
ingestion stages independently testable.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

#: The three retrieval corpora the Matrix spec is partitioned into. ``core`` is the
#: general API documentation; ``room_versions`` holds per-room-version rules that are
#: heavily near-duplicated and should be down-ranked unless explicitly asked for;
#: ``cryptography`` holds the dense Olm/Megolm ratchet specs.
Corpus = Literal["core", "room_versions", "cryptography"]

#: Matrix API family a document belongs to, when applicable.
ApiFamily = Literal[
    "client-server",
    "server-server",
    "application-service",
    "identity-service",
    "push-gateway",
]

ContentFormat = Literal["markdown", "text", "openapi"]

#: What a leaf section / document represents. ``prose`` is ordinary specification text;
#: ``endpoint`` and ``event`` are the ``rendered-data`` blocks, told apart by their title.
SectionKind = Literal["prose", "endpoint", "event"]


class SourceDocument(BaseModel):
    """A normalized specification document extracted from a single rendered page.

    One rendered spec page (e.g. the Client-Server API) yields many
    ``SourceDocument`` records — typically one per heading section — before they
    are chunked for embedding.
    """

    document_id: str = Field(description="Stable identifier, e.g. 'v1.19:client-server-api:0042'.")
    corpus: Corpus
    api_family: ApiFamily | None = None
    spec_version: str = Field(description="Pinned spec release, e.g. 'v1.19'.")
    page: str = Field(description="Slug of the rendered page, e.g. 'client-server-api'.")
    title: str
    heading_path: list[str] = Field(
        default_factory=list,
        description="Ordered heading hierarchy from page title down to this section.",
    )
    kind: SectionKind = "prose"
    http_method: str | None = None
    http_path: str | None = None
    event_type: str | None = None
    content: str
    content_format: ContentFormat = "markdown"
    source_url: str = Field(description="Canonical spec.matrix.org URL, anchor included.")
    source_path: str | None = Field(
        default=None,
        description="Originating repo path in matrix-org/matrix-spec, when known.",
    )
    room_version: str | None = None
    content_hash: str = Field(description="Hash of `content`, for incremental skip/dedup.")


class MatrixChunkMetadata(BaseModel):
    """Metadata attached to every embedded chunk.

    These fields drive retrieval filtering (by corpus/api_family/room_version) and
    the source citations returned alongside answers.
    """

    spec_version: str
    corpus: Corpus
    page: str = Field(description="Slug of the rendered page the chunk came from.")
    api_family: ApiFamily | None = None
    heading_path: list[str] = Field(default_factory=list)
    kind: SectionKind = "prose"
    http_method: str | None = None
    http_path: str | None = None
    event_type: str | None = None
    source_url: str
    source_path: str | None = None
    room_version: str | None = None
    content_hash: str


class MatrixChunk(BaseModel):
    """An embeddable unit of specification text plus its retrieval metadata.

    ``text`` is prefixed with its heading hierarchy so short queries (e.g.
    "sync timeout") match the right section.
    """

    chunk_id: str
    text: str
    metadata: MatrixChunkMetadata
