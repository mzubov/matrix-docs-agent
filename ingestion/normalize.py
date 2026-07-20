"""Stage 3 — turn extracted sections into normalized `SourceDocument` records.

Combines the per-section Markdown from :mod:`ingestion.html_extract` with the manifest
categorization (corpus, api_family, room_version, canonical URL) and computes a content
hash for incremental skipping and deduplication. Document ids are positional within a
page so they stay unique even when several prose fragments share a heading anchor.
"""

from __future__ import annotations

import hashlib

from ingestion.html_extract import ExtractedSection
from ingestion.models import SourceDocument
from ingestion.sources import SourceManifest, SourcePage


def _content_hash(content: str) -> str:
    """Short stable hash of a document's content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def _source_url(manifest: SourceManifest, page: SourcePage, anchor: str | None) -> str:
    """Canonical spec URL for a section, including its heading anchor when present."""
    base = f"{manifest.spec.base_url.rstrip('/')}{page.path}"
    return f"{base}#{anchor}" if anchor else base


def normalize_sections(
    sections: list[ExtractedSection],
    page: SourcePage,
    manifest: SourceManifest,
) -> list[SourceDocument]:
    """Build `SourceDocument` records for one page's extracted `sections`."""
    spec_version = manifest.spec.git_ref
    documents: list[SourceDocument] = []
    for index, section in enumerate(sections):
        documents.append(
            SourceDocument(
                document_id=f"{spec_version}:{page.slug}:{index:04d}",
                corpus=page.corpus,
                api_family=page.api_family,
                spec_version=spec_version,
                page=page.slug,
                title=section.heading_path[-1] if section.heading_path else page.slug,
                heading_path=section.heading_path,
                kind=section.kind,
                http_method=section.http_method,
                http_path=section.http_path,
                event_type=section.event_type,
                content=section.markdown,
                source_url=_source_url(manifest, page, section.anchor),
                room_version=page.room_version,
                content_hash=_content_hash(section.markdown),
            )
        )
    return documents
