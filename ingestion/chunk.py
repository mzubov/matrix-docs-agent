"""Stage 4 — split normalized documents into embeddable chunks.

The extraction stage already produces small, heading-delimited leaf documents, so most
pass through as a single chunk. Only the long tail (large endpoint/event blocks) is
split, character-based, with ``RecursiveCharacterTextSplitter`` biased toward Markdown
heading/paragraph boundaries. Every chunk is prefixed with its heading breadcrumb so
short queries (e.g. "sync timeout") retrieve the right section.

Sizing is in characters rather than tokens: it needs no tokenizer, stays deterministic
and offline (good for tests), and is a fine proxy at roughly four characters per token.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingestion.models import MatrixChunk, MatrixChunkMetadata, SourceDocument

#: Character-based chunk targets (~4 chars/token, so ≈640 / 1200 / 96 tokens).
TARGET_CHARS = 2560
MAX_CHARS = 4800
OVERLAP_CHARS = 384

#: Prefer splitting at Markdown headings, then paragraphs, then lines/words.
_SEPARATORS = ["\n## ", "\n### ", "\n#### ", "\n\n", "\n", " ", ""]


def _breadcrumb(document: SourceDocument) -> str:
    """Heading-hierarchy prefix prepended to every chunk from a document."""
    return f"{document.spec_version} · {' > '.join(document.heading_path)}"


def _metadata(document: SourceDocument) -> MatrixChunkMetadata:
    """Project a document's fields onto the chunk metadata carried into the index."""
    return MatrixChunkMetadata(
        spec_version=document.spec_version,
        corpus=document.corpus,
        page=document.page,
        api_family=document.api_family,
        heading_path=document.heading_path,
        kind=document.kind,
        http_method=document.http_method,
        http_path=document.http_path,
        event_type=document.event_type,
        source_url=document.source_url,
        source_path=document.source_path,
        room_version=document.room_version,
        content_hash=document.content_hash,
    )


def chunk_documents(
    documents: list[SourceDocument],
    *,
    target_chars: int = TARGET_CHARS,
    max_chars: int = MAX_CHARS,
    overlap_chars: int = OVERLAP_CHARS,
) -> list[MatrixChunk]:
    """Split `documents` into breadcrumb-prefixed :class:`MatrixChunk` records.

    A document whose content is at most ``max_chars`` becomes a single chunk; larger
    ones are split into ``target_chars``-sized pieces with ``overlap_chars`` overlap.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=target_chars,
        chunk_overlap=overlap_chars,
        separators=_SEPARATORS,
    )

    chunks: list[MatrixChunk] = []
    for document in documents:
        if len(document.content) <= max_chars:
            bodies = [document.content]
        else:
            bodies = splitter.split_text(document.content)

        breadcrumb = _breadcrumb(document)
        metadata = _metadata(document)
        for position, body in enumerate(bodies):
            chunks.append(
                MatrixChunk(
                    chunk_id=f"{document.document_id}:{position}",
                    text=f"{breadcrumb}\n\n{body}",
                    metadata=metadata,
                )
            )
    return chunks
