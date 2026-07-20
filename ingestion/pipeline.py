"""Pipeline orchestration — wire the ingestion stages together.

Two entry points back the CLI:

* :func:`fetch` — download the manifest pages to ``data/raw/``.
* :func:`build` — extract -> normalize -> chunk -> index from the raw snapshot,
  writing a JSONL record of the chunks to ``data/processed/`` and the Chroma index to
  ``data/index/``.

The stages themselves live in the sibling modules; this module only sequences them
and handles the on-disk layout, so notebooks can call the same functions the CLI does.
"""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.embeddings import Embeddings

from ingestion.chunk import chunk_documents
from ingestion.fetch import DEFAULT_RAW_DIR, fetch_pages
from ingestion.html_extract import extract_sections
from ingestion.index import DEFAULT_PERSIST_DIR, build_index
from ingestion.models import MatrixChunk
from ingestion.normalize import normalize_sections
from ingestion.sources import DEFAULT_MANIFEST_PATH, SourceManifest, load_manifest

log = logging.getLogger(__name__)

#: Where the chunk JSONL record is written.
DEFAULT_PROCESSED_DIR = Path("data/processed")


async def fetch(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> list[Path]:
    """Download the manifest pages into `raw_dir`; return the written paths."""
    manifest = load_manifest(manifest_path)
    return await fetch_pages(manifest, raw_dir)


def _chunks_for_manifest(manifest: SourceManifest, raw_dir: Path) -> list[MatrixChunk]:
    """Extract -> normalize -> chunk every fetched page in the manifest."""
    pages_dir = raw_dir / f"matrix-spec-{manifest.spec.git_ref}"
    chunks: list[MatrixChunk] = []
    for page in manifest.pages:
        html_path = pages_dir / f"{page.slug}.html"
        if not html_path.exists():
            log.warning("skipping %s — not fetched (%s missing)", page.slug, html_path)
            continue
        sections = extract_sections(html_path.read_text(encoding="utf-8"))
        documents = normalize_sections(sections, page, manifest)
        page_chunks = chunk_documents(documents)
        log.info("%s -> %d sections, %d chunks", page.slug, len(sections), len(page_chunks))
        chunks.extend(page_chunks)
    return chunks


def _write_chunks_jsonl(chunks: list[MatrixChunk], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(chunk.model_dump_json() + "\n")


def build(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
    embeddings: Embeddings | None = None,
) -> Path:
    """Build the corpus and Chroma index from the raw snapshot; return the index path.

    Processes every fetched page in the manifest (skipping any not yet downloaded),
    writes the chunks to ``processed_dir`` for inspection, then embeds and indexes them.
    """
    manifest = load_manifest(manifest_path)
    chunks = _chunks_for_manifest(manifest, raw_dir)
    if not chunks:
        raise RuntimeError("No fetched pages found — run `uv run python -m ingestion fetch` first.")

    jsonl_path = processed_dir / f"matrix-spec-{manifest.spec.git_ref}.chunks.jsonl"
    _write_chunks_jsonl(chunks, jsonl_path)

    index_path = build_index(chunks, persist_dir, embeddings)
    log.info("indexed %d chunks -> %s", len(chunks), index_path)
    return index_path
