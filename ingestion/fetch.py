"""Stage 1 — download the rendered specification pages.

Fetches the pages named in the manifest and stores the raw HTML under
``data/raw/matrix-spec-<version>/`` so later stages (and debugging) work against a
stable local snapshot. Network calls use bounded ``tenacity`` retries. A page already
present on disk is skipped, making re-runs cheap and offline-friendly.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from ingestion.sources import SourceManifest, SourcePage

#: Where downloaded raw pages are cached.
DEFAULT_RAW_DIR = Path("data/raw")


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
async def fetch_page(client: httpx.AsyncClient, url: str, destination: Path) -> Path:
    """Download ``url`` to ``destination`` (unless already cached); return the path."""
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    response = await client.get(url, follow_redirects=True)
    response.raise_for_status()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(response.text, encoding="utf-8")
    return destination


async def fetch_pages(
    manifest: SourceManifest,
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    concurrency: int = 4,
) -> list[Path]:
    """Download every page in ``manifest`` into ``raw_dir``; return the written paths.

    Downloads run concurrently up to ``concurrency`` at a time. Pages are stored under
    a version-scoped subdirectory (``matrix-spec-<git_ref>``).
    """
    out_dir = raw_dir / f"matrix-spec-{manifest.spec.git_ref}"
    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=60) as client:

        async def _one(page: SourcePage) -> Path:
            async with semaphore:
                return await fetch_page(
                    client, manifest.page_url(page), out_dir / f"{page.slug}.html"
                )

        return list(await asyncio.gather(*(_one(page) for page in manifest.pages)))
