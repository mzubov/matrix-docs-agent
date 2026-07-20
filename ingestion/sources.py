"""Load and validate the pinned source manifest (`data/sources.yaml`).

An explicit manifest is used in place of a crawler: the corpus is a small, known
set of rendered specification pages tied to an exact spec release, which keeps
ingestion deterministic and prevents accidentally pulling in proposals,
changelogs, or unstable pages.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel

from ingestion.models import ApiFamily, Corpus

#: Repo-root-relative default location of the manifest.
DEFAULT_MANIFEST_PATH = Path("data/sources.yaml")


class SpecSource(BaseModel):
    """Pinned upstream source the corpus is built from."""

    repository: str
    git_ref: str
    base_url: str


class SourcePage(BaseModel):
    """A single rendered specification page to ingest."""

    path: str
    corpus: Corpus
    api_family: ApiFamily | None = None
    room_version: str | None = None

    @property
    def slug(self) -> str:
        """Stable page identifier, e.g. ``/client-server-api/`` -> ``client-server-api``."""
        return self.path.strip("/").replace("/", "-") or "index"


class SourceManifest(BaseModel):
    """The full ingestion manifest: what to fetch and how to categorize it."""

    spec: SpecSource
    pages: list[SourcePage]

    def page_url(self, page: SourcePage) -> str:
        """Return the absolute URL for `page` under the pinned base URL."""
        return f"{self.spec.base_url.rstrip('/')}{page.path}"


def load_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> SourceManifest:
    """Load and validate the manifest at `path`.

    Reads the YAML manifest and returns a validated :class:`SourceManifest`.
    Room-version pages may be expanded programmatically here in the real
    implementation; for now the manifest is taken as authored.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return SourceManifest.model_validate(raw)
