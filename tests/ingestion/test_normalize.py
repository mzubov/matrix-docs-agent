"""Tests for `normalize_sections` — extracted sections -> SourceDocument records."""

from __future__ import annotations

import pytest

from ingestion.html_extract import extract_sections
from ingestion.normalize import normalize_sections
from ingestion.sources import SourceManifest, SourcePage, SpecSource


@pytest.fixture
def manifest() -> SourceManifest:
    return SourceManifest(
        spec=SpecSource(
            repository="matrix-org/matrix-spec",
            git_ref="v1.19",
            base_url="https://spec.matrix.org/v1.19",
        ),
        pages=[SourcePage(path="/client-server-api/", corpus="core", api_family="client-server")],
    )


def test_normalizes_every_section(cs_api_html: str, manifest: SourceManifest) -> None:
    page = manifest.pages[0]
    sections = extract_sections(cs_api_html)
    docs = normalize_sections(sections, page, manifest)

    assert len(docs) == len(sections)
    # Positional, unique, page-scoped ids.
    assert docs[0].document_id == "v1.19:client-server-api:0000"
    assert len({d.document_id for d in docs}) == len(docs)
    assert all(d.page == "client-server-api" for d in docs)
    assert all(d.corpus == "core" and d.api_family == "client-server" for d in docs)
    assert all(len(d.content_hash) == 16 for d in docs)


def test_endpoint_document(cs_api_html: str, manifest: SourceManifest) -> None:
    docs = normalize_sections(extract_sections(cs_api_html), manifest.pages[0], manifest)
    endpoint = next(d for d in docs if d.kind == "endpoint")
    assert endpoint.http_method == "GET"
    assert endpoint.http_path == "/.well-known/matrix/client"
    assert endpoint.title == "GET /.well-known/matrix/client"
    assert endpoint.source_url == (
        "https://spec.matrix.org/v1.19/client-server-api/#getwell-knownmatrixclient"
    )


def test_event_document_and_anchorless_url(cs_api_html: str, manifest: SourceManifest) -> None:
    docs = normalize_sections(extract_sections(cs_api_html), manifest.pages[0], manifest)

    event = next(d for d in docs if d.kind == "event")
    assert event.event_type == "m.room.message"

    # The page-intro prose leaf has no anchor -> URL without a fragment.
    intro = docs[0]
    assert intro.source_url == "https://spec.matrix.org/v1.19/client-server-api/"
