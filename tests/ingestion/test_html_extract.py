"""Tests for the rendered-HTML section extractor.

Uses the shared ``cs_api_html`` fixture (see ``conftest.py``), which mirrors the real
``spec.matrix.org`` structure. No network access.
"""

from __future__ import annotations

from ingestion.html_extract import extract_sections


def _by_anchor(sections, anchor):
    return next(s for s in sections if s.anchor == anchor)


def test_extracts_expected_leaf_sections(cs_api_html: str) -> None:
    sections = extract_sections(cs_api_html)
    kinds = [s.kind for s in sections]
    assert kinds.count("endpoint") == 1
    assert kinds.count("event") == 1
    # Prose leaves: the page intro, the "Server Discovery" body, the "Events" body.
    # Pure-container headings (API Standards) with no body text are skipped.
    assert kinds.count("prose") == 3
    assert not any(s.heading_path[-1] == "API Standards" for s in sections)


def test_heading_path_and_anchor(cs_api_html: str) -> None:
    endpoint = _by_anchor(extract_sections(cs_api_html), "getwell-knownmatrixclient")
    assert endpoint.heading_path == [
        "Client-Server API",
        "API Standards",
        "Server Discovery",
        "GET /.well-known/matrix/client",
    ]
    assert endpoint.kind == "endpoint"
    assert endpoint.http_method == "GET"
    assert endpoint.http_path == "/.well-known/matrix/client"


def test_event_classification(cs_api_html: str) -> None:
    event = _by_anchor(extract_sections(cs_api_html), "mroommessage")
    assert event.kind == "event"
    assert event.event_type == "m.room.message"
    assert event.heading_path == ["Client-Server API", "Events", "m.room.message"]


def test_tables_and_code_survive_as_markdown(cs_api_html: str) -> None:
    endpoint = _by_anchor(extract_sections(cs_api_html), "getwell-knownmatrixclient")
    md = endpoint.markdown
    # basic-info table -> pipe table
    assert "| Rate-limited: | No |" in md
    # example JSON -> fenced code block, content preserved
    assert "```" in md
    assert '"m.homeserver"' in md


def test_no_content_returns_empty() -> None:
    assert extract_sections("<html><body><p>no main</p></body></html>") == []
