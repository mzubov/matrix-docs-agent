"""Tests for deterministic gold matching (path, section, keyword overlap)."""

from __future__ import annotations

from evals.dataset import GoldEvidence
from evals.matching import (
    chunk_matches_gold,
    path_matches,
    required_facts_overlap,
    section_matches,
    url_path_after_version,
)
from tests.evals.conftest import make_chunk


def test_url_path_after_version_strips_spec_version() -> None:
    assert url_path_after_version("https://spec.matrix.org/v1.19/") == "/"
    assert (
        url_path_after_version("https://spec.matrix.org/v1.19/client-server-api/#sync")
        == "/client-server-api/"
    )
    assert url_path_after_version("https://spec.matrix.org/v1.19/rooms/v7/#x") == "/rooms/v7/"


def test_root_path_matches_only_the_spec_index() -> None:
    # matrix-001: gold path "/" must match the spec root, not client-server-api's
    # own "Room aliases" section.
    assert path_matches("https://spec.matrix.org/v1.19/#room-aliases", "/")
    assert not path_matches("https://spec.matrix.org/v1.19/client-server-api/#room-aliases", "/")


def test_subarea_path_matches_by_prefix() -> None:
    # matrix-009: gold path "/rooms/" must cover the per-version page "/rooms/v7/".
    assert path_matches("https://spec.matrix.org/v1.19/rooms/v7/#x", "/rooms/")
    assert path_matches("https://spec.matrix.org/v1.19/rooms/", "/rooms/")
    # A more specific gold path is not matched by an unrelated version.
    assert not path_matches("https://spec.matrix.org/v1.19/rooms/v7/", "/rooms/v12/")
    # Distinct API areas do not cross-match.
    assert not path_matches(
        "https://spec.matrix.org/v1.19/server-server-api/#x", "/client-server-api/"
    )


def test_section_matches_is_case_insensitive_substring() -> None:
    chunk = make_chunk(heading_path=["Room Version 7", "Client considerations"])
    assert section_matches(chunk, "Version 7")
    assert section_matches(chunk, "client considerations")
    assert not section_matches(chunk, "Version 12")


def test_chunk_matches_gold_requires_both_path_and_section() -> None:
    # A specific gold path so the wrong-path case is genuinely a different page.
    gold = GoldEvidence(path="/rooms/v7/", section_contains="Version 7", required_facts=[])
    good = make_chunk(
        source_url="https://spec.matrix.org/v1.19/rooms/v7/#x",
        heading_path=["Room Version 7"],
    )
    wrong_path = make_chunk(
        source_url="https://spec.matrix.org/v1.19/rooms/v12/#x",
        heading_path=["Room Version 7"],
    )
    wrong_section = make_chunk(
        source_url="https://spec.matrix.org/v1.19/rooms/v7/#x",
        heading_path=["Room Version 6"],
    )
    assert chunk_matches_gold(good, gold)
    assert not chunk_matches_gold(wrong_path, gold)
    assert not chunk_matches_gold(wrong_section, gold)


def test_required_facts_overlap_rewards_keyword_presence() -> None:
    facts = ["A room alias points to a room ID.", "The alias-to-room-ID mapping can change."]
    grounded = "A room alias points to a room ID, and that mapping can change over time."
    assert required_facts_overlap(grounded, facts) == 1.0
    assert required_facts_overlap("Totally unrelated encryption text.", facts) == 0.0
    assert required_facts_overlap("anything", []) == 1.0
