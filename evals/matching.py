"""Deterministic matching of retrieved chunks against golden evidence.

A retrieved :class:`EvidenceChunk` matches a :class:`GoldEvidence` entry when both
of the following hold:

- **path** — the chunk's ``source_url`` path (after stripping the ``/vX.Y`` spec
  version segment) matches the gold ``path``. The spec root ``"/"`` must match
  *exactly* (so it does not collide with e.g. ``/client-server-api/#room-aliases``,
  which also has a "Room aliases" heading), while a sub-area path like ``/rooms/``
  matches by **prefix** (so it covers per-version pages such as ``/rooms/v7/`` where
  the actual content lives).
- **section** — the gold ``section_contains`` string appears (case-insensitively)
  in the chunk's heading breadcrumb.

``required_facts`` are scored separately by a lightweight keyword-overlap proxy —
never an LLM judge (see ``CLAUDE.md``).
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from matrix_docs_agent.rag.models import EvidenceChunk

from evals.dataset import GoldEvidence

#: Leading ``/v1.19`` (or any ``/vN[.N...]``) segment of a spec URL path.
_VERSION_RE = re.compile(r"^/v\d+(?:\.\d+)*")

#: Alphanumeric word tokens for the keyword-overlap proxy.
_WORD_RE = re.compile(r"[a-z0-9_]+")

#: High-frequency function words dropped before keyword overlap so the proxy keys
#: on content words (spec nouns/verbs), not grammar.
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from",
        "has", "have", "in", "into", "is", "it", "its", "of", "on", "or", "that",
        "the", "their", "them", "they", "this", "to", "using", "which", "with",
    }
)  # fmt: skip

#: A required-fact counts as "covered" when at least this share of its content
#: words appear in the evidence text.
_FACT_COVERAGE_THRESHOLD = 0.6


def url_path_after_version(source_url: str) -> str:
    """Return the URL path with the leading spec-version segment removed.

    ``https://spec.matrix.org/v1.19/rooms/v7/#x`` -> ``/rooms/v7/``;
    ``https://spec.matrix.org/v1.19/`` -> ``/``.
    """
    path = urlsplit(source_url).path or "/"
    stripped = _VERSION_RE.sub("", path)
    return stripped or "/"


def path_matches(source_url: str, gold_path: str) -> bool:
    """Match a chunk's source URL against a gold ``path`` (see module docstring)."""
    remainder = url_path_after_version(source_url)
    if gold_path == "/":
        return remainder == "/"
    return remainder.startswith(gold_path)


def _breadcrumb(chunk: EvidenceChunk) -> str:
    return " > ".join(chunk.heading_path) if chunk.heading_path else chunk.title


def section_matches(chunk: EvidenceChunk, section_contains: str) -> bool:
    """True when ``section_contains`` is a substring of the heading breadcrumb."""
    return section_contains.lower() in _breadcrumb(chunk).lower()


def chunk_matches_gold(chunk: EvidenceChunk, gold: GoldEvidence) -> bool:
    """A chunk matches a gold entry when both path and section match."""
    return path_matches(chunk.source_url, gold.path) and section_matches(
        chunk, gold.section_contains
    )


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 2}


def fact_is_covered(fact: str, evidence_text: str) -> bool:
    """Keyword-overlap proxy: is a required fact supported by the evidence text?

    Deterministic stand-in for semantic faithfulness — a fact counts as covered
    when a sufficient share of its content words appear in the evidence.
    """
    keywords = _content_words(fact)
    if not keywords:
        return True
    haystack = evidence_text.lower()
    present = sum(1 for w in keywords if w in haystack)
    return present / len(keywords) >= _FACT_COVERAGE_THRESHOLD


def required_facts_overlap(evidence_text: str, required_facts: list[str]) -> float:
    """Fraction of ``required_facts`` covered by ``evidence_text`` (0.0–1.0)."""
    if not required_facts:
        return 1.0
    covered = sum(1 for fact in required_facts if fact_is_covered(fact, evidence_text))
    return covered / len(required_facts)
