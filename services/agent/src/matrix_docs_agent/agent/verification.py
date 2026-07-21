"""`verify_citations` — deterministic citation-integrity check.

Checks that every cited identifier exists and is well-formed, and flags factual
paragraphs that carry no citation. It cannot prove semantic entailment (that an
evidence chunk truly supports a sentence) — that belongs in offline evaluation.
Missing citations are warnings, not failures; unknown or malformed ids fail.
"""

from __future__ import annotations

import re

from matrix_docs_agent.agent.schemas import CitationCheck
from matrix_docs_agent.rag.models import EvidenceChunk

#: A bracketed group not immediately followed by "(" (so Markdown links are skipped).
_CITATION_GROUP = re.compile(r"\[([^\[\]]+?)\](?!\()")
#: A single well-formed evidence identifier, e.g. E1, E12.
_VALID_ID = re.compile(r"^E\d+$")
#: Rough "this paragraph asserts something" heuristic: enough words to be a claim.
_MIN_FACTUAL_WORDS = 12


def _tokens(group: str) -> list[str]:
    """Split a bracket group like ``E1, E2`` / ``E1`` into individual tokens."""
    return [token.strip() for token in group.split(",") if token.strip()]


def verify_citations(answer: str, evidence: list[EvidenceChunk]) -> CitationCheck:
    known = {chunk.evidence_id for chunk in evidence if chunk.evidence_id}

    cited: set[str] = set()
    unknown: list[str] = []
    malformed: list[str] = []
    for group in _CITATION_GROUP.findall(answer):
        for token in _tokens(group):
            if not _VALID_ID.match(token):
                malformed.append(token)
            elif token not in known:
                unknown.append(token)
            else:
                cited.add(token)

    unused = sorted(known - cited)

    uncited: list[int] = []
    for index, paragraph in enumerate(answer.split("\n\n")):
        text = paragraph.strip()
        if not text:
            continue
        has_citation = bool(_CITATION_GROUP.search(text))
        looks_factual = len(text.split()) >= _MIN_FACTUAL_WORDS
        if looks_factual and not has_citation:
            uncited.append(index)

    warnings: list[str] = []
    if unknown:
        warnings.append(f"Answer cited unknown evidence ids: {', '.join(sorted(set(unknown)))}.")
    if malformed:
        warnings.append(f"Malformed citations: {', '.join(sorted(set(malformed)))}.")
    if uncited:
        warnings.append("Some claims could not be linked to retrieved evidence.")

    # Only structural failures block; missing citations are surfaced as warnings.
    passed = not unknown and not malformed

    return CitationCheck(
        passed=passed,
        unknown_ids=sorted(set(unknown)),
        unused_evidence_ids=unused,
        uncited_factual_paragraphs=uncited,
        malformed_citations=sorted(set(malformed)),
        warnings=warnings,
    )
