"""Deterministic per-subtask retrieval grading.

Runtime evidence assessment uses only cheap, deterministic signals — relevance
scores, section diversity, and metadata matches — never another LLM call, which
would be too slow on the local 4B backend. Semantic faithfulness is checked
offline in the evaluation set, not here.
"""

from __future__ import annotations

from matrix_docs_agent.rag.models import (
    EvidenceChunk,
    RetrievalAssessment,
    SectionKind,
)


def _section_key(chunk: EvidenceChunk) -> str:
    return " > ".join(chunk.heading_path) if chunk.heading_path else chunk.source_url


def grade(
    task_id: str,
    candidates: list[EvidenceChunk],
    *,
    relevance_threshold: float,
    expected_kind: SectionKind | None = None,
) -> RetrievalAssessment:
    """Classify a subtask's retrieval as ``strong`` / ``weak`` / ``missing``.

    - ``missing``: no candidate clears the relevance threshold.
    - ``weak``: relevant chunks exist but an expected section kind (e.g. an
      ``endpoint`` block) was requested and none matched — evidence is diffuse.
    - ``strong``: at least one relevant chunk, and the expected kind matched
      when one was specified. A single exact endpoint chunk can suffice.
    """
    top_score = candidates[0].score if candidates else None
    relevant = [c for c in candidates if (c.score or 0.0) >= relevance_threshold]
    distinct_sections = {_section_key(c) for c in relevant}
    distinct_count = len(distinct_sections)
    duplicate_ratio = 0.0 if not relevant else 1.0 - distinct_count / len(relevant)

    if not relevant:
        status: str = "missing"
        reason = "no candidate cleared the relevance threshold"
    elif expected_kind is not None and not any(c.kind == expected_kind for c in relevant):
        status = "weak"
        reason = f"relevant chunks found but none of the expected kind '{expected_kind}'"
    else:
        status = "strong"
        reason = f"{len(relevant)} relevant chunk(s) across {distinct_count} section(s)"

    return RetrievalAssessment(
        task_id=task_id,
        status=status,  # type: ignore[arg-type]
        top_score=top_score,
        relevant_chunk_count=len(relevant),
        distinct_section_count=distinct_count,
        duplicate_ratio=round(duplicate_ratio, 3),
        reason=reason,
    )
