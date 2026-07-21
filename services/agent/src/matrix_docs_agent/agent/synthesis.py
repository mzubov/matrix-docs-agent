"""`synthesize_answer` helpers — evidence prep, prompt assembly, source list.

The synthesizer streams Markdown that cites evidence by turn-local identifier
(``[E1]``). This module assigns those identifiers, renders the evidence block the
model sees, and derives the deduplicated source list the UI renders — so the model
never has to emit URLs itself.
"""

from __future__ import annotations

from langchain_core.messages import AnyMessage, SystemMessage

from matrix_agent_api import SourceRef
from matrix_docs_agent.agent.prompts import SYNTHESIS_PROMPT
from matrix_docs_agent.rag.models import EvidenceChunk


def assign_evidence_ids(evidence: list[EvidenceChunk]) -> list[EvidenceChunk]:
    """Give each chunk a stable turn-local id (``E1``, ``E2`` …)."""
    return [
        chunk.model_copy(update={"evidence_id": f"E{index}"})
        for index, chunk in enumerate(evidence, start=1)
    ]


def _breadcrumb(chunk: EvidenceChunk) -> str:
    return " > ".join(chunk.heading_path) if chunk.heading_path else chunk.title


def render_evidence_block(evidence: list[EvidenceChunk]) -> str:
    """Format the evidence the synthesizer may cite, keyed by identifier."""
    return "\n\n".join(
        f"[{chunk.evidence_id}] {_breadcrumb(chunk)}\n{chunk.text}" for chunk in evidence
    )


def build_synthesis_messages(
    messages: list[AnyMessage],
    evidence: list[EvidenceChunk],
    *,
    guidance: str,
) -> list[AnyMessage]:
    """Assemble the synthesizer prompt: rules + evidence + the conversation.

    `guidance` is a short situational instruction from the graph (e.g. answer
    normally, note partial coverage, or explain that the spec does not cover it).
    """
    parts = [SYNTHESIS_PROMPT, guidance.strip()]
    if evidence:
        parts.append("Evidence you may cite:\n\n" + render_evidence_block(evidence))
    else:
        parts.append("No specification evidence was retrieved for this turn.")
    system = SystemMessage(content="\n\n".join(part for part in parts if part))
    return [system, *messages]


def sources_from_evidence(evidence: list[EvidenceChunk]) -> list[SourceRef]:
    """Deduplicate cited evidence into a source list for the UI.

    Multiple chunks from the same section collapse into one entry.
    """
    seen: set[tuple[str, str]] = set()
    sources: list[SourceRef] = []
    for chunk in evidence:
        section = _breadcrumb(chunk)
        key = (section, chunk.source_url)
        if key in seen:
            continue
        seen.add(key)
        sources.append(SourceRef(title=chunk.title, section=section, source_url=chunk.source_url))
    return sources
