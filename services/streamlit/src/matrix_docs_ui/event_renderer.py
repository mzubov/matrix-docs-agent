"""Folding of the agent event stream into UI updates.

`render_events` turns the raw agent event stream into a small tagged union of
display updates: answer text deltas, workflow progress lines, the retrieval
plan, and the citation/sources summary. It is the single place that tolerates a
terminal `ErrorEvent` after tokens, ignores unknown/future event types, and
turns transport/API failures into readable text instead of a traceback. Keeping
it a pure generator means the app's Streamlit wiring stays trivially testable.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import httpx

from matrix_agent_api import (
    AgentAPIError,
    AgentEvent,
    CitationStatusEvent,
    ErrorEvent,
    ErrorInfo,
    PlanEvent,
    RetrievalEvent,
    RunCompletedEvent,
    SourceRef,
    StageEvent,
    TokenEvent,
)

#: Human-readable labels for the workflow nodes shown in the steps panel.
STAGE_LABELS = {
    "route_request": "Routing the question",
    "decompose_request": "Planning retrieval",
    "rag_worker": "Retrieving evidence",
    "assess_evidence": "Assessing evidence",
    "synthesize_answer": "Writing the answer",
    "verify_citations": "Verifying citations",
    "clarify": "Asking for clarification",
}


@dataclass
class AnswerChunk:
    """A piece of answer text (or an inline error suffix) for the chat bubble."""

    text: str


@dataclass
class Progress:
    """A one-line status update for the agent-steps panel."""

    label: str


@dataclass
class PlanUpdate:
    """The retrieval subtasks the agent decomposed the question into."""

    objectives: list[str]


@dataclass
class SourcesUpdate:
    """The citation verification result and resolved source list."""

    passed: bool
    sources: list[SourceRef] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


StreamUpdate = AnswerChunk | Progress | PlanUpdate | SourcesUpdate


def format_agent_error(error: ErrorInfo) -> str:
    """Render an agent-reported error as an inline chat suffix."""
    return f"\n\n⚠️ {error.message}"


def format_transport_error(exc: Exception) -> str:
    """Render a transport-level failure (agent unreachable) as chat text."""
    return "\n\n⚠️ Could not reach the agent service."


def _translate(event: AgentEvent) -> StreamUpdate | None:
    if isinstance(event, TokenEvent):
        return AnswerChunk(event.text) if event.text else None
    if isinstance(event, StageEvent):
        # Only the "started" edge advances the steps panel, to avoid duplicates.
        if event.status == "started":
            return Progress(STAGE_LABELS.get(event.node, event.node))
        return None
    if isinstance(event, PlanEvent):
        return PlanUpdate([task.objective for task in event.tasks])
    if isinstance(event, RetrievalEvent):
        return Progress(f"Retrieved {event.chunk_count} passage(s) — {event.status}")
    if isinstance(event, CitationStatusEvent):
        return SourcesUpdate(passed=event.passed, sources=event.sources, warnings=event.warnings)
    if isinstance(event, ErrorEvent):
        return AnswerChunk(format_agent_error(event.error))
    return None  # RunStartedEvent / unknown: nothing to display


def render_events(events: Iterable[AgentEvent]) -> Iterator[StreamUpdate]:
    """Yield display updates for a stream of agent events."""
    saw_token = False
    try:
        for event in events:
            if isinstance(event, TokenEvent):
                saw_token = True
            elif isinstance(event, RunCompletedEvent):
                # Non-streaming fallback: emit the full answer only when no tokens
                # streamed, so the text is never duplicated.
                if not saw_token and event.answer:
                    yield AnswerChunk(event.answer)
                continue
            update = _translate(event)
            if update is not None:
                yield update
    except AgentAPIError as exc:
        yield AnswerChunk(format_agent_error(exc.error))
    except httpx.HTTPError as exc:
        yield AnswerChunk(format_transport_error(exc))
