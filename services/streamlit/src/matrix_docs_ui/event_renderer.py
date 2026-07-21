"""Rendering of agent streaming events in the UI.

`render_stream` folds the agent event stream into the text chunks that
`st.write_stream` displays. It is the single place that tolerates a terminal
`ErrorEvent` arriving after tokens, ignores unknown/future event types, and
turns transport/API failures into readable text instead of a traceback.
"""

from collections.abc import Iterable, Iterator

import httpx

from matrix_agent_api import (
    AgentAPIError,
    AgentEvent,
    ErrorEvent,
    ErrorInfo,
    RunCompletedEvent,
    TokenEvent,
)


def format_agent_error(error: ErrorInfo) -> str:
    """Render an agent-reported error as an inline chat suffix."""
    return f"\n\n⚠️ {error.message}"


def format_transport_error(exc: Exception) -> str:
    """Render a transport-level failure (agent unreachable) as chat text."""
    return "\n\n⚠️ Could not reach the agent service."


def render_stream(events: Iterable[AgentEvent]) -> Iterator[str]:
    """Yield display text chunks for a stream of agent events."""
    saw_token = False
    try:
        for event in events:
            if isinstance(event, TokenEvent):
                saw_token = True
                if event.text:
                    yield event.text
            elif isinstance(event, RunCompletedEvent):
                # Non-streaming fallback: only emit the full answer when no
                # tokens were streamed, so the text is never duplicated.
                if not saw_token and event.answer:
                    yield event.answer
            elif isinstance(event, ErrorEvent):
                yield format_agent_error(event.error)
            # RunStartedEvent and any future/unknown event type: ignore.
    except AgentAPIError as exc:
        yield format_agent_error(exc.error)
    except httpx.HTTPError as exc:
        yield format_transport_error(exc)
