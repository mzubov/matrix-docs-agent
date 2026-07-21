"""render_stream folds agent events into display text robustly."""

from collections.abc import Iterator

import httpx

from matrix_agent_api import (
    AgentAPIError,
    AgentEvent,
    ErrorEvent,
    ErrorInfo,
    RunCompletedEvent,
    RunStartedEvent,
    TokenEvent,
)
from matrix_docs_ui import event_renderer


def test_tokens_are_joined() -> None:
    events: list[AgentEvent] = [
        RunStartedEvent(run_id="r1"),
        TokenEvent(run_id="r1", text="Hello "),
        TokenEvent(run_id="r1", text="world"),
        RunCompletedEvent(run_id="r1", answer="Hello world"),
    ]
    assert "".join(event_renderer.render_stream(events)) == "Hello world"


def test_run_completed_fallback_without_tokens() -> None:
    events: list[AgentEvent] = [
        RunStartedEvent(run_id="r1"),
        RunCompletedEvent(run_id="r1", answer="full answer"),
    ]
    assert "".join(event_renderer.render_stream(events)) == "full answer"


def test_run_completed_does_not_duplicate_streamed_tokens() -> None:
    events: list[AgentEvent] = [
        TokenEvent(run_id="r1", text="Hello world"),
        RunCompletedEvent(run_id="r1", answer="Hello world"),
    ]
    assert "".join(event_renderer.render_stream(events)) == "Hello world"


def test_trailing_error_after_tokens() -> None:
    events: list[AgentEvent] = [
        TokenEvent(run_id="r1", text="partial"),
        ErrorEvent(run_id="r1", error=ErrorInfo(code="upstream_error", message="llm down")),
    ]
    out = "".join(event_renderer.render_stream(events))
    assert out.startswith("partial")
    assert "llm down" in out


def test_unknown_event_is_ignored() -> None:
    class MysteryEvent:
        type = "mystery"

    events = [TokenEvent(run_id="r1", text="hi"), MysteryEvent()]
    assert "".join(event_renderer.render_stream(events)) == "hi"  # type: ignore[arg-type]


def test_agent_api_error_raised_mid_iteration() -> None:
    def gen() -> Iterator[AgentEvent]:
        yield TokenEvent(run_id="r1", text="hi")
        raise AgentAPIError(502, ErrorInfo(code="upstream_error", message="boom"))

    out = "".join(event_renderer.render_stream(gen()))
    assert out.startswith("hi")
    assert "boom" in out


def test_transport_error_becomes_readable_text() -> None:
    def gen() -> Iterator[AgentEvent]:
        raise httpx.ConnectError("refused")
        yield  # pragma: no cover

    out = "".join(event_renderer.render_stream(gen()))
    assert "Could not reach the agent service" in out
