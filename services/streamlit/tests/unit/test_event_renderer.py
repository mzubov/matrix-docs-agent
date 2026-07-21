"""render_events folds agent events into typed UI updates robustly."""

from collections.abc import Iterator

import httpx

from matrix_agent_api import (
    AgentAPIError,
    AgentEvent,
    CitationStatusEvent,
    ErrorEvent,
    ErrorInfo,
    PlanEvent,
    PlanTask,
    RetrievalEvent,
    RunCompletedEvent,
    RunStartedEvent,
    SourceRef,
    StageEvent,
    TokenEvent,
)
from matrix_docs_ui import event_renderer
from matrix_docs_ui.event_renderer import (
    AnswerChunk,
    PlanUpdate,
    Progress,
    SourcesUpdate,
)


def _answer_text(events: list[AgentEvent]) -> str:
    return "".join(
        u.text for u in event_renderer.render_events(events) if isinstance(u, AnswerChunk)
    )


def test_tokens_are_joined() -> None:
    events: list[AgentEvent] = [
        RunStartedEvent(run_id="r1"),
        TokenEvent(run_id="r1", text="Hello "),
        TokenEvent(run_id="r1", text="world"),
        RunCompletedEvent(run_id="r1", answer="Hello world"),
    ]
    assert _answer_text(events) == "Hello world"


def test_run_completed_fallback_without_tokens() -> None:
    events: list[AgentEvent] = [
        RunStartedEvent(run_id="r1"),
        RunCompletedEvent(run_id="r1", answer="full answer"),
    ]
    assert _answer_text(events) == "full answer"


def test_run_completed_does_not_duplicate_streamed_tokens() -> None:
    events: list[AgentEvent] = [
        TokenEvent(run_id="r1", text="Hello world"),
        RunCompletedEvent(run_id="r1", answer="Hello world"),
    ]
    assert _answer_text(events) == "Hello world"


def test_trailing_error_after_tokens() -> None:
    events: list[AgentEvent] = [
        TokenEvent(run_id="r1", text="partial"),
        ErrorEvent(run_id="r1", error=ErrorInfo(code="upstream_error", message="llm down")),
    ]
    out = _answer_text(events)
    assert out.startswith("partial")
    assert "llm down" in out


def test_stage_started_becomes_progress_with_label() -> None:
    updates = list(
        event_renderer.render_events(
            [StageEvent(run_id="r1", node="route_request", status="started")]
        )
    )
    assert updates == [Progress("Routing the question")]


def test_stage_completed_is_ignored() -> None:
    updates = list(
        event_renderer.render_events(
            [StageEvent(run_id="r1", node="route_request", status="completed")]
        )
    )
    assert updates == []


def test_plan_event_becomes_objectives() -> None:
    (update,) = event_renderer.render_events(
        [PlanEvent(run_id="r1", tasks=[PlanTask(id="t1", objective="find homeserver def")])]
    )
    assert isinstance(update, PlanUpdate)
    assert update.objectives == ["find homeserver def"]


def test_retrieval_event_becomes_progress() -> None:
    (update,) = event_renderer.render_events(
        [RetrievalEvent(run_id="r1", task_id="t1", chunk_count=3, status="strong")]
    )
    assert isinstance(update, Progress)
    assert "3 passage" in update.label and "strong" in update.label


def test_citation_status_becomes_sources_update() -> None:
    (update,) = event_renderer.render_events(
        [
            CitationStatusEvent(
                run_id="r1",
                passed=True,
                sources=[SourceRef(title="H", section="CS > H", source_url="https://s")],
                warnings=[],
            )
        ]
    )
    assert isinstance(update, SourcesUpdate)
    assert update.passed is True
    assert update.sources[0].source_url == "https://s"


def test_unknown_event_is_ignored() -> None:
    class MysteryEvent:
        type = "mystery"

    events = [TokenEvent(run_id="r1", text="hi"), MysteryEvent()]
    assert _answer_text(events) == "hi"  # type: ignore[arg-type]


def test_agent_api_error_raised_mid_iteration() -> None:
    def gen() -> Iterator[AgentEvent]:
        yield TokenEvent(run_id="r1", text="hi")
        raise AgentAPIError(502, ErrorInfo(code="upstream_error", message="boom"))

    out = "".join(u.text for u in event_renderer.render_events(gen()) if isinstance(u, AnswerChunk))
    assert out.startswith("hi")
    assert "boom" in out


def test_transport_error_becomes_readable_text() -> None:
    def gen() -> Iterator[AgentEvent]:
        raise httpx.ConnectError("refused")
        yield  # pragma: no cover

    out = "".join(u.text for u in event_renderer.render_events(gen()) if isinstance(u, AnswerChunk))
    assert "Could not reach the agent service" in out
