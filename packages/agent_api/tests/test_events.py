"""The SSE event union round-trips through its TypeAdapter."""

import pytest
from pydantic import ValidationError

from matrix_agent_api import (
    AGENT_EVENT_ADAPTER,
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

EVENTS: list[AgentEvent] = [
    RunStartedEvent(run_id="r1"),
    StageEvent(run_id="r1", node="route_request", status="started"),
    PlanEvent(run_id="r1", tasks=[PlanTask(id="t1", objective="find the homeserver definition")]),
    RetrievalEvent(run_id="r1", task_id="t1", chunk_count=3, status="strong"),
    TokenEvent(run_id="r1", text="Hello "),
    CitationStatusEvent(
        run_id="r1",
        passed=True,
        sources=[
            SourceRef(title="Homeserver", section="CS API > Homeserver", source_url="https://s")
        ],
    ),
    RunCompletedEvent(run_id="r1", answer="Hello world"),
    ErrorEvent(run_id="r1", error=ErrorInfo(code="upstream_error", message="llm down")),
    ErrorEvent(run_id=None, error=ErrorInfo(code="internal_error", message="boom")),
]


@pytest.mark.parametrize("event", EVENTS, ids=lambda e: e.type)
def test_round_trip(event: AgentEvent) -> None:
    raw = event.model_dump_json()
    parsed = AGENT_EVENT_ADAPTER.validate_json(raw)
    assert parsed == event
    assert type(parsed) is type(event)


@pytest.mark.parametrize("event", EVENTS, ids=lambda e: e.type)
def test_serialized_json_contains_discriminator(event: AgentEvent) -> None:
    assert f'"type":"{event.type}"' in event.model_dump_json()


def test_unknown_type_rejected() -> None:
    with pytest.raises(ValidationError):
        AGENT_EVENT_ADAPTER.validate_json('{"type": "bogus", "run_id": "r1"}')


def test_missing_discriminator_rejected() -> None:
    with pytest.raises(ValidationError):
        AGENT_EVENT_ADAPTER.validate_json('{"run_id": "r1"}')
