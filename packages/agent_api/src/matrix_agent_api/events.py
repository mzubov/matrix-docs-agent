"""Streaming event models emitted by the agent service.

The SSE wire mapping is: `event:` = the `type` discriminator, `data:` = the full
event JSON (so `data` alone is parseable). The union is extended additively as
the agent grows (tool/retrieval events) without breaking existing consumers.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter

from matrix_agent_api.errors import ErrorInfo


class RunStartedEvent(BaseModel):
    type: Literal["run_started"] = "run_started"
    run_id: str


class TokenEvent(BaseModel):
    """An incremental text delta of the assistant answer."""

    type: Literal["token"] = "token"
    run_id: str
    text: str


class RunCompletedEvent(BaseModel):
    """Terminal success event; `answer` is the full accumulated text."""

    type: Literal["run_completed"] = "run_completed"
    run_id: str
    answer: str


class ErrorEvent(BaseModel):
    """Terminal failure event, emitted in-band once the stream has started."""

    type: Literal["error"] = "error"
    run_id: str | None = None
    error: ErrorInfo


AgentEvent = Annotated[
    RunStartedEvent | TokenEvent | RunCompletedEvent | ErrorEvent,
    Field(discriminator="type"),
]

AGENT_EVENT_ADAPTER: TypeAdapter[AgentEvent] = TypeAdapter(AgentEvent)
