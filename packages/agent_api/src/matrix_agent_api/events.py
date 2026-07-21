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


class StageEvent(BaseModel):
    """A workflow node entering or leaving execution.

    Lets the UI show the agent's progress (routing, planning, retrieval,
    synthesis, verification) as distinct steps rather than an opaque wait.
    """

    type: Literal["stage"] = "stage"
    run_id: str
    node: str
    status: Literal["started", "completed"]


class PlanTask(BaseModel):
    """One decomposed retrieval subtask."""

    id: str
    objective: str


class PlanEvent(BaseModel):
    """The subtask decomposition produced for the current turn."""

    type: Literal["plan"] = "plan"
    run_id: str
    tasks: list[PlanTask]


class RetrievalEvent(BaseModel):
    """The outcome of retrieving evidence for a single subtask."""

    type: Literal["retrieval"] = "retrieval"
    run_id: str
    task_id: str
    chunk_count: int
    status: Literal["strong", "weak", "missing"]


class TokenEvent(BaseModel):
    """An incremental text delta of the assistant answer."""

    type: Literal["token"] = "token"
    run_id: str
    text: str


class SourceRef(BaseModel):
    """A deduplicated specification source backing the answer."""

    title: str
    section: str
    source_url: str


class CitationStatusEvent(BaseModel):
    """Terminal-ish verification summary for the streamed answer.

    Emitted after synthesis so the UI can show whether every factual claim was
    linked to retrieved evidence, plus the resolved source list.
    """

    type: Literal["citation_status"] = "citation_status"
    run_id: str
    passed: bool
    sources: list[SourceRef] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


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
    RunStartedEvent
    | StageEvent
    | PlanEvent
    | RetrievalEvent
    | TokenEvent
    | CitationStatusEvent
    | RunCompletedEvent
    | ErrorEvent,
    Field(discriminator="type"),
]

AGENT_EVENT_ADAPTER: TypeAdapter[AgentEvent] = TypeAdapter(AgentEvent)
