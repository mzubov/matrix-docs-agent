"""Shared API contract between the Streamlit UI and the agent service."""

from matrix_agent_api.client import AgentAPIError, AgentClient, iter_sse_events
from matrix_agent_api.errors import ErrorCode, ErrorInfo, ErrorResponse
from matrix_agent_api.events import (
    AGENT_EVENT_ADAPTER,
    AgentEvent,
    CitationStatusEvent,
    ErrorEvent,
    PlanEvent,
    PlanTask,
    RetrievalEvent,
    RunCompletedEvent,
    RunStartedEvent,
    SourceRef,
    StageEvent,
    TokenEvent,
)
from matrix_agent_api.requests import ChatRequest, ChatResponse

__all__ = [
    "AGENT_EVENT_ADAPTER",
    "AgentAPIError",
    "AgentClient",
    "AgentEvent",
    "ChatRequest",
    "ChatResponse",
    "CitationStatusEvent",
    "ErrorCode",
    "ErrorEvent",
    "ErrorInfo",
    "ErrorResponse",
    "PlanEvent",
    "PlanTask",
    "RetrievalEvent",
    "RunCompletedEvent",
    "RunStartedEvent",
    "SourceRef",
    "StageEvent",
    "TokenEvent",
    "iter_sse_events",
]
