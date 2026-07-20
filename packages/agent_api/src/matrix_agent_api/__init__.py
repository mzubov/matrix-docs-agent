"""Shared API contract between the Streamlit UI and the agent service."""

from matrix_agent_api.client import AgentAPIError, AgentClient, iter_sse_events
from matrix_agent_api.errors import ErrorCode, ErrorInfo, ErrorResponse
from matrix_agent_api.events import (
    AGENT_EVENT_ADAPTER,
    AgentEvent,
    ErrorEvent,
    RunCompletedEvent,
    RunStartedEvent,
    TokenEvent,
)
from matrix_agent_api.requests import ChatMessage, ChatRequest, ChatResponse, Role

__all__ = [
    "AGENT_EVENT_ADAPTER",
    "AgentAPIError",
    "AgentClient",
    "AgentEvent",
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "ErrorCode",
    "ErrorEvent",
    "ErrorInfo",
    "ErrorResponse",
    "Role",
    "RunCompletedEvent",
    "RunStartedEvent",
    "TokenEvent",
    "iter_sse_events",
]
