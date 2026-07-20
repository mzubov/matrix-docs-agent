"""Validation rules of the request/response models."""

import pytest
from pydantic import ValidationError

from matrix_agent_api import ChatMessage, ChatRequest, ErrorInfo, ErrorResponse


def test_minimal_request() -> None:
    request = ChatRequest(message="hi")
    assert request.history == []


def test_request_with_history() -> None:
    request = ChatRequest(
        message="and encryption?",
        history=[
            ChatMessage(role="user", content="what is a homeserver?"),
            ChatMessage(role="assistant", content="A homeserver stores..."),
        ],
    )
    assert [m.role for m in request.history] == ["user", "assistant"]


def test_empty_message_rejected() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="")


def test_oversized_message_rejected() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="x" * 8_001)


def test_invalid_history_role_rejected() -> None:
    with pytest.raises(ValidationError):
        ChatMessage(role="system", content="nope")  # type: ignore[arg-type]


def test_error_response_shape() -> None:
    body = ErrorResponse(error=ErrorInfo(code="upstream_error", message="llm down"))
    assert body.model_dump() == {"error": {"code": "upstream_error", "message": "llm down"}}
