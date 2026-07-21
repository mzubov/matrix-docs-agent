"""Validation rules of the request/response models."""

import pytest
from pydantic import ValidationError

from matrix_agent_api import ChatRequest, ErrorInfo, ErrorResponse


def test_minimal_request() -> None:
    request = ChatRequest(message="hi", conversation_id="c1")
    assert request.conversation_id == "c1"


def test_conversation_id_required() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="hi")  # type: ignore[call-arg]


def test_empty_conversation_id_rejected() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="hi", conversation_id="")


def test_history_field_removed() -> None:
    # History is server-held now; the field must no longer exist.
    assert "history" not in ChatRequest.model_fields


def test_empty_message_rejected() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="", conversation_id="c1")


def test_oversized_message_rejected() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="x" * 8_001, conversation_id="c1")


def test_error_response_shape() -> None:
    body = ErrorResponse(error=ErrorInfo(code="upstream_error", message="llm down"))
    assert body.model_dump() == {"error": {"code": "upstream_error", "message": "llm down"}}
