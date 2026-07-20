"""App-level error handlers."""

import json

from fastapi import Request

from matrix_agent_api import ErrorResponse
from matrix_docs_agent.application.chat_service import UpstreamLLMError
from matrix_docs_agent.main import _internal_error_handler, _upstream_error_handler


def _request() -> Request:
    return Request(
        scope={
            "type": "http",
            "method": "POST",
            "path": "/v1/chat",
            "headers": [],
            "query_string": b"",
        }
    )


async def test_upstream_handler_returns_502() -> None:
    response = await _upstream_error_handler(_request(), UpstreamLLMError("down"))
    assert response.status_code == 502
    body = ErrorResponse.model_validate(json.loads(bytes(response.body)))
    assert body.error.code == "upstream_error"


async def test_internal_handler_returns_500_without_details() -> None:
    response = await _internal_error_handler(_request(), RuntimeError("secret detail"))
    assert response.status_code == 500
    body = ErrorResponse.model_validate(json.loads(bytes(response.body)))
    assert body.error.code == "internal_error"
    assert "secret" not in body.error.message
