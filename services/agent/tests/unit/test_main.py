"""App-level error handlers and SQLite-checkpointer wiring."""

import json
from collections.abc import Callable
from pathlib import Path

import httpx
from fastapi import Request
from langchain_core.language_models import BaseChatModel

from matrix_agent_api import ChatResponse, ErrorResponse
from matrix_docs_agent.application.chat_service import UpstreamLLMError
from matrix_docs_agent.config import AgentSettings
from matrix_docs_agent.main import (
    _internal_error_handler,
    _upstream_error_handler,
    create_app,
)
from matrix_docs_agent.rag.retriever import Retriever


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


async def test_sqlite_checkpointer_boots_and_persists(
    tmp_path: Path,
    make_agent_model: Callable[..., BaseChatModel],
    make_fake_retriever: Callable[..., Retriever],
) -> None:
    # No injected checkpointer -> the app opens a real SQLite saver on disk,
    # creating parent dirs and tables, and serves a chat turn end to end. The
    # model and retriever are injected to keep the turn off the network.
    db_path = tmp_path / "nested" / "checkpoints.sqlite"
    settings = AgentSettings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        ollama_base_url="http://127.0.0.1:59999",
        checkpoint_db_path=str(db_path),
        log_format="console",
    )
    app = create_app(
        settings=settings,
        chat_model=make_agent_model(["ok"]),
        retriever=make_fake_retriever([]),
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://agent.test") as client:
            response = await client.post(
                "/v1/chat", json={"message": "hi", "conversation_id": "c1"}
            )

    assert response.status_code == 200
    assert ChatResponse.model_validate_json(response.text).answer == "ok"
    assert db_path.exists()
