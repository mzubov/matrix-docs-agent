"""Boundary-test fixtures: the real ASGI app with a fake chat model."""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from matrix_docs_agent.config import AgentSettings
from matrix_docs_agent.main import create_app

ANSWER = "Hello world from Matrix"


def _answers() -> Iterator[AIMessage]:
    """Fresh answer per turn so multi-turn tests never exhaust the model."""
    while True:
        yield AIMessage(content=ANSWER)


class RaisingFakeChatModel(GenericFakeChatModel):
    def _generate(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        raise ConnectionError("ollama is down")

    def _stream(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        raise ConnectionError("ollama is down")


@pytest.fixture
def settings() -> AgentSettings:
    # Ollama URL points at a port nothing listens on: exercises the
    # "unreachable" health branch and guarantees no accidental network use.
    return AgentSettings(
        _env_file=None,  # pyright: ignore[reportCallIssue]  # keep local .env out of the test
        ollama_base_url="http://127.0.0.1:59999",
        log_format="console",
    )


@asynccontextmanager
async def make_client(
    settings: AgentSettings, model: BaseChatModel
) -> AsyncIterator[httpx.AsyncClient]:
    """The real app (lifespan included) behind an in-process transport.

    An in-memory checkpointer keeps conversation memory per test without
    touching disk; each client gets a fresh, isolated store.
    """
    app = create_app(settings=settings, chat_model=model, checkpointer=MemorySaver())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://agent.test") as client:
            yield client


@pytest.fixture
async def client(settings: AgentSettings) -> AsyncIterator[httpx.AsyncClient]:
    model = GenericFakeChatModel(messages=_answers())
    async with make_client(settings, model) as client:
        yield client


@pytest.fixture
async def failing_client(settings: AgentSettings) -> AsyncIterator[httpx.AsyncClient]:
    async with make_client(settings, RaisingFakeChatModel(messages=iter([]))) as client:
        yield client
