"""Boundary-test fixtures: the real ASGI app with fake model + retriever."""

import itertools
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver

from matrix_docs_agent.config import AgentSettings
from matrix_docs_agent.main import create_app
from matrix_docs_agent.rag.retriever import Retriever

ANSWER = "Hello world from Matrix"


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
    settings: AgentSettings, model: BaseChatModel, retriever: Retriever
) -> AsyncIterator[httpx.AsyncClient]:
    """The real app (lifespan included) behind an in-process transport.

    An in-memory checkpointer keeps conversation memory per test without
    touching disk; a fake retriever keeps retrieval off the network.
    """
    app = create_app(
        settings=settings, chat_model=model, checkpointer=MemorySaver(), retriever=retriever
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://agent.test") as client:
            yield client


@pytest.fixture
async def client(
    settings: AgentSettings,
    make_agent_model: Callable[..., BaseChatModel],
    make_fake_retriever: Callable[..., Retriever],
    sample_evidence: list,
) -> AsyncIterator[httpx.AsyncClient]:
    # Fresh answer per turn (infinite) so multi-turn tests never exhaust the model.
    model = make_agent_model(itertools.repeat(ANSWER))
    async with make_client(settings, model, make_fake_retriever(sample_evidence)) as client:
        yield client


@pytest.fixture
async def failing_client(
    settings: AgentSettings,
    make_raising_model: Callable[[], BaseChatModel],
    make_fake_retriever: Callable[..., Retriever],
) -> AsyncIterator[httpx.AsyncClient]:
    async with make_client(settings, make_raising_model(), make_fake_retriever([])) as client:
        yield client
