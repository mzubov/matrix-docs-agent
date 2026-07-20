"""ChatService event sequences and error containment, over fake models."""

from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from matrix_agent_api import (
    AgentEvent,
    ChatRequest,
    ErrorEvent,
    RunCompletedEvent,
    RunStartedEvent,
    TokenEvent,
)
from matrix_docs_agent.agent.graph import build_graph
from matrix_docs_agent.application.chat_service import ChatService, UpstreamLLMError


class RaisingFakeChatModel(GenericFakeChatModel):
    def _generate(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        raise ConnectionError("ollama is down")

    def _stream(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        raise ConnectionError("ollama is down")


def _responses() -> Iterator[AIMessage]:
    return iter([AIMessage(content="Hello world from Matrix")])


def _service(model: GenericFakeChatModel) -> ChatService:
    return ChatService(build_graph(model))


async def _collect(stream: AsyncIterator[AgentEvent]) -> list[AgentEvent]:
    return [event async for event in stream]


async def test_complete_returns_answer() -> None:
    service = _service(GenericFakeChatModel(messages=_responses()))
    response = await service.complete(ChatRequest(message="hi"))
    assert response.answer == "Hello world from Matrix"
    assert response.run_id


async def test_complete_wraps_llm_failure() -> None:
    service = _service(RaisingFakeChatModel(messages=iter([])))
    with pytest.raises(UpstreamLLMError):
        await service.complete(ChatRequest(message="hi"))


async def test_stream_event_sequence() -> None:
    service = _service(GenericFakeChatModel(messages=_responses()))
    events = await _collect(service.stream(ChatRequest(message="hi")))

    assert isinstance(events[0], RunStartedEvent)
    assert isinstance(events[-1], RunCompletedEvent)
    tokens = [e for e in events if isinstance(e, TokenEvent)]
    # GenericFakeChatModel streams by splitting content on whitespace.
    assert len(tokens) >= 2
    assert "".join(t.text for t in tokens) == events[-1].answer
    assert events[-1].answer == "Hello world from Matrix"


async def test_stream_events_share_run_id() -> None:
    service = _service(GenericFakeChatModel(messages=_responses()))
    events = await _collect(service.stream(ChatRequest(message="hi")))
    assert len({e.run_id for e in events}) == 1


async def test_stream_failure_yields_terminal_error_event() -> None:
    service = _service(RaisingFakeChatModel(messages=iter([])))
    events = await _collect(service.stream(ChatRequest(message="hi")))

    assert isinstance(events[0], RunStartedEvent)
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].error.code == "upstream_error"
    assert not any(isinstance(e, RunCompletedEvent) for e in events)


async def test_stream_history_is_passed_through() -> None:
    service = _service(GenericFakeChatModel(messages=_responses()))
    request = ChatRequest(
        message="and rooms?",
        history=[
            {"role": "user", "content": "what is a homeserver?"},
            {"role": "assistant", "content": "it stores account data"},
        ],  # type: ignore[arg-type]
    )
    events = await _collect(service.stream(request))
    assert isinstance(events[-1], RunCompletedEvent)
