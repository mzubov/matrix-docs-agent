"""ChatService event sequences, error containment, and server-held memory."""

from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import Field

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


class RecordingFakeChatModel(GenericFakeChatModel):
    """Captures the message list handed to the model on each (non-stream) call."""

    seen: list[list[BaseMessage]] = Field(default_factory=list)

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:  # type: ignore[override]
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def _responses() -> Iterator[AIMessage]:
    return iter([AIMessage(content="Hello world from Matrix")])


def _service(
    model: GenericFakeChatModel, checkpointer: BaseCheckpointSaver | None = None
) -> ChatService:
    return ChatService(build_graph(model, checkpointer))


def _request(message: str, conversation_id: str = "c1") -> ChatRequest:
    return ChatRequest(message=message, conversation_id=conversation_id)


async def _collect(stream: AsyncIterator[AgentEvent]) -> list[AgentEvent]:
    return [event async for event in stream]


async def _thread_contents(graph: CompiledStateGraph, conversation_id: str) -> Sequence[str]:
    config: RunnableConfig = {"configurable": {"thread_id": conversation_id}}
    snapshot = await graph.aget_state(config)
    return [m.content for m in snapshot.values["messages"]]


async def test_complete_returns_answer() -> None:
    service = _service(GenericFakeChatModel(messages=_responses()))
    response = await service.complete(_request("hi"))
    assert response.answer == "Hello world from Matrix"
    assert response.run_id


async def test_complete_wraps_llm_failure() -> None:
    service = _service(RaisingFakeChatModel(messages=iter([])))
    with pytest.raises(UpstreamLLMError):
        await service.complete(_request("hi"))


async def test_stream_event_sequence() -> None:
    service = _service(GenericFakeChatModel(messages=_responses()))
    events = await _collect(service.stream(_request("hi")))

    assert isinstance(events[0], RunStartedEvent)
    assert isinstance(events[-1], RunCompletedEvent)
    tokens = [e for e in events if isinstance(e, TokenEvent)]
    # GenericFakeChatModel streams by splitting content on whitespace.
    assert len(tokens) >= 2
    assert "".join(t.text for t in tokens) == events[-1].answer
    assert events[-1].answer == "Hello world from Matrix"


async def test_stream_events_share_run_id() -> None:
    service = _service(GenericFakeChatModel(messages=_responses()))
    events = await _collect(service.stream(_request("hi")))
    assert len({e.run_id for e in events}) == 1


async def test_stream_failure_yields_terminal_error_event() -> None:
    service = _service(RaisingFakeChatModel(messages=iter([])))
    events = await _collect(service.stream(_request("hi")))

    assert isinstance(events[0], RunStartedEvent)
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].error.code == "upstream_error"
    assert not any(isinstance(e, RunCompletedEvent) for e in events)


async def test_complete_second_turn_sees_prior_context() -> None:
    model = RecordingFakeChatModel(
        messages=iter([AIMessage(content="nice to meet you"), AIMessage(content="you are Sam")])
    )
    graph = build_graph(model, MemorySaver())
    service = ChatService(graph)

    await service.complete(_request("I am Sam", "conv-a"))
    await service.complete(_request("who am I?", "conv-a"))

    # The model's second call must include the first turn (human + assistant).
    second_call = [m.content for m in model.seen[1]]
    assert "I am Sam" in second_call
    assert "nice to meet you" in second_call
    assert "who am I?" in second_call


async def test_history_accumulates_in_checkpoint() -> None:
    graph = build_graph(
        GenericFakeChatModel(messages=iter([AIMessage(content="a"), AIMessage(content="b")])),
        MemorySaver(),
    )
    service = ChatService(graph)

    await service.complete(_request("first", "conv-a"))
    await service.complete(_request("second", "conv-a"))

    contents = await _thread_contents(graph, "conv-a")
    assert contents == ["first", "a", "second", "b"]


async def test_conversations_are_isolated_by_id() -> None:
    graph = build_graph(
        GenericFakeChatModel(messages=iter([AIMessage(content="a"), AIMessage(content="b")])),
        MemorySaver(),
    )
    service = ChatService(graph)

    await service.complete(_request("hi from a", "conv-a"))
    await service.complete(_request("hi from b", "conv-b"))

    assert await _thread_contents(graph, "conv-a") == ["hi from a", "a"]
    assert await _thread_contents(graph, "conv-b") == ["hi from b", "b"]


async def test_stream_persists_assistant_turn() -> None:
    graph = build_graph(
        GenericFakeChatModel(messages=iter([AIMessage(content="Hello world")])),
        MemorySaver(),
    )
    service = ChatService(graph)

    await _collect(service.stream(_request("hi", "conv-a")))

    assert await _thread_contents(graph, "conv-a") == ["hi", "Hello world"]
