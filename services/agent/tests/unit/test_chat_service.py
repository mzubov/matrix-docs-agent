"""ChatService event sequences, error containment, and server-held memory."""

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph

from matrix_agent_api import (
    AgentEvent,
    ChatRequest,
    CitationStatusEvent,
    ErrorEvent,
    PlanEvent,
    RetrievalEvent,
    RunCompletedEvent,
    RunStartedEvent,
    StageEvent,
    TokenEvent,
)
from matrix_docs_agent.application.chat_service import ChatService, UpstreamLLMError


def _request(message: str, conversation_id: str = "c1") -> ChatRequest:
    return ChatRequest(message=message, conversation_id=conversation_id)


async def _collect(stream: AsyncIterator[AgentEvent]) -> list[AgentEvent]:
    return [event async for event in stream]


async def _thread_messages(graph: CompiledStateGraph, conversation_id: str) -> Sequence[str]:
    config: RunnableConfig = {"configurable": {"thread_id": conversation_id}}
    snapshot = await graph.aget_state(config)
    return [m.content for m in snapshot.values["messages"]]


async def test_complete_returns_answer(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
    sample_evidence: list,
) -> None:
    graph = build_agent_graph(make_agent_model(["Grounded answer. [E1]"]), evidence=sample_evidence)
    response = await ChatService(graph).complete(_request("hi"))
    assert response.answer == "Grounded answer. [E1]"
    assert response.run_id


async def test_complete_wraps_llm_failure(
    make_raising_model: Callable[[], BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
) -> None:
    graph = build_agent_graph(make_raising_model())
    with pytest.raises(UpstreamLLMError):
        await ChatService(graph).complete(_request("hi"))


async def test_stream_event_sequence_and_progress(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
    sample_evidence: list,
) -> None:
    graph = build_agent_graph(
        make_agent_model(["A homeserver stores account data. [E1]"]), evidence=sample_evidence
    )
    events = await _collect(ChatService(graph).stream(_request("hi")))

    assert isinstance(events[0], RunStartedEvent)
    assert isinstance(events[-1], RunCompletedEvent)
    tokens = [e for e in events if isinstance(e, TokenEvent)]
    assert len(tokens) >= 2
    assert "".join(t.text for t in tokens) == events[-1].answer

    # The workflow's progress events all surfaced.
    assert any(isinstance(e, StageEvent) and e.node == "route_request" for e in events)
    assert any(isinstance(e, PlanEvent) for e in events)
    assert any(isinstance(e, RetrievalEvent) for e in events)
    citation = [e for e in events if isinstance(e, CitationStatusEvent)]
    assert len(citation) == 1
    assert citation[0].passed is True
    assert citation[0].sources  # the cited evidence resolved to a source


async def test_stream_events_share_run_id(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
    sample_evidence: list,
) -> None:
    graph = build_agent_graph(make_agent_model(), evidence=sample_evidence)
    events = await _collect(ChatService(graph).stream(_request("hi")))
    assert len({e.run_id for e in events}) == 1


async def test_stream_failure_yields_terminal_error_event(
    make_raising_model: Callable[[], BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
) -> None:
    graph = build_agent_graph(make_raising_model())
    events = await _collect(ChatService(graph).stream(_request("hi")))

    assert isinstance(events[0], RunStartedEvent)
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].error.code == "upstream_error"
    assert not any(isinstance(e, RunCompletedEvent) for e in events)


async def test_complete_second_turn_sees_prior_context(
    make_agent_model: Callable[..., Any],
    build_agent_graph: Callable[..., CompiledStateGraph],
    sample_evidence: list,
) -> None:
    model = make_agent_model(["nice to meet you", "you are Sam"])
    graph = build_agent_graph(model, checkpointer=MemorySaver(), evidence=sample_evidence)
    service = ChatService(graph)

    await service.complete(_request("I am Sam", "conv-a"))
    await service.complete(_request("who am I?", "conv-a"))

    # The synthesizer's second call must include the first turn (human + assistant).
    second_call = [m.content for m in model.seen[1]]
    assert "I am Sam" in second_call
    assert "nice to meet you" in second_call
    assert "who am I?" in second_call


async def test_history_accumulates_in_checkpoint(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
    sample_evidence: list,
) -> None:
    graph = build_agent_graph(
        make_agent_model(["a", "b"]), checkpointer=MemorySaver(), evidence=sample_evidence
    )
    service = ChatService(graph)

    await service.complete(_request("first", "conv-a"))
    await service.complete(_request("second", "conv-a"))

    assert await _thread_messages(graph, "conv-a") == ["first", "a", "second", "b"]


async def test_conversations_are_isolated_by_id(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
    sample_evidence: list,
) -> None:
    graph = build_agent_graph(
        make_agent_model(["a", "b"]), checkpointer=MemorySaver(), evidence=sample_evidence
    )
    service = ChatService(graph)

    await service.complete(_request("hi from a", "conv-a"))
    await service.complete(_request("hi from b", "conv-b"))

    assert await _thread_messages(graph, "conv-a") == ["hi from a", "a"]
    assert await _thread_messages(graph, "conv-b") == ["hi from b", "b"]


async def test_stream_persists_assistant_turn(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
    sample_evidence: list,
) -> None:
    graph = build_agent_graph(
        make_agent_model(["Hello world"]), checkpointer=MemorySaver(), evidence=sample_evidence
    )
    service = ChatService(graph)

    await _collect(service.stream(_request("hi", "conv-a")))

    assert await _thread_messages(graph, "conv-a") == ["hi", "Hello world"]
