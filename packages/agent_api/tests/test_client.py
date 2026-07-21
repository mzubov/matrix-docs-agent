"""SSE parsing and HTTP behavior of AgentClient, all over mock transports."""

from collections.abc import AsyncIterator

import httpx
import pytest

from matrix_agent_api import (
    AgentAPIError,
    AgentClient,
    AgentEvent,
    ChatRequest,
    RunCompletedEvent,
    RunStartedEvent,
    TokenEvent,
    iter_sse_events,
)


async def _lines(text: str) -> AsyncIterator[str]:
    for line in text.split("\n"):
        yield line


async def _collect(stream: AsyncIterator[AgentEvent]) -> list[AgentEvent]:
    return [event async for event in stream]


SSE_STREAM = (
    ": ping\n"
    "\n"
    "event: run_started\n"
    'data: {"type": "run_started", "run_id": "r1"}\n'
    "\n"
    "event: token\n"
    'data: {"type": "token", "run_id": "r1", "text": "Hello "}\n'
    "\n"
    ": keep-alive comment mid-stream\n"
    "event: token\n"
    'data: {"type": "token", "run_id": "r1", "text": "world"}\n'
    "\n"
    "event: run_completed\n"
    'data: {"type": "run_completed", "run_id": "r1", "answer": "Hello world"}\n'
    "\n"
)


async def test_iter_sse_events_parses_full_stream() -> None:
    events = await _collect(iter_sse_events(_lines(SSE_STREAM)))
    assert [e.type for e in events] == ["run_started", "token", "token", "run_completed"]
    assert isinstance(events[0], RunStartedEvent)
    assert isinstance(events[3], RunCompletedEvent)
    assert events[3].answer == "Hello world"


async def test_iter_sse_events_multiline_data_and_missing_final_blank() -> None:
    stream = (
        'data: {"type": "token",\n'
        'data:  "run_id": "r1", "text": "hi"}\n'
        "\n"
        'data: {"type": "run_completed", "run_id": "r1", "answer": "hi"}'
    )
    events = await _collect(iter_sse_events(_lines(stream)))
    assert isinstance(events[0], TokenEvent)
    assert events[0].text == "hi"
    assert [e.type for e in events] == ["token", "run_completed"]


async def test_iter_sse_events_empty_stream() -> None:
    assert await _collect(iter_sse_events(_lines(""))) == []


def _mock_client(handler: httpx.MockTransport) -> AgentClient:
    return AgentClient(
        "http://agent.test",
        client=httpx.AsyncClient(base_url="http://agent.test", transport=handler),
    )


async def test_health() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"status": "ok", "ollama": "ok"})
    )
    async with _mock_client(transport) as client:
        assert await client.health() == {"status": "ok", "ollama": "ok"}


async def test_health_error_mapped() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(503, text="down"))
    async with _mock_client(transport) as client:
        with pytest.raises(AgentAPIError) as exc_info:
            await client.health()
    assert exc_info.value.status_code == 503


async def test_chat_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat"
        return httpx.Response(200, json={"run_id": "r1", "answer": "Hello"})

    async with _mock_client(httpx.MockTransport(handler)) as client:
        response = await client.chat(ChatRequest(message="hi", conversation_id="c1"))
    assert response.answer == "Hello"


async def test_chat_error_body_mapped() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            502, json={"error": {"code": "upstream_error", "message": "llm down"}}
        )
    )
    async with _mock_client(transport) as client:
        with pytest.raises(AgentAPIError) as exc_info:
            await client.chat(ChatRequest(message="hi", conversation_id="c1"))
    assert exc_info.value.status_code == 502
    assert exc_info.value.error.code == "upstream_error"


async def test_chat_unparseable_error_body() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(500, text="oops"))
    async with _mock_client(transport) as client:
        with pytest.raises(AgentAPIError) as exc_info:
            await client.chat(ChatRequest(message="hi", conversation_id="c1"))
    assert exc_info.value.error.code == "internal_error"


async def test_stream_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/stream"
        return httpx.Response(
            200, content=SSE_STREAM.encode(), headers={"content-type": "text/event-stream"}
        )

    async with _mock_client(httpx.MockTransport(handler)) as client:
        events = await _collect(client.stream(ChatRequest(message="hi", conversation_id="c1")))
    assert [e.type for e in events] == ["run_started", "token", "token", "run_completed"]


async def test_stream_http_error_raises() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            502, json={"error": {"code": "upstream_error", "message": "llm down"}}
        )
    )
    async with _mock_client(transport) as client:
        with pytest.raises(AgentAPIError):
            await _collect(client.stream(ChatRequest(message="hi", conversation_id="c1")))
