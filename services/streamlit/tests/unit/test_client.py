"""Contract translation and the sync bridge over the async AgentClient."""

import httpx
import pytest

from matrix_agent_api import AgentAPIError, ChatMessage, ChatRequest
from matrix_docs_ui import client

SSE_STREAM = (
    ": ping\n"
    "\n"
    "event: run_started\n"
    'data: {"type": "run_started", "run_id": "r1"}\n'
    "\n"
    "event: token\n"
    'data: {"type": "token", "run_id": "r1", "text": "Hello "}\n'
    "\n"
    "event: token\n"
    'data: {"type": "token", "run_id": "r1", "text": "world"}\n'
    "\n"
    "event: run_completed\n"
    'data: {"type": "run_completed", "run_id": "r1", "answer": "Hello world"}\n'
    "\n"
)


def test_to_history() -> None:
    history = client.to_history(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    )
    assert history == [
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="assistant", content="hello"),
    ]


def test_build_request() -> None:
    history = [ChatMessage(role="user", content="prev")]
    request = client.build_request("now", history)
    assert request.message == "now"
    assert request.history == history


def test_stream_events_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/stream"
        return httpx.Response(
            200, content=SSE_STREAM.encode(), headers={"content-type": "text/event-stream"}
        )

    events = list(
        client.stream_events(
            ChatRequest(message="hi"),
            base_url="http://agent.test",
            transport=httpx.MockTransport(handler),
        )
    )
    assert [e.type for e in events] == ["run_started", "token", "token", "run_completed"]


def test_stream_events_http_error() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            502, json={"error": {"code": "upstream_error", "message": "llm down"}}
        )
    )
    with pytest.raises(AgentAPIError) as exc_info:
        list(
            client.stream_events(
                ChatRequest(message="hi"),
                base_url="http://agent.test",
                transport=transport,
            )
        )
    assert exc_info.value.status_code == 502
    assert exc_info.value.error.code == "upstream_error"
