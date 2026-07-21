"""Client wrapper for calling the agent service.

Streamlit is synchronous while `AgentClient` is fully async. `stream_events`
bridges the two by driving the async generator step-by-step on a private,
per-call event loop. The loop, the `httpx.AsyncClient`, and its `aclose()` all
live and die inside a single call, so nothing is cached across Streamlit reruns
and the "AsyncClient bound to a dead loop" hazard cannot occur.
"""

import asyncio
from collections.abc import Iterable, Iterator, Mapping

import httpx

from matrix_agent_api import AgentClient, AgentEvent, ChatMessage, ChatRequest


def to_history(messages: Iterable[Mapping[str, str]]) -> list[ChatMessage]:
    """Convert UI message dicts (``{"role", "content"}``) into API messages."""
    return [ChatMessage(role=m["role"], content=m["content"]) for m in messages]  # type: ignore[arg-type]


def build_request(message: str, history: list[ChatMessage]) -> ChatRequest:
    """Wrap the current turn plus prior history into a `ChatRequest`."""
    return ChatRequest(message=message, history=history)


def stream_events(
    request: ChatRequest,
    *,
    base_url: str,
    timeout: float = 120.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Iterator[AgentEvent]:
    """Synchronously iterate agent events for `request`.

    `transport` is a test seam: pass an `httpx.MockTransport` to drive the
    stream without real network I/O. `AgentAPIError`/`httpx.HTTPError` raised
    before the first event propagate to the caller.
    """
    loop = asyncio.new_event_loop()
    try:
        http = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)
        agent = AgentClient(base_url, client=http)
        events = agent.stream(request)
        try:
            while True:
                try:
                    event = loop.run_until_complete(events.__anext__())
                except StopAsyncIteration:
                    break
                yield event
        finally:
            loop.run_until_complete(agent.aclose())
    finally:
        loop.close()
