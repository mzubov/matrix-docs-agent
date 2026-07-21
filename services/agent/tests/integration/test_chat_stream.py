"""POST /v1/chat/stream — SSE round-trip through the shared client parser."""

import httpx

from matrix_agent_api import (
    AgentEvent,
    RunCompletedEvent,
    RunStartedEvent,
    TokenEvent,
    iter_sse_events,
)

from .conftest import ANSWER


async def _stream_events(client: httpx.AsyncClient, payload: dict) -> list[AgentEvent]:
    async with client.stream("POST", "/v1/chat/stream", json=payload) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        return [event async for event in iter_sse_events(response.aiter_lines())]


async def test_stream_round_trip(client: httpx.AsyncClient) -> None:
    events = await _stream_events(
        client, {"message": "What is a homeserver?", "conversation_id": "c1"}
    )

    assert isinstance(events[0], RunStartedEvent)
    assert isinstance(events[-1], RunCompletedEvent)
    tokens = [e for e in events if isinstance(e, TokenEvent)]
    assert len(tokens) >= 2
    assert "".join(t.text for t in tokens) == ANSWER
    assert events[-1].answer == ANSWER
    assert len({e.run_id for e in events}) == 1


async def test_stream_invalid_body_rejected(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat/stream", json={"message": "", "conversation_id": "c1"})
    assert response.status_code == 422
