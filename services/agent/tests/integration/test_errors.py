"""Failure mapping: JSON errors on /v1/chat, in-band error events on the stream."""

import httpx

from matrix_agent_api import ErrorEvent, ErrorResponse, RunCompletedEvent, iter_sse_events


async def test_chat_upstream_failure_maps_to_502(failing_client: httpx.AsyncClient) -> None:
    response = await failing_client.post(
        "/v1/chat", json={"message": "hi", "conversation_id": "c1"}
    )
    assert response.status_code == 502
    body = ErrorResponse.model_validate_json(response.text)
    assert body.error.code == "upstream_error"


async def test_stream_upstream_failure_is_in_band(failing_client: httpx.AsyncClient) -> None:
    async with failing_client.stream(
        "POST", "/v1/chat/stream", json={"message": "hi", "conversation_id": "c1"}
    ) as response:
        # The stream commits 200 before the failure; the error must be in-band.
        assert response.status_code == 200
        events = [event async for event in iter_sse_events(response.aiter_lines())]

    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].error.code == "upstream_error"
    assert not any(isinstance(e, RunCompletedEvent) for e in events)
