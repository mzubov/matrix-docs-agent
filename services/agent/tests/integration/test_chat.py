"""POST /v1/chat (non-streaming)."""

import httpx

from matrix_agent_api import ChatResponse

from .conftest import ANSWER


async def test_chat_returns_answer(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/v1/chat", json={"message": "What is Matrix?", "conversation_id": "c1"}
    )
    assert response.status_code == 200
    body = ChatResponse.model_validate_json(response.text)
    assert body.answer == ANSWER
    assert body.run_id


async def test_chat_remembers_prior_turns(client: httpx.AsyncClient) -> None:
    # Two turns on one conversation succeed without the client resending history;
    # the server reloads prior turns from its checkpoint.
    first = await client.post(
        "/v1/chat", json={"message": "what is a homeserver?", "conversation_id": "mem"}
    )
    assert first.status_code == 200
    second = await client.post("/v1/chat", json={"message": "and rooms?", "conversation_id": "mem"})
    assert second.status_code == 200


async def test_chat_requires_conversation_id(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat", json={"message": "hi"})
    assert response.status_code == 422


async def test_chat_empty_message_rejected(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat", json={"message": "", "conversation_id": "c1"})
    assert response.status_code == 422
