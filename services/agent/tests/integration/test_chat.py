"""POST /v1/chat (non-streaming)."""

import httpx

from matrix_agent_api import ChatResponse

from .conftest import ANSWER


async def test_chat_returns_answer(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat", json={"message": "What is Matrix?"})
    assert response.status_code == 200
    body = ChatResponse.model_validate_json(response.text)
    assert body.answer == ANSWER
    assert body.run_id


async def test_chat_accepts_history(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/v1/chat",
        json={
            "message": "and rooms?",
            "history": [
                {"role": "user", "content": "what is a homeserver?"},
                {"role": "assistant", "content": "it stores account data"},
            ],
        },
    )
    assert response.status_code == 200


async def test_chat_empty_message_rejected(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat", json={"message": ""})
    assert response.status_code == 422
