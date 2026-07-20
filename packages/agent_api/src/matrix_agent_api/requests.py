"""Request models sent from a channel/UI to the agent service."""

from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["user", "assistant"]


class ChatMessage(BaseModel):
    """A single turn of prior conversation, held by the client."""

    role: Role
    content: str


class ChatRequest(BaseModel):
    """A chat turn. History is client-held: the service keeps no sessions."""

    message: str = Field(min_length=1, max_length=8_000)
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    """Non-streaming reply to a chat turn."""

    run_id: str
    answer: str
