"""Request models sent from a channel/UI to the agent service."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """A chat turn. History is server-held, keyed by `conversation_id`.

    The channel/UI sends only the new message plus the conversation it belongs
    to; the service reloads prior turns from its checkpoint and appends this one.
    """

    message: str = Field(min_length=1, max_length=8_000)
    conversation_id: str = Field(min_length=1)


class ChatResponse(BaseModel):
    """Non-streaming reply to a chat turn."""

    run_id: str
    answer: str
