"""Agent event -> SSE wire encoding."""

from fastapi.sse import ServerSentEvent

from matrix_agent_api import AgentEvent


def to_sse(event: AgentEvent) -> ServerSentEvent:
    """`event:` carries the discriminator; `data:` the full event JSON.

    `raw_data` keeps the exact pydantic serialization (plain `data=` would
    re-encode through FastAPI's JSON encoder).
    """
    return ServerSentEvent(event=event.type, raw_data=event.model_dump_json())
