"""HTTP client for talking to the agent service."""

from collections.abc import AsyncIterator
from types import TracebackType
from typing import Self

import httpx

from matrix_agent_api.errors import ErrorInfo, ErrorResponse
from matrix_agent_api.events import AGENT_EVENT_ADAPTER, AgentEvent
from matrix_agent_api.requests import ChatRequest, ChatResponse


class AgentAPIError(Exception):
    """Non-2xx response from the agent service."""

    def __init__(self, status_code: int, error: ErrorInfo) -> None:
        super().__init__(f"{status_code}: {error.code}: {error.message}")
        self.status_code = status_code
        self.error = error


async def iter_sse_events(lines: AsyncIterator[str]) -> AsyncIterator[AgentEvent]:
    """Parse an SSE line stream into agent events.

    Only `data:` fields are consumed — the event JSON embeds its own `type`
    discriminator, so `event:`/`id:`/`retry:` fields and comment lines are
    skipped. An event is dispatched on each blank line, per the SSE spec.
    """
    data_lines: list[str] = []
    async for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data_lines:
                yield AGENT_EVENT_ADAPTER.validate_json("\n".join(data_lines))
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if field == "data":
            data_lines.append(value.removeprefix(" "))
    if data_lines:
        yield AGENT_EVENT_ADAPTER.validate_json("\n".join(data_lines))


def _raise_for_error(status_code: int, body: str) -> None:
    try:
        error = ErrorResponse.model_validate_json(body).error
    except ValueError:
        error = ErrorInfo(code="internal_error", message=f"unexpected response: HTTP {status_code}")
    raise AgentAPIError(status_code, error)


class AgentClient:
    """Async client for the agent service HTTP API."""

    def __init__(
        self,
        base_url: str,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._client = client or httpx.AsyncClient(base_url=base_url, timeout=timeout)

    async def health(self) -> dict[str, str]:
        response = await self._client.get("/health")
        if response.is_error:
            _raise_for_error(response.status_code, response.text)
        return response.json()

    async def chat(self, request: ChatRequest) -> ChatResponse:
        response = await self._client.post("/v1/chat", json=request.model_dump())
        if response.is_error:
            _raise_for_error(response.status_code, response.text)
        return ChatResponse.model_validate_json(response.text)

    async def stream(self, request: ChatRequest) -> AsyncIterator[AgentEvent]:
        async with self._client.stream(
            "POST", "/v1/chat/stream", json=request.model_dump()
        ) as response:
            if response.is_error:
                await response.aread()
                _raise_for_error(response.status_code, response.text)
            async for event in iter_sse_events(response.aiter_lines()):
                yield event

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()
