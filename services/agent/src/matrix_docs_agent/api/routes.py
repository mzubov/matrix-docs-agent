"""HTTP routes of the agent service."""

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent

from matrix_agent_api import ChatRequest, ChatResponse, ErrorResponse
from matrix_docs_agent.api.sse import to_sse
from matrix_docs_agent.application.chat_service import ChatService
from matrix_docs_agent.config import AgentSettings
from matrix_docs_agent.infrastructure.llm import check_ollama

router = APIRouter()


def get_settings(request: Request) -> AgentSettings:
    return request.app.state.settings


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service


SettingsDep = Annotated[AgentSettings, Depends(get_settings)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]


@router.get("/health")
async def health(settings: SettingsDep) -> dict[str, str]:
    """Liveness always ok; the Ollama probe is informational, never fatal."""
    ollama_ok = await check_ollama(settings)
    return {"status": "ok", "ollama": "ok" if ollama_ok else "unreachable"}


@router.post(
    "/v1/chat",
    responses={502: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def chat(request: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    # UpstreamLLMError is mapped to a 502 by the app-level exception handler.
    return await service.complete(request)


@router.post("/v1/chat/stream", response_class=EventSourceResponse)
async def chat_stream(
    request: ChatRequest, service: ChatServiceDep
) -> AsyncIterator[ServerSentEvent]:
    # Failures after the first byte arrive as an in-band terminal `error` event.
    async for event in service.stream(request):
        yield to_sse(event)
