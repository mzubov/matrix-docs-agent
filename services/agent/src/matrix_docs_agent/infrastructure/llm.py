"""Ollama chat model factory and reachability probe."""

import httpx
from langchain_ollama import ChatOllama

from matrix_docs_agent.config import AgentSettings


def build_chat_model(settings: AgentSettings) -> ChatOllama:
    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.generation_model,
        # qwen3: with reasoning disabled the model narrates its chain of thought
        # inside the answer itself (verified live). With reasoning=True Ollama
        # routes thinking to additional_kwargs.reasoning_content, which we never
        # emit, so the visible stream stays clean.
        reasoning=True,
        temperature=0.1,
    )


async def check_ollama(settings: AgentSettings) -> bool:
    """Best-effort probe used by /health; never raises."""
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            response = await client.get(f"{settings.ollama_base_url}/api/version")
        return response.is_success
    except httpx.HTTPError:
        return False
