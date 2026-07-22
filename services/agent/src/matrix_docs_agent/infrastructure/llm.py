"""Ollama chat model factory and reachability probe."""

import httpx
from langchain_ollama import ChatOllama

from matrix_docs_agent.config import AgentSettings


def build_chat_model(settings: AgentSettings) -> ChatOllama:
    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.generation_model,
        # Default is granite3.3:2b, the best router quality/latency trade-off
        # (see docs/evaluation.md); docs/model-benchmark.md has the CPU speed context.
        # reasoning=False keeps `think` off for any hybrid model (e.g. qwen3 variants).
        reasoning=False,
        num_predict=settings.generation_num_predict,
        # Empty by default; pins Ollama's CPU thread count on hybrid P/E-core
        # machines that otherwise only schedule onto the performance cores.
        num_thread=settings.generation_num_thread,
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
