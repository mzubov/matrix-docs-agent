"""Chat model factory and the Ollama health probe."""

import httpx
import pytest

from matrix_docs_agent.config import AgentSettings
from matrix_docs_agent.infrastructure.llm import build_chat_model, check_ollama


def _settings(**overrides: object) -> AgentSettings:
    return AgentSettings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_build_chat_model_binds_settings() -> None:
    settings = _settings(
        ollama_base_url="http://ollama:11434",
        generation_model="qwen3:8b",
        generation_num_predict=256,
        generation_num_thread=10,
    )
    model = build_chat_model(settings)
    assert model.base_url == "http://ollama:11434"
    assert model.model == "qwen3:8b"
    assert model.reasoning is False
    assert model.num_predict == 256
    assert model.num_thread == 10


def test_build_chat_model_num_thread_defaults_to_none() -> None:
    # Empty by default: no thread pin, Ollama auto-detects cores.
    model = build_chat_model(_settings())
    assert model.num_thread is None


async def test_check_ollama_success(monkeypatch: pytest.MonkeyPatch) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"version": "0.9.0"}))
    real_client = httpx.AsyncClient

    def fake_client(**kwargs: object) -> httpx.AsyncClient:
        return real_client(transport=transport)

    monkeypatch.setattr(httpx, "AsyncClient", fake_client)
    assert await check_ollama(_settings()) is True


async def test_check_ollama_unreachable() -> None:
    # Nothing listens on this port; the probe must swallow the error.
    assert await check_ollama(_settings(ollama_base_url="http://127.0.0.1:59999")) is False
