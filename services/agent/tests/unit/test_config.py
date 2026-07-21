"""AgentSettings binds the shared env vars with sane defaults."""

import pytest

from matrix_docs_agent.config import AgentSettings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "AGENT_HOST",
        "AGENT_PORT",
        "OLLAMA_BASE_URL",
        "GENERATION_MODEL",
        "LOG_LEVEL",
        "LOG_FORMAT",
    ):
        monkeypatch.delenv(var, raising=False)


def _settings() -> AgentSettings:
    # _env_file=None keeps the developer's local .env out of the test.
    return AgentSettings(_env_file=None)  # pyright: ignore[reportCallIssue]


def test_defaults() -> None:
    settings = _settings()
    assert settings.agent_port == 8000
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.generation_model == "qwen3:4b-instruct"
    assert settings.generation_num_predict == 512
    assert settings.log_format == "json"


def test_env_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_PORT", "9000")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434")
    monkeypatch.setenv("GENERATION_MODEL", "qwen3:8b")
    monkeypatch.setenv("LOG_FORMAT", "console")
    settings = _settings()
    assert settings.agent_port == 9000
    assert settings.ollama_base_url == "http://ollama:11434"
    assert settings.generation_model == "qwen3:8b"
    assert settings.log_format == "console"


def test_unrelated_env_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "embeddinggemma")
    monkeypatch.setenv("CHROMA_PERSIST_DIR", "./data/index")
    settings = _settings()
    assert not hasattr(settings, "embedding_model")
