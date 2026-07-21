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
        "EMBEDDING_MODEL",
        "CHROMA_PERSIST_DIR",
        "CHROMA_COLLECTION",
        "RETRIEVAL_TOP_K",
        "RETRIEVAL_RELEVANCE_THRESHOLD",
        "RAG_MAX_ATTEMPTS",
    ):
        monkeypatch.delenv(var, raising=False)


def _settings() -> AgentSettings:
    # _env_file=None keeps the developer's local .env out of the test.
    return AgentSettings(_env_file=None)  # pyright: ignore[reportCallIssue]


def test_defaults() -> None:
    settings = _settings()
    assert settings.agent_port == 8000
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.generation_model == "granite3.1-moe:1b"
    assert settings.generation_num_predict == 512
    assert settings.log_format == "json"
    # Query-side RAG defaults, sharing the ingestion env-var names.
    assert settings.embedding_model == "embeddinggemma"
    assert settings.chroma_persist_dir == "data/index"
    assert settings.chroma_collection == "matrix-spec"
    assert settings.retrieval_top_k == 5
    assert settings.retrieval_relevance_threshold == 0.3
    assert settings.rag_max_attempts == 2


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


def test_rag_env_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setenv("CHROMA_PERSIST_DIR", "/data/idx")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "8")
    monkeypatch.setenv("RETRIEVAL_RELEVANCE_THRESHOLD", "0.55")
    settings = _settings()
    assert settings.embedding_model == "nomic-embed-text"
    assert settings.chroma_persist_dir == "/data/idx"
    assert settings.retrieval_top_k == 8
    assert settings.retrieval_relevance_threshold == 0.55


def test_unrelated_env_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOTALLY_UNRELATED_VAR", "x")
    settings = _settings()
    assert not hasattr(settings, "totally_unrelated_var")
