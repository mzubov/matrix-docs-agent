"""UISettings binds the shared env vars with sane defaults."""

import pytest

from matrix_docs_ui.config import UISettings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("AGENT_API_URL", "LOG_LEVEL", "LOG_FORMAT"):
        monkeypatch.delenv(var, raising=False)


def _settings() -> UISettings:
    # _env_file=None keeps the developer's local .env out of the test.
    return UISettings(_env_file=None)  # pyright: ignore[reportCallIssue]


def test_defaults() -> None:
    settings = _settings()
    assert settings.agent_api_url == "http://localhost:8000"
    assert settings.log_level == "info"
    assert settings.log_format == "json"


def test_env_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_API_URL", "http://agent:8000")
    monkeypatch.setenv("LOG_FORMAT", "console")
    settings = _settings()
    assert settings.agent_api_url == "http://agent:8000"
    assert settings.log_format == "console"


def test_unrelated_env_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "embeddinggemma")
    monkeypatch.setenv("CHROMA_PERSIST_DIR", "./data/index")
    settings = _settings()
    assert not hasattr(settings, "embedding_model")
