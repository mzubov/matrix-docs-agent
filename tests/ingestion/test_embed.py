"""Tests for the Ollama embeddings factory (construction only, no network)."""

from __future__ import annotations

import pytest

from ingestion.embed import (
    DEFAULT_BASE_URL,
    DEFAULT_EMBEDDING_MODEL,
    build_embeddings,
)


def test_explicit_args_win() -> None:
    emb = build_embeddings(base_url="http://ollama:11434", model="nomic-embed-text")
    assert emb.base_url == "http://ollama:11434"
    assert emb.model == "nomic-embed-text"


def test_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://host:9999")
    monkeypatch.setenv("EMBEDDING_MODEL", "custom-embed")
    emb = build_embeddings()
    assert emb.base_url == "http://host:9999"
    assert emb.model == "custom-embed"


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    emb = build_embeddings()
    assert emb.base_url == DEFAULT_BASE_URL
    assert emb.model == DEFAULT_EMBEDDING_MODEL
