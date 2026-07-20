"""Embeddings factory — Ollama-served embedding model.

Per the no-paid-APIs constraint, embeddings are produced by a model pulled into a
local Ollama container and called over HTTP through ``langchain-ollama``. This keeps
heavy local inference libraries (torch, sentence-transformers) out of the project's
dependencies entirely — the same client is reused build-time (indexing) and, later,
query-time in the agent.
"""

from __future__ import annotations

import os

from langchain_ollama import OllamaEmbeddings

#: Environment variables shared with the agent service and compose.
OLLAMA_BASE_URL_ENV = "OLLAMA_BASE_URL"
EMBEDDING_MODEL_ENV = "EMBEDDING_MODEL"

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_EMBEDDING_MODEL = "embeddinggemma"


def build_embeddings(base_url: str | None = None, model: str | None = None) -> OllamaEmbeddings:
    """Construct an ``OllamaEmbeddings`` client from args, falling back to env/defaults.

    The same model and preprocessing must be used to build the index and to embed
    queries at retrieval time, so both paths call this factory.
    """
    base_url = base_url or os.environ.get(OLLAMA_BASE_URL_ENV, DEFAULT_BASE_URL)
    model = model or os.environ.get(EMBEDDING_MODEL_ENV, DEFAULT_EMBEDDING_MODEL)
    return OllamaEmbeddings(base_url=base_url, model=model)
