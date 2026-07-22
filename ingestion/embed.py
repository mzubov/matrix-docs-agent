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
EMBEDDING_NUM_THREAD_ENV = "EMBEDDING_NUM_THREAD"

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_EMBEDDING_MODEL = "embeddinggemma"


def build_embeddings(
    base_url: str | None = None,
    model: str | None = None,
    num_thread: int | None = None,
) -> OllamaEmbeddings:
    """Construct an ``OllamaEmbeddings`` client from args, falling back to env/defaults.

    The same model and preprocessing must be used to build the index and to embed
    queries at retrieval time, so both paths call this factory.

    ``num_thread`` pins Ollama's CPU thread count (empty = Ollama's default);
    setting it speeds the corpus embedding build on hybrid P/E-core CPUs where
    Ollama otherwise only uses the performance cores.
    """
    base_url = base_url or os.environ.get(OLLAMA_BASE_URL_ENV, DEFAULT_BASE_URL)
    model = model or os.environ.get(EMBEDDING_MODEL_ENV, DEFAULT_EMBEDDING_MODEL)
    if num_thread is None:
        env_num_thread = os.environ.get(EMBEDDING_NUM_THREAD_ENV)
        if env_num_thread:
            num_thread = int(env_num_thread)
    return OllamaEmbeddings(base_url=base_url, model=model, num_thread=num_thread)
