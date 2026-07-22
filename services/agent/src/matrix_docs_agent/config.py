"""Application configuration (pydantic-settings)."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    """Bound from environment / `.env`; field names match the shared env vars."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    agent_host: str = "0.0.0.0"
    agent_port: int = 8000
    ollama_base_url: str = "http://localhost:11434"
    generation_model: str = "granite3.3:2b"
    # Cap generated tokens so a runaway answer can't stall the CPU backend.
    generation_num_predict: int = 512
    # Ollama thread count for generation. Empty = Ollama's default (auto-detected
    # cores). Set to the physical core count on hybrid P/E-core CPUs where Ollama
    # otherwise only uses the performance cores.
    generation_num_thread: int | None = None
    # SQLite file backing the LangGraph checkpointer (per-conversation memory).
    checkpoint_db_path: str = "data/checkpoints.sqlite"
    log_level: str = "info"
    log_format: Literal["json", "console"] = "json"

    # --- Retrieval / RAG subsystem (query-side; the index is built by `ingestion`) ---
    embedding_model: str = "embeddinggemma"
    # Ollama thread count for embeddings; same rationale as generation_num_thread.
    # Empty = Ollama's default (auto-detected cores).
    embedding_num_thread: int | None = None
    chroma_persist_dir: str = "data/index"
    chroma_collection: str = "matrix-spec"
    # Candidates fetched per retrieval attempt.
    retrieval_top_k: int = 5
    # Relevance a hit must clear to count as evidence. Calibrated for the
    # embeddinggemma index: in-scope spec passages score ~0.35-0.65, adjacent but
    # uncovered topics (e.g. Synapse config) ~0.1-0.16, and out-of-scope queries
    # go negative — so 0.3 cleanly separates covered from not-covered.
    retrieval_relevance_threshold: float = 0.3
    # A weak/missing subtask gets at most this many total retrieval attempts
    # (initial + corrective broadening).
    rag_max_attempts: int = 2
