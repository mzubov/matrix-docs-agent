"""Application configuration (pydantic-settings)."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    """Bound from environment / `.env`; field names match the shared env vars."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    agent_host: str = "0.0.0.0"
    agent_port: int = 8000
    ollama_base_url: str = "http://localhost:11434"
    generation_model: str = "qwen3:4b-instruct"
    # Cap generated tokens so a runaway answer can't stall the CPU backend.
    generation_num_predict: int = 512
    # SQLite file backing the LangGraph checkpointer (per-conversation memory).
    checkpoint_db_path: str = "data/checkpoints.sqlite"
    log_level: str = "info"
    log_format: Literal["json", "console"] = "json"
