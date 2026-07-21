"""UI configuration (pydantic-settings)."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class UISettings(BaseSettings):
    """Bound from environment / `.env`; field names match the shared env vars.

    `extra="ignore"` matters: the shared `.env` also carries the agent's
    ingestion/ollama variables, which the UI must tolerate rather than reject.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    agent_api_url: str = "http://localhost:8000"
    log_level: str = "info"
    log_format: Literal["json", "console"] = "json"
