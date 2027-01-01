"""Shared core settings loaded from environment variables and ``.env``."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

SessionBackend = Literal["in_memory", "vertex_ai"]


class CoreSettings(BaseSettings):
    """Base runtime settings shared across agent deployment targets."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_genai_use_vertexai: bool = True
    google_cloud_location: str = "global"
    model_name: str = Field(default="gemini-3-flash-preview", min_length=1)
    session_backend: SessionBackend = "in_memory"
    google_cloud_project: str = ""
    agent_engine_location: str = "us-central1"
    agent_engine_id: str = ""
