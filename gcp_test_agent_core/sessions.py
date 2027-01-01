"""Session service factory for switching between in-memory and Vertex AI backends."""

from __future__ import annotations

from google.adk.sessions import (
    BaseSessionService,
    InMemorySessionService,
    VertexAiSessionService,
)

from gcp_test_agent_core.models.settings import CoreSettings


def create_session_service(settings: CoreSettings | None = None) -> BaseSessionService:
    """Create the configured ADK session service."""
    active = settings or CoreSettings()
    if active.session_backend == "vertex_ai":
        missing = [
            env_name
            for env_name, value in (
                ("GOOGLE_CLOUD_PROJECT", active.google_cloud_project),
                ("AGENT_ENGINE_ID", active.agent_engine_id),
            )
            if not value.strip()
        ]
        if missing:
            raise ValueError(
                "Missing required setting(s) for vertex_ai session backend: "
                f"{', '.join(missing)}"
            )
        return VertexAiSessionService(
            project=active.google_cloud_project.strip(),
            location=active.agent_engine_location.strip(),
            agent_engine_id=active.agent_engine_id.strip(),
        )
    return InMemorySessionService()
