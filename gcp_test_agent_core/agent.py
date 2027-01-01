"""Shared root agent factory and default instance.

Model selection
---------------
``MODEL_NAME`` selects the model at runtime (default: ``gemini-3-flash-preview``).
ADK's model registry resolves the string:

* Gemini / Vertex AI IDs (e.g. ``gemini-3-flash-preview``) work out of the box.
* LiteLLM portability: any ``provider/model`` (or ``litellm:<model>``) name
  is routed through ADK's ``LiteLlm`` adapter when the optional ``litellm``
  package is installed (``pip install litellm``), e.g.::

      MODEL_NAME=litellm:gpt-4o-mini
      MODEL_NAME=openai/gpt-4o-mini
"""

from __future__ import annotations

from google.adk.agents import Agent

from gcp_test_agent_core.models.settings import CoreSettings
from gcp_test_agent_core.tools import check_service_status, get_utc_time


def create_agent(settings: CoreSettings | None = None) -> Agent:
    """Create the shared ADK root agent using the provided or default settings."""
    active = settings or CoreSettings()
    return Agent(
        name="gcp_test_agent_core",
        model=active.model_name,
        description=(
            "A minimal shared test agent for verifying local development, "
            "Google Cloud Run, and Vertex AI Agent Engine deployments."
        ),
        instruction=(
            "You are a friendly test agent. Use the available tools to answer "
            "questions about the current UTC time and service status. Keep "
            "answers short and factual."
        ),
        tools=[get_utc_time, check_service_status],
    )


root_agent = create_agent()
