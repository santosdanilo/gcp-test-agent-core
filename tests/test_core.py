"""Offline tests for shared core settings, models, tools, and agent factory."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from gcp_test_agent_core.models import CoreSettings, ServiceStatus
from gcp_test_agent_core.tools import check_service_status, get_utc_time


def test_get_utc_time_returns_iso_utc() -> None:
    value = get_utc_time()
    parsed = datetime.fromisoformat(value)
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() == timezone.utc.utcoffset(None)


@pytest.mark.parametrize("service", ["Vertex-AI", "cloud-run", "agent-engine", "cloud-storage", "litellm"])
def test_check_service_status_known_services(service: str) -> None:
    result = check_service_status(service)
    assert result["service"] == service.lower()
    assert result["status"] == "operational"
    assert "operational" in result["message"]


def test_check_service_status_unknown_service() -> None:
    result = check_service_status("does-not-exist")
    assert result["service"] == "does-not-exist"
    assert result["status"] == "unknown"


def test_check_service_status_is_deterministic() -> None:
    assert check_service_status("cloud-run") == check_service_status("  cloud-run  ")
    assert check_service_status("agent-engine") == check_service_status("  agent-engine  ")


def test_service_status_model_validation() -> None:
    record = ServiceStatus(service="cloud-run", status="operational", message="ok")
    assert record.status == "operational"

    with pytest.raises(ValidationError):
        ServiceStatus(service="cloud-run", status="invalid", message="bad")


def test_core_settings_defaults_and_env_override(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)

    defaults = CoreSettings(_env_file=None)
    assert defaults.google_genai_use_vertexai is True
    assert defaults.google_cloud_location == "global"
    assert defaults.model_name == "gemini-3-flash-preview"

    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    monkeypatch.setenv("MODEL_NAME", "openai/gpt-4o-mini")

    overridden = CoreSettings(_env_file=None)
    assert overridden.google_genai_use_vertexai is False
    assert overridden.google_cloud_location == "us-central1"
    assert overridden.model_name == "openai/gpt-4o-mini"

    with pytest.raises(ValidationError):
        CoreSettings(_env_file=None, model_name="")


def test_create_agent_and_root_agent() -> None:
    pytest.importorskip("google.adk")
    from gcp_test_agent_core import create_agent, root_agent

    assert root_agent.name == "gcp_test_agent_core"
    assert root_agent.model
    assert len(root_agent.tools) == 2

    custom = create_agent(CoreSettings(_env_file=None, model_name="gemini-2.5-flash"))
    assert custom.name == "gcp_test_agent_core"
    assert custom.model == "gemini-2.5-flash"
    assert len(custom.tools) == 2
