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


def test_create_content_qa_agent_structure() -> None:
    pytest.importorskip("google.adk")
    from gcp_test_agent_core import (
        ContentQAStateKeys,
        content_qa_agent,
        create_academic_fact_checker,
        create_content_qa_agent,
        create_content_refiner,
        create_fact_check_workflow,
        create_intake_agent,
        create_news_fact_checker,
        create_official_fact_checker,
        create_quality_checker,
        create_quality_gate,
        create_quality_loop,
    )

    assert content_qa_agent.name == "content_qa_system"
    assert [a.name for a in content_qa_agent.sub_agents] == [
        "intake",
        "fact_check_parallel",
        "quality_loop",
    ]

    parallel = content_qa_agent.sub_agents[1]
    assert [a.name for a in parallel.sub_agents] == [
        "fact_checker_academic",
        "fact_checker_news",
        "fact_checker_official",
    ]

    loop = content_qa_agent.sub_agents[2]
    assert loop.max_iterations == 5
    assert [a.name for a in loop.sub_agents] == [
        "quality_checker",
        "quality_gate",
        "content_refiner",
    ]

    custom_qa = create_content_qa_agent(CoreSettings(_env_file=None, model_name="gemini-2.5-flash"))
    assert custom_qa.sub_agents[0].model == "gemini-2.5-flash"

    custom_settings = CoreSettings(_env_file=None, model_name="gemini-2.5-flash")
    assert create_intake_agent(custom_settings).model == "gemini-2.5-flash"
    assert create_intake_agent(custom_settings).output_key == ContentQAStateKeys.CONTENT
    assert create_academic_fact_checker(custom_settings).output_key == ContentQAStateKeys.FACT_CHECK_ACADEMIC
    assert create_news_fact_checker(custom_settings).output_key == ContentQAStateKeys.FACT_CHECK_NEWS
    assert create_official_fact_checker(custom_settings).output_key == ContentQAStateKeys.FACT_CHECK_OFFICIAL
    assert len(create_fact_check_workflow(custom_settings).sub_agents) == 3
    assert create_quality_checker(custom_settings).output_key == ContentQAStateKeys.QUALITY_SCORE
    assert create_quality_gate().name == "quality_gate"
    assert create_content_refiner(custom_settings).output_key == ContentQAStateKeys.CONTENT
    assert len(create_quality_loop(custom_settings).sub_agents) == 3


def test_quality_gate_agent_escalation() -> None:
    pytest.importorskip("google.adk")
    import asyncio
    from types import SimpleNamespace
    from gcp_test_agent_core import QualityGateAgent

    gate = QualityGateAgent(name="quality_gate")

    async def run_gate(score_value: str):
        ctx = SimpleNamespace(
            invocation_id="test-invocation",
            session=SimpleNamespace(state={"quality_score": score_value}),
        )
        return [event async for event in gate._run_async_impl(ctx)]

    high_events = asyncio.run(run_gate("8.5"))
    assert len(high_events) == 1
    assert high_events[0].actions.escalate is True
    assert "8.5/10" in high_events[0].content.parts[0].text

    low_events = asyncio.run(run_gate("6"))
    assert len(low_events) == 1
    assert not low_events[0].actions.escalate
    assert "6.0/10" in low_events[0].content.parts[0].text

    bad_events = asyncio.run(run_gate("not-a-number"))
    assert len(bad_events) == 1
    assert not bad_events[0].actions.escalate


def test_create_session_service_backends() -> None:
    pytest.importorskip("google.adk")
    from google.adk.sessions import InMemorySessionService, VertexAiSessionService

    from gcp_test_agent_core import create_session_service

    in_mem = create_session_service(CoreSettings(_env_file=None))
    assert isinstance(in_mem, InMemorySessionService)

    with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT, AGENT_ENGINE_ID"):
        create_session_service(CoreSettings(_env_file=None, session_backend="vertex_ai"))

    vertex = create_session_service(
        CoreSettings(
            _env_file=None,
            session_backend="vertex_ai",
            google_cloud_project="my-project",
            agent_engine_location="us-central1",
            agent_engine_id="12345",
        )
    )
    assert isinstance(vertex, VertexAiSessionService)
