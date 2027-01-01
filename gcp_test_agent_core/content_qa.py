"""Content QA System workflow agent.

Demonstrates a multi-stage ADK workflow (SequentialAgent -> ParallelAgent ->
LoopAgent with dynamic escalation via BaseAgent) inside the shared core package.
"""

from __future__ import annotations

from enum import StrEnum

from google.adk.agents import BaseAgent, LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.events import Event, EventActions
from google.genai import types

from gcp_test_agent_core.models.settings import CoreSettings


class ContentQAStateKeys(StrEnum):
    """Centralized session state keys shared across Content QA stages."""

    CONTENT = "content"
    FACT_CHECK_ACADEMIC = "fact_check_academic"
    FACT_CHECK_NEWS = "fact_check_news"
    FACT_CHECK_OFFICIAL = "fact_check_official"
    QUALITY_SCORE = "quality_score"


class QualityGateAgent(BaseAgent):
    """Escalates loop termination if the quality threshold (>= 8) is met."""

    async def _run_async_impl(self, ctx):
        quality_score_text = ctx.session.state.get(ContentQAStateKeys.QUALITY_SCORE, "0")

        try:
            quality_score = float(quality_score_text)
        except (TypeError, ValueError):
            quality_score = 0.0

        if quality_score >= 8:
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=f"✓ Quality threshold met: {quality_score}/10")],
                ),
                actions=EventActions(escalate=True),
            )
        else:
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            text=(
                                f"Quality below threshold: {quality_score}/10. "
                                "Continue refinement."
                            )
                        )
                    ],
                ),
            )


def create_intake_agent(settings: CoreSettings | None = None) -> LlmAgent:
    """Build the intake stage that structures submitted content."""
    return LlmAgent(
        model=(settings or CoreSettings()).model_name,
        name="intake",
        output_key=ContentQAStateKeys.CONTENT,
        instruction="""
        You are an intake specialist for content quality assurance.

        Extract and structure the content provided by the user.
        Store the extracted content in state for downstream processing.
        """,
    )

def create_academic_fact_checker(settings: CoreSettings | None = None) -> LlmAgent:
    """Build the academic sources fact-checking stage."""
    return LlmAgent(
        model=(settings or CoreSettings()).model_name,
        name="fact_checker_academic",
        output_key=ContentQAStateKeys.FACT_CHECK_ACADEMIC,
        instruction=f"""
        Verify facts in content: {{{ContentQAStateKeys.CONTENT}}}

        Focus on ACADEMIC SOURCES:
        - Research papers
        - Academic journals
        - University studies

        Rate accuracy 0-10.
        """,
    )

def create_news_fact_checker(settings: CoreSettings | None = None) -> LlmAgent:
    """Build the news sources fact-checking stage."""
    return LlmAgent(
        model=(settings or CoreSettings()).model_name,
        name="fact_checker_news",
        output_key=ContentQAStateKeys.FACT_CHECK_NEWS,
        instruction=f"""
        Verify facts in content: {{{ContentQAStateKeys.CONTENT}}}

        Focus on NEWS SOURCES:
        - Major news outlets
        - Investigative journalism
        - Current events

        Rate accuracy 0-10.
        """,
    )

def create_official_fact_checker(settings: CoreSettings | None = None) -> LlmAgent:
    """Build the government and official sources fact-checking stage."""
    return LlmAgent(
        model=(settings or CoreSettings()).model_name,
        name="fact_checker_official",
        output_key=ContentQAStateKeys.FACT_CHECK_OFFICIAL,
        instruction=f"""
        Verify facts in content: {{{ContentQAStateKeys.CONTENT}}}

        Focus on OFFICIAL SOURCES:
        - Government data
        - Official statistics
        - Policy documents

        Rate accuracy 0-10.
        """,
    )

def create_fact_check_workflow(settings: CoreSettings | None = None) -> ParallelAgent:
    """Build the parallel fact-checking stage."""
    return ParallelAgent(
        name="fact_check_parallel",
        sub_agents=[
            create_academic_fact_checker(settings),
            create_news_fact_checker(settings),
            create_official_fact_checker(settings),
        ],
    )


def create_quality_checker(settings: CoreSettings | None = None) -> LlmAgent:
    """Build the quality scoring stage."""
    return LlmAgent(
        model=(settings or CoreSettings()).model_name,
        name="quality_checker",
        output_key=ContentQAStateKeys.QUALITY_SCORE,
        instruction=f"""
        Assess overall content quality based on fact-checking results:
        - Academic sources: {{{ContentQAStateKeys.FACT_CHECK_ACADEMIC}}}
        - News sources: {{{ContentQAStateKeys.FACT_CHECK_NEWS}}}
        - Official sources: {{{ContentQAStateKeys.FACT_CHECK_OFFICIAL}}}

        Calculate OVERALL QUALITY SCORE (0-10).
        If score >= 8, content meets quality standards.
        If score < 8, content needs refinement.

        Return only the numeric score.
        """,
    )

def create_quality_gate() -> QualityGateAgent:
    """Build the stage that exits the refinement loop at score 8 or higher."""
    return QualityGateAgent(name="quality_gate")


def create_content_refiner(settings: CoreSettings | None = None) -> LlmAgent:
    """Build the content refinement stage."""
    return LlmAgent(
        model=(settings or CoreSettings()).model_name,
        name="content_refiner",
        output_key=ContentQAStateKeys.CONTENT,
        instruction=f"""
        Refine content based on fact-checking feedback:
        - Academic: {{{ContentQAStateKeys.FACT_CHECK_ACADEMIC}}}
        - News: {{{ContentQAStateKeys.FACT_CHECK_NEWS}}}
        - Official: {{{ContentQAStateKeys.FACT_CHECK_OFFICIAL}}}

        Improve accuracy, clarity, and source citations.
        Return refined content.
        """,
    )

def create_quality_loop(settings: CoreSettings | None = None) -> LoopAgent:
    """Build the scoring, gate, and refinement loop."""
    return LoopAgent(
        name="quality_loop",
        sub_agents=[
            create_quality_checker(settings),
            create_quality_gate(),
            create_content_refiner(settings),
        ],
        max_iterations=5,
    )


def create_content_qa_agent(settings: CoreSettings | None = None) -> SequentialAgent:
    """Compose the independently constructible Content QA stages."""
    return SequentialAgent(
        name="content_qa_system",
        sub_agents=[
            create_intake_agent(settings),
            create_fact_check_workflow(settings),
            create_quality_loop(settings),
        ],
    )


content_qa_agent = create_content_qa_agent()
