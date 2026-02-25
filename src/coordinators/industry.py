"""Industry Analysis Coordinator.

Builds the Industry Analysis Coordinator agent with 3 sub-agents/pipelines:
  - Industry & Market Position (parallel: Industry Overview, Industry Characteristics & Trends)
  - ESG Assessment (single agent)
  - Peer Analysis Analyst (single agent)
"""

from __future__ import annotations

from google.adk.agents import LlmAgent

from decision_agentic.src.agent_factory import AgentFactory


def build_industry_coordinator(factory: AgentFactory) -> LlmAgent:
    """Build the Industry Analysis Coordinator with all its sub-pipelines.

    Args:
        factory: AgentFactory instance with loaded prompts and model config.

    Returns:
        LlmAgent coordinator with industry analysis sub-agents.
    """

    # ── Industry & Market Position Pipeline ─────────────────
    industry_market_pipeline = factory._mk_parallel_then_merge(
        pipeline_name="IndustryMarketPositionPipeline",
        parallel_name="IndustryMarketAnalysis",
        merger_name="IndustryMarketMerger",
        merger_output_key="industry_market_output",
        merger_prompt_key="ind_market_merger",
        analyst_specs=[
            ("IndustryOverviewAnalyst", "ind_overview", "industry_overview_notes"),
            ("IndustryCharacteristicsTrendsAnalyst", "ind_characteristics_trends", "industry_characteristics_trends_notes"),
        ],
    )

    # ── ESG Assessment (single agent) ───────────────────────
    esg_agent = factory._mk_single_agent_pipeline(
        name="ESGAssessmentAgent",
        prompt_key="esg_assessment",
        output_key="esg_assessment_output",
        description="Performs ESG (Environmental, Social, Governance) assessment analysis.",
    )

    # ── Peer Analysis (single agent) ────────────────────────
    peer_analysis_agent = factory._mk_single_agent_pipeline(
        name="PeerAnalysisAnalyst",
        prompt_key="peer_analysis",
        output_key="peer_analysis_output",
        description="Conducts peer comparison and competitive analysis.",
    )

    # ── Industry Analysis Coordinator ───────────────────────
    coordinator = LlmAgent(
        name="IndustryAnalysisCoordinator",
        model=factory.model,
        before_model_callback=factory.before_model_callback,
        instruction=factory.prompts.get(
            "industry_coordinator",
            "You are the Industry Analysis Coordinator. Delegate work to your "
            "sub-agents to produce comprehensive industry analysis covering "
            "market position, ESG assessment, and peer analysis.",
        ),
        description=(
            "Coordinates industry analysis across market position, "
            "ESG assessment, and peer comparison."
        ),
        sub_agents=[
            industry_market_pipeline,
            esg_agent,
            peer_analysis_agent,
        ],
    )

    return coordinator
