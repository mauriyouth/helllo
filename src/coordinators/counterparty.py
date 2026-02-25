"""CounterParty Analysis Coordinator.

Builds the CounterParty Analysis Coordinator agent with 3 pipelines:
  - Business Segments (parallel: General Description, Business Segments)
  - Management & Strategy (parallel: Management, Recent Developments & News,
    Strategy incl Investment & Divestments)
  - Shareholder & Market Data (parallel: Ownership Structure, Market Cap / Stock Price)
"""

from __future__ import annotations

from google.adk.agents import LlmAgent

from decision_agentic.src.agent_factory import AgentFactory


def build_counterparty_coordinator(factory: AgentFactory) -> LlmAgent:
    """Build the CounterParty Analysis Coordinator with all its sub-pipelines.

    Args:
        factory: AgentFactory instance with loaded prompts and model config.

    Returns:
        LlmAgent coordinator with counterparty analysis sub-agents.
    """

    # ── Business Segments Pipeline ──────────────────────────
    business_segments_pipeline = factory._mk_parallel_then_merge(
        pipeline_name="BusinessSegmentsPipeline",
        parallel_name="BusinessSegmentsAnalysis",
        merger_name="BusinessSegmentsMerger",
        merger_output_key="business_segments_output",
        merger_prompt_key="biz_segments_merger",
        analyst_specs=[
            ("GeneralDescriptionAgent", "cp_general_description", "general_description_notes"),
            ("BusinessSegmentsAgent", "cp_business_segments", "business_segments_notes"),
        ],
    )

    # ── Management & Strategy Pipeline ──────────────────────
    management_strategy_pipeline = factory._mk_parallel_then_merge(
        pipeline_name="ManagementStrategyPipeline",
        parallel_name="ManagementStrategyAnalysis",
        merger_name="ManagementStrategyMerger",
        merger_output_key="management_strategy_output",
        merger_prompt_key="mgmt_strategy_merger",
        analyst_specs=[
            ("ManagementAnalyst", "cp_management", "management_notes"),
            ("RecentDevelopmentsNewsAnalyst", "cp_recent_developments", "recent_developments_notes"),
            ("StrategyInvestmentDivestmentsAnalyst", "cp_strategy_invest_divest", "strategy_invest_divest_notes"),
        ],
    )

    # ── Shareholder & Market Data Pipeline ──────────────────
    shareholder_market_pipeline = factory._mk_parallel_then_merge(
        pipeline_name="ShareholderMarketPipeline",
        parallel_name="ShareholderMarketAnalysis",
        merger_name="ShareholderMarketMerger",
        merger_output_key="shareholder_market_output",
        merger_prompt_key="shareholder_merger",
        analyst_specs=[
            ("OwnershipStructureAnalyst", "cp_ownership_structure", "ownership_structure_notes"),
            ("MarketCapStockPriceAnalyst", "cp_market_cap_stock", "market_cap_stock_notes"),
        ],
    )

    # ── CounterParty Analysis Coordinator ───────────────────
    coordinator = LlmAgent(
        name="CounterPartyAnalysisCoordinator",
        model=factory.model,
        before_model_callback=factory.before_model_callback,
        instruction=factory.prompts.get(
            "counterparty_coordinator",
            "You are the CounterParty Analysis Coordinator. Delegate work to your "
            "sub-agents to produce comprehensive counterparty analysis covering "
            "business segments, management & strategy, and shareholder & market data.",
        ),
        description=(
            "Coordinates counterparty analysis across business segments, "
            "management & strategy, and shareholder & market data."
        ),
        sub_agents=[
            business_segments_pipeline,
            management_strategy_pipeline,
            shareholder_market_pipeline,
        ],
    )

    return coordinator
