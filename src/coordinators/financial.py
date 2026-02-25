"""Financial Analysis Coordinator.

Builds the Financial Analysis Coordinator agent with 5 pipelines:
  - Profitability (parallel: Gross Margin, EBITDA/EBIT, Net Interest, Net Profit/Loss)
  - Cashflow (parallel: Operations CF, Investment CF, Financing CF)
  - Balance Sheet (parallel: Asset Liabilities, Funding Liquidity, Off-Balance Sheet)
  - Performance (parallel: Revenues, Segments)
  - Outlook & Forecasts (single agent)
"""

from __future__ import annotations

from google.adk.agents import LlmAgent, SequentialAgent

from decision_agentic.src.agent_factory import AgentFactory


def build_financial_coordinator(factory: AgentFactory) -> LlmAgent:
    """Build the Financial Analysis Coordinator with all its sub-pipelines.

    Args:
        factory: AgentFactory instance with loaded prompts and model config.

    Returns:
        LlmAgent coordinator with all financial analysis pipelines as sub_agents.
    """

    # ── Profitability Pipeline ──────────────────────────────
    profitability_pipeline = factory._mk_parallel_then_merge(
        pipeline_name="ProfitabilityPipeline",
        parallel_name="ProfitabilityAnalysis",
        merger_name="ProfitabilityMerger",
        merger_output_key="profitability_output",
        merger_prompt_key="prof_merger",
        analyst_specs=[
            ("GrossMarginAnalyst", "prof_gross_margin", "gross_margin_notes"),
            ("EbitdaEbitAnalyst", "prof_ebitda_ebit", "ebitda_ebit_notes"),
            ("NetInterestAnalyst", "prof_net_interest", "net_interest_notes"),
            ("NetProfitLossAnalyst", "prof_net_profit_loss", "net_profit_loss_notes"),
        ],
    )

    # ── Cashflow Pipeline ───────────────────────────────────
    cashflow_pipeline = factory._mk_parallel_then_merge(
        pipeline_name="CashflowPipeline",
        parallel_name="CashflowAnalysis",
        merger_name="CashflowMerger",
        merger_output_key="cashflow_output",
        merger_prompt_key="cf_merger",
        analyst_specs=[
            ("OperationsCashflowAnalyst", "cf_operations", "operations_cashflow_notes"),
            ("InvestmentCashflowAnalyst", "cf_investment", "investment_cashflow_notes"),
            ("FinancingCashflowAnalyst", "cf_financing", "financing_cashflow_notes"),
        ],
    )

    # ── Balance Sheet Pipeline ──────────────────────────────
    balance_sheet_pipeline = factory._mk_parallel_then_merge(
        pipeline_name="BalanceSheetPipeline",
        parallel_name="BalanceSheetAnalysis",
        merger_name="BalanceSheetMerger",
        merger_output_key="balance_sheet_output",
        merger_prompt_key="bs_merger",
        analyst_specs=[
            ("AssetLiabilitiesAnalyst", "bs_asset_liabilities", "asset_liabilities_notes"),
            ("FundingLiquidityAnalyst", "bs_funding_liquidity", "funding_liquidity_notes"),
            ("OffBalanceSheetAnalyst", "bs_off_balance_sheet", "off_balance_sheet_notes"),
        ],
    )

    # ── Performance Pipeline ────────────────────────────────
    performance_pipeline = factory._mk_parallel_then_merge(
        pipeline_name="PerformancePipeline",
        parallel_name="PerformanceAnalysis",
        merger_name="PerformanceMerger",
        merger_output_key="performance_output",
        merger_prompt_key="perf_merger",
        analyst_specs=[
            ("RevenuesAnalyst", "perf_revenues", "revenues_notes"),
            ("SegmentsAnalyst", "perf_segments", "segments_notes"),
        ],
    )

    # ── Outlook & Forecasts (single agent) ──────────────────
    outlook_agent = factory._mk_single_agent_pipeline(
        name="OutlookForecastsAgent",
        prompt_key="outlook_forecasts",
        output_key="outlook_forecasts_output",
        description="Analyzes outlook and forecasts for the entity.",
    )

    # ── Financial Analysis Coordinator ──────────────────────
    coordinator = LlmAgent(
        name="FinancialAnalysisCoordinator",
        model=factory.model,
        before_model_callback=factory.before_model_callback,
        instruction=factory.prompts.get(
            "financial_coordinator",
            "You are the Financial Analysis Coordinator. Delegate work to your "
            "sub-agents to produce comprehensive financial analysis covering "
            "profitability, cashflow, balance sheet, performance, and outlook.",
        ),
        description=(
            "Coordinates financial analysis across profitability, cashflow, "
            "balance sheet, performance, and outlook & forecasts."
        ),
        sub_agents=[
            profitability_pipeline,
            cashflow_pipeline,
            balance_sheet_pipeline,
            performance_pipeline,
            outlook_agent,
        ],
    )

    return coordinator
