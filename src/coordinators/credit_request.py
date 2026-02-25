"""Credit Request Agent Coordinator.

Builds the Credit Request Coordinator agent with 3 pipelines:
  - Request Purpose (parallel: Requests Submitted to Credit Committee, Recommendation)
  - Relationship Strategy (parallel: Status & History, Revenue-profitability/RWA, Track Record)
  - Key Risks & Mitigants (parallel: Key Risks Analyst, Key Mitigants Analyst)
"""

from __future__ import annotations

from google.adk.agents import LlmAgent

from decision_agentic.src.agent_factory import AgentFactory


def build_credit_request_coordinator(factory: AgentFactory) -> LlmAgent:
    """Build the Credit Request Agent Coordinator with all its sub-pipelines.

    Args:
        factory: AgentFactory instance with loaded prompts and model config.

    Returns:
        LlmAgent coordinator with credit request analysis sub-agents.
    """

    # ── Request Purpose Pipeline ────────────────────────────
    request_purpose_pipeline = factory._mk_parallel_then_merge(
        pipeline_name="RequestPurposePipeline",
        parallel_name="RequestPurposeAnalysis",
        merger_name="RequestPurposeMerger",
        merger_output_key="request_purpose_output",
        merger_prompt_key="req_purpose_merger",
        analyst_specs=[
            ("RequestsSubmittedAnalyst", "req_submitted", "requests_submitted_notes"),
            ("RecommendationAnalyst", "req_recommendation", "recommendation_notes"),
        ],
    )

    # ── Relationship Strategy Pipeline ──────────────────────
    relationship_pipeline = factory._mk_parallel_then_merge(
        pipeline_name="RelationshipStrategyPipeline",
        parallel_name="RelationshipAnalysis",
        merger_name="RelationshipMerger",
        merger_output_key="relationship_output",
        merger_prompt_key="rel_merger",
        analyst_specs=[
            ("RelationshipStatusHistoryAnalyst", "rel_status_history", "relationship_status_history_notes"),
            ("RevenueProfitabilityRWAAnalyst", "rel_revenue_profitability", "revenue_profitability_rwa_notes"),
            ("TrackRecordAnalyst", "rel_track_record", "track_record_notes"),
        ],
    )

    # ── Key Risks & Mitigants Pipeline ──────────────────────
    key_risks_pipeline = factory._mk_parallel_then_merge(
        pipeline_name="KeyRisksMitigantsPipeline",
        parallel_name="KeyRisksAnalysis",
        merger_name="KeyRisksMerger",
        merger_output_key="key_risks_output",
        merger_prompt_key="risks_merger",
        analyst_specs=[
            ("KeyRisksAnalyst", "risks_key_risks", "key_risks_notes"),
            ("KeyMitigantsAnalyst", "risks_key_mitigants", "key_mitigants_notes"),
        ],
    )

    # ── Credit Request Coordinator ──────────────────────────
    coordinator = LlmAgent(
        name="CreditRequestCoordinator",
        model=factory.model,
        before_model_callback=factory.before_model_callback,
        instruction=factory.prompts.get(
            "credit_request_coordinator",
            "You are the Credit Request Agent Coordinator. Delegate work to your "
            "sub-agents to produce comprehensive credit request analysis covering "
            "request purpose, relationship strategy, and key risks & mitigants.",
        ),
        description=(
            "Coordinates credit request analysis across request purpose, "
            "relationship strategy, and key risks & mitigants."
        ),
        sub_agents=[
            request_purpose_pipeline,
            relationship_pipeline,
            key_risks_pipeline,
        ],
    )

    return coordinator
