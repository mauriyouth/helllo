"""Root agent entry point for the Credit Analysis Multi-Agent System.

This module creates the Agent Orchestrator that delegates to 4 coordinators:
  - Credit Request Agent Coordinator
  - CounterParty Analysis Coordinator
  - Industry Analysis Coordinator
  - Financial Analysis Coordinator
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import LlmAgent

from decision_agentic.src.agent_factory import AgentFactory
from decision_agentic.src.callbacks import security_then_rag_callback
from decision_agentic.src.coordinators.credit_request import build_credit_request_coordinator
from decision_agentic.src.coordinators.counterparty import build_counterparty_coordinator
from decision_agentic.src.coordinators.industry import build_industry_coordinator
from decision_agentic.src.coordinators.financial import build_financial_coordinator

# ─────────────────────────────────────────────────
# Load environment variables
# ─────────────────────────────────────────────────

load_dotenv(Path(__file__).resolve().parent / ".env")

# ─────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────

PROMPTS_DIR = Path(__file__).resolve().parent / "src" / "prompts"
MODEL = "anthropic/claude-opus-4-20250514"  # Claude Opus 4 via LiteLLM
LANGUAGE = "en"

# ─────────────────────────────────────────────────
# Factory + Coordinators
# ─────────────────────────────────────────────────

factory = AgentFactory(
    prompts_dir=PROMPTS_DIR,
    model=MODEL,
    language=LANGUAGE,
)

# Build all 4 coordinators
credit_request_coordinator = build_credit_request_coordinator(factory)
counterparty_coordinator = build_counterparty_coordinator(factory)
industry_coordinator = build_industry_coordinator(factory)
financial_coordinator = build_financial_coordinator(factory)

# ─────────────────────────────────────────────────
# Root Orchestrator Agent
# ─────────────────────────────────────────────────

root_agent = LlmAgent(
    model=MODEL,
    name="root_agent",
    description="An agent responsible for delegating work to sub agents.",
    before_model_callback=security_then_rag_callback,
    instruction=factory.prompts.get(
        "orchestrator",
        (
            "You are the Credit Analysis Orchestrator. You have to read the user "
            "input and delegate the work to the right sub agent:\n"
            "- \"CreditRequestCoordinator\": request purpose, relationship strategy, "
            "key risks & mitigants\n"
            "- \"CounterPartyAnalysisCoordinator\": business segments, management & "
            "strategy, shareholder & market data\n"
            "- \"IndustryAnalysisCoordinator\": industry & market position, ESG "
            "assessment, peer analysis\n"
            "- \"FinancialAnalysisCoordinator\": profitability, cashflow, balance "
            "sheet, performance, outlook & forecasts\n\n"
            "Delegate work to the appropriate coordinator based on the user's request."
        ),
    ),
    sub_agents=[
        credit_request_coordinator,
        counterparty_coordinator,
        industry_coordinator,
        financial_coordinator,
    ],
)
