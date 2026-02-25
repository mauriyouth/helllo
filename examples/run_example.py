"""End-to-end execution example for the Credit Analysis Multi-Agent System.

This script:
  1. Generates a sample company PDF (TechNova Industries)
  2. Extracts text from the PDF
  3. Sets up the ADK Runner with InMemorySessionService
  4. Stores the PDF text in session state
  5. Sends the query "I want the cashflow analysis of this company"
  6. Prints all events and final response

Usage:
    pip install google-adk litellm fpdf2 PyPDF2 python-dotenv
    python -m decision_agentic.examples.run_example
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env before any ADK imports
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# ── Configure logging ────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────
APP_NAME = "credit_analysis"
USER_ID = "analyst_001"
SESSION_ID = "session_001"

EXAMPLES_DIR = Path(__file__).resolve().parent
PDF_PATH = EXAMPLES_DIR / "sample_company.pdf"


def generate_pdf_if_needed() -> Path:
    """Generate the sample PDF if it doesn't exist yet."""
    if PDF_PATH.exists():
        logger.info(f"📄 PDF already exists: {PDF_PATH}")
        return PDF_PATH

    logger.info("📄 Generating sample company PDF...")
    from decision_agentic.examples.generate_pdf import generate_company_pdf
    generate_company_pdf(PDF_PATH)
    return PDF_PATH


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract text from a PDF file using PyPDF2.

    Falls back to a hardcoded summary if PyPDF2 is not installed.
    """
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(str(pdf_path))
        texts = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                texts.append(page_text)

        full_text = "\n\n".join(texts)
        logger.info(f"📄 Extracted {len(full_text)} characters from PDF ({len(reader.pages)} pages)")
        return full_text

    except ImportError:
        logger.warning("⚠️ PyPDF2 not installed, using hardcoded financial data")
        return _get_fallback_text()


def _get_fallback_text() -> str:
    """Fallback financial data if PyPDF2 is not installed."""
    return """
TechNova Industries Inc. - Annual Financial Report FY 2024

COMPANY OVERVIEW:
TechNova Industries Inc. is a multinational technology and industrial conglomerate
headquartered in Frankfurt, Germany, with operations spanning 45 countries.
The company operates across four main business segments:
(1) Advanced Manufacturing Solutions, (2) Digital Infrastructure Services,
(3) Renewable Energy Systems, and (4) Enterprise Software.
As of December 31, 2024, TechNova employs approximately 82,000 people worldwide.
Market capitalization: EUR 34.2 billion.
CEO: Dr. Helena Fischer (appointed 2019).

CONSOLIDATED CASH FLOW STATEMENT (EUR millions):

OPERATING ACTIVITIES:
                           FY 2024    FY 2023    FY 2022
Net Profit                  3,188      2,498      2,003
Depreciation & Amort.       1,550      1,415      1,400
Share-based compensation      210        185        160
Changes in Working Capital   (380)      (290)      (210)
  - Accounts Receivable      (420)      (310)      (180)
  - Inventories              (180)      (140)      (120)
  - Accounts Payable          220        160         90
Other Operating Items          95         72         55
Cash from Operations        4,663      3,880      3,408

INVESTING ACTIVITIES:
Capital Expenditures       (2,280)    (1,890)    (1,650)
Acquisitions (net of cash) (2,100)      (450)      (320)
Proceeds from Divestitures    890        150         80
Other Investing              (120)       (85)       (65)
Cash from Investing        (3,610)    (2,275)    (1,955)

FINANCING ACTIVITIES:
Proceeds from Borrowings    1,800        500        300
Repayment of Borrowings    (1,200)      (850)      (780)
Dividends Paid               (960)      (820)      (720)
Share Buybacks               (500)      (350)      (200)
Lease Payments               (280)      (250)      (220)
Other Financing               (45)       (30)       (25)
Cash from Financing        (1,185)    (1,800)    (1,645)

Net Change in Cash           (132)      (195)      (192)
Cash at Beginning           2,840      3,035      3,227
Cash at End of Period       2,708      2,840      3,035

Free Cash Flow              2,383      1,990      1,758

INCOME STATEMENT (EUR millions):
Revenue                    28,450     25,120     22,890
Cost of Goods Sold        (17,640)   (15,825)   (14,590)
Gross Profit               10,810      9,295      8,300
Gross Margin                38.0%      37.0%      36.3%
EBITDA                      6,240      5,180      4,490
EBIT                        4,690      3,765      3,090
Net Interest                 (440)      (435)      (420)
Net Profit                  3,188      2,498      2,003

BALANCE SHEET (EUR millions):
Total Assets               35,998     32,700     31,245
Total Current Assets       11,408     10,790     10,415
Cash & Equivalents          2,708      2,840      3,035
Total Non-Current Assets   24,590     21,910     20,830
Total Liabilities          20,480     18,760     18,370
Long-term Debt              8,200      7,600      7,950
Total Equity               15,518     13,940     12,875
"""


async def run_analysis():
    """Run the full credit analysis pipeline."""

    # ── Step 1: Generate & extract PDF ───────────────────
    print("=" * 70)
    print("  CREDIT ANALYSIS MULTI-AGENT SYSTEM - EXECUTION DEMO")
    print("=" * 70)
    print()

    pdf_path = generate_pdf_if_needed()
    pdf_text = extract_text_from_pdf(pdf_path)
    print(f"📄 PDF text extracted: {len(pdf_text)} characters")
    print()

    # ── Step 2: Import the root agent ────────────────────
    print("🔧 Loading agent hierarchy...")
    from decision_agentic.agent import root_agent
    print(f"✅ Root agent loaded: '{root_agent.name}'")
    print(f"   Sub-agents: {[a.name for a in root_agent.sub_agents]}")
    print()

    # ── Step 3: Set up session & runner ──────────────────
    print("🔧 Setting up session and runner...")
    session_service = InMemorySessionService()

    # Create session with the PDF text pre-loaded in state
    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID,
        state={"uploaded_pdf_text": pdf_text},  # Pre-load PDF text
    )
    print(f"✅ Session created: {SESSION_ID}")
    print(f"   PDF text stored in state['uploaded_pdf_text'] ({len(pdf_text)} chars)")

    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )
    print(f"✅ Runner ready")
    print()

    # ── Step 4: Send user query ──────────────────────────
    user_query = "I want the cashflow analysis of this company"
    print("─" * 70)
    print(f"👤 USER QUERY: \"{user_query}\"")
    print("─" * 70)
    print()

    user_message = types.Content(
        role="user",
        parts=[types.Part(text=user_query)],
    )

    # ── Step 5: Run and process events ───────────────────
    print("🚀 Running agent pipeline...\n")

    event_count = 0
    final_response = None

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=SESSION_ID,
        new_message=user_message,
    ):
        event_count += 1

        # Print event details
        agent_name = getattr(event, "author", "unknown")
        print(f"  📨 Event #{event_count} | Agent: {agent_name}")

        # Check for content in the event
        if hasattr(event, "content") and event.content:
            if event.content.parts:
                for part in event.content.parts:
                    if hasattr(part, "text") and part.text:
                        # Truncate long text for display
                        text_preview = part.text[:200] + "..." if len(part.text) > 200 else part.text
                        print(f"     💬 {text_preview}")

        # Check for function calls
        if hasattr(event, "content") and event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, "function_call") and part.function_call:
                    print(f"     🔧 Function call: {part.function_call.name}")

        # Capture final response
        if event.is_final_response():
            final_response = event
            print(f"  ✅ FINAL RESPONSE from: {agent_name}")

        print()

    # ── Step 6: Display final result ─────────────────────
    print("=" * 70)
    print("  FINAL ANALYSIS RESULT")
    print("=" * 70)
    print()

    if final_response and final_response.content and final_response.content.parts:
        for part in final_response.content.parts:
            if hasattr(part, "text") and part.text:
                print(part.text)
    else:
        print("⚠️ No final response received.")

    print()
    print(f"📊 Total events processed: {event_count}")
    print("✅ Execution complete!")


# ── Entry point ──────────────────────────────────────────
if __name__ == "__main__":
    asyncio.run(run_analysis())
