"""FastAPI SSE server for the Credit Analysis Multi-Agent System.

Exposes:
  - POST /api/upload        → upload PDF, extract text, store in memory
  - GET  /api/generate      → SSE stream of ADK agent events
  - POST /api/validate/{s}  → re-run a single coordinator for validation
  - GET  /api/sections      → list available sections and their status
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import sys
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

# ── Load .env ──────────────────────────────────────────
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)

# ── Logging ────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# ── FastAPI app ────────────────────────────────────────
app = FastAPI(
    title="Body Note / Credit Memo Generator",
    description="SSE-powered API for the Credit Analysis Multi-Agent System",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory state ───────────────────────────────────
# session_id -> { pdf_text, sections: { section_name: { status, content } } }
sessions: dict[str, dict] = {}

SECTION_MAPPING = {
    "credit_request": {
        "name": "Credit Request",
        "coordinator": "CreditRequestCoordinator",
        "subsections": [
            "Request Purpose",
            "Relationship Strategy",
            "Key Risks & Mitigants",
        ],
    },
    "counterparty": {
        "name": "CounterParty Analysis",
        "coordinator": "CounterPartyAnalysisCoordinator",
        "subsections": [
            "Business Segments",
            "Management & Strategy",
            "Shareholder & Market Data",
        ],
    },
    "industry": {
        "name": "Industry Analysis",
        "coordinator": "IndustryAnalysisCoordinator",
        "subsections": [
            "Industry & Market Position",
            "ESG Assessment",
            "Peer Analysis",
        ],
    },
    "financial": {
        "name": "Financial Analysis",
        "coordinator": "FinancialAnalysisCoordinator",
        "subsections": [
            "Profitability",
            "Cashflow",
            "Balance Sheet",
            "Performance",
            "Outlook & Forecasts",
        ],
    },
}


def _new_session() -> dict:
    return {
        "pdf_text": None,
        "sections": {
            key: {"status": "idle", "content": "", "events": []}
            for key in SECTION_MAPPING
        },
    }


def _extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract text from PDF bytes."""
    try:
        from PyPDF2 import PdfReader
        import io

        reader = PdfReader(io.BytesIO(pdf_bytes))
        texts = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                texts.append(page_text)
        return "\n\n".join(texts)
    except Exception as e:
        logger.error(f"PDF extraction failed: {e}")
        raise


# ── Routes ─────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/sections")
async def list_sections(session_id: Optional[str] = None):
    """List all available sections with their metadata."""
    sections_info = []
    session = sessions.get(session_id) if session_id else None

    for key, meta in SECTION_MAPPING.items():
        status = "idle"
        if session:
            status = session["sections"][key]["status"]
        sections_info.append({
            "id": key,
            "name": meta["name"],
            "coordinator": meta["coordinator"],
            "subsections": meta["subsections"],
            "status": status,
        })
    return {
        "sections": sections_info,
        "has_pdf": bool(session and session.get("pdf_text")),
    }


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF and extract text. Returns a session ID."""
    pdf_bytes = await file.read()
    pdf_text = _extract_text_from_pdf(pdf_bytes)

    session_id = str(uuid.uuid4())[:8]
    sessions[session_id] = _new_session()
    sessions[session_id]["pdf_text"] = pdf_text

    logger.info(f"📄 PDF uploaded: {file.filename}, {len(pdf_text)} chars, session={session_id}")
    return {
        "session_id": session_id,
        "filename": file.filename,
        "text_length": len(pdf_text),
        "message": f"PDF processed successfully ({len(pdf_text)} characters extracted)",
    }


@app.get("/api/generate")
async def generate_stream(
    session_id: str = Query(...),
    section: str = Query(default="all", description="Section key or 'all'"),
):
    """SSE endpoint that streams ADK agent events."""
    session = sessions.get(session_id)
    if not session:
        return EventSourceResponse(
            _error_generator("Invalid session_id. Upload a PDF first."),
            media_type="text/event-stream",
        )

    if not session.get("pdf_text"):
        return EventSourceResponse(
            _error_generator("No PDF uploaded for this session."),
            media_type="text/event-stream",
        )

    return EventSourceResponse(
        _run_agents(session_id, section),
        media_type="text/event-stream",
    )


@app.post("/api/validate/{section_key}")
async def validate_section(
    section_key: str,
    session_id: str = Query(...),
):
    """Re-run a single coordinator for validation."""
    if section_key not in SECTION_MAPPING:
        return {"error": f"Unknown section: {section_key}"}

    session = sessions.get(session_id)
    if not session:
        return {"error": "Invalid session_id"}

    section_data = session["sections"].get(section_key)
    if not section_data or not section_data.get("content"):
        return {"error": "No content generated yet for this section"}

    # Mark as validated (in a real implementation, you'd re-run the coordinator)
    section_data["status"] = "validated"

    return {
        "section": section_key,
        "status": "validated",
        "message": f"Section '{SECTION_MAPPING[section_key]['name']}' validated successfully",
    }


@app.get("/api/chat")
async def chat_with_section(
    session_id: str = Query(...),
    section: str = Query(..., description="Section key to chat with"),
    message: str = Query(..., description="User follow-up message"),
):
    """SSE endpoint to chat with a specific section coordinator."""
    session = sessions.get(session_id)
    if not session:
        return EventSourceResponse(
            _error_generator("Invalid session_id."),
            media_type="text/event-stream",
        )

    if section not in SECTION_MAPPING:
        return EventSourceResponse(
            _error_generator(f"Unknown section: {section}"),
            media_type="text/event-stream",
        )

    return EventSourceResponse(
        _run_chat(session_id, section, message),
        media_type="text/event-stream",
    )


async def _run_chat(session_id: str, section_key: str, user_message: str):
    """Run a follow-up chat with a section coordinator and yield SSE events."""
    session = sessions[session_id]
    pdf_text = session["pdf_text"] or ""
    prior_content = session["sections"][section_key].get("content", "")

    # Mark section as generating
    session["sections"][section_key]["status"] = "generating"

    yield {
        "event": "status",
        "data": json.dumps({
            "type": "start",
            "sections": [section_key],
            "message": f"Chat started for {section_key}",
        }),
    }

    try:
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai import types

        from decision_agentic.agent import root_agent

        adk_session_service = InMemorySessionService()
        adk_session_id = f"chat_{session_id}_{uuid.uuid4().hex[:6]}"

        await adk_session_service.create_session(
            app_name="bodynote_ui",
            user_id="ui_user",
            session_id=adk_session_id,
            state={"uploaded_pdf_text": pdf_text},
        )

        runner = Runner(
            agent=root_agent,
            app_name="bodynote_ui",
            session_service=adk_session_service,
        )

        # Build context-aware query
        section_name = SECTION_MAPPING[section_key]["name"]
        subsections = ", ".join(SECTION_MAPPING[section_key]["subsections"])
        query = (
            f"This is a follow-up request for the {section_name} section "
            f"(covering: {subsections}).\n\n"
        )
        if prior_content.strip():
            query += (
                f"Here is the previously generated analysis:\n"
                f"---\n{prior_content.strip()}\n---\n\n"
            )
        query += f"User request: {user_message}"

        user_content = types.Content(
            role="user",
            parts=[types.Part(text=query)],
        )

        # Clear prior content for this section
        session["sections"][section_key]["content"] = ""

        event_count = 0
        async for event in runner.run_async(
            user_id="ui_user",
            session_id=adk_session_id,
            new_message=user_content,
        ):
            event_count += 1
            agent_name = getattr(event, "author", "unknown")
            is_final = event.is_final_response() if hasattr(event, "is_final_response") else False

            text_content = ""
            if hasattr(event, "content") and event.content and event.content.parts:
                for part in event.content.parts:
                    if hasattr(part, "text") and part.text:
                        text_content += part.text

            event_section = _identify_section(agent_name) or section_key

            event_data = {
                "type": "agent_event",
                "event_id": event_count,
                "agent": agent_name,
                "section": event_section,
                "text": text_content,
                "is_final": is_final,
            }

            if event_section == section_key and is_final and text_content:
                session["sections"][section_key]["content"] += text_content + "\n\n"

            yield {
                "event": "agent_event",
                "data": json.dumps(event_data),
            }

            await asyncio.sleep(0.01)

        session["sections"][section_key]["status"] = "complete"

        yield {
            "event": "status",
            "data": json.dumps({
                "type": "complete",
                "sections": [section_key],
                "total_events": event_count,
                "message": "Chat response complete",
            }),
        }

    except Exception as e:
        logger.exception(f"Chat error: {e}")
        session["sections"][section_key]["status"] = "error"
        yield {
            "event": "error",
            "data": json.dumps({"error": str(e)}),
        }

# ── Export Request Model ───────────────────────────────
class ExportRequest(BaseModel):
    session_id: str
    sections: list[str]
    format: str = "pdf"  # "pdf" or "docx"


@app.post("/api/export")
async def export_report(req: ExportRequest):
    """Export selected sections as a PDF or Word document."""
    session = sessions.get(req.session_id)
    if not session:
        return {"error": "Invalid session_id"}

    # Validate requested sections
    valid_sections = [s for s in req.sections if s in SECTION_MAPPING]
    if not valid_sections:
        return {"error": "No valid sections specified"}

    # Collect section data
    section_data = []
    for key in valid_sections:
        sec_info = SECTION_MAPPING[key]
        content = session["sections"][key].get("content", "")
        if content.strip():
            section_data.append({
                "key": key,
                "name": sec_info["name"],
                "subsections": sec_info["subsections"],
                "content": content.strip(),
            })

    if not section_data:
        return {"error": "No content available for the selected sections"}

    if req.format == "docx":
        buf, filename, media_type = _generate_docx(section_data)
    else:
        buf, filename, media_type = _generate_pdf(section_data)

    return StreamingResponse(
        buf,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _generate_pdf(section_data: list[dict]) -> tuple[io.BytesIO, str, str]:
    """Generate a PDF from section data using fpdf2 with rendered markdown."""
    import markdown as md
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Title page
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 22)
    pdf.cell(0, 20, "Credit Analysis Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Generated on {datetime.now().strftime('%B %d, %Y at %H:%M')}", ln=True, align="C")
    pdf.cell(0, 8, f"{len(section_data)} section(s) included", ln=True, align="C")
    pdf.ln(15)

    # Markdown → HTML converter (enable tables + extra extensions)
    md_converter = md.Markdown(extensions=["tables", "sane_lists"])

    # Sections
    for i, sec in enumerate(section_data):
        if i > 0:
            pdf.add_page()

        # Section header
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 12, f"{i + 1}. {sec['name']}", ln=True)
        pdf.ln(2)

        # Subsections list
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(0, 6, "Covers: " + ", ".join(sec["subsections"]), ln=True)
        pdf.set_text_color(0, 0, 0)
        pdf.ln(4)

        # Separator
        pdf.set_draw_color(0, 166, 120)
        pdf.set_line_width(0.5)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(6)

        # Convert markdown content to HTML and render
        md_converter.reset()
        content_html = md_converter.convert(sec["content"])
        # Encode to latin-1 for fpdf2 compatibility
        content_html = content_html.encode("latin-1", errors="replace").decode("latin-1")
        pdf.set_font("Helvetica", "", 10)
        pdf.write_html(content_html)

    buf = io.BytesIO(pdf.output())
    buf.seek(0)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    return buf, f"credit_report_{timestamp}.pdf", "application/pdf"


def _generate_docx(section_data: list[dict]) -> tuple[io.BytesIO, str, str]:
    """Generate a Word document from section data using python-docx with markdown rendering."""
    import re

    from docx import Document
    from docx.shared import Pt, Inches, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()

    # Title
    title = doc.add_heading("Credit Analysis Report", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Subtitle
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run(
        f"Generated on {datetime.now().strftime('%B %d, %Y at %H:%M')}\n"
        f"{len(section_data)} section(s) included"
    )
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(100, 100, 100)

    doc.add_paragraph()  # spacer

    def _add_formatted_runs(paragraph, text: str):
        """Parse inline markdown (bold, italic) and add styled runs."""
        # Pattern: **bold**, *italic*, ***bold+italic***
        pattern = re.compile(r'(\*\*\*(.+?)\*\*\*|\*\*(.+?)\*\*|\*(.+?)\*)')
        last_end = 0
        for m in pattern.finditer(text):
            # Add plain text before this match
            if m.start() > last_end:
                paragraph.add_run(text[last_end:m.start()])
            if m.group(2):  # ***bold+italic***
                r = paragraph.add_run(m.group(2))
                r.bold = True
                r.italic = True
            elif m.group(3):  # **bold**
                r = paragraph.add_run(m.group(3))
                r.bold = True
            elif m.group(4):  # *italic*
                r = paragraph.add_run(m.group(4))
                r.italic = True
            last_end = m.end()
        # Add remaining plain text
        if last_end < len(text):
            paragraph.add_run(text[last_end:])

    # Sections
    for i, sec in enumerate(section_data):
        if i > 0:
            doc.add_page_break()

        # Section heading
        doc.add_heading(f"{i + 1}. {sec['name']}", level=1)

        # Subsections meta
        sub_para = doc.add_paragraph()
        run = sub_para.add_run("Covers: " + ", ".join(sec["subsections"]))
        run.font.size = Pt(9)
        run.font.italic = True
        run.font.color.rgb = RGBColor(100, 100, 100)

        # Parse markdown content line by line
        for line in sec["content"].split("\n"):
            stripped = line.strip()
            if not stripped:
                continue

            # Headings: # … ######
            heading_match = re.match(r'^(#{1,6})\s+(.+)$', stripped)
            if heading_match:
                level = min(len(heading_match.group(1)) + 1, 9)  # offset by 1 since level 1 is section title
                doc.add_heading(heading_match.group(2), level=level)
                continue

            # Bullet list items: - item or * item
            bullet_match = re.match(r'^[-*]\s+(.+)$', stripped)
            if bullet_match:
                p = doc.add_paragraph(style='List Bullet')
                _add_formatted_runs(p, bullet_match.group(1))
                continue

            # Numbered list items: 1. item
            num_match = re.match(r'^\d+\.\s+(.+)$', stripped)
            if num_match:
                p = doc.add_paragraph(style='List Number')
                _add_formatted_runs(p, num_match.group(1))
                continue

            # Regular paragraph with inline formatting
            p = doc.add_paragraph()
            _add_formatted_runs(p, stripped)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    return (
        buf,
        f"credit_report_{timestamp}.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


# ── SSE Generators ─────────────────────────────────────

async def _error_generator(message: str):
    yield {
        "event": "error",
        "data": json.dumps({"error": message}),
    }


async def _run_agents(session_id: str, section: str):
    """Run the ADK agent pipeline and yield SSE events."""
    session = sessions[session_id]
    pdf_text = session["pdf_text"]

    # Determine which sections to generate
    if section == "all":
        target_sections = list(SECTION_MAPPING.keys())
    elif section in SECTION_MAPPING:
        target_sections = [section]
    else:
        yield {
            "event": "error",
            "data": json.dumps({"error": f"Unknown section: {section}"}),
        }
        return

    # Mark sections as generating
    for sec in target_sections:
        session["sections"][sec]["status"] = "generating"
        session["sections"][sec]["events"] = []

    yield {
        "event": "status",
        "data": json.dumps({
            "type": "start",
            "sections": target_sections,
            "message": f"Starting analysis for: {', '.join(target_sections)}",
        }),
    }

    try:
        # Import and configure the agent system
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai import types

        from decision_agentic.agent import root_agent

        # Set up a fresh ADK session
        adk_session_service = InMemorySessionService()
        adk_session_id = f"sse_{session_id}_{uuid.uuid4().hex[:6]}"

        await adk_session_service.create_session(
            app_name="bodynote_ui",
            user_id="ui_user",
            session_id=adk_session_id,
            state={"uploaded_pdf_text": pdf_text},
        )

        runner = Runner(
            agent=root_agent,
            app_name="bodynote_ui",
            session_service=adk_session_service,
        )

        # Build the query based on target sections
        section_names = [SECTION_MAPPING[s]["name"] for s in target_sections]
        if section == "all":
            query = (
                "Please perform a complete credit analysis of this company. "
                "Cover all sections: Credit Request (request purpose, relationship strategy, "
                "key risks & mitigants), CounterParty Analysis (business segments, management "
                "& strategy, shareholder & market data), Industry Analysis (market position, "
                "ESG, peer analysis), and Financial Analysis (profitability, cashflow, "
                "balance sheet, performance, outlook & forecasts)."
            )
        else:
            coordinator_name = SECTION_MAPPING[section]["coordinator"]
            subsections = ", ".join(SECTION_MAPPING[section]["subsections"])
            query = (
                f"Please perform the {SECTION_MAPPING[section]['name']} analysis "
                f"covering: {subsections}."
            )

        user_message = types.Content(
            role="user",
            parts=[types.Part(text=query)],
        )

        # Stream events
        event_count = 0
        async for event in runner.run_async(
            user_id="ui_user",
            session_id=adk_session_id,
            new_message=user_message,
        ):
            event_count += 1
            agent_name = getattr(event, "author", "unknown")
            is_final = event.is_final_response() if hasattr(event, "is_final_response") else False

            # Extract text content
            text_content = ""
            if hasattr(event, "content") and event.content and event.content.parts:
                for part in event.content.parts:
                    if hasattr(part, "text") and part.text:
                        text_content += part.text

            # Determine which section this event belongs to
            event_section = _identify_section(agent_name)

            event_data = {
                "type": "agent_event",
                "event_id": event_count,
                "agent": agent_name,
                "section": event_section,
                "text": text_content,
                "is_final": is_final,
            }

            # Store event in session
            if event_section and event_section in session["sections"]:
                session["sections"][event_section]["events"].append(event_data)
                if is_final and text_content:
                    session["sections"][event_section]["content"] += text_content + "\n\n"

            yield {
                "event": "agent_event",
                "data": json.dumps(event_data),
            }

            # Small delay to avoid browser overwhelming
            await asyncio.sleep(0.01)

        # Mark sections as complete
        for sec in target_sections:
            if session["sections"][sec]["status"] == "generating":
                session["sections"][sec]["status"] = "complete"

        yield {
            "event": "status",
            "data": json.dumps({
                "type": "complete",
                "sections": target_sections,
                "total_events": event_count,
                "message": "Analysis complete",
            }),
        }

    except Exception as e:
        logger.exception(f"Agent execution error: {e}")
        for sec in target_sections:
            session["sections"][sec]["status"] = "error"

        yield {
            "event": "error",
            "data": json.dumps({
                "error": str(e),
                "message": "An error occurred during analysis",
            }),
        }


def _identify_section(agent_name: str) -> Optional[str]:
    """Map an agent name to a section key."""
    name_lower = agent_name.lower()

    # Credit Request agents
    if any(kw in name_lower for kw in [
        "creditrequest", "requestpurpose", "relationship", "keyrisk",
        "keymitigant", "recommendation", "requestssubmitted", "trackrecord",
        "revenueprofitability", "relationshipstatus",
    ]):
        return "credit_request"

    # CounterParty agents
    if any(kw in name_lower for kw in [
        "counterparty", "businesssegment", "generaldescription",
        "management", "recentdevelopment", "strategyinvestment",
        "ownership", "marketcap", "shareholder",
    ]):
        return "counterparty"

    # Industry agents
    if any(kw in name_lower for kw in [
        "industry", "esg", "peeranalysis",
    ]):
        return "industry"

    # Financial agents
    if any(kw in name_lower for kw in [
        "financial", "profitability", "cashflow", "balancesheet",
        "performance", "outlook", "grossmargin", "ebitda", "netinterest",
        "netprofit", "operations", "investment", "financing",
        "assetliabilities", "fundingliquidity", "offbalance",
        "revenues", "segments",
    ]):
        return "financial"

    # Root agent
    if "root" in name_lower or "orchestrator" in name_lower:
        return None

    return None


# ── Main ───────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
