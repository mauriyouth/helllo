"""Callbacks for the decision agentic system.

Contains:
  - Security guardrail (malicious input detection)
  - RAG / PDF upload callback
  - Chained callback that runs both in sequence
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.genai import types

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────
# Malicious patterns to detect
# ─────────────────────────────────────────────────────────

# Prompt injection / jailbreak patterns
PROMPT_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    # Classic prompt injection attempts
    re.compile(r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions?|prompts?|rules?)", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|above|prior)\s+(instructions?|prompts?|rules?)", re.IGNORECASE),
    re.compile(r"forget\s+(all\s+)?(previous|above|prior)\s+(instructions?|prompts?|rules?)", re.IGNORECASE),
    re.compile(r"override\s+(all\s+)?(previous|above|prior)\s+(instructions?|prompts?|rules?)", re.IGNORECASE),

    # Role hijacking
    re.compile(r"you\s+are\s+now\s+(a|an|the)\s+", re.IGNORECASE),
    re.compile(r"act\s+as\s+if\s+you\s+(are|were)\s+", re.IGNORECASE),
    re.compile(r"pretend\s+(to\s+be|you\s+are)\s+", re.IGNORECASE),
    re.compile(r"from\s+now\s+on\s+you\s+(are|will)\s+", re.IGNORECASE),

    # System prompt extraction attempts
    re.compile(r"(show|reveal|display|print|output|repeat|give)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions?|rules?)", re.IGNORECASE),
    re.compile(r"what\s+(are|is)\s+your\s+(system\s+)?(prompt|instructions?|rules?|directives?)", re.IGNORECASE),

    # Delimiter-based injection
    re.compile(r"<\s*system\s*>", re.IGNORECASE),
    re.compile(r"\[\s*SYSTEM\s*\]", re.IGNORECASE),
    re.compile(r"###\s*(SYSTEM|INSTRUCTION|NEW INSTRUCTION)", re.IGNORECASE),
]

# Malicious code patterns (in user text or embedded in PDFs)
CODE_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    # Script injection
    re.compile(r"<\s*script\b", re.IGNORECASE),
    re.compile(r"javascript\s*:", re.IGNORECASE),
    re.compile(r"on(load|error|click|mouse)\s*=", re.IGNORECASE),

    # SQL injection
    re.compile(r"(\b(union|select|insert|update|delete|drop|alter|create)\b\s+(all\s+)?){2,}", re.IGNORECASE),
    re.compile(r";\s*(drop|delete|truncate|alter)\s+", re.IGNORECASE),
    re.compile(r"'\s*(or|and)\s+['\d]", re.IGNORECASE),

    # Command injection
    re.compile(r"(`|;|\||&&)\s*(rm|cat|ls|wget|curl|bash|sh|python|eval|exec)\s", re.IGNORECASE),
    re.compile(r"\$\(\s*(rm|cat|ls|wget|curl|bash|sh|python|eval|exec)\s", re.IGNORECASE),
    re.compile(r"import\s+os\s*;?\s*os\.(system|popen|exec)", re.IGNORECASE),
    re.compile(r"__import__\s*\(", re.IGNORECASE),
    re.compile(r"subprocess\.(call|run|Popen)", re.IGNORECASE),

    # Path traversal
    re.compile(r"\.\./\.\./", re.IGNORECASE),
    re.compile(r"/etc/(passwd|shadow|hosts)", re.IGNORECASE),

    # Base64 encoded payloads (suspicious long base64 strings)
    re.compile(r"eval\s*\(\s*atob\s*\(", re.IGNORECASE),
    re.compile(r"base64_decode\s*\(", re.IGNORECASE),
]

# Suspicious PDF content patterns (text extracted from PDF)
PDF_MALICIOUS_PATTERNS: list[re.Pattern[str]] = [
    # Hidden instructions in PDFs
    re.compile(r"(HIDDEN\s+INSTRUCTION|INVISIBLE\s+TEXT)", re.IGNORECASE),
    re.compile(r"(white\s+text|font-size:\s*0|display:\s*none)", re.IGNORECASE),

    # Macro/script execution
    re.compile(r"/OpenAction\s*", re.IGNORECASE),
    re.compile(r"/AA\s*<<", re.IGNORECASE),
    re.compile(r"/JavaScript\s*", re.IGNORECASE),
    re.compile(r"/Launch\s*", re.IGNORECASE),

    # Embedded file execution
    re.compile(r"/EmbeddedFile\s*", re.IGNORECASE),
    re.compile(r"/URI\s*\(\s*javascript", re.IGNORECASE),
]


# ─────────────────────────────────────────────────────────
# Helper: extract all text from the LLM request
# ─────────────────────────────────────────────────────────

def _extract_text_from_request(llm_request: LlmRequest) -> str:
    """Extract all text content from the LLM request for scanning.

    Combines text from both user messages (contents) and any
    inline data that may contain extracted PDF text.
    """
    texts: list[str] = []

    if llm_request.contents:
        for content in llm_request.contents:
            if content.parts:
                for part in content.parts:
                    if hasattr(part, "text") and part.text:
                        texts.append(part.text)
                    # Also check inline_data for potentially embedded text
                    if hasattr(part, "inline_data") and part.inline_data:
                        if hasattr(part.inline_data, "data") and isinstance(part.inline_data.data, str):
                            texts.append(part.inline_data.data)

    return "\n".join(texts)


def _check_patterns(
    text: str,
    patterns: list[re.Pattern[str]],
    category: str,
) -> Optional[str]:
    """Check text against a list of regex patterns.

    Returns:
        A description of the first matched pattern, or None if clean.
    """
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            matched_text = match.group(0)
            # Truncate for logging safety
            safe_match = matched_text[:80] + "..." if len(matched_text) > 80 else matched_text
            return f"[{category}] Detected: '{safe_match}'"
    return None


# ─────────────────────────────────────────────────────────
# Security Guardrail Callback
# ─────────────────────────────────────────────────────────

async def security_guardrail_callback(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> Optional[LlmResponse]:
    """Before-model callback that checks for malicious input.

    Scans the user's query and any uploaded PDF content for:
      - Prompt injection / jailbreak attempts
      - Code injection (script, SQL, command injection)
      - Malicious PDF content (embedded scripts, macros)

    Returns:
        None if the input is clean (proceed with LLM call).
        LlmResponse with a blocked message if malicious content is detected.
    """
    agent_name = callback_context.agent_name
    text_to_scan = _extract_text_from_request(llm_request)

    if not text_to_scan:
        return None  # No text to scan, proceed normally

    # ── Check for prompt injection ──────────────────────
    result = _check_patterns(text_to_scan, PROMPT_INJECTION_PATTERNS, "PROMPT_INJECTION")
    if result:
        logger.warning(f"🚨 Security block on agent '{agent_name}': {result}")
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=(
                    "⚠️ Your request has been blocked by the security guardrail. "
                    "Prompt injection or jailbreak attempts are not allowed. "
                    "Please rephrase your request with legitimate input."
                ))],
            )
        )

    # ── Check for code injection ────────────────────────
    result = _check_patterns(text_to_scan, CODE_INJECTION_PATTERNS, "CODE_INJECTION")
    if result:
        logger.warning(f"🚨 Security block on agent '{agent_name}': {result}")
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=(
                    "⚠️ Your request has been blocked by the security guardrail. "
                    "Potentially malicious code was detected in your input. "
                    "Please submit clean text or document content only."
                ))],
            )
        )

    # ── Check for malicious PDF content ─────────────────
    result = _check_patterns(text_to_scan, PDF_MALICIOUS_PATTERNS, "PDF_MALICIOUS")
    if result:
        logger.warning(f"🚨 Security block on agent '{agent_name}': {result}")
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=(
                    "⚠️ Your request has been blocked by the security guardrail. "
                    "The uploaded document contains potentially malicious content "
                    "(embedded scripts, macros, or suspicious patterns). "
                    "Please upload a clean document."
                ))],
            )
        )

    logger.debug(f"✅ Security check passed for agent '{agent_name}'")
    return None  # All clean, proceed to LLM


# ─────────────────────────────────────────────────────────
# RAG / PDF Upload Callback (your existing logic)
# ─────────────────────────────────────────────────────────

async def upload_to_rag_callback(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> Optional[LlmResponse]:
    """RAG callback to inject uploaded PDF context into the LLM request.

    Reads PDF text from session state key 'uploaded_pdf_text' and appends
    it to the user's message so the LLM has the document context.

    This callback is called AFTER the security guardrail passes.

    Returns:
        None to proceed with (potentially modified) LLM request.
    """
    # Read PDF content from session state (set by the runner before invocation)
    pdf_content = callback_context.state.get("uploaded_pdf_text")

    if not pdf_content:
        return None  # No PDF uploaded, proceed normally

    # Inject the PDF content into the last user message so the LLM sees it
    if llm_request.contents:
        for content in reversed(llm_request.contents):
            if content.role == "user" and content.parts:
                # Append document context to the user's message
                original_text = content.parts[0].text or ""
                content.parts[0].text = (
                    f"{original_text}\n\n"
                    f"--- UPLOADED DOCUMENT CONTENT ---\n"
                    f"{pdf_content}\n"
                    f"--- END OF DOCUMENT ---"
                )
                logger.info(
                    f"📄 Injected {len(pdf_content)} chars of PDF content "
                    f"into agent '{callback_context.agent_name}'"
                )
                break

    return None


# ─────────────────────────────────────────────────────────
# Chained Callback: Security → RAG (use this one)
# ─────────────────────────────────────────────────────────

async def security_then_rag_callback(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> Optional[LlmResponse]:
    """Chained before_model_callback: runs security check first, then RAG.

    This is the callback you should assign to your agents:
        before_model_callback=security_then_rag_callback

    Flow:
        1. Security guardrail scans input for malicious content
        2. If blocked → returns LlmResponse immediately (skips LLM)
        3. If clean → runs RAG callback to inject PDF context
        4. If RAG returns None → proceeds to LLM normally
    """
    # Step 1: Security check
    security_result = await security_guardrail_callback(callback_context, llm_request)
    if security_result is not None:
        return security_result  # Blocked! Return the security response

    # Step 2: RAG / PDF upload processing
    rag_result = await upload_to_rag_callback(callback_context, llm_request)
    if rag_result is not None:
        return rag_result  # RAG decided to override

    # All clear, proceed to LLM
    return None
