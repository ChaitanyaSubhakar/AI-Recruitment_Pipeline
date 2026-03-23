"""
AI Recruitment Pipeline - MCP Tools Server
FastMCP tools for PDF parsing, web search, skill matching, 
business day calculation, and report formatting.
Runs as a standalone stdio server.
"""

import os
import json
import datetime
from typing import Optional

import httpx
import fitz  # PyMuPDF
from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv

load_dotenv()

mcp = FastMCP("RecruitmentTools")


# ---------------------------------------------------------------------------
# Tool 1: parse_pdf_document
# ---------------------------------------------------------------------------
@mcp.tool()
def parse_pdf_document(file_path: str) -> str:
    """Extract text from a PDF file.

    Args:
        file_path: Absolute path to the PDF file.

    Returns:
        Extracted plain text from all pages.
    """
    if not os.path.isfile(file_path):
        return f"Error: File not found at '{file_path}'"

    try:
        doc = fitz.open(file_path)
        pages_text: list[str] = []
        for page in doc:
            pages_text.append(page.get_text("text"))
        doc.close()
        text = "\n".join(pages_text).strip()
        return text if text else "Error: PDF contains no extractable text."
    except Exception as exc:
        return f"Error extracting PDF text: {exc}"


# ---------------------------------------------------------------------------
# Tool 2: run_web_search
# ---------------------------------------------------------------------------
@mcp.tool()
def run_web_search(query: str) -> list[dict]:
    """Search the web using Serper API for market salary data, company info, etc.

    Args:
        query: The search query string.

    Returns:
        List of top 3 search results with title, link, and snippet.
    """
    api_key = os.getenv("SERPER_API_KEY", "")
    if not api_key:
        # Return mock results when no API key is configured
        return [
            {
                "title": f"Mock result for: {query}",
                "link": "https://example.com",
                "snippet": "Serper API key not configured. This is a placeholder result. "
                           "Set SERPER_API_KEY in your .env to enable real web search.",
            }
        ]

    try:
        resp = httpx.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            json={"q": query, "num": 3},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data.get("organic", [])[:3]:
            results.append(
                {
                    "title": item.get("title", ""),
                    "link": item.get("link", ""),
                    "snippet": item.get("snippet", ""),
                }
            )
        return results if results else [{"title": "No results found", "link": "", "snippet": ""}]
    except Exception as exc:
        return [{"title": "Search error", "link": "", "snippet": str(exc)}]


# ---------------------------------------------------------------------------
# Tool 3: calculate_match_score
# ---------------------------------------------------------------------------
@mcp.tool()
def calculate_match_score(required_skills: list[str], candidate_skills: list[str]) -> dict:
    """Calculate skill overlap between job requirements and candidate skills.

    Args:
        required_skills: List of skills required by the job description.
        candidate_skills: List of skills the candidate possesses.

    Returns:
        Dict with matched_skills, missing_skills, bonus_skills, and match_percentage.
    """
    req_lower = {s.strip().lower() for s in required_skills if s.strip()}
    cand_lower = {s.strip().lower() for s in candidate_skills if s.strip()}

    matched = req_lower & cand_lower
    missing = req_lower - cand_lower
    bonus = cand_lower - req_lower

    match_pct = round((len(matched) / len(req_lower)) * 100, 1) if req_lower else 0.0

    return {
        "matched_skills": sorted(matched),
        "missing_skills": sorted(missing),
        "bonus_skills": sorted(bonus),
        "match_percentage": match_pct,
        "matched_count": len(matched),
        "required_count": len(req_lower),
    }


# ---------------------------------------------------------------------------
# Tool 4: get_business_days
# ---------------------------------------------------------------------------
INDIAN_HOLIDAYS_2026 = [
    datetime.date(2026, 1, 26),   # Republic Day
    datetime.date(2026, 3, 10),   # Maha Shivaratri
    datetime.date(2026, 3, 17),   # Holi
    datetime.date(2026, 3, 31),   # Id-ul-Fitr (approx)
    datetime.date(2026, 4, 2),    # Ram Navami
    datetime.date(2026, 4, 3),    # Good Friday
    datetime.date(2026, 4, 14),   # Ambedkar Jayanti
    datetime.date(2026, 5, 1),    # May Day
    datetime.date(2026, 6, 7),    # Id-ul-Zuha (approx)
    datetime.date(2026, 7, 6),    # Muharram (approx)
    datetime.date(2026, 8, 15),   # Independence Day
    datetime.date(2026, 8, 16),   # Janmashtami
    datetime.date(2026, 9, 5),    # Milad-un-Nabi (approx)
    datetime.date(2026, 10, 2),   # Gandhi Jayanti
    datetime.date(2026, 10, 20),  # Dussehra
    datetime.date(2026, 11, 8),   # Diwali
    datetime.date(2026, 11, 9),   # Diwali (day 2)
    datetime.date(2026, 11, 19),  # Guru Nanak Jayanti
    datetime.date(2026, 12, 25),  # Christmas
]


@mcp.tool()
def get_business_days(start_date: str, num_days: int) -> list[str]:
    """Return the next N business days from a given start date.

    Excludes weekends (Sat/Sun) and Indian public holidays.

    Args:
        start_date: Start date in YYYY-MM-DD format.
        num_days: Number of business days to return.

    Returns:
        List of date strings in YYYY-MM-DD format.
    """
    try:
        current = datetime.datetime.strptime(start_date, "%Y-%m-%d").date()
    except ValueError:
        current = datetime.date.today()

    holidays = set(INDIAN_HOLIDAYS_2026)
    business_days: list[str] = []

    while len(business_days) < num_days:
        current += datetime.timedelta(days=1)
        if current.weekday() < 5 and current not in holidays:
            business_days.append(current.strftime("%Y-%m-%d"))

    return business_days


# ---------------------------------------------------------------------------
# Tool 5: format_report_as_markdown
# ---------------------------------------------------------------------------
@mcp.tool()
def format_report_as_markdown(report_data: dict) -> str:
    """Format structured report data into a clean markdown document.

    Args:
        report_data: Dictionary with report sections. Expected keys:
            candidate_name, role_title, match_score, match_breakdown,
            recommendation, screening_questions, interview_slots,
            outreach_email, summary.

    Returns:
        Formatted markdown string.
    """
    lines: list[str] = []
    lines.append(f"# Hiring Manager Report")
    lines.append("")
    lines.append(f"**Candidate:** {report_data.get('candidate_name', 'N/A')}")
    lines.append(f"**Role:** {report_data.get('role_title', 'N/A')}")
    lines.append(f"**Date:** {datetime.date.today().strftime('%B %d, %Y')}")
    lines.append("")

    # Summary
    lines.append("## Candidate Summary")
    lines.append(report_data.get("summary", "No summary available."))
    lines.append("")

    # Match Score
    score = report_data.get("match_score", "N/A")
    lines.append(f"## Match Score: {score}/100")
    breakdown = report_data.get("match_breakdown", {})
    if breakdown:
        lines.append("")
        lines.append("| Criteria | Score |")
        lines.append("|---|---|")
        for key, val in breakdown.items():
            lines.append(f"| {key.replace('_', ' ').title()} | {val} |")
    lines.append("")

    # Recommendation
    rec = report_data.get("recommendation", "N/A")
    lines.append(f"## Recommendation: **{rec}**")
    lines.append("")

    # Screening Questions
    questions = report_data.get("screening_questions", [])
    if questions:
        lines.append("## Screening Questions")
        for i, q in enumerate(questions, 1):
            if isinstance(q, dict):
                lines.append(f"{i}. **{q.get('question', '')}**")
                lines.append(f"   - *What to listen for:* {q.get('what_to_listen_for', '')}")
            else:
                lines.append(f"{i}. {q}")
        lines.append("")

    # Interview Slots
    slots = report_data.get("interview_slots", [])
    if slots:
        lines.append("## Suggested Interview Slots")
        lines.append("")
        lines.append("| Date | Time | Format | Panel |")
        lines.append("|---|---|---|---|")
        for slot in slots:
            if isinstance(slot, dict):
                lines.append(
                    f"| {slot.get('date', '')} | {slot.get('time', '')} "
                    f"| {slot.get('format', '')} | {slot.get('panel_composition', '')} |"
                )
            else:
                lines.append(f"| {slot} | | | |")
        lines.append("")

    # Outreach Email
    email = report_data.get("outreach_email", "")
    if email:
        lines.append("## Draft Outreach Email")
        lines.append("")
        lines.append("```")
        lines.append(email)
        lines.append("```")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point — run as MCP stdio server
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    mcp.run(transport="stdio")
