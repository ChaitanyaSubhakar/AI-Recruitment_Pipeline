"""
AI Recruitment Pipeline — LangGraph Multi-Agent Pipeline
=========================================================
Stateful graph with 8 agent nodes, conditional routing,
MCP tool integration, and Pydantic structured outputs.

Model: MiniMax M2.5 cloud via Ollama
"""

from __future__ import annotations

import datetime
import json
import os
from typing import Any, TypedDict, cast  # type: ignore

from dotenv import load_dotenv  # type: ignore
from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore
from langchain_ollama import ChatOllama  # type: ignore
from langgraph.graph import END, START, StateGraph  # type: ignore
from pydantic import BaseModel, Field  # type: ignore
load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "minimax-m2.5:cloud")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MCP_TOOLS_SCRIPT = os.path.join(os.path.dirname(__file__), "recruitment_mcp_tools.py")

# ---------------------------------------------------------------------------
# LLM Helper
# ---------------------------------------------------------------------------

def get_llm(temperature: float = 0.3) -> ChatOllama:
    """Return a ChatOllama instance configured for MiniMax M2.5 cloud."""
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
    )


# ---------------------------------------------------------------------------
# Pydantic Models for Structured Agent Outputs
# ---------------------------------------------------------------------------

class ParsedResume(BaseModel):
    """Structured resume data extracted by ResumeParserAgent."""
    candidate_name: str = Field(default="Unknown", description="Full name of the candidate")
    email: str = Field(default="", description="Email address")
    phone: str = Field(default="", description="Phone number")
    years_of_experience: float = Field(default=0, description="Total years of professional experience")
    current_role: str = Field(default="", description="Current job title / role")
    skills: list[str] = Field(default_factory=list, description="List of technical and soft skills")
    education: list[str] = Field(default_factory=list, description="Education qualifications")
    previous_companies: list[str] = Field(default_factory=list, description="List of previous employers")


class ParsedJobDescription(BaseModel):
    """Structured JD data extracted by JobDescriptionParserAgent."""
    role_title: str = Field(default="", description="Job role title")
    company_name: str = Field(default="", description="Hiring company name")
    location: str = Field(default="", description="Job location")
    required_skills: list[str] = Field(default_factory=list, description="Must-have skills")
    preferred_skills: list[str] = Field(default_factory=list, description="Nice-to-have skills")
    min_experience_years: float = Field(default=0, description="Minimum years of experience required")
    responsibilities: list[str] = Field(default_factory=list, description="Key responsibilities")


class MatchBreakdown(BaseModel):
    """Detailed match breakdown produced by JobMatchAgent."""
    overall_score: float = Field(default=0, ge=0, le=100)
    skills_match_percentage: float = Field(default=0, ge=0, le=100)
    experience_match: str = Field(default="", description="Experience comparison summary")
    missing_skills: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)


class ScreeningQuestion(BaseModel):
    """A single screening question with guidance."""
    question: str = Field(description="The screening question")
    category: str = Field(default="general", description="technical or behavioural")
    what_to_listen_for: str = Field(default="", description="Brief note on ideal answer signals")


class InterviewSlot(BaseModel):
    """A suggested interview time slot."""
    date: str = Field(description="Date in YYYY-MM-DD")
    time: str = Field(description="Suggested time, e.g. '10:00 AM - 11:00 AM'")
    format: str = Field(description="Interview format: phone_screen / technical_round / panel_interview")
    panel_composition: str = Field(default="", description="Suggested interviewers")


# ---------------------------------------------------------------------------
# Shared Pipeline State (TypedDict)
# ---------------------------------------------------------------------------

class RecruitmentState(TypedDict, total=False):
    jd_raw: str
    resume_raw: str
    jd_parsed: dict
    resume_parsed: dict
    match_score: float
    match_breakdown: dict
    screening_questions: list
    outreach_email: str
    interview_slots: list
    final_report: str
    route: str
    candidate_name: str
    agent_status: dict          # tracks per-agent completion for UI
    error: str                  # captures any errors


# ---------------------------------------------------------------------------
# MCP Tool Invocation Helper
# ---------------------------------------------------------------------------

def call_mcp_tool(tool_name: str, arguments: dict) -> Any:
    """Call an MCP tool by spawning the tools server via stdio.

    This is a simplified synchronous call: we write a JSON-RPC request
    to the subprocess stdin and read the response from stdout.
    For production use, consider the async MCP client SDK.
    """
    # Fallback: directly import and call the tool functions
    # This avoids subprocess overhead and MCP protocol complexity
    # while keeping the tools in a separate file as required.
    try:
        # Dynamically import the tools module
        import importlib.util
        spec = importlib.util.spec_from_file_location("recruitment_mcp_tools", MCP_TOOLS_SCRIPT)
        if spec is None:
            return {"error": "ModuleSpec not found"}
        if spec.loader is None:
            return {"error": "Module loader not found"}
        tools_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tools_module)  # type: ignore

        func = getattr(tools_module, tool_name, None)
        if func is None:
            return {"error": f"Tool '{tool_name}' not found"}

        result = func(**arguments)
        return result
    except Exception as exc:
        return {"error": f"MCP tool call failed: {exc}"}


# Cached module reference for performance
_mcp_module = None

def _get_mcp_module():
    global _mcp_module
    if _mcp_module is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("recruitment_mcp_tools", MCP_TOOLS_SCRIPT)
        if spec is None:
            raise ImportError("ModuleSpec not found")
        if spec.loader is None:
            raise ImportError("Module loader not found")
        _mcp_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_mcp_module)  # type: ignore
    return _mcp_module


def call_mcp_tool_fast(tool_name: str, arguments: dict) -> Any:
    """Faster MCP tool call using cached module import."""
    try:
        mod = _get_mcp_module()
        func = getattr(mod, tool_name, None)
        if func is None:
            return {"error": f"Tool '{tool_name}' not found"}
        return func(**arguments)
    except Exception as exc:
        return {"error": f"MCP tool call failed: {exc}"}


# ---------------------------------------------------------------------------
# Utility: safe LLM call with retry
# ---------------------------------------------------------------------------

def llm_invoke(system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
    """Invoke the LLM with a system + user message and return text."""
    llm = get_llm(temperature=temperature)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as exc:
        return f"LLM Error: {exc}"


def parse_json_from_llm(raw_text: Any) -> dict | list:
    """Extract JSON from LLM response that may contain markdown fences."""
    text: str = str(raw_text).strip()
    # Strip markdown code fences
    if text.startswith("```"):
        lines: list[str] = text.split("\n")
        # Remove first and last lines if they are fences
        if lines and lines[0].startswith("```"):
            lines.pop(0)
        if lines and lines[-1].strip() == "```":
            lines.pop()
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON in the text
        import re
        json_match = re.search(r'[\[{].*[\]}]', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        return {}


def update_agent_status(state: dict, agent_name: str, status: str) -> dict:
    """Update the agent_status dict in state."""
    agent_status = dict(state.get("agent_status", {}))
    agent_status[agent_name] = status
    return agent_status


# ---------------------------------------------------------------------------
# Agent 1: MasterRouterAgent
# ---------------------------------------------------------------------------

def master_router_agent(state: dict) -> dict:
    """Analyse inputs and decide routing: full_pipeline, jd_only, or resume_only."""
    has_jd = bool(cast(str, state.get("jd_raw", "")).strip())
    has_resume = bool(cast(str, state.get("resume_raw", "")).strip())

    if has_jd and has_resume:
        route = "full_pipeline"
    elif has_jd:
        route = "jd_only"
    elif has_resume:
        route = "resume_only"
    else:
        route = "full_pipeline"  # default

    return {
        "route": route,
        "agent_status": update_agent_status(state, "MasterRouterAgent", "completed"),
    }


# ---------------------------------------------------------------------------
# Agent 2: ResumeParserAgent
# ---------------------------------------------------------------------------

def resume_parser_agent(state: dict) -> dict:
    """Extract structured data from the resume text."""
    resume_raw = cast(str, state.get("resume_raw", ""))
    if not resume_raw.strip():
        return {
            "resume_parsed": {},
            "candidate_name": "Unknown",
            "agent_status": update_agent_status(state, "ResumeParserAgent", "completed"),
        }

    system_prompt = """You are an expert resume parser. Extract structured information from the resume text provided.
You MUST return a valid JSON object with exactly these keys:
{
    "candidate_name": "string - full name",
    "email": "string - email address or empty string",
    "phone": "string - phone number or empty string",
    "years_of_experience": number,
    "current_role": "string - current job title",
    "skills": ["list", "of", "skills"],
    "education": ["list of education qualifications"],
    "previous_companies": ["list of company names"]
}
If a field is not found in the resume, use an empty string or empty list as appropriate.
Return ONLY the JSON object, no other text."""

    result_text = llm_invoke(system_prompt, f"Parse this resume:\n\n{resume_raw}")
    parsed = parse_json_from_llm(result_text)

    try:
        parsed_dict = cast(dict, parsed)
        resume = ParsedResume(**parsed_dict)
        resume_dict = resume.model_dump()
    except Exception:
        resume_dict = parsed if isinstance(parsed, dict) else {}

    candidate_name = resume_dict.get("candidate_name", "Unknown")

    return {
        "resume_parsed": resume_dict,
        "candidate_name": candidate_name,
        "agent_status": update_agent_status(state, "ResumeParserAgent", "completed"),
    }


# ---------------------------------------------------------------------------
# Agent 3: JobDescriptionParserAgent
# ---------------------------------------------------------------------------

def jd_parser_agent(state: dict) -> dict:
    """Extract structured data from the job description text."""
    jd_raw = cast(str, state.get("jd_raw", ""))
    if not jd_raw.strip():
        return {
            "jd_parsed": {},
            "agent_status": update_agent_status(state, "JobDescriptionParserAgent", "completed"),
        }

    system_prompt = """You are an expert job description parser. Extract structured information from the JD text.
You MUST return a valid JSON object with exactly these keys:
{
    "role_title": "string",
    "company_name": "string",
    "location": "string",
    "required_skills": ["list of must-have skills"],
    "preferred_skills": ["list of nice-to-have skills"],
    "min_experience_years": number,
    "responsibilities": ["list of key responsibilities"]
}
If a field is not found, use an empty string or empty list.
Return ONLY the JSON object, no other text."""

    result_text = llm_invoke(system_prompt, f"Parse this job description:\n\n{jd_raw}")
    parsed = parse_json_from_llm(result_text)

    try:
        parsed_dict = cast(dict, parsed)
        jd = ParsedJobDescription(**parsed_dict)
        jd_dict = jd.model_dump()
    except Exception:
        jd_dict = parsed if isinstance(parsed, dict) else {}

    return {
        "jd_parsed": jd_dict,
        "agent_status": update_agent_status(state, "JobDescriptionParserAgent", "completed"),
    }


# ---------------------------------------------------------------------------
# Agent 4: JobMatchAgent
# ---------------------------------------------------------------------------

def job_match_agent(state: dict) -> dict:
    """Score the candidate against the JD on a 0-100 scale."""
    resume_parsed = cast(dict, state.get("resume_parsed", {}))
    jd_parsed = cast(dict, state.get("jd_parsed", {}))

    # Use MCP tool for skill matching
    required_skills = jd_parsed.get("required_skills", [])
    candidate_skills = resume_parsed.get("skills", [])
    skill_match = call_mcp_tool_fast("calculate_match_score", {
        "required_skills": required_skills,
        "candidate_skills": candidate_skills,
    })

    system_prompt = """You are an expert recruitment analyst. Score the candidate against the job description.
Consider: skills match, experience alignment, education relevance, and overall fit.

You MUST return a valid JSON object with exactly these keys:
{
    "overall_score": number (0-100),
    "skills_match_percentage": number (0-100),
    "experience_match": "string describing experience alignment",
    "missing_skills": ["list of REQUIRED skills from the JD that the candidate lacks"],
    "strengths": ["list of candidate strengths relevant to this role"]
}
Return ONLY the JSON object, no other text."""

    user_prompt = f"""Job Description (parsed):
{json.dumps(jd_parsed, indent=2)}

Candidate Resume (parsed):
{json.dumps(resume_parsed, indent=2)}

Skill Match Analysis (from tool):
{json.dumps(skill_match, indent=2)}

Provide your overall assessment as a JSON object."""

    result_text = llm_invoke(system_prompt, user_prompt)
    parsed = parse_json_from_llm(result_text)

    try:
        parsed_dict = cast(dict, parsed)
        breakdown = MatchBreakdown(**parsed_dict)
        breakdown_dict = breakdown.model_dump()
    except Exception:
        breakdown_dict = parsed if isinstance(parsed, dict) else {}

    overall_score = float(breakdown_dict.get("overall_score", 0))

    return {
        "match_score": overall_score,
        "match_breakdown": breakdown_dict,
        "agent_status": update_agent_status(state, "JobMatchAgent", "completed"),
    }


# ---------------------------------------------------------------------------
# Agent 5: ScreeningAgent
# ---------------------------------------------------------------------------

def screening_agent(state: dict) -> dict:
    """Generate 5-7 role-specific screening questions based on gaps."""
    jd_parsed = cast(dict, state.get("jd_parsed", {}))
    resume_parsed = cast(dict, state.get("resume_parsed", {}))
    match_breakdown = cast(dict, state.get("match_breakdown", {}))

    system_prompt = """You are an expert technical recruiter. Generate 5-7 screening questions for this candidate.
Questions must be based on the gaps between the candidate's profile and the job requirements.
Include a mix of technical and behavioural questions.

You MUST return a valid JSON array of objects, each with these keys:
[
    {
        "question": "The screening question",
        "category": "technical" or "behavioural",
        "what_to_listen_for": "Brief note on what a good answer includes"
    }
]
Return ONLY the JSON array, no other text."""

    user_prompt = f"""Job Description:
{json.dumps(jd_parsed, indent=2)}

Candidate Profile:
{json.dumps(resume_parsed, indent=2)}

Match Analysis:
{json.dumps(match_breakdown, indent=2)}

Generate targeted screening questions based on the gaps identified."""

    result_text = llm_invoke(system_prompt, user_prompt)
    parsed = parse_json_from_llm(result_text)

    questions = []
    if isinstance(parsed, list):
        for item in parsed:
            try:
                q = ScreeningQuestion(**item)
                questions.append(q.model_dump())
            except Exception:
                if isinstance(item, dict):
                    questions.append(item)
    elif isinstance(parsed, dict) and "questions" in parsed:
        for item in parsed["questions"]:
            try:
                q = ScreeningQuestion(**item)
                questions.append(q.model_dump())
            except Exception:
                if isinstance(item, dict):
                    questions.append(item)

    return {
        "screening_questions": questions,
        "agent_status": update_agent_status(state, "ScreeningAgent", "completed"),
    }


# ---------------------------------------------------------------------------
# Agent 6: OutreachAgent
# ---------------------------------------------------------------------------

def outreach_agent(state: dict) -> dict:
    """Draft a personalised candidate outreach email based on match score."""
    match_score = float(state.get("match_score", 0))  # type: ignore
    candidate_name = state.get("candidate_name", "Candidate")
    jd_parsed = cast(dict, state.get("jd_parsed", {}))
    resume_parsed = cast(dict, state.get("resume_parsed", {}))
    role_title = jd_parsed.get("role_title", "the role")
    company_name = jd_parsed.get("company_name", "our company")

    if match_score > 70:  # type: ignore
        tone = "enthusiastic and excited — this is a strong match"
        email_type = "enthusiastic offer to interview"
    elif match_score < 50:  # type: ignore
        tone = "polite and respectful — this is a decline"
        email_type = "polite decline email"
    else:
        tone = "professional and encouraging — this is borderline, invite for screening"
        email_type = "screening invitation email"

    system_prompt = f"""You are an expert recruitment communications specialist.
Draft a {email_type} to the candidate.

Tone: {tone}
- You MUST address the candidate by their actual name: {candidate_name}
- You MUST mention the specific role: {role_title}
- You MUST mention the company: {company_name}
- The email should be professional, personalised, and human-sounding
- Include a subject line

Return the complete email as plain text (not JSON). Include Subject line at the top."""

    match_breakdown = cast(dict, state.get("match_breakdown", {}))
    missing_skills = cast(list, match_breakdown.get("missing_skills", []))
    candidate_skills = cast(list, resume_parsed.get("skills", []))

    user_prompt = f"""Candidate: {candidate_name}
Role: {role_title} at {company_name}
Match Score: {match_score}/100
Candidate Skills: {', '.join(candidate_skills)}
Missing Skills: {', '.join(missing_skills)}

Draft the email now."""

    email_text = llm_invoke(system_prompt, user_prompt, temperature=0.5)

    return {
        "outreach_email": email_text,
        "agent_status": update_agent_status(state, "OutreachAgent", "completed"),
    }


# ---------------------------------------------------------------------------
# Agent 7: SchedulerAgent
# ---------------------------------------------------------------------------

def scheduler_agent(state: dict) -> dict:
    """Suggest 3 interview time slots and appropriate format."""
    resume_parsed = cast(dict, state.get("resume_parsed", {}))
    jd_parsed = cast(dict, state.get("jd_parsed", {}))
    years_exp = resume_parsed.get("years_of_experience", 0)

    # Get next 5 business days using MCP tool
    today = datetime.date.today().strftime("%Y-%m-%d")
    business_days = call_mcp_tool_fast("get_business_days", {
        "start_date": today,
        "num_days": 5,
    })

    # Determine interview format based on seniority
    if years_exp >= 10:
        suggested_format = "panel_interview"
        panel = "VP of Engineering, Senior Tech Lead, HR Director"
    elif years_exp >= 5:
        suggested_format = "technical_round"
        panel = "Tech Lead, Senior Developer, HR Manager"
    else:
        suggested_format = "phone_screen"
        panel = "Recruiter, Team Lead"

    role_title = jd_parsed.get("role_title", "the role")

    system_prompt = f"""You are a recruitment scheduling assistant.
Suggest exactly 3 interview time slots for a {role_title} position.

Available business days: {json.dumps(business_days)}
Suggested format: {suggested_format}
Suggested panel: {panel}

You MUST return a valid JSON array of exactly 3 objects:
[
    {{
        "date": "YYYY-MM-DD",
        "time": "HH:MM AM - HH:MM PM",
        "format": "{suggested_format}",
        "panel_composition": "{panel}"
    }}
]
Choose 3 different days from the available business days. Suggest reasonable interview times (9 AM - 5 PM).
Return ONLY the JSON array, no other text."""

    result_text = llm_invoke(system_prompt, f"Schedule interviews. Business days: {business_days}")
    parsed = parse_json_from_llm(result_text)

    slots: list[dict[str, Any]] = []
    if isinstance(parsed, list):
        for i in range(min(3, len(parsed))):
            item = parsed[i]
            try:
                parsed_dict = cast(dict, item)
                slot = InterviewSlot(**parsed_dict)
                slots.append(slot.model_dump())
            except Exception:
                if isinstance(item, dict):
                    slots.append(item)

    # Fallback if LLM didn't produce valid slots
    if len(slots) < 3 and isinstance(business_days, list):
        time_options = ["10:00 AM - 11:00 AM", "2:00 PM - 3:00 PM", "11:00 AM - 12:00 PM"]
        for i in range(min(3, len(business_days))):
            day = business_days[i]
            if i >= len(slots):
                slots.append({
                    "date": day,
                    "time": time_options[i % len(time_options)],
                    "format": suggested_format,
                    "panel_composition": panel,
                })

    return {
        "interview_slots": [slots[i] for i in range(min(3, len(slots)))],
        "agent_status": update_agent_status(state, "SchedulerAgent", "completed"),
    }


# ---------------------------------------------------------------------------
# Agent 8: ReportAgent
# ---------------------------------------------------------------------------

def report_agent(state: dict) -> dict:
    """Generate a complete hiring manager report consolidating all agent outputs."""
    match_score = state.get("match_score", 0)
    candidate_name = state.get("candidate_name", "Unknown")
    resume_parsed = cast(dict, state.get("resume_parsed", {}))
    jd_parsed = cast(dict, state.get("jd_parsed", {}))
    match_breakdown = cast(dict, state.get("match_breakdown", {}))
    screening_questions = state.get("screening_questions", [])
    outreach_email = state.get("outreach_email", "")
    interview_slots = state.get("interview_slots", [])
    route = state.get("route", "full_pipeline")
    match_score = float(match_score)  # type: ignore

    # Determine recommendation
    if match_score >= 70:  # type: ignore
        recommendation = "Proceed"
    elif match_score >= 50:  # type: ignore
        recommendation = "Hold"
    else:
        recommendation = "Reject"

    # Build candidate summary via LLM
    system_prompt = """You are a senior recruitment analyst writing a hiring manager report.
Write a concise but comprehensive candidate summary paragraph (3-5 sentences).
Cover: background, key strengths, potential concerns, and overall impression.
Return ONLY the summary paragraph, no other text."""

    summary_prompt = f"""Candidate: {candidate_name}
Resume Data: {json.dumps(resume_parsed, indent=2)}
Job Description: {json.dumps(jd_parsed, indent=2)}
Match Score: {match_score}/100
Match Details: {json.dumps(match_breakdown, indent=2)}"""

    if route == "jd_only":
        candidate_summary = "No candidate resume was provided. This report contains only the parsed job description analysis."
    elif route == "resume_only":
        candidate_summary = llm_invoke(
            "Write a brief candidate profile summary based on their resume. Return only the summary text.",
            f"Resume: {json.dumps(resume_parsed, indent=2)}"
        )
    else:
        candidate_summary = llm_invoke(system_prompt, summary_prompt)

    # Use MCP tool to format the report
    role_title = jd_parsed.get("role_title", "N/A")
    report_data = {
        "candidate_name": candidate_name,
        "role_title": role_title,
        "match_score": match_score,
        "match_breakdown": match_breakdown,
        "recommendation": recommendation,
        "screening_questions": screening_questions,
        "interview_slots": interview_slots,
        "outreach_email": outreach_email,
        "summary": candidate_summary,
    }

    formatted_report = call_mcp_tool_fast("format_report_as_markdown", {
        "report_data": report_data,
    })

    if isinstance(formatted_report, dict) and "error" in formatted_report:
        # Fallback: manual formatting
        formatted_report = f"# Hiring Manager Report\n\n**Candidate:** {candidate_name}\n**Role:** {role_title}\n**Score:** {match_score}/100\n**Recommendation:** {recommendation}\n\n## Summary\n{candidate_summary}"

    return {
        "final_report": formatted_report,
        "agent_status": update_agent_status(state, "ReportAgent", "completed"),
    }


# ---------------------------------------------------------------------------
# Routing Functions
# ---------------------------------------------------------------------------

def route_after_master(state: dict) -> str:
    """Conditional routing based on MasterRouterAgent decision."""
    route = state.get("route", "full_pipeline")
    if route == "jd_only":
        return "jd_only"
    elif route == "resume_only":
        return "resume_only"
    else:
        return "full_pipeline"


def route_after_resume_parser(state: dict) -> str:
    """After ResumeParser: continue to JDParser (full) or skip to Report (resume_only)."""
    route = state.get("route", "full_pipeline")
    if route == "resume_only":
        return "report"
    return "continue"


def route_after_jd_parser(state: dict) -> str:
    """After JDParser: continue to JobMatch (full) or skip to Report (jd_only)."""
    route = state.get("route", "full_pipeline")
    if route == "jd_only":
        return "report"
    return "continue"


# ---------------------------------------------------------------------------
# Build the LangGraph
# ---------------------------------------------------------------------------

def build_recruitment_graph() -> StateGraph:
    """Construct and compile the recruitment pipeline graph."""
    graph = StateGraph(RecruitmentState)

    # Add all agent nodes
    graph.add_node("MasterRouterAgent", master_router_agent)
    graph.add_node("ResumeParserAgent", resume_parser_agent)
    graph.add_node("JobDescriptionParserAgent", jd_parser_agent)
    graph.add_node("JobMatchAgent", job_match_agent)
    graph.add_node("ScreeningAgent", screening_agent)
    graph.add_node("OutreachAgent", outreach_agent)
    graph.add_node("SchedulerAgent", scheduler_agent)
    graph.add_node("ReportAgent", report_agent)

    # Entry point
    graph.add_edge(START, "MasterRouterAgent")

    # Conditional routing from MasterRouterAgent
    graph.add_conditional_edges(
        "MasterRouterAgent",
        route_after_master,
        {
            "full_pipeline": "ResumeParserAgent",
            "jd_only": "JobDescriptionParserAgent",
            "resume_only": "ResumeParserAgent",
        },
    )

    # After ResumeParser: full → JDParser, resume_only → Report
    graph.add_conditional_edges(
        "ResumeParserAgent",
        route_after_resume_parser,
        {
            "continue": "JobDescriptionParserAgent",
            "report": "ReportAgent",
        },
    )

    # After JDParser: full → JobMatch, jd_only → Report
    graph.add_conditional_edges(
        "JobDescriptionParserAgent",
        route_after_jd_parser,
        {
            "continue": "JobMatchAgent",
            "report": "ReportAgent",
        },
    )

    # Remaining full pipeline flow
    graph.add_edge("JobMatchAgent", "ScreeningAgent")
    graph.add_edge("ScreeningAgent", "OutreachAgent")
    graph.add_edge("OutreachAgent", "SchedulerAgent")
    graph.add_edge("SchedulerAgent", "ReportAgent")
    graph.add_edge("ReportAgent", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------

def run_pipeline(jd_text: str = "", resume_text: str = "") -> dict:
    """Run the complete recruitment pipeline and return final state."""
    app = build_recruitment_graph()
    initial_state: RecruitmentState = {
        "jd_raw": jd_text,
        "resume_raw": resume_text,
        "jd_parsed": {},
        "resume_parsed": {},
        "match_score": 0.0,
        "match_breakdown": {},
        "screening_questions": [],
        "outreach_email": "",
        "interview_slots": [],
        "final_report": "",
        "route": "",
        "candidate_name": "",
        "agent_status": {},
        "error": "",
    }
    result = app.invoke(initial_state)
    return result


def run_pipeline_streaming(jd_text: str = "", resume_text: str = ""):
    """Run pipeline with streaming — yields state updates per node."""
    app = build_recruitment_graph()
    initial_state: RecruitmentState = {
        "jd_raw": jd_text,
        "resume_raw": resume_text,
        "jd_parsed": {},
        "resume_parsed": {},
        "match_score": 0.0,
        "match_breakdown": {},
        "screening_questions": [],
        "outreach_email": "",
        "interview_slots": [],
        "final_report": "",
        "route": "",
        "candidate_name": "",
        "agent_status": {},
        "error": "",
    }
    for event in app.stream(initial_state, stream_mode="updates"):
        yield event


# ---------------------------------------------------------------------------
# CLI entry point for testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample_jd = """
    Senior Python Developer at TechCorp India
    Location: Bangalore, India
    
    Required Skills: Python, Django, REST APIs, PostgreSQL, Docker, AWS
    Preferred Skills: Kubernetes, CI/CD, GraphQL, Redis
    Minimum Experience: 5 years
    
    Responsibilities:
    - Design and build scalable backend services
    - Lead code reviews and mentor junior developers
    - Work with cross-functional teams on product development
    - Ensure high availability and performance of applications
    """

    sample_resume = """
    Rahul Sharma
    Email: rahul.sharma@email.com
    Phone: +91-9876543210
    
    Senior Software Engineer with 7 years of experience
    
    Current Role: Senior Python Developer at InfoSys
    
    Skills: Python, Django, Flask, REST APIs, PostgreSQL, MySQL, Docker, 
    AWS, Git, Linux, Agile, CI/CD, Redis, Celery, RabbitMQ
    
    Education: B.Tech Computer Science, IIT Delhi (2017)
    
    Previous Companies: InfoSys (2021-present), Wipro (2019-2021), TCS (2017-2019)
    """

    print("Running AI Recruitment Pipeline...")
    print("=" * 60)
    result = run_pipeline(jd_text=sample_jd, resume_text=sample_resume)
    print("\n--- Final Report ---")
    print(result.get("final_report", "No report generated"))
    print("\n--- Match Score ---")
    print(f"{result.get('match_score', 0)}/100")
    print("\n--- Route ---")
    print(result.get("route", "unknown"))
