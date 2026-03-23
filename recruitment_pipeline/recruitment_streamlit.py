"""
AI Recruitment Pipeline — Streamlit UI
========================================
Interactive interface with sidebar uploads, live pipeline status,
results dashboard, and full report viewer with PDF download.
"""

import io
import json
import os
import tempfile
import time
from typing import cast

import streamlit as st  # type: ignore
from fpdf import FPDF  # type: ignore

# Must be first Streamlit call
st.set_page_config(
    page_title="AI Recruitment Pipeline",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Import pipeline after st.set_page_config
try:
    from recruitment_pipeline.recruitment_langgraph import run_pipeline_streaming, call_mcp_tool_fast  # type: ignore
except ModuleNotFoundError:
    from recruitment_langgraph import run_pipeline_streaming, call_mcp_tool_fast  # type: ignore


# ---------------------------------------------------------------------------
# Custom CSS for premium look
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * { font-family: 'Inter', sans-serif; }

    .main { background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%); }

    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* Header */
    .hero-title {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.3rem;
    }
    .hero-subtitle {
        text-align: center;
        color: #8892b0;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    /* Glass cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 1.5rem;
        margin-bottom: 1rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.15);
    }

    /* Score display */
    .score-container {
        text-align: center;
        padding: 2rem;
    }
    .score-large {
        font-size: 5rem;
        font-weight: 700;
        line-height: 1;
    }
    .score-green { color: #00d4aa; }
    .score-yellow { color: #ffd700; }
    .score-red { color: #ff6b6b; }

    /* Tags */
    .skill-tag {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
        margin: 3px;
    }
    .tag-green {
        background: rgba(0, 212, 170, 0.15);
        color: #00d4aa;
        border: 1px solid rgba(0, 212, 170, 0.3);
    }
    .tag-red {
        background: rgba(255, 107, 107, 0.15);
        color: #ff6b6b;
        border: 1px solid rgba(255, 107, 107, 0.3);
    }
    .tag-blue {
        background: rgba(102, 126, 234, 0.15);
        color: #667eea;
        border: 1px solid rgba(102, 126, 234, 0.3);
    }

    /* Agent status */
    .agent-row {
        display: flex;
        align-items: center;
        padding: 10px 16px;
        border-radius: 10px;
        margin-bottom: 6px;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        transition: all 0.3s ease;
    }
    .agent-row.completed {
        background: rgba(0, 212, 170, 0.08);
        border-color: rgba(0, 212, 170, 0.2);
    }
    .agent-row.running {
        background: rgba(255, 215, 0, 0.08);
        border-color: rgba(255, 215, 0, 0.2);
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }
    .agent-name {
        flex: 1;
        font-weight: 500;
        color: #ccd6f6;
        font-size: 0.95rem;
    }
    .agent-icon { font-size: 1.2rem; margin-right: 12px; }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        font-size: 1.05rem;
        transition: all 0.3s ease;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.05);
        border-radius: 10px;
        border: 1px solid rgba(255,255,255,0.1);
        color: #8892b0;
        padding: 8px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white !important;
        border-color: transparent;
    }

    /* Progress bar override */
    .stProgress > div > div > div > div {
        background: linear-gradient(135deg, #667eea, #764ba2);
    }

    /* Hide default streamlit footer */
    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

AGENT_ORDER = [
    "MasterRouterAgent",
    "ResumeParserAgent",
    "JobDescriptionParserAgent",
    "JobMatchAgent",
    "ScreeningAgent",
    "OutreachAgent",
    "SchedulerAgent",
    "ReportAgent",
]

AGENT_DISPLAY_NAMES = {
    "MasterRouterAgent": "🧠 Master Router",
    "ResumeParserAgent": "📄 Resume Parser",
    "JobDescriptionParserAgent": "📋 JD Parser",
    "JobMatchAgent": "🎯 Job Matcher",
    "ScreeningAgent": "❓ Screening Generator",
    "OutreachAgent": "✉️ Outreach Drafter",
    "SchedulerAgent": "📅 Interview Scheduler",
    "ReportAgent": "📊 Report Generator",
}


def render_agent_status(agent_status: dict, current_agent: str = ""):
    """Render the agent status panel."""
    for agent in AGENT_ORDER:
        status = agent_status.get(agent, "waiting")
        display = AGENT_DISPLAY_NAMES.get(agent, agent)

        if agent == current_agent:
            icon = "⏳"
            css_class = "running"
        elif status == "completed":
            icon = "✅"
            css_class = "completed"
        else:
            icon = "⬜"
            css_class = ""

        st.markdown(
            f'<div class="agent-row {css_class}">'
            f'<span class="agent-icon">{icon}</span>'
            f'<span class="agent-name">{display}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


def get_score_class(score: float) -> str:
    if score >= 70:
        return "score-green"
    elif score >= 50:
        return "score-yellow"
    else:
        return "score-red"


def generate_pdf(report_text: str) -> bytes:
    """Convert a markdown report to PDF bytes."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Helvetica", size=11)

    for line in report_text.split("\n"):
        line = line.strip()
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 18)
            pdf.cell(0, 12, line.replace("# ", ""), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", size=11)
        elif line.startswith("## "):
            pdf.set_font("Helvetica", "B", 14)
            pdf.cell(0, 10, line.replace("## ", ""), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", size=11)
        elif line.startswith("**") and line.endswith("**"):
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 7, line.replace("**", ""), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", size=11)
        elif line.startswith("|"):
            # Table row
            pdf.set_font("Courier", size=9)
            pdf.cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", size=11)
        elif line == "```":
            continue
        elif line:
            # Prevent FPDFException from unbroken strings (e.g., URLs, hyphens) wider than the page
            words = line.split(" ")
            safe_line = " ".join(
                " ".join(w[i:i+80] for i in range(0, len(w), 80)) if len(w) > 80 else w  # type: ignore
                for w in words
            )
            # Encode/Decode to avoid unicode character crashes in standard Helvetica
            safe_line = safe_line.encode("latin-1", "replace").decode("latin-1")
            
            try:
                pdf.multi_cell(0, 6, safe_line)
            except Exception:
                pass # Fail silently instead of crashing the Streamlit server
        else:
            pdf.ln(3)

    return bytes(pdf.output())


def extract_pdf_text(uploaded_file) -> str:
    """Extract text from an uploaded PDF file."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    text = call_mcp_tool_fast("parse_pdf_document", {"file_path": tmp_path})
    os.unlink(tmp_path)
    return text if isinstance(text, str) else str(text)


# ---------------------------------------------------------------------------
# Sidebar — Input Section
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div style="text-align:center;margin-bottom:1.5rem;">'
                '<span style="font-size:2.5rem;">🎯</span></div>',
                unsafe_allow_html=True)
    st.markdown("### Upload Documents")
    st.caption("Provide a Job Description and/or Resume to analyze")

    st.markdown("---")

    # JD Input
    st.markdown("#### 📋 Job Description")
    jd_method = st.radio("Input method", ["Upload PDF", "Paste Text"], key="jd_method",
                         horizontal=True, label_visibility="collapsed")

    jd_text = ""
    if jd_method == "Upload PDF":
        jd_file = st.file_uploader("Upload JD PDF", type=["pdf"], key="jd_upload",
                                    label_visibility="collapsed")
        if jd_file:
            jd_text = extract_pdf_text(jd_file)
            st.success(f"✅ Extracted {len(jd_text)} chars")
    else:
        jd_text = st.text_area("Paste JD text", height=150, key="jd_text",
                                placeholder="Paste the job description here...",
                                label_visibility="collapsed")

    st.markdown("---")

    # Resume Input
    st.markdown("#### 📄 Resume")
    resume_method = st.radio("Input method", ["Upload PDF", "Paste Text"], key="resume_method",
                              horizontal=True, label_visibility="collapsed")

    resume_text = ""
    if resume_method == "Upload PDF":
        resume_file = st.file_uploader("Upload Resume PDF", type=["pdf"], key="resume_upload",
                                        label_visibility="collapsed")
        if resume_file:
            resume_text = extract_pdf_text(resume_file)
            st.success(f"✅ Extracted {len(resume_text)} chars")
    else:
        resume_text = st.text_area("Paste Resume text", height=150, key="resume_text",
                                    placeholder="Paste the resume here...",
                                    label_visibility="collapsed")

    st.markdown("---")

    run_btn = st.button("🚀 Run Analysis", use_container_width=True, type="primary")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<h1 class="hero-title">AI Recruitment Pipeline</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-subtitle">Multi-Agent Recruitment Analysis powered by LangGraph & MiniMax M2.5</p>',
            unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main Panel — Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3 = st.tabs(["🔄 Live Pipeline", "📊 Results Dashboard", "📝 Full Report"])

# Initialize session state
if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None
if "agent_status" not in st.session_state:
    st.session_state.agent_status = {}
if "pipeline_running" not in st.session_state:
    st.session_state.pipeline_running = False


# ---------------------------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------------------------
if run_btn:
    if not jd_text.strip() and not resume_text.strip():
        st.error("⚠️ Please provide at least a Job Description or a Resume.")
    else:
        st.session_state.pipeline_running = True
        st.session_state.agent_status = {}
        st.session_state.pipeline_result = None

        with tab1:
            st.markdown("### 🔄 Pipeline Execution")
            status_container = st.container()
            progress_bar = st.progress(0)
            current_result: dict = {}

            agent_count = len(AGENT_ORDER)
            completed: int = 0

            for event in run_pipeline_streaming(jd_text=jd_text, resume_text=resume_text):
                # event is a dict like {"NodeName": {updated_state_fields}}
                for node_name, raw_updates in event.items():
                    if isinstance(raw_updates, dict):
                        updates = cast(dict, raw_updates)
                        current_result.update(updates)
                        # Update agent status
                        new_status = cast(dict, updates.get("agent_status", {}))
                        st.session_state.agent_status.update(new_status)
                        completed += 1  # type: ignore
                        progress_bar.progress(min(completed / agent_count, 1.0))

                with status_container:
                    status_container.empty()
                    with status_container.container():
                        render_agent_status(st.session_state.agent_status)

            progress_bar.progress(1.0)
            st.session_state.pipeline_result = current_result
            st.session_state.pipeline_running = False
            st.success("✅ Pipeline completed successfully!")
            st.balloons()


# ---------------------------------------------------------------------------
# Tab 1: Live Pipeline (status view when not running)
# ---------------------------------------------------------------------------
with tab1:
    if not st.session_state.pipeline_running and not run_btn:
        if st.session_state.agent_status:
            st.markdown("### Pipeline Status")
            render_agent_status(st.session_state.agent_status)
        else:
            st.markdown("""
            <div class="glass-card" style="text-align:center;padding:3rem;">
                <p style="font-size:3rem;margin-bottom:1rem;">🚀</p>
                <h3 style="color:#ccd6f6;">Ready to Analyze</h3>
                <p style="color:#8892b0;">Upload a Job Description and/or Resume in the sidebar, then click <strong>Run Analysis</strong></p>
            </div>
            """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 2: Results Dashboard
# ---------------------------------------------------------------------------
with tab2:
    result = st.session_state.pipeline_result

    if result:
        # --- Match Score ---
        score = float(result.get("match_score", 0))
        score_class = get_score_class(score)

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown(f"""
            <div class="glass-card score-container">
                <p style="color:#8892b0;font-size:0.9rem;margin-bottom:0.5rem;">MATCH SCORE</p>
                <p class="score-large {score_class}">{score:.0f}</p>
                <p style="color:#8892b0;font-size:1.1rem;">out of 100</p>
            </div>
            """, unsafe_allow_html=True)

        # --- Skills Match ---
        breakdown = result.get("match_breakdown", {})
        skills_pct = float(breakdown.get("skills_match_percentage", 0))

        st.markdown("### Skills Analysis")
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("**Skills Match**")
            st.progress(skills_pct / 100)
            st.caption(f"{skills_pct:.0f}% match")
            st.markdown('</div>', unsafe_allow_html=True)

        with col_b:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown(f"**Experience:** {breakdown.get('experience_match', 'N/A')}")
            st.markdown('</div>', unsafe_allow_html=True)

        # Matched Skills
        strengths = breakdown.get("strengths", [])
        missing = breakdown.get("missing_skills", [])

        if strengths:
            st.markdown("#### ✅ Matched Skills & Strengths")
            tags_html = " ".join(
                f'<span class="skill-tag tag-green">{s}</span>' for s in strengths
            )
            st.markdown(tags_html, unsafe_allow_html=True)

        if missing:
            st.markdown("#### ❌ Missing Skills")
            tags_html = " ".join(
                f'<span class="skill-tag tag-red">{s}</span>' for s in missing
            )
            st.markdown(tags_html, unsafe_allow_html=True)

        st.markdown("---")

        # --- Screening Questions ---
        questions = result.get("screening_questions", [])
        if questions:
            st.markdown("### ❓ Screening Questions")
            for i, q in enumerate(questions, 1):
                if isinstance(q, dict):
                    with st.expander(f"Q{i}: {q.get('question', '')}", expanded=False):
                        cat = q.get("category", "general")
                        cat_tag = f'<span class="skill-tag tag-blue">{cat}</span>'
                        st.markdown(cat_tag, unsafe_allow_html=True)
                        st.markdown(f"**What to listen for:** {q.get('what_to_listen_for', '')}")
                else:
                    st.markdown(f"{i}. {q}")

        st.markdown("---")

        # --- Outreach Email ---
        email = result.get("outreach_email", "")
        if email:
            st.markdown("### ✉️ Outreach Email")
            # Dynamic key prevents cached state from overwriting new pipeline results
            st.text_area("Email Draft (copy below)", value=email, height=250,
                         key=f"email_display_{hash(email)}", label_visibility="collapsed")

        st.markdown("---")

        # --- Interview Slots ---
        slots = result.get("interview_slots", [])
        if slots:
            st.markdown("### 📅 Interview Slots")
            import pandas as pd  # type: ignore
            slots_data = []
            for s in slots:
                if isinstance(s, dict):
                    slots_data.append({
                        "Date": s.get("date", ""),
                        "Time": s.get("time", ""),
                        "Format": s.get("format", "").replace("_", " ").title(),
                        "Panel": s.get("panel_composition", ""),
                    })
            if slots_data:
                df = pd.DataFrame(slots_data)
                st.dataframe(df, use_container_width=True, hide_index=True)

    else:
        st.markdown("""
        <div class="glass-card" style="text-align:center;padding:3rem;">
            <p style="font-size:3rem;margin-bottom:1rem;">📊</p>
            <h3 style="color:#ccd6f6;">No Results Yet</h3>
            <p style="color:#8892b0;">Run the pipeline to see the results dashboard here.</p>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 3: Full Report
# ---------------------------------------------------------------------------
with tab3:
    result = st.session_state.pipeline_result

    if result and result.get("final_report"):
        report = result["final_report"]

        st.markdown("### 📝 Hiring Manager Report")
        st.markdown(report)

        st.markdown("---")

        # Download as PDF
        pdf_bytes = generate_pdf(report)
        candidate = result.get("candidate_name", "candidate")
        filename = f"recruitment_report_{candidate.replace(' ', '_').lower()}.pdf"

        st.download_button(
            label="📥 Download Report as PDF",
            data=pdf_bytes,
            file_name=filename,
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        st.markdown("""
        <div class="glass-card" style="text-align:center;padding:3rem;">
            <p style="font-size:3rem;margin-bottom:1rem;">📝</p>
            <h3 style="color:#ccd6f6;">Report Not Generated</h3>
            <p style="color:#8892b0;">Complete the pipeline analysis to generate the full hiring manager report.</p>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#4a5568;font-size:0.8rem;">'
    'AI Recruitment Pipeline • Powered by LangGraph & MiniMax M2.5 Cloud • 2026'
    '</p>',
    unsafe_allow_html=True,
)
