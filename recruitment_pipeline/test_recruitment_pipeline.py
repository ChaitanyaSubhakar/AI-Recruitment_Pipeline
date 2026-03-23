"""
AI Recruitment Pipeline — DeepEval Test Suite
===============================================
Tests for each agent using GEval, HallucinationMetric,
AnswerRelevancyMetric, and FaithfulnessMetric.
Includes mock data unit tests and one end-to-end integration test.
"""

import json
import os
import sys
import pytest  # type: ignore

from deepeval import assert_test  # type: ignore
from deepeval.metrics import (  # type: ignore
    GEval,
    HallucinationMetric,
    AnswerRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams  # type: ignore

# Add parent dir to path so we can import pipeline modules
sys.path.insert(0, os.path.dirname(__file__))

try:
    # Standard Pylance resolution relative to Workspace root
    from recruitment_pipeline.recruitment_langgraph import (  # type: ignore
        resume_parser_agent,
        job_match_agent,
        screening_agent,
        outreach_agent,
        report_agent,
        run_pipeline,
        RecruitmentState,
    )
except ModuleNotFoundError:
    # Runtime execution resolution relative to current script directory
    from recruitment_langgraph import (  # type: ignore
        resume_parser_agent,
        job_match_agent,
        screening_agent,
        outreach_agent,
        report_agent,
        run_pipeline,
        RecruitmentState,
    )


# ---------------------------------------------------------------------------
# Mock Data
# ---------------------------------------------------------------------------

MOCK_RESUME_TEXT = """
Priya Mehta
Email: priya.mehta@email.com
Phone: +91-9988776655

Senior Software Engineer with 6 years of experience in backend development.

Current Role: Senior Backend Developer at Flipkart

Skills: Python, Java, Django, Flask, REST APIs, PostgreSQL, MongoDB, 
Docker, Kubernetes, AWS, CI/CD, Redis, Kafka, Microservices, Git

Education: 
- M.Tech Computer Science, IIIT Hyderabad (2020)
- B.Tech Information Technology, NIT Trichy (2018)

Previous Companies:
- Flipkart (2022-present)
- Amazon India (2020-2022)
- Zoho Corporation (2018-2020)
"""

MOCK_JD_TEXT = """
Senior Python Developer at DataVista Analytics
Location: Hyderabad, India

About the Role:
We are looking for a Senior Python Developer to join our growing engineering team.

Required Skills: Python, Django, REST APIs, PostgreSQL, Docker, AWS, Microservices
Preferred Skills: Kubernetes, Kafka, GraphQL, Redis, Elasticsearch
Minimum Experience: 5 years

Key Responsibilities:
- Design and develop scalable microservices architecture
- Build and maintain RESTful APIs
- Optimize database performance and queries
- Implement CI/CD pipelines
- Mentor junior developers and conduct code reviews
- Collaborate with data science team on ML model deployment
"""

MOCK_RESUME_PARSED = {
    "candidate_name": "Priya Mehta",
    "email": "priya.mehta@email.com",
    "phone": "+91-9988776655",
    "years_of_experience": 6,
    "current_role": "Senior Backend Developer",
    "skills": ["Python", "Java", "Django", "Flask", "REST APIs", "PostgreSQL",
               "MongoDB", "Docker", "Kubernetes", "AWS", "CI/CD", "Redis",
               "Kafka", "Microservices", "Git"],
    "education": ["M.Tech Computer Science, IIIT Hyderabad",
                   "B.Tech Information Technology, NIT Trichy"],
    "previous_companies": ["Flipkart", "Amazon India", "Zoho Corporation"],
}

MOCK_JD_PARSED = {
    "role_title": "Senior Python Developer",
    "company_name": "DataVista Analytics",
    "location": "Hyderabad, India",
    "required_skills": ["Python", "Django", "REST APIs", "PostgreSQL",
                         "Docker", "AWS", "Microservices"],
    "preferred_skills": ["Kubernetes", "Kafka", "GraphQL", "Redis", "Elasticsearch"],
    "min_experience_years": 5,
    "responsibilities": [
        "Design and develop scalable microservices architecture",
        "Build and maintain RESTful APIs",
        "Optimize database performance",
        "Implement CI/CD pipelines",
        "Mentor junior developers",
        "Collaborate with data science team",
    ],
}

MOCK_MATCH_BREAKDOWN = {
    "overall_score": 82,
    "skills_match_percentage": 85.7,
    "experience_match": "Candidate has 6 years — meets 5-year minimum requirement",
    "missing_skills": ["GraphQL", "Elasticsearch"],
    "strengths": ["Python", "Django", "REST APIs", "Microservices", "Docker", "AWS"],
}


def _build_state(**overrides) -> RecruitmentState:
    """Build a mock RecruitmentState with defaults."""
    base: RecruitmentState = {
        "jd_raw": MOCK_JD_TEXT,
        "resume_raw": MOCK_RESUME_TEXT,
        "jd_parsed": MOCK_JD_PARSED,
        "resume_parsed": MOCK_RESUME_PARSED,
        "match_score": 82.0,
        "match_breakdown": MOCK_MATCH_BREAKDOWN,
        "screening_questions": [],
        "outreach_email": "",
        "interview_slots": [],
        "final_report": "",
        "route": "full_pipeline",
        "candidate_name": "Priya Mehta",
        "agent_status": {},
        "error": "",
    }
    base.update(overrides)
    return base


# ============================================================================
# Test 1: ResumeParserAgent
# ============================================================================

class TestResumeParserAgent:
    """Tests for ResumeParserAgent output quality."""

    def test_geval_fields_extracted(self):
        """GEval: Checks all 8 fields are correctly extracted from resume."""
        state = _build_state(resume_parsed={}, candidate_name="")
        result = resume_parser_agent(state)
        parsed = result.get("resume_parsed", {})

        actual_output = json.dumps(parsed, indent=2)

        test_case = LLMTestCase(
            input=MOCK_RESUME_TEXT,
            actual_output=actual_output,
        )

        metric = GEval(
            name="Resume Field Extraction",
            criteria=(
                "The output must be a valid JSON containing all 8 required fields: "
                "candidate_name, email, phone, years_of_experience, current_role, "
                "skills (list), education (list), previous_companies (list). "
                "Each field must contain relevant data extracted from the input resume. "
                "candidate_name should not be empty or 'Unknown'."
            ),
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.7,
        )

        assert_test(test_case, [metric])

    def test_hallucination(self):
        """HallucinationMetric: Output must match resume content."""
        state = _build_state(resume_parsed={}, candidate_name="")
        result = resume_parser_agent(state)
        parsed = result.get("resume_parsed", {})

        actual_output = json.dumps(parsed, indent=2)

        test_case = LLMTestCase(
            input=MOCK_RESUME_TEXT,
            actual_output=actual_output,
            context=[MOCK_RESUME_TEXT],
        )

        metric = HallucinationMetric(threshold=0.7)
        assert_test(test_case, [metric])


# ============================================================================
# Test 2: JobMatchAgent
# ============================================================================

class TestJobMatchAgent:
    """Tests for JobMatchAgent scoring accuracy."""

    def test_geval_score_numeric(self):
        """GEval: Score must be numeric 0-100."""
        state = _build_state()
        result = job_match_agent(state)
        breakdown = result.get("match_breakdown", {})

        actual_output = json.dumps(breakdown, indent=2)

        test_case = LLMTestCase(
            input=f"JD: {json.dumps(MOCK_JD_PARSED)}\nResume: {json.dumps(MOCK_RESUME_PARSED)}",
            actual_output=actual_output,
        )

        metric = GEval(
            name="Numeric Score Validation",
            criteria=(
                "The output must contain an 'overall_score' field with a numeric value "
                "between 0 and 100. The 'skills_match_percentage' must also be numeric 0-100. "
                "Both values should be reasonable given the input data."
            ),
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.7,
        )

        assert_test(test_case, [metric])

    def test_geval_missing_skills_valid(self):
        """GEval: Missing skills must reference actual JD requirements."""
        state = _build_state()
        result = job_match_agent(state)
        breakdown = result.get("match_breakdown", {})

        actual_output = json.dumps(breakdown, indent=2)

        test_case = LLMTestCase(
            input=f"Required skills from JD: {json.dumps(MOCK_JD_PARSED.get('required_skills', []))}",
            actual_output=actual_output,
        )

        metric = GEval(
            name="Missing Skills Validation",
            criteria=(
                "The 'missing_skills' list in the output must only contain skills that "
                "are actually mentioned in the job description requirements. No hallucinated "
                "or invented skills should appear in the missing list."
            ),
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.7,
        )

        assert_test(test_case, [metric])


# ============================================================================
# Test 3: ScreeningAgent
# ============================================================================

class TestScreeningAgent:
    """Tests for ScreeningAgent question generation."""

    def test_geval_question_count(self):
        """GEval: Must produce 5-7 questions."""
        state = _build_state()
        result = screening_agent(state)
        questions = result.get("screening_questions", [])

        actual_output = json.dumps(questions, indent=2)

        test_case = LLMTestCase(
            input=f"JD: {json.dumps(MOCK_JD_PARSED)}\nGaps: {json.dumps(MOCK_MATCH_BREAKDOWN)}",
            actual_output=actual_output,
        )

        metric = GEval(
            name="Question Count",
            criteria=(
                "The output must be a JSON array containing between 5 and 7 screening questions. "
                "Each question must have a 'question' field with meaningful text, a 'category' "
                "field (technical or behavioural), and a 'what_to_listen_for' field."
            ),
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.7,
        )

        assert_test(test_case, [metric])

    def test_answer_relevancy(self):
        """AnswerRelevancyMetric: Questions must be relevant to role and gaps."""
        state = _build_state()
        result = screening_agent(state)
        questions = result.get("screening_questions", [])

        questions_text = "\n".join(
            q.get("question", str(q)) if isinstance(q, dict) else str(q)
            for q in questions
        )

        test_case = LLMTestCase(
            input=(
                f"Generate screening questions for a {MOCK_JD_PARSED['role_title']} role. "
                f"Gaps identified: {MOCK_MATCH_BREAKDOWN.get('missing_skills', [])}"
            ),
            actual_output=questions_text,
        )

        metric = AnswerRelevancyMetric(threshold=0.6)
        assert_test(test_case, [metric])


# ============================================================================
# Test 4: OutreachAgent
# ============================================================================

class TestOutreachAgent:
    """Tests for OutreachAgent email quality."""

    def test_geval_tone_matches_score(self):
        """GEval: Email tone must match the score bracket."""
        # Test enthusiastic tone (score > 70)
        state = _build_state(match_score=82.0)
        result = outreach_agent(state)
        email = result.get("outreach_email", "")

        test_case = LLMTestCase(
            input="Match score: 82/100 (strong match — enthusiastic tone expected)",
            actual_output=email,
        )

        metric = GEval(
            name="Tone Matching",
            criteria=(
                "Given a match score of 82 (strong match), the email must have an "
                "enthusiastic and excited tone. It should express genuine interest "
                "in the candidate and excitement about their potential fit."
            ),
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.7,
        )

        assert_test(test_case, [metric])

    def test_geval_contains_name_and_role(self):
        """GEval: Email must contain candidate name and role title."""
        state = _build_state(match_score=82.0)
        result = outreach_agent(state)
        email = result.get("outreach_email", "")

        test_case = LLMTestCase(
            input=f"Candidate: Priya Mehta, Role: Senior Python Developer",
            actual_output=email,
        )

        metric = GEval(
            name="Name and Role Presence",
            criteria=(
                "The email must explicitly contain the candidate's name 'Priya Mehta' "
                "and the role title 'Senior Python Developer'. Both must appear in the "
                "email body, not just implied."
            ),
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.7,
        )

        assert_test(test_case, [metric])


# ============================================================================
# Test 5: ReportAgent
# ============================================================================

class TestReportAgent:
    """Tests for ReportAgent completeness and faithfulness."""

    def test_geval_all_sections_present(self):
        """GEval: All sections must be present in the final report."""
        state = _build_state(
            screening_questions=[
                {"question": "Tell me about your Python experience",
                 "category": "technical",
                 "what_to_listen_for": "Depth of Python knowledge"},
            ],
            outreach_email="Subject: Exciting Opportunity\n\nDear Priya...",
            interview_slots=[
                {"date": "2026-03-20", "time": "10:00 AM",
                 "format": "technical_round", "panel_composition": "Tech Lead"},
            ],
        )
        result = report_agent(state)
        report = result.get("final_report", "")

        test_case = LLMTestCase(
            input="Generate a complete hiring manager report with all sections",
            actual_output=report,
        )

        metric = GEval(
            name="Report Completeness",
            criteria=(
                "The report must include ALL of these sections: "
                "1) Candidate summary/overview, "
                "2) Match score with breakdown, "
                "3) Recommendation (Proceed/Hold/Reject), "
                "4) Screening questions, "
                "5) Interview slots/schedule, "
                "6) Outreach email draft. "
                "Do NOT penalize if 'strengths', 'weaknesses', or 'interview feedback' are missing. "
                "Only check for these exact 6 sections."
            ),
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.4,
        )

        assert_test(test_case, [metric])

    def test_faithfulness(self):
        """FaithfulnessMetric: Report must be grounded in agent outputs."""
        state = _build_state(
            screening_questions=[
                {"question": "Describe your microservices experience",
                 "category": "technical",
                 "what_to_listen_for": "Practical implementation details"},
            ],
            outreach_email="Dear Priya, we'd love to interview you...",
            interview_slots=[
                {"date": "2026-03-20", "time": "10:00 AM",
                 "format": "technical", "panel_composition": "Engineering Lead"},
            ],
        )
        result = report_agent(state)
        report = result.get("final_report", "")

        context = [
            f"Candidate: Priya Mehta",
            f"Match Score: 82/100",
            f"Resume: {json.dumps(MOCK_RESUME_PARSED)}",
            f"JD: {json.dumps(MOCK_JD_PARSED)}",
            f"Breakdown: {json.dumps(MOCK_MATCH_BREAKDOWN)}",
        ]

        test_case = LLMTestCase(
            input="Generate hiring manager report based on pipeline data",
            actual_output=report,
            retrieval_context=context,
        )

        metric = FaithfulnessMetric(threshold=0.6)
        assert_test(test_case, [metric])


# ============================================================================
# End-to-End Integration Test
# ============================================================================

class TestEndToEnd:
    """Full pipeline integration test with sample JD and resume."""

    def test_full_pipeline(self):
        """Run complete pipeline and verify all outputs are populated."""
        result = run_pipeline(jd_text=MOCK_JD_TEXT, resume_text=MOCK_RESUME_TEXT)

        # Verify all fields are populated
        assert result.get("route") == "full_pipeline"
        assert result.get("candidate_name"), "Candidate name should be extracted"
        assert isinstance(result.get("resume_parsed"), dict)
        assert isinstance(result.get("jd_parsed"), dict)
        assert 0 <= result.get("match_score", -1) <= 100
        assert isinstance(result.get("match_breakdown"), dict)
        assert isinstance(result.get("screening_questions"), list)
        assert len(result.get("screening_questions", [])) >= 1
        assert result.get("outreach_email", "").strip(), "Outreach email should not be empty"
        assert isinstance(result.get("interview_slots"), list)
        assert len(result.get("interview_slots", [])) >= 1
        assert result.get("final_report", "").strip(), "Final report should not be empty"

        # Verify structured data quality
        resume = result["resume_parsed"]
        assert resume.get("skills"), "Skills list should be populated"

        jd = result["jd_parsed"]
        assert jd.get("required_skills"), "Required skills should be parsed"

        breakdown = result["match_breakdown"]
        assert "overall_score" in breakdown or "skills_match_percentage" in breakdown

    def test_jd_only_pipeline(self):
        """Test JD-only routing path."""
        result = run_pipeline(jd_text=MOCK_JD_TEXT, resume_text="")

        assert result.get("route") == "jd_only"
        assert isinstance(result.get("jd_parsed"), dict)
        assert result.get("final_report", "").strip()

    def test_resume_only_pipeline(self):
        """Test resume-only routing path."""
        result = run_pipeline(jd_text="", resume_text=MOCK_RESUME_TEXT)

        assert result.get("route") == "resume_only"
        assert isinstance(result.get("resume_parsed"), dict)
        assert result.get("candidate_name")
        assert result.get("final_report", "").strip()


# ============================================================================
# Run with: deepeval test run test_recruitment_pipeline.py -v
# or: pytest test_recruitment_pipeline.py -v
# ============================================================================
