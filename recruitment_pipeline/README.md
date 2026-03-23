# AI Recruitment Pipeline

> **Multi-agent recruitment analysis system** powered by LangGraph, MCP tools, and MiniMax M2.5 Cloud via Ollama.

Takes a Job Description and candidate resume as input. Produces a complete recruitment package: candidate scoring, screening questions, outreach emails, interview scheduling, and a hiring manager report.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                        Streamlit UI                                  │
│  ┌──────────┐  ┌──────────────────┐  ┌────────────────────────────┐ │
│  │ Sidebar   │  │ Live Pipeline    │  │ Results    │ Full Report   │ │
│  │ JD Upload │  │ Agent Status     │  │ Dashboard  │ + PDF Export  │ │
│  │ Resume    │  │ ✅⏳⬜           │  │ Scores     │               │ │
│  │ Run Btn   │  │                  │  │ Skills     │               │ │
│  └──────────┘  └──────────────────┘  └────────────────────────────┘ │
└──────────────────────────┬───────────────────────────────────────────┘
                           │ streaming events
┌──────────────────────────▼───────────────────────────────────────────┐
│                    LangGraph Pipeline                                 │
│                                                                      │
│  START → MasterRouterAgent                                           │
│           │                                                          │
│           ├─ full_pipeline ──→ ResumeParser → JDParser → JobMatch    │
│           │                    → Screening → Outreach → Scheduler    │
│           │                    → Report → END                        │
│           │                                                          │
│           ├─ jd_only ────────→ JDParser → Report → END               │
│           │                                                          │
│           └─ resume_only ───→ ResumeParser → Report → END            │
│                                                                      │
│  Shared State: RecruitmentState (TypedDict)                          │
│  Structured Output: Pydantic models per agent                        │
└──────────────────────────┬───────────────────────────────────────────┘
                           │ tool calls
┌──────────────────────────▼───────────────────────────────────────────┐
│                    MCP Tools Layer                                    │
│  ┌─────────────────┐ ┌──────────────┐ ┌──────────────────────────┐  │
│  │ parse_pdf_doc    │ │ web_search   │ │ calculate_match_score    │  │
│  │ (PyMuPDF)        │ │ (Serper API) │ │ (skill overlap)          │  │
│  └─────────────────┘ └──────────────┘ └──────────────────────────┘  │
│  ┌─────────────────┐ ┌──────────────────────────────────────────┐   │
│  │ get_business_day │ │ format_report_as_markdown                │   │
│  │ (Indian holidays)│ │ (structured dict → markdown)             │   │
│  └─────────────────┘ └──────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Why LangGraph over LangChain

| Aspect | LangChain | LangGraph |
|--------|-----------|-----------|
| **State Management** | Manual passing between chains | Built-in typed state shared across all nodes |
| **Conditional Routing** | Requires custom router chains | Native conditional edges with simple functions |
| **Streaming** | Limited to token-level | Node-level streaming — perfect for UI status updates |
| **Graph Visibility** | Opaque chain execution | Visual graph with clear data flow |
| **Error Recovery** | Difficult to retry specific steps | Can checkpoint and resume from any node |

LangGraph gives us **stateful execution with conditional branching**, which is essential for routing between full/JD-only/resume-only pipelines without duplicating logic.

---

## MCP Tool Separation

The MCP (Model Context Protocol) tools live in `recruitment_mcp_tools.py` — a separate file that can run as a standalone FastMCP server via stdio.

**Why separate?**
- **Reusability**: Tools can be used by any MCP-compatible client
- **Testing**: Tools are independently testable without LLM overhead
- **Security**: PDF parsing and web calls are isolated from the LLM agent logic
- **Scalability**: Tools can be deployed as a separate service in production

---

## File Structure

```
recruitment_pipeline/
├── recruitment_langgraph.py      # Main LangGraph pipeline (8 agents)
├── recruitment_mcp_tools.py      # MCP tools server (FastMCP)
├── recruitment_streamlit.py      # Streamlit UI (3-tab layout)
├── test_recruitment_pipeline.py  # DeepEval test suite
├── generate_sample_pdfs.py       # Script to generate sample PDFs
├── sample_jd.pdf                 # Sample job description
├── sample_resume.pdf             # Sample candidate resume
├── requirements.txt              # Python dependencies
├── .env                          # API keys (not committed)
└── README.md                     # This file
```

---

## Setup & Running

### Prerequisites
- Python 3.10+
- Ollama installed and running

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Pull the Model
```bash
ollama pull minimax-m2.5:cloud
```

### 3. Configure Environment
Edit `.env` with your API keys:
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=minimax-m2.5:cloud
SERPER_API_KEY=your_key_here  # optional
```

### 4. Generate Sample PDFs
```bash
python generate_sample_pdfs.py
```

### 5. Run Streamlit UI
```bash
streamlit run recruitment_streamlit.py
```

### 6. Run Pipeline (CLI)
```bash
python recruitment_langgraph.py
```

---

## Running the DeepEval Test Suite

```bash
# Run all tests with verbose output
deepeval test run test_recruitment_pipeline.py -v

# Or with pytest
pytest test_recruitment_pipeline.py -v

# Run specific test class
pytest test_recruitment_pipeline.py::TestResumeParserAgent -v

# Run only end-to-end tests
pytest test_recruitment_pipeline.py::TestEndToEnd -v
```

> **Note**: DeepEval metrics that use LLM-as-judge require an OpenAI API key set as `OPENAI_API_KEY` in your environment. The end-to-end tests require Ollama to be running.

---

## Sample Input & Expected Output

**Input**: Sample JD (Senior Python Developer at DataVista) + Sample Resume (Priya Mehta, 6 yrs exp)

**Expected Output**:
- **Route**: `full_pipeline`
- **Match Score**: ~75-85/100 (strong match)
- **Recommendation**: Proceed
- **Matched Skills**: Python, Django, REST APIs, PostgreSQL, Docker, AWS, Microservices
- **Missing Skills**: GraphQL, Elasticsearch
- **Screening Questions**: 5-7 targeted questions on gaps
- **Outreach Email**: Enthusiastic tone (score > 70)
- **Interview Slots**: 3 slots, technical round format

---

## Known Limitations

1. **PDF Parsing**: Complex multi-column PDFs may lose formatting
2. **Skill Matching**: Uses exact string matching — "JS" won't match "JavaScript"
3. **Web Search**: Falls back to mock data without Serper API key
4. **Business Days**: Only Indian holidays for 2026 are included
5. **Single Candidate**: Processes one resume at a time (batch support is a future enhancement)
6. **No Persistence**: Results are lost on page refresh (no database backend)

## Future Improvements

- Batch resume processing with comparative ranking
- Semantic skill matching using embeddings
- Persistent storage with PostgreSQL
- Email sending integration (Gmail/Outlook API)
- Calendar integration for slot booking
- ATS (Applicant Tracking System) integration
- Multi-language resume support
- Custom scoring rubrics per company
