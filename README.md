<p align="center">
  <img src="shared/nexus.svg" alt="NEXUS logo" width="100">
</p>
<h1 align="center">NEXUS</h1>
<p align="center"><strong>Multi-Agent Research &amp; Intelligence Platform</strong></p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/LangGraph-orchestration-4338CA" alt="LangGraph">
  <img src="https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Streamlit-frontend-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Qdrant-vector%20store-DC244C" alt="Qdrant">
</p>

NEXUS is a research platform that plans and delegates queries across specialized research workers, retrieves evidence from public sources and uploaded documents, and synthesizes citation-backed findings. It combines LangGraph orchestration, multimodal document processing, hybrid retrieval and a FastAPI backend with an interactive Streamlit research dashboard.

Unlike a single-tool search assistant, NEXUS can split a complex question into multiple tasks and execute independent workers concurrently. Eligible repeated requests bypass the research workflow through a persistent cache.

## Core Features

| Area | Capabilities |
|---|---|
| Research planning | LLM supervisor, dynamic task decomposition, Quick and Deep modes |
| Multi-agent execution | LangGraph `Send` for dynamic fan-out and evidence aggregation |
| External research | Tavily, Wikipedia, DDGS fallback, arXiv with title, author and identifier matching |
| Document intelligence | PDF text, tables, OCR, embedded images and vector diagrams |
| Multimodal vision | Groq, free-only OpenRouter fallback, optional Gemini; cached visual descriptions and on-demand analysis of available rendered pages |
| Retrieval | BGE dense search, BM25, RRF, cross-encoder reranking and parent-context expansion |
| Synthesis | Evidence relevance filtering, citation identifier validation and transparent research limitations |
| Persistence | Workspaces, document deduplication, SQLite history and LangGraph checkpoints |
| Caching | TTL, least-recently-used eviction, expired-entry cleanup, Force Refresh and workspace invalidation |
| Streaming and reports | SSE progress and incremental answer text; JSON, Markdown and PDF reports |
| Reliability | Bounded retries and timeouts, provider cooldowns, fallback handling and partial results |

## Architecture

### 1. End-to-end system

```mermaid
flowchart TD
    U([User]) --> UI[Streamlit research studio]
    UI -->|REST / SSE| API[FastAPI]
    API --> R[Research service]
    R --> C{Eligible cache hit?}
    C -->|Yes| DONE[Stored answer]
    C -->|No / Force Refresh| G[LangGraph workflow]
    G <--> LLM[Groq text LLM]
    G --> E[Evidence-backed synthesis]
    E --> V[Citation validation and status]
    V --> DB[(SQLite: history and cache)]
    DB --> DONE
    DONE --> UI
    G -.->|Progress and provisional text| UI
    API --> P[PDF ingestion]
    P --> Q[(Qdrant: vectors and metadata)]
    Q --> G
    G --> S[External search providers]
    S --> G
    P --> VL[Vision provider fallback]
    VL --> P
    DB --> REP[Report builder / ReportLab]
    REP --> UI
    classDef main fill:#5b21b6,stroke:#4c1d95,color:#fff
    classDef store fill:#0e7490,stroke:#155e75,color:#fff
    class U,UI,G main
    class DB,Q,C store
```

The research workflow uses SQLite for persistence and Qdrant for document retrieval. Report exports are generated from stored research rather than calling the LLM again.

### 2. Multi-agent research workflow

Four specialized research workers are coordinated by an LLM-powered supervisor and a synthesizer. The workers perform defined retrieval operations; they are not four independent autonomous LLMs.

| Component | Responsibility |
|---|---|
| Supervisor | Generates a structured research plan and selects relevant workers |
| Web | Retrieves web evidence, with optional-provider failure handling |
| Academic | Queries arXiv using provider-specific search terms and relevance filtering |
| Document | Retrieves evidence from the selected document workspace |
| Multimodal | Retrieves indexed visual evidence and can analyze available page assets when needed |
| Synthesizer | Combines evidence into an answer with source references and limitations |

```mermaid
flowchart TD
    A[Validated uncached research request] --> B[Supervisor: plan tasks]
    B --> C[LangGraph Send: dynamic delegation]
    subgraph W[Selected workers only - concurrent tasks]
        direction LR
        W1[Web]
        W2[Academic]
        W3[Document]
        W4[Multimodal]
    end
    C --> W1 & W2 & W3 & W4
    W1 & W2 & W3 & W4 --> D[Aggregate evidence and worker outcomes]
    D --> E[Synthesizer]
    E --> F[Validate citation identifiers]
    F --> H[Determine outcome and cache eligibility]
    H --> I[Persist research response]
    I --> J([Final response])
    classDef agent fill:#5b21b6,stroke:#4c1d95,color:#fff
    classDef process fill:#0e7490,stroke:#155e75,color:#fff
    class W1,W2,W3,W4,B agent
    class C,D,F,H process
```

Quick Mode generally plans one or two tasks; Deep Mode allows up to six. Not every query invokes every worker. Independent tasks can run concurrently, with usable evidence retained if other tasks fail. An optional web-provider outage can be reported as a warning rather than a failed task when the remaining relevant evidence satisfies the task's requirements. Explicitly required providers are handled more strictly.

### 3. Multimodal ingestion and hybrid retrieval

```mermaid
flowchart TD
    A([PDF upload]) --> B[Validate file and detect duplicates]
    B --> C[PyMuPDF extraction]
    C --> T[Text and tables]
    C --> O[Scanned content / PaddleOCR]
    C --> I[Embedded images and vector diagrams]
    I --> V[Check visual cache / analyze with VLM]
    V --> X[Visual descriptions and metadata]
    T & O & X --> K[Document chunking]
    K --> EM[BGE embeddings]
    EM --> Q[(Qdrant)]
    A1([Workspace research query]) --> D[Dense semantic search]
    A1 --> S[BM25 lexical search]
    Q -.-> D
    Q -.-> S
    D & S --> R[Reciprocal Rank Fusion]
    R --> RE[Cross-encoder reranking]
    RE --> P[Parent-context expansion]
    P --> EV([Text, table and visual evidence])
    classDef process fill:#5b21b6,stroke:#4c1d95,color:#fff
    classDef store fill:#0e7490,stroke:#155e75,color:#fff
    class V,D,S,R,RE process
    class Q store
```

The retrieval configuration uses 20 dense candidates, 20 sparse candidates, RRF with `k=60` and a reranking target of five results by default. Page and figure references help prioritize explicitly requested document evidence while retaining useful surrounding context.

Vision calls are bounded by retries, provider cooldowns and cache checks. If analysis is unavailable, extracted visual assets can be preserved for later on-demand analysis; the ingestion result reports the limitation.

```mermaid
flowchart LR
    A[Visual asset] --> B{Cached description?}
    B -->|Yes| Z[Reuse description]
    B -->|No| G[Groq vision]
    G -->|Unavailable| O[OpenRouter free-only]
    O -->|Unavailable| M[Gemini if enabled]
    G -->|Success| Z
    O -->|Success| Z
    M -->|Success| Z
    M -->|Disabled or unavailable| P[Preserve asset and warning]
    classDef provider fill:#5b21b6,stroke:#4c1d95,color:#fff
    class G,O,M provider
```

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Agent orchestration | LangChain, LangGraph |
| Text model | Groq `openai/gpt-oss-120b` |
| Vision | Groq `qwen/qwen3.8-27b`, OpenRouter `openrouter/free`, optional Google Gemini |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| Vector storage | Local Qdrant |
| Embeddings / reranking | `BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base` |
| Retrieval | BM25, dense search, RRF, cross-encoder reranking |
| Persistence | SQLite, LangGraph SQLite checkpointing |
| PDF / OCR | PyMuPDF, PaddleOCR |
| Search | Tavily, Wikipedia, arXiv, DDGS |
| Streaming / exports | Server-Sent Events, ReportLab, Markdown |
| Testing | Pytest, Streamlit AppTest |

## Research Cache

| Policy | Default / behaviour |
|---|---|
| Completed responses | 3,600-second TTL, subject to cache eligibility |
| Eligible context-limited partial responses | 300-second TTL |
| Unsupported, failed or genuinely degraded responses | Excluded |
| Maximum capacity | 500 entries, configurable |
| Maintenance | Automatic expired-entry cleanup and LRU eviction |
| Refresh | Force Refresh bypasses cached research |
| Workspace changes | Document fingerprinting and cache invalidation |

Eligible cache hits reuse the answer and source references without repeating supervisor, worker or synthesis calls. Optional provider warnings are preserved; citation checks are not bypassed to admit unsupported answers.

## Evaluation and Performance

### Retrieval evaluation

Controlled corpus: **6 documents, 48 passages, 24 queries**, evaluated at K=3 before the final retrieval refinements.

| Method | Recall@3 |
|---|---:|
| Dense | 85.4% |
| BM25 | 54.2% |
| Hybrid (RRF) | 70.8% |
| Hybrid + reranking | 79.2% |

Dense retrieval performed best on this limited corpus. Reranking improved hybrid recall. Parent-context expansion achieved **93.8% relevant-text coverage**, a separate metric that must not be compared directly with Recall@3.

### Measured execution performance

Earlier controlled benchmarks reported a **46.7% median latency reduction** for parallel execution using mocked providers and a **74.7% reduction** for cached responses. These are controlled results, not production benchmarks.

| Live comparison | Cache miss | Cache hit | Speedup |
|---|---:|---:|---:|
| Phase 12 research | 19.1833 s | 0.0625 s | ~307x |
| Academic paper research after query fix | 4.302 s | 0.0394 s | ~109x |
| Final web research (photosynthesis) | 7.052 s | 0.031 s | ~227x |

Each row represents one measured request pair. In the final web test the completed answer retained five citations, with no additional supervisor, worker or synthesizer execution on the cache hit.

### Validation history

| Validation milestone | Reported result |
|---|---|
| Phase 12 consolidated regression | 122 passed |
| Search-quality fix (targeted) | 29 passed |
| Final stabilization (targeted) | 48 passed |
| Final live web research and cached repeat | Passed |
| Live OpenRouter synthetic image test | Passed, 3.719 s |

The suites overlap and their counts are not additive. The full regression suite was not rerun after the latest targeted changes. Live text, Groq vision and Gemini vision calls were verified during Phase 12. The final OpenRouter smoke test identified the two shapes and their positions; full provider fallback was tested offline. Vision may still be partially unavailable during larger PDF ingestion.

## Research Studio

The Streamlit interface includes a research dashboard, live task progress, source citations, workspaces and document uploads, a retrieval playground with raw retrieval scores, research history, cache indicators, mathematical rendering and report downloads. **Refresh Data** reloads dashboard metadata; **Force Refresh** bypasses the research cache.

## API

The FastAPI backend exposes research, workspace and document management, retrieval, research history and report endpoints. Interactive Swagger documentation is available at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/research` | Execute research and return a structured response |
| POST | `/research/stream` | Stream progress and provisional answer chunks via SSE |
| GET | `/reports/{research_id}` | Structured research report |
| GET | `/reports/{research_id}/markdown` | Download Markdown report |
| GET | `/reports/{research_id}/pdf` | Download PDF report |

The terminal research SSE event carries the final citation-validated, persisted response. See Swagger for the registered route prefixes and full request/response schemas.

## Local Setup

From the project root, with Python 3.11 installed:

```bash
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows Command Prompt, `.\.venv\Scripts\Activate.ps1` on PowerShell, or `source .venv/bin/activate` on macOS/Linux), then install dependencies:

```bash
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and configure your own credentials:

| Setting | Purpose |
|---|---|
| `GROQ_API_KEY` | Text inference and primary vision |
| `TAVILY_API_KEY` | Tavily web search |
| `OPENROUTER_API_KEY` | Optional free-only vision fallback |
| `OPENROUTER_VISION_MODEL` | `openrouter/free` |
| `GOOGLE_API_KEY` | Optional Gemini vision fallback |

Keep secrets out of version control. Consult `.env.example` for provider toggles and other settings. Local embedding, OCR and reranking models may need an initial download and can reuse cached files afterward.

Start the backend:

```bash
python -m uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000/docs>. Start the Streamlit application from a second terminal using `streamlit run` with the frontend's entry script in `frontend/`. Run the test suite with `python -m pytest`.

## Project Structure

```text
NEXUS/
├── app/
│   ├── main.py, config.py, schemas.py
│   ├── api/           # FastAPI routes
│   ├── agents/        # Supervisor, workers, query optimization, synthesis
│   ├── graph/         # Workflow, state, checkpoint serialization
│   ├── tools/         # Web and academic search
│   ├── prompts/       # Planning and synthesis prompts
│   ├── ingestion/     # PDF processing
│   ├── rag/           # Retrieval and vector storage
│   ├── services/      # Research, vision, caching, document orchestration
│   ├── storage/       # SQLite repositories
│   ├── streaming/     # SSE transport and token streaming
│   └── reports/       # Report construction and exports
├── frontend/          # Streamlit research studio
├── shared/            # Branding and Markdown/math formatting
├── tests/             # Regression and integration tests
├── .env.example
└── requirements.txt
```

## Limitations

- External provider availability, model quotas and rate limits can lead to partial results. OpenRouter free-model availability is provider-dependent.
- Citation identifier validation checks that cited evidence exists; it does not guarantee factual correctness or claim-level grounding. Academic search may provide abstracts rather than full papers.
- Vision descriptions can be inaccurate, and some PDF assets may remain unanalyzed. Existing documents are not automatically bulk-reindexed.
- Local inference for retrieval and OCR requires computing resources. PDF export supports readable math, not full LaTeX typesetting.
- Evaluation used a limited corpus and individual live request pairs; multi-user production performance and deployment are not established by these results.

## Author

**Prithvi Raj Mukhiya**  
B.Tech, Electronics and Communication Engineering  
Indian Institute of Information Technology (IIIT), Kota  
Interested in AI/ML, deep learning, generative AI and building practical intelligent systems.

GitHub: [gojo2005](https://github.com/gojo2005)
