# SkillGap AI — AI-Based Student Skill Gap Analyzer

An end-to-end full-stack platform that verifies student engineering skills from **real GitHub Python AST analysis + PDF/DOCX resumes**, benchmarks them against **live industry job requirements in Pinecone**, computes **NumPy cosine-similarity readiness scores**, and synthesizes a **NetworkX DAG learning roadmap** with verified resources.

---

## Problem Statement

Traditional resume parsers treat self-reported keywords at face value and ignore whether a candidate has actually implemented those technologies in code. Meanwhile, static course checklists ignore prerequisite dependencies and live market demand.

## Objectives

1. **Code-Verified Skill Profiling**: Parse uploaded PDF/DOCX resumes with Google Gemini while inspecting the student's GitHub Python repositories using Python's `ast` module to distinguish **AST Code-Verified** skills from **Resume-Only** claims.
2. **Semantic Market Benchmarking**: Extract structured job requirements from industry job descriptions via Gemini NER, embed them (`gemini-embedding-001`, 768 dimensions), and index them in Pinecone.
3. **Quantifiable Readiness & Gap Scoring**: Measure semantic alignment between student skills and target-role industry requirements via NumPy cosine similarity.
4. **Prerequisite-Aware Roadmaps**: Build a directed acyclic graph (DAG) with `networkx` (`lexicographical_topological_sort`, `topological_generations`, `dag_longest_path`) to order missing skills into phased learning modules with curated official resources.

---

## Architecture

```text
AI_skill_analyser/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI entrypoint, CORS, error middleware, lifespan
│   │   ├── core/
│   │   │   ├── config.py           # Pydantic Settings loaded from backend/.env
│   │   │   └── database.py         # Async Motor MongoDB connection manager
│   │   ├── services/
│   │   │   ├── ast_parser.py       # GitHub REST API fetcher & Python AST visitor
│   │   │   └── dag_engine.py       # NetworkX DAG prerequisite & resource engine
│   │   ├── agents/
│   │   │   ├── profiler_agent.py   # Resume PDF/DOCX + Gemini + AST skill merger
│   │   │   ├── industry_agent.py   # Job NER + Gemini embeddings + Pinecone upsert
│   │   │   ├── mentor_agent.py     # Pinecone retrieval + NumPy cosine gaps + DAG
│   │   │   └── _retry.py           # Async transient network retry helper
│   │   └── api/routes/
│   │       ├── profile.py          # /api/v1/profile/*
│   │       ├── market.py           # /api/v1/market/*
│   │       └── roadmap.py          # /api/v1/roadmap/*
│   ├── tests/                      # Pytest suite (AST, agents, routes)
│   ├── requirements.txt
│   └── .env.example
└── frontend/
    ├── src/
    │   ├── app/
    │   │   ├── page.tsx            # `/` Analytics dashboard (Recharts + verification table)
    │   │   ├── upload/page.tsx     # `/upload` Resume, GitHub, and optional JD indexer
    │   │   └── roadmap/page.tsx    # `/roadmap` Interactive @xyflow/react DAG explorer
    │   ├── components/
    │   │   └── Navbar.tsx
    │   └── lib/
    │       ├── api.ts              # Typed Axios API client
    │       └── session.ts          # Browser session persistence
    ├── package.json
    └── .env.example
```

---

## Technology Stack

### Backend
- **Framework**: Python 3.11+, FastAPI, Uvicorn
- **Database**: MongoDB (Async Motor / PyMongo)
- **Vector / Semantic Search**: Pinecone (supports both Document Schema and Classic Vector indexes)
- **AI & Embeddings**: Google Gemini API (`google-genai`, `gemini-3.5-flash-lite`, `gemini-embedding-001`)
- **Graph & Math**: NetworkX (`DiGraph`), NumPy (cosine similarity)
- **Parsing & HTTP**: `pypdf`, `python-docx`, `httpx` (GitHub REST API)
- **Testing**: `pytest`, `pytest-asyncio`

### Frontend
- **Framework**: Next.js 16 (App Router), React 19, TypeScript
- **Styling & Icons**: Tailwind CSS v4, `lucide-react`
- **Visualizations**: `recharts` (Radar & skill comparison), `@xyflow/react` (Interactive DAG roadmap)
- **HTTP Client**: `axios`

---

## Features & Pages

- **`/upload` (Profile & Upload)**: Accepts `student_id`, GitHub username/repositories, target role, and PDF/DOCX resume upload, plus an optional toggle to index a target Job Description directly into Pinecone via `/api/v1/market/index-job`.
- **`/` (Analytics Dashboard)**: Displays the overall Cosine Similarity readiness score, a Recharts radar chart comparing Student Verified Skills vs. Industry Demand, and a skill audit table distinguishing `verified_by_code`, `discovered_in_code`, and `resume_only` skills.
- **`/roadmap` (DAG Roadmap)**: Interactive `@xyflow/react` directed acyclic graph rendering topologically sorted learning phases, critical-path highlights, estimated study hours, and clickable verified documentation/course links.

---

## Local Setup & Installation

### Prerequisites
- Python 3.11+
- Node.js 20+ and `npm`
- MongoDB Atlas or local MongoDB instance
- Pinecone index (768-dimension cosine index or 2026-07 Document Schema index)
- Google Gemini API key
- GitHub Personal Access Token *(recommended to avoid anonymous API rate limits)*

### 1. Backend Setup

```bash
cd backend
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell)**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```

Install dependencies and configure environment variables:

```bash
pip install -r requirements.txt
cp .env.example .env
```

Edit `backend/.env` with your credentials (`MONGODB_URI`, `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, `GEMINI_API_KEY`, `GITHUB_TOKEN`), then run the backend:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Run backend tests:

```bash
pytest -v
```

### 2. Frontend Setup

```bash
cd frontend
npm install
cp .env.example .env.local
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) in your browser. For a production build:

```bash
npm run build
npm run start
```

---

## API Documentation

Interactive Swagger UI is available at `http://localhost:8000/docs` and OpenAPI JSON at `http://localhost:8000/openapi.json`.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Root metadata and endpoint links |
| `GET` | `/health` | Service health status |
| `POST` | `/api/v1/profile/analyze` | Multipart upload for PDF/DOCX resume + GitHub AST analysis & MongoDB persistence |
| `GET` | `/api/v1/profile/{student_id}` | Fetch saved student profile from MongoDB |
| `POST` | `/api/v1/market/index-job` | Extract skills from a job description and upsert to Pinecone + MongoDB |
| `POST` | `/api/v1/roadmap/generate` | Compute cosine-similarity skill gaps and topologically sorted DAG roadmap |
