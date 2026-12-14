# Project Rules: AI-Based Student Skill Gap Analyzer

## Architecture
- Monorepo layout with:
  - `backend/`: Python 3.11+, FastAPI, async Motor (MongoDB), Pinecone, NetworkX
  - `frontend/`: Next.js App Router, TypeScript, Tailwind CSS

## No Mock Code
- Never use placeholder data, hardcoded skill scores, or dummy functions.
- Every endpoint must connect to real MongoDB, Pinecone, GitHub REST API, and Gemini API services.

## Modularity
- Keep business logic in `backend/app/services/`.
- Keep agent orchestration in `backend/app/agents/`.
- Route handlers in `backend/app/api/routes/` must stay thin and delegate to services/agents.

## Verification Loop
- After creating or modifying any backend module, write and run a `pytest` verification script before finishing the turn.
