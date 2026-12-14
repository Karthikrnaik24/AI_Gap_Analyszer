"""Thin route handlers for student profile analysis and retrieval."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.agents.profiler_agent import ProfilerAgent, StudentProfileDocument
from app.core.database import get_db
from app.services.ast_parser import GitHubFetcherError

router = APIRouter(prefix="/profile", tags=["profile"])


def _parse_repo_list(raw_repos: str) -> list[str]:
    """Parse comma-separated or JSON-encoded GitHub repository identifiers."""
    cleaned = raw_repos.strip()
    if not cleaned:
        return []
    if cleaned.startswith(("[", "{")):
        parsed = json.loads(cleaned)
        if not isinstance(parsed, list):
            raise ValueError("github_repos JSON payload must be a list of strings.")
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [part.strip() for part in cleaned.split(",") if part.strip()]


@router.post(
    "/analyze",
    response_model=StudentProfileDocument,
    status_code=status.HTTP_200_OK,
    summary="Analyze student resume and GitHub repositories",
)
async def analyze_student_profile(
    student_id: str = Form(..., min_length=1),
    resume: UploadFile = File(...),
    github_username: str | None = Form(default=None),
    github_repos: str = Form(default=""),
    github_token: str | None = Form(default=None),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> StudentProfileDocument:
    """Delegate resume parsing, Gemini extraction, GitHub AST merging, and DB persistence."""
    try:
        repo_list = _parse_repo_list(github_repos)
        file_bytes = await resume.read()
        agent = ProfilerAgent(db=db)
        return await agent.profile_student(
            student_id=student_id,
            filename=resume.filename or "resume.txt",
            file_bytes=file_bytes,
            github_repos=repo_list,
            github_username=github_username,
            github_token=github_token,
            persist=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except GitHubFetcherError as exc:
        code = exc.status_code if exc.status_code and 400 <= exc.status_code < 500 else 502
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get(
    "/{student_id}",
    response_model=StudentProfileDocument,
    status_code=status.HTTP_200_OK,
    summary="Fetch persisted student profile from MongoDB",
)
async def get_student_profile(
    student_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> StudentProfileDocument:
    """Retrieve a student's saved profile document from MongoDB."""
    doc = await db["students"].find_one({"student_id": student_id}, {"_id": 0})
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Student profile '{student_id}' not found.",
        )
    return StudentProfileDocument.model_validate(doc)
