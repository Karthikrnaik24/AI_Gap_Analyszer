"""Thin route handlers for skill gap analysis and DAG learning roadmap generation."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel, Field

from app.agents.mentor_agent import MentorAgent, MentorGapAnalysisResult
from app.agents.profiler_agent import StudentProfileDocument
from app.core.database import get_db

router = APIRouter(prefix="/roadmap", tags=["roadmap"])


class GenerateRoadmapRequest(BaseModel):
    """Request body for generating a gap analysis and topological learning roadmap."""

    student_id: str = Field(..., min_length=1)
    target_role_id: str = Field(..., min_length=1)
    namespace: str = Field(default="industry_skills", min_length=1)
    top_k: int = Field(default=25, ge=1, le=100)
    similarity_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    coverage_threshold: float = Field(default=0.55, ge=0.0, le=1.0)


@router.post(
    "/generate",
    response_model=MentorGapAnalysisResult,
    status_code=status.HTTP_200_OK,
    summary="Compute skill gaps via Pinecone + NumPy cosine similarity and build DAG roadmap",
)
async def generate_learning_roadmap(
    payload: GenerateRoadmapRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> MentorGapAnalysisResult:
    """Load student profile from MongoDB and delegate gap/roadmap synthesis to MentorAgent."""
    student_doc = await db["students"].find_one(
        {"student_id": payload.student_id},
        {"_id": 0},
    )
    if student_doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Student profile '{payload.student_id}' not found in MongoDB.",
        )

    profile = StudentProfileDocument.model_validate(student_doc)

    try:
        agent = MentorAgent()
        result = await agent.generate_gap_roadmap(
            student_id=payload.student_id,
            student_skills=profile.skills,
            target_role_id=payload.target_role_id,
            namespace=payload.namespace,
            top_k=payload.top_k,
            similarity_threshold=payload.similarity_threshold,
            coverage_threshold=payload.coverage_threshold,
        )
        await db["analyses"].insert_one(
            {
                **result.model_dump(mode="python"),
                "created_at": datetime.now(timezone.utc),
            }
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
