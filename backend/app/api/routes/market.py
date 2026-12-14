"""Thin route handlers for industry job skill extraction and Pinecone indexing."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel, Field

from app.agents.industry_agent import IndustryAgent, IndustryIngestionResult
from app.core.database import get_db

router = APIRouter(prefix="/market", tags=["market"])


class IndexJobRequest(BaseModel):
    """Payload for indexing an industry job description into Pinecone."""

    role_id: str = Field(..., min_length=1)
    role_title: str = Field(..., min_length=1)
    job_description: str = Field(..., min_length=10)
    company: str | None = None
    namespace: str = Field(default="industry_skills", min_length=1)


@router.post(
    "/index-job",
    response_model=IndustryIngestionResult,
    status_code=status.HTTP_200_OK,
    summary="Extract industry job skills and upsert embeddings to Pinecone",
)
async def index_job_requirements(
    payload: IndexJobRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> IndustryIngestionResult:
    """Delegate Gemini NER, text-embedding-004 embedding, and Pinecone upsert to IndustryAgent."""
    try:
        agent = IndustryAgent()
        result = await agent.ingest_job_description(
            role_id=payload.role_id,
            role_title=payload.role_title,
            job_description=payload.job_description,
            company=payload.company,
            namespace=payload.namespace,
        )
        await db["market_roles"].update_one(
            {"role_id": payload.role_id},
            {
                "$set": {
                    **result.model_dump(mode="python"),
                    "updated_at": datetime.now(timezone.utc),
                }
            },
            upsert=True,
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
