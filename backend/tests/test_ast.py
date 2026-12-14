"""Verification tests for AST parsing, FastAPI route detection, DB imports, and complexity metrics."""

import pytest

from app.core.config import Settings
from app.core.database import MongoDatabaseManager
from app.services.ast_parser import (
    analyze_python_source,
    parse_github_repo_identifier,
)

SAMPLE_FASTAPI_SERVICE = '''
"""Sample student repository module using FastAPI, Motor, SQLAlchemy, and Pinecone."""

from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase
from sqlalchemy.ext.asyncio import AsyncSession
from pinecone import Pinecone
import redis.asyncio as aioredis

router = APIRouter(prefix="/api/v1/students", tags=["students"])


class SkillEvaluator:
    """Evaluates student skill vectors."""

    def normalize_score(self, raw_score: float, weight: float = 1.0) -> float:
        if raw_score < 0 or weight <= 0:
            raise ValueError("Score and weight must be valid.")
        elif raw_score > 100:
            return 100.0
        return round(raw_score * weight, 2)


@router.get("/{student_id}")
async def get_student_profile(
    student_id: str,
    include_repos: bool = True,
    db: AsyncIOMotorDatabase = Depends(),
):
    profile = await db["students"].find_one({"_id": student_id})
    if not profile:
        raise HTTPException(status_code=404, detail="Student not found")

    if include_repos:
        repos = []
        async for repo in db["repositories"].find({"student_id": student_id}):
            if repo.get("stars", 0) > 0 and not repo.get("archived"):
                repos.append(repo["name"])
        profile["repositories"] = repos

    return profile


@router.post("/{student_id}/sync")
async def sync_student_skills(student_id: str, session: AsyncSession = Depends()):
    try:
        async with session.begin():
            await session.flush()
    except RuntimeError:
        return {"status": "failed"}

    active_tags = [tag for tag in ["python", "fastapi"] if len(tag) > 2]
    return {"status": "ok", "tags": active_tags}


@router.websocket("/ws/{student_id}")
async def stream_progress(websocket):
    await websocket.accept()


def compute_summary_labels(scores: list[int]) -> list[str]:
    labels = []
    for score in scores:
        labels.append("strong" if score >= 80 else "developing")
    return labels
'''


def test_analyze_python_source_extracts_routes_async_db_and_complexity() -> None:
    """Verify AST visitor extracts FastAPI routes, async metrics, DB imports, and complexity."""
    metrics = analyze_python_source(SAMPLE_FASTAPI_SERVICE, file_path="students_router.py")

    assert metrics.syntax_valid is True
    assert metrics.syntax_error is None
    assert metrics.file_path == "students_router.py"

    # FastAPI routes (including APIRouter prefix resolution)
    assert metrics.fastapi_detected is True
    assert len(metrics.fastapi_routes) == 3

    routes_by_fn = {route.function_name: route for route in metrics.fastapi_routes}
    assert routes_by_fn["get_student_profile"].method == "GET"
    assert routes_by_fn["get_student_profile"].path == "/api/v1/students/{student_id}"
    assert routes_by_fn["get_student_profile"].is_async is True
    assert routes_by_fn["get_student_profile"].router_name == "router"

    assert routes_by_fn["sync_student_skills"].method == "POST"
    assert routes_by_fn["sync_student_skills"].path == "/api/v1/students/{student_id}/sync"
    assert routes_by_fn["sync_student_skills"].is_async is True

    assert routes_by_fn["stream_progress"].method == "WEBSOCKET"
    assert routes_by_fn["stream_progress"].path == "/api/v1/students/ws/{student_id}"
    assert routes_by_fn["stream_progress"].is_async is True

    # Async & sync function counts
    assert metrics.total_functions == 5
    assert metrics.async_function_count == 3
    assert metrics.sync_function_count == 2
    assert metrics.async_function_names == [
        "get_student_profile",
        "sync_student_skills",
        "stream_progress",
    ]
    assert metrics.async_ratio == pytest.approx(0.6)
    assert metrics.await_count == 3
    assert metrics.async_with_count == 1
    assert metrics.async_for_count == 1

    # Database imports detection
    assert metrics.database_technologies == [
        "Motor (MongoDB Async)",
        "SQLAlchemy",
        "Pinecone",
        "Redis",
    ]
    assert metrics.database_categories == ["mongodb", "sql", "vector_db", "cache"]
    assert len(metrics.database_imports) == 4

    # Complexity metrics per function and aggregate
    fn_by_name = {fn.name: fn for fn in metrics.functions}

    # normalize_score: base 1 + If(1) + BoolOp(or -> +1) + elif(1) = 4; nesting depth = 1
    assert fn_by_name["SkillEvaluator.normalize_score"].cyclomatic_complexity == 4
    assert fn_by_name["SkillEvaluator.normalize_score"].max_nesting_depth == 1
    assert fn_by_name["SkillEvaluator.normalize_score"].is_async is False

    # get_student_profile: base 1 + If(not profile: +1) + If(include_repos: +1)
    # + AsyncFor(+1) + If(stars and not archived: +1) + BoolOp(and: +1) = 6; nesting depth = 3
    assert fn_by_name["get_student_profile"].cyclomatic_complexity == 6
    assert fn_by_name["get_student_profile"].max_nesting_depth == 3
    assert fn_by_name["get_student_profile"].await_count == 1

    # sync_student_skills: base 1 + ExceptHandler(+1) + ListComp if(+1) = 3; nesting depth = 2 (Try -> AsyncWith)
    assert fn_by_name["sync_student_skills"].cyclomatic_complexity == 3
    assert fn_by_name["sync_student_skills"].max_nesting_depth == 2

    # stream_progress: base 1; nesting depth = 0
    assert fn_by_name["stream_progress"].cyclomatic_complexity == 1
    assert fn_by_name["stream_progress"].max_nesting_depth == 0

    # compute_summary_labels: base 1 + For(+1) + IfExp(+1) = 3; nesting depth = 1
    assert fn_by_name["compute_summary_labels"].cyclomatic_complexity == 3
    assert fn_by_name["compute_summary_labels"].max_nesting_depth == 1

    assert metrics.complexity.total_cyclomatic_complexity == 17
    assert metrics.complexity.max_cyclomatic_complexity == 6
    assert metrics.complexity.average_cyclomatic_complexity == pytest.approx(3.4)
    assert metrics.complexity.max_nesting_depth == 3
    assert metrics.complexity.class_count == 1
    assert metrics.complexity.import_count == 7
    assert metrics.complexity.code_lines > 30


def test_analyze_python_source_handles_syntax_error() -> None:
    """Verify invalid Python code reports syntax_valid=False without crashing."""
    broken_source = "async def broken(:\n    pass\n"
    metrics = analyze_python_source(broken_source, file_path="broken.py")

    assert metrics.syntax_valid is False
    assert metrics.syntax_error is not None
    assert metrics.total_functions == 0


def test_parse_github_repo_identifier_variants() -> None:
    """Verify GitHub repository identifier parsing for owner/repo and full URLs."""
    assert parse_github_repo_identifier("tiangolo/fastapi") == ("tiangolo", "fastapi")
    assert parse_github_repo_identifier("https://github.com/tiangolo/fastapi") == ("tiangolo", "fastapi")
    assert parse_github_repo_identifier("https://github.com/tiangolo/fastapi.git/") == ("tiangolo", "fastapi")

    with pytest.raises(ValueError):
        parse_github_repo_identifier("not-a-valid-repo")

    with pytest.raises(ValueError):
        parse_github_repo_identifier("https://gitlab.com/user/repo")


def test_settings_and_database_manager_initialization() -> None:
    """Verify Settings defaults and MongoDatabaseManager instantiation."""
    cfg = Settings()
    assert cfg.PROJECT_NAME == "AI-Based Student Skill Gap Analyzer"
    assert cfg.GITHUB_API_BASE_URL == "https://api.github.com"

    manager = MongoDatabaseManager()
    assert manager._client is None
    assert manager._db is None
