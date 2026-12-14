"""Unit tests for NumPy cosine similarity math, DAG topological ordering, and agent helpers."""

import io

import numpy as np
import pytest
from docx import Document as DocxDocument

from app.agents._retry import retry_async_network_call
from app.agents.industry_agent import IndustryAgent
from app.agents.mentor_agent import (
    IndustrySkillBenchmark,
    compute_cosine_similarity,
    compute_pairwise_similarity_matrix,
    filter_critical_skill_gaps,
)
from app.agents.profiler_agent import (
    MergedSkill,
    ProfilerAgent,
    ResumeSkillItem,
    extract_resume_text,
    merge_resume_and_ast_skills,
)
from app.core.database import MongoDatabaseManager
from app.services.ast_parser import RepositoryASTAnalysis, analyze_python_source
from app.services.dag_engine import SkillDAGEngine, normalize_skill_id


def test_cosine_similarity_identical_orthogonal_and_opposite() -> None:
    """Verify exact cosine similarity values for collinear, orthogonal, and inverted vectors."""
    assert compute_cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert compute_cosine_similarity([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]) == pytest.approx(0.0)
    assert compute_cosine_similarity([2.0, -4.0], [-2.0, 4.0]) == pytest.approx(-1.0)


def test_cosine_similarity_scale_invariance_and_zero_norm() -> None:
    """Verify scale invariance (3-4 vs 4-3 triangle) and safe zero-vector handling."""
    sim_base = compute_cosine_similarity([3.0, 4.0], [4.0, 3.0])
    sim_scaled = compute_cosine_similarity([6.0, 8.0], [12.0, 9.0])

    assert sim_base == pytest.approx(0.96)
    assert sim_scaled == pytest.approx(0.96)
    assert compute_cosine_similarity([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]) == 0.0


def test_cosine_similarity_validation_errors() -> None:
    """Verify invalid dimensions or empty vectors raise ValueError."""
    with pytest.raises(ValueError, match="mismatch"):
        compute_cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="empty"):
        compute_cosine_similarity([], [])

    with pytest.raises(ValueError, match="1D"):
        compute_cosine_similarity([[1.0, 2.0]], [[1.0, 2.0]])


def test_pairwise_cosine_similarity_matrix() -> None:
    """Verify vectorized 2D NumPy cosine similarity matrix math."""
    student_vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    industry_vecs = np.array(
        [
            [2.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],
        ]
    )

    matrix = compute_pairwise_similarity_matrix(student_vecs, industry_vecs)
    assert matrix.shape == (3, 2)
    assert matrix[0, 0] == pytest.approx(1.0)
    assert matrix[0, 1] == pytest.approx(0.0)
    assert matrix[1, 0] == pytest.approx(1.0 / np.sqrt(2.0))
    assert matrix[1, 1] == pytest.approx(1.0 / np.sqrt(2.0))
    assert matrix[2, 0] == pytest.approx(0.0)
    assert matrix[2, 1] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="dimension mismatch"):
        compute_pairwise_similarity_matrix(np.ones((2, 3)), np.ones((2, 4)))


def test_dag_topological_ordering_respects_all_prerequisites() -> None:
    """Verify every prerequisite edge precedes its dependent in order and learning phase."""
    engine = SkillDAGEngine()
    roadmap = engine.build_learning_roadmap(
        missing_skills=["llm_engineering", "kubernetes", "nextjs"],
        known_skills=["python", "git"],
    )

    assert roadmap.is_acyclic is True
    assert len(roadmap.ordered_steps) > 0
    assert roadmap.total_estimated_hours > 0

    step_by_id = {step.skill_id: step for step in roadmap.ordered_steps}
    assert "python" not in step_by_id
    assert "git" not in step_by_id
    assert "llm_engineering" in step_by_id
    assert "kubernetes" in step_by_id
    assert "nextjs" in step_by_id

    # Every edge source -> target must appear strictly earlier in topological order and phase.
    for edge in roadmap.edges:
        assert step_by_id[edge.source].order < step_by_id[edge.target].order
        assert step_by_id[edge.source].phase < step_by_id[edge.target].phase

    # Transitive prerequisites must be present and verified resources must be populated.
    assert step_by_id["async_python"].order < step_by_id["fastapi"].order
    assert step_by_id["fastapi"].order < step_by_id["llm_engineering"].order
    assert step_by_id["docker"].order < step_by_id["kubernetes"].order
    assert step_by_id["javascript"].order < step_by_id["typescript"].order
    assert step_by_id["typescript"].order < step_by_id["react"].order
    assert step_by_id["react"].order < step_by_id["nextjs"].order

    assert "python" in step_by_id["async_python"].completed_prerequisites
    assert all(
        url.url.startswith("https://")
        for step in roadmap.ordered_steps
        for url in step.resources
    )
    assert len(step_by_id["llm_engineering"].resources) >= 1


def test_dag_rejects_cycles_and_self_dependencies() -> None:
    """Verify SkillDAGEngine enforces acyclicity and rejects circular prerequisites."""
    engine = SkillDAGEngine()

    with pytest.raises(ValueError, match="cycle"):
        engine.add_dependencies({"python": ["fastapi"]})

    with pytest.raises(ValueError, match="Self-dependency"):
        engine.add_dependencies({"fastapi": ["fastapi"]})


def test_filter_critical_skill_gaps_with_real_vectors() -> None:
    """Verify critical vs moderate gap filtering and weighted readiness calculation."""
    student_skills = [
        MergedSkill(
            skill_id="python",
            display_name="Python",
            category="programming",
            resume_confidence=0.9,
            ast_confidence=0.85,
            merged_confidence=0.87,
            verification_status="verified_by_code",
        ),
        MergedSkill(
            skill_id="fastapi",
            display_name="FastAPI",
            category="backend",
            resume_confidence=0.3,
            ast_confidence=0.0,
            merged_confidence=0.25,
            verification_status="resume_only",
        ),
    ]
    student_vectors = {
        "python": [1.0, 0.0, 0.0, 0.0],
        "fastapi": [0.0, 1.0, 0.0, 0.0],
    }
    benchmarks = [
        IndustrySkillBenchmark(
            skill_id="python",
            skill_name="Python",
            category="programming",
            requirement_level="required",
            importance_weight=0.9,
            vector=[1.0, 0.0, 0.0, 0.0],
        ),
        IndustrySkillBenchmark(
            skill_id="pinecone",
            skill_name="Pinecone",
            category="ai_ml",
            requirement_level="required",
            importance_weight=0.95,
            vector=[0.0, 0.0, 1.0, 0.0],
        ),
        IndustrySkillBenchmark(
            skill_id="docker",
            skill_name="Docker",
            category="devops",
            requirement_level="preferred",
            importance_weight=0.5,
            vector=[0.0, 0.0, 0.0, 1.0],
        ),
    ]

    matched, critical, moderate, readiness = filter_critical_skill_gaps(
        student_skills=student_skills,
        student_skill_vectors=student_vectors,
        industry_benchmarks=benchmarks,
        similarity_threshold=0.75,
        coverage_threshold=0.60,
    )

    assert matched == ["python"]
    assert [g.skill_id for g in critical] == ["pinecone"]
    assert critical[0].priority == "critical"
    assert critical[0].semantic_similarity == pytest.approx(0.0)
    assert [g.skill_id for g in moderate] == ["docker"]
    assert moderate[0].priority == "moderate"
    assert 0.0 < readiness < 1.0


def test_merge_resume_and_ast_skills_and_docx_extraction() -> None:
    """Verify AST confidence merging and real DOCX text extraction."""
    sample_code = """
from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorClient

app = FastAPI()

@app.get("/health")
async def health_check():
    return {"ok": True}
"""
    file_metrics = analyze_python_source(sample_code, file_path="main.py")
    repo_analysis = RepositoryASTAnalysis(
        owner="student",
        repo="backend-app",
        branch="main",
        default_branch="main",
        primary_language="Python",
        files_discovered=1,
        files_analyzed=1,
        total_fastapi_routes=len(file_metrics.fastapi_routes),
        total_functions=file_metrics.total_functions,
        total_async_functions=file_metrics.async_function_count,
        total_sync_functions=file_metrics.sync_function_count,
        async_ratio=file_metrics.async_ratio,
        database_technologies=file_metrics.database_technologies,
        database_categories=file_metrics.database_categories,
        total_code_lines=file_metrics.complexity.code_lines,
        file_results=[file_metrics],
    )

    resume_skills = [
        ResumeSkillItem(name="FastAPI", category="backend", resume_confidence=0.8),
        ResumeSkillItem(name="Kubernetes", category="devops", resume_confidence=0.6),
    ]
    merged = merge_resume_and_ast_skills(resume_skills, repo_analyses=[repo_analysis])
    by_id = {s.skill_id: s for s in merged}

    assert by_id["fastapi"].verification_status == "verified_by_code"
    assert by_id["fastapi"].ast_confidence > 0.5
    assert by_id["motor"].verification_status == "discovered_in_code"
    assert by_id["kubernetes"].verification_status == "resume_only"
    assert by_id["kubernetes"].merged_confidence == pytest.approx(0.6 * 0.65)

    # Real DOCX generation and extraction via python-docx
    doc = DocxDocument()
    doc.add_paragraph("Alex Rivera - Backend Engineer")
    doc.add_paragraph("Skills: Python, FastAPI, Motor, Pinecone")
    buf = io.BytesIO()
    doc.save(buf)

    extracted = extract_resume_text("alex_resume.docx", buf.getvalue())
    assert "Alex Rivera" in extracted
    assert "FastAPI" in extracted

    # Verify canonical normalization and deterministic vector IDs
    assert normalize_skill_id("Next.js") == "nextjs"
    assert IndustryAgent.build_vector_id("ml_eng", "pinecone") == IndustryAgent.build_vector_id(
        "ml_eng", "pinecone"
    )


def test_profiler_agent_resolves_motor_database_without_truthiness_error() -> None:
    """Verify ProfilerAgent handles AsyncIOMotorDatabase without raising bool() NotImplementedError."""
    manager = MongoDatabaseManager()
    db = manager.connect(uri="mongodb://localhost:27017", db_name="skill_gap_test")
    try:
        agent = ProfilerAgent(db=db)
        resolved = agent._resolve_database()
        assert resolved.name == "skill_gap_test"
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_retry_async_network_call_recovers_from_transient_connect_error() -> None:
    """Verify transient ConnectError/OSError retries succeed while ValueError fails fast."""
    attempts = 0

    class ConnectError(Exception):
        pass

    async def flaky_call() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise ConnectError()
        return "ok"

    result = await retry_async_network_call(flaky_call, max_attempts=3, base_delay_seconds=0.01)
    assert result == "ok"
    assert attempts == 2

    async def bad_value() -> str:
        raise ValueError("invalid")

    with pytest.raises(ValueError, match="invalid"):
        await retry_async_network_call(bad_value, max_attempts=3, base_delay_seconds=0.01)


def test_filter_critical_skill_gaps_empty_benchmarks_returns_zero_readiness() -> None:
    """Verify empty Pinecone benchmarks return empty gaps and 0.0 readiness."""
    matched, critical, moderate, readiness = filter_critical_skill_gaps(
        student_skills=[],
        student_skill_vectors={},
        industry_benchmarks=[],
    )
    assert matched == []
    assert critical == []
    assert moderate == []
    assert readiness == 0.0
