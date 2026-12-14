"""Mentor Agent: Pinecone semantic query, NumPy cosine similarity, gap filtering, and DAG roadmap."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import numpy as np
from google import genai
from google.genai import types
from numpy.typing import ArrayLike
from pinecone import EmbedQuery, Pinecone
from pydantic import BaseModel, Field

from app.agents._retry import retry_async_network_call
from app.agents.profiler_agent import MergedSkill
from app.core.config import settings
from app.services.dag_engine import LearningRoadmap, SkillDAGEngine, normalize_skill_id

EMBEDDING_MODEL = settings.GEMINI_EMBEDDING_MODEL


class IndustrySkillBenchmark(BaseModel):
    """Industry skill benchmark vector and metadata retrieved from Pinecone."""

    skill_id: str
    skill_name: str
    category: str = "general"
    requirement_level: str = "required"
    importance_weight: float = Field(default=0.8, ge=0.0, le=1.0)
    pinecone_score: float = 0.0
    source_text: str = ""
    vector: list[float] = Field(default_factory=list)


class SkillGapItem(BaseModel):
    """Quantified skill gap produced by cosine similarity and confidence filtering."""

    skill_id: str
    skill_name: str
    category: str
    requirement_level: str
    importance_weight: float
    semantic_similarity: float
    student_confidence: float
    effective_coverage: float
    gap_severity: float
    priority: str  # critical | moderate


class MentorGapAnalysisResult(BaseModel):
    """End-to-end gap analysis and topological learning roadmap for a student."""

    student_id: str
    target_role_id: str
    similarity_threshold: float
    coverage_threshold: float
    overall_readiness_score: float
    matched_skills: list[str] = Field(default_factory=list)
    critical_gaps: list[SkillGapItem] = Field(default_factory=list)
    moderate_gaps: list[SkillGapItem] = Field(default_factory=list)
    roadmap: LearningRoadmap


def compute_cosine_similarity(vector_a: ArrayLike, vector_b: ArrayLike) -> float:
    """Compute exact NumPy cosine similarity between two 1D vectors in `[-1.0, 1.0]`."""
    arr_a = np.asarray(vector_a, dtype=np.float64)
    arr_b = np.asarray(vector_b, dtype=np.float64)

    if arr_a.ndim != 1 or arr_b.ndim != 1:
        raise ValueError("Cosine similarity expects 1D vectors.")
    if arr_a.size == 0 or arr_b.size == 0:
        raise ValueError("Cosine similarity vectors cannot be empty.")
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Vector shape mismatch: {arr_a.shape} vs {arr_b.shape}.")

    norm_a = float(np.linalg.norm(arr_a))
    norm_b = float(np.linalg.norm(arr_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    similarity = float(np.dot(arr_a, arr_b) / (norm_a * norm_b))
    return float(np.clip(similarity, -1.0, 1.0))


def compute_pairwise_similarity_matrix(
    student_vectors: ArrayLike,
    industry_vectors: ArrayLike,
) -> np.ndarray:
    """Compute a `(M, N)` NumPy cosine similarity matrix between M student and N industry vectors."""
    s_mat = np.asarray(student_vectors, dtype=np.float64)
    i_mat = np.asarray(industry_vectors, dtype=np.float64)

    if s_mat.ndim != 2 or i_mat.ndim != 2:
        raise ValueError("Pairwise similarity expects 2D matrices of shape (M, D) and (N, D).")
    if s_mat.shape[0] == 0 or i_mat.shape[0] == 0:
        return np.zeros((s_mat.shape[0], i_mat.shape[0]), dtype=np.float64)
    if s_mat.shape[1] != i_mat.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: {s_mat.shape[1]} vs {i_mat.shape[1]}."
        )

    s_norms = np.linalg.norm(s_mat, axis=1, keepdims=True)
    i_norms = np.linalg.norm(i_mat, axis=1, keepdims=True)

    s_safe = np.divide(s_mat, s_norms, out=np.zeros_like(s_mat), where=s_norms != 0.0)
    i_safe = np.divide(i_mat, i_norms, out=np.zeros_like(i_mat), where=i_norms != 0.0)

    matrix = s_safe @ i_safe.T
    return np.clip(matrix, -1.0, 1.0)


def filter_critical_skill_gaps(
    *,
    student_skills: Sequence[MergedSkill],
    student_skill_vectors: dict[str, Sequence[float]],
    industry_benchmarks: Sequence[IndustrySkillBenchmark],
    similarity_threshold: float = 0.72,
    coverage_threshold: float = 0.55,
) -> tuple[list[str], list[SkillGapItem], list[SkillGapItem], float]:
    """Evaluate industry benchmarks against student embeddings and filter critical gaps.

    Returns `(matched_skill_ids, critical_gaps, moderate_gaps, overall_readiness_score)`.
    """
    if not industry_benchmarks:
        return [], [], [], 0.0

    confidence_by_id: dict[str, float] = {
        normalize_skill_id(s.skill_id): float(s.merged_confidence)
        for s in student_skills
    }

    available_student_ids = [
        sid for sid, vec in student_skill_vectors.items() if len(vec) > 0
    ]

    matched_ids: list[str] = []
    critical_gaps: list[SkillGapItem] = []
    moderate_gaps: list[SkillGapItem] = []
    weighted_coverage_sum = 0.0
    total_weight = 0.0

    for benchmark in industry_benchmarks:
        bench_id = normalize_skill_id(benchmark.skill_id or benchmark.skill_name)
        direct_conf = confidence_by_id.get(bench_id, 0.0)

        best_similarity = 0.0
        best_matched_student_conf = direct_conf

        if benchmark.vector and available_student_ids:
            for sid in available_student_ids:
                sim = compute_cosine_similarity(
                    student_skill_vectors[sid],
                    benchmark.vector,
                )
                if sim > best_similarity:
                    best_similarity = sim
                    best_matched_student_conf = max(
                        direct_conf,
                        confidence_by_id.get(sid, 0.0) * max(0.0, sim),
                    )
        else:
            best_similarity = float(benchmark.pinecone_score)

        # Combine semantic similarity and verified student confidence into effective coverage.
        if direct_conf > 0.0:
            effective_coverage = round(max(direct_conf, 0.5 * direct_conf + 0.5 * max(0.0, best_similarity)), 4)
        else:
            effective_coverage = round(max(0.0, best_similarity) * best_matched_student_conf, 4)

        effective_coverage = min(1.0, max(0.0, effective_coverage))
        weight = max(0.05, float(benchmark.importance_weight))
        weighted_coverage_sum += weight * effective_coverage
        total_weight += weight

        is_covered = (
            (direct_conf >= coverage_threshold)
            or (best_similarity >= similarity_threshold and effective_coverage >= coverage_threshold)
        )

        if is_covered:
            matched_ids.append(bench_id)
            continue

        gap_severity = round(weight * (1.0 - effective_coverage), 4)
        is_critical = (
            benchmark.requirement_level.lower() == "required"
            and (benchmark.importance_weight >= 0.65 or effective_coverage < 0.35)
        )
        priority = "critical" if is_critical else "moderate"

        gap_item = SkillGapItem(
            skill_id=bench_id,
            skill_name=benchmark.skill_name,
            category=benchmark.category,
            requirement_level=benchmark.requirement_level,
            importance_weight=round(float(benchmark.importance_weight), 4),
            semantic_similarity=round(best_similarity, 4),
            student_confidence=round(direct_conf, 4),
            effective_coverage=effective_coverage,
            gap_severity=gap_severity,
            priority=priority,
        )

        if is_critical:
            critical_gaps.append(gap_item)
        else:
            moderate_gaps.append(gap_item)

    critical_gaps.sort(key=lambda g: g.gap_severity, reverse=True)
    moderate_gaps.sort(key=lambda g: g.gap_severity, reverse=True)
    readiness = round(weighted_coverage_sum / total_weight, 4) if total_weight > 0.0 else 1.0
    return matched_ids, critical_gaps, moderate_gaps, readiness


class MentorAgent:
    """Queries Pinecone for role benchmarks, scores cosine gaps, and builds a DAG roadmap."""

    def __init__(
        self,
        gemini_api_key: str | None = None,
        pinecone_api_key: str | None = None,
        pinecone_index_name: str | None = None,
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
        dag_engine: SkillDAGEngine | None = None,
    ) -> None:
        self.gemini_api_key = gemini_api_key or settings.GEMINI_API_KEY
        self.pinecone_api_key = pinecone_api_key or settings.PINECONE_API_KEY
        self.pinecone_index_name = pinecone_index_name or settings.PINECONE_INDEX_NAME
        self.embedding_model = embedding_model or settings.GEMINI_EMBEDDING_MODEL
        self.embedding_dimension = embedding_dimension or settings.GEMINI_EMBEDDING_DIMENSION
        self.dag_engine = dag_engine or SkillDAGEngine()

    def _get_genai_client(self) -> genai.Client:
        if not self.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Cannot embed student skills for semantic query."
            )
        return genai.Client(api_key=self.gemini_api_key)

    def _get_pinecone_index(self) -> tuple[Any, bool]:
        if not self.pinecone_api_key:
            raise RuntimeError(
                "PINECONE_API_KEY is not configured. Cannot query industry skill vectors."
            )
        pc = Pinecone(api_key=self.pinecone_api_key)
        desc = pc.describe_index(self.pinecone_index_name)
        uses_documents = bool(desc.to_dict().get("schema"))
        return pc.Index(self.pinecone_index_name), uses_documents

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Embed text items using Gemini embedding model at configured dimensionality."""
        if not texts:
            return []
        client = self._get_genai_client()
        response = await retry_async_network_call(
            lambda: client.aio.models.embed_content(
                model=self.embedding_model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.embedding_dimension,
                ),
            )
        )
        embeddings = response.embeddings or []
        return [list(emb.values) for emb in embeddings if emb.values]

    async def embed_student_skills(
        self,
        skills: Sequence[MergedSkill],
    ) -> tuple[list[float], dict[str, list[float]]]:
        """Embed student's aggregate profile and individual skills via `text-embedding-004`."""
        if not skills:
            raise ValueError("Student must have at least one skill to embed for semantic querying.")

        client = self._get_genai_client()
        profile_summary = ", ".join(
            f"{skill.display_name} ({skill.merged_confidence:.2f})"
            for skill in skills
        )
        texts = [profile_summary, *[f"{s.display_name} ({s.category})" for s in skills]]

        response = await retry_async_network_call(
            lambda: client.aio.models.embed_content(
                model=self.embedding_model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=self.embedding_dimension,
                ),
            )
        )
        embeddings = response.embeddings or []
        if len(embeddings) != len(texts):
            raise RuntimeError(
                f"Expected {len(texts)} embeddings from Gemini, received {len(embeddings)}."
            )

        aggregate_vector = list(embeddings[0].values)
        per_skill_vectors = {
            normalize_skill_id(skill.skill_id): list(emb.values)
            for skill, emb in zip(skills, embeddings[1:])
        }
        return aggregate_vector, per_skill_vectors

    async def query_industry_benchmarks(
        self,
        *,
        query_vector: list[float],
        query_text: str,
        role_id: str,
        namespace: str = "industry_skills",
        top_k: int = 25,
    ) -> list[IndustrySkillBenchmark]:
        """Query Pinecone (Document Schema or classic vector index) for role benchmarks."""
        index, uses_documents = await asyncio.to_thread(self._get_pinecone_index)
        benchmarks: list[IndustrySkillBenchmark] = []

        if uses_documents:
            search_response = await asyncio.to_thread(
                index.documents.search,
                namespace=namespace,
                score_by=[EmbedQuery(query=query_text, field="chunk_text")],
                top_k=top_k,
                filter={"role_id": {"$eq": role_id}},
                include_fields=[
                    "chunk_text",
                    "title",
                    "role_id",
                    "role_title",
                    "skill_id",
                    "skill_name",
                    "category",
                    "requirement_level",
                    "importance_weight",
                    "context_snippet",
                ],
            )
            for doc in getattr(search_response, "matches", []):
                skill_name = str(doc.get("skill_name") or doc.get("skill_id") or doc.get("title") or "")
                skill_id = normalize_skill_id(str(doc.get("skill_id") or skill_name))
                if not skill_id:
                    continue
                benchmarks.append(
                    IndustrySkillBenchmark(
                        skill_id=skill_id,
                        skill_name=skill_name or skill_id,
                        category=str(doc.get("category") or "general"),
                        requirement_level=str(doc.get("requirement_level") or "required"),
                        importance_weight=float(doc.get("importance_weight") or 0.8),
                        pinecone_score=float(getattr(doc, "score", 0.0) or 0.0),
                        source_text=str(doc.get("chunk_text") or skill_name),
                        vector=[],
                    )
                )
        else:
            query_response = await asyncio.to_thread(
                index.query,
                vector=query_vector,
                top_k=top_k,
                namespace=namespace,
                filter={"role_id": {"$eq": role_id}},
                include_metadata=True,
                include_values=True,
            )

            matches = getattr(query_response, "matches", None) or query_response.get("matches", [])
            for match in matches:
                meta = getattr(match, "metadata", None) or match.get("metadata", {}) or {}
                values = getattr(match, "values", None) or match.get("values", []) or []
                score = float(getattr(match, "score", None) or match.get("score", 0.0) or 0.0)

                skill_name = str(meta.get("skill_name") or meta.get("skill_id") or "")
                skill_id = normalize_skill_id(str(meta.get("skill_id") or skill_name))
                if not skill_id:
                    continue

                benchmarks.append(
                    IndustrySkillBenchmark(
                        skill_id=skill_id,
                        skill_name=skill_name or skill_id,
                        category=str(meta.get("category") or "general"),
                        requirement_level=str(meta.get("requirement_level") or "required"),
                        importance_weight=float(meta.get("importance_weight") or 0.8),
                        pinecone_score=score,
                        source_text=str(meta.get("context_snippet") or skill_name),
                        vector=[float(v) for v in values],
                    )
                )

        # For document-schema indexes that do not return raw vectors, embed benchmark
        # texts in the same Gemini embedding space so NumPy cosine similarity runs directly.
        missing_vec_indices = [idx for idx, b in enumerate(benchmarks) if not b.vector]
        if missing_vec_indices:
            texts = [
                benchmarks[idx].source_text or benchmarks[idx].skill_name
                for idx in missing_vec_indices
            ]
            embedded = await self.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
            for idx, vec in zip(missing_vec_indices, embedded):
                benchmarks[idx].vector = vec

        return benchmarks

    async def generate_gap_roadmap(
        self,
        *,
        student_id: str,
        student_skills: Sequence[MergedSkill],
        target_role_id: str,
        namespace: str = "industry_skills",
        top_k: int = 25,
        similarity_threshold: float = 0.72,
        coverage_threshold: float = 0.55,
    ) -> MentorGapAnalysisResult:
        """Run Pinecone query, NumPy cosine gap filtering, and DAG roadmap synthesis."""
        aggregate_vec, per_skill_vecs = await self.embed_student_skills(student_skills)
        query_text = ", ".join(
            f"{skill.display_name} ({skill.category})" for skill in student_skills
        )
        benchmarks = await self.query_industry_benchmarks(
            query_vector=aggregate_vec,
            query_text=query_text,
            role_id=target_role_id,
            namespace=namespace,
            top_k=top_k,
        )

        matched_ids, critical_gaps, moderate_gaps, readiness = filter_critical_skill_gaps(
            student_skills=student_skills,
            student_skill_vectors=per_skill_vecs,
            industry_benchmarks=benchmarks,
            similarity_threshold=similarity_threshold,
            coverage_threshold=coverage_threshold,
        )

        gap_skills = [g.skill_id for g in [*critical_gaps, *moderate_gaps]]
        known_skills = [
            normalize_skill_id(s.skill_id)
            for s in student_skills
            if s.merged_confidence >= coverage_threshold
        ]
        known_skills = list(dict.fromkeys([*known_skills, *matched_ids]))

        priorities = {g.skill_id: g.priority for g in [*critical_gaps, *moderate_gaps]}
        roadmap = self.dag_engine.build_learning_roadmap(
            missing_skills=gap_skills,
            known_skills=known_skills,
            skill_priorities=priorities,
        )

        return MentorGapAnalysisResult(
            student_id=student_id,
            target_role_id=target_role_id,
            similarity_threshold=similarity_threshold,
            coverage_threshold=coverage_threshold,
            overall_readiness_score=readiness,
            matched_skills=matched_ids,
            critical_gaps=critical_gaps,
            moderate_gaps=moderate_gaps,
            roadmap=roadmap,
        )
