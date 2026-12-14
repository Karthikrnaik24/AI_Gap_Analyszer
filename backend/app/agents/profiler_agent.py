"""Profiler Agent: Resume PDF/DOCX parsing, Gemini skill extraction, AST merging, and MongoDB persistence."""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from docx import Document as DocxDocument
from google import genai
from google.genai import types
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel, Field
from pypdf import PdfReader

from app.agents._retry import retry_async_network_call
from app.core.config import settings
from app.core.database import get_database
from app.services.ast_parser import RepositoryASTAnalysis, analyze_github_repository
from app.services.dag_engine import normalize_skill_id


class ResumeSkillItem(BaseModel):
    """Structured skill extracted from a student's resume via Gemini."""

    name: str
    category: str = "general"
    proficiency: str = "intermediate"
    resume_confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = ""
    years_experience: float = Field(default=0.0, ge=0.0)


class GeminiExtractedProfile(BaseModel):
    """Structured JSON schema returned by Gemini for resume skill extraction."""

    candidate_name: str | None = None
    target_role: str | None = None
    summary: str = ""
    skills: list[ResumeSkillItem] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)


class MergedSkill(BaseModel):
    """Skill combining resume claims with GitHub AST static analysis evidence."""

    skill_id: str
    display_name: str
    category: str
    resume_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    ast_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    merged_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    verification_status: str  # verified_by_code | discovered_in_code | resume_only
    evidence: list[str] = Field(default_factory=list)


class StudentProfileDocument(BaseModel):
    """Persisted student profile stored in MongoDB `students` collection."""

    student_id: str
    github_username: str | None = None
    candidate_name: str | None = None
    target_role: str | None = None
    summary: str = ""
    education: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    skills: list[MergedSkill] = Field(default_factory=list)
    analyzed_repositories: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract UTF-8 text from all pages of a PDF byte stream using `pypdf`."""
    if not file_bytes:
        raise ValueError("PDF payload is empty.")
    reader = PdfReader(io.BytesIO(file_bytes))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    combined = "\n".join(text.strip() for text in pages_text if text.strip())
    if not combined:
        raise ValueError("No extractable text found in the PDF document.")
    return combined


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract paragraph and table text from a DOCX byte stream using `python-docx`."""
    if not file_bytes:
        raise ValueError("DOCX payload is empty.")
    doc = DocxDocument(io.BytesIO(file_bytes))
    segments: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_values = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_values:
                segments.append(" | ".join(row_values))
    combined = "\n".join(segments)
    if not combined:
        raise ValueError("No extractable text found in the DOCX document.")
    return combined


def extract_resume_text(filename: str, file_bytes: bytes) -> str:
    """Extract plain text from a `.pdf`, `.docx`, or `.txt` resume upload."""
    lower_name = filename.lower().strip()
    if lower_name.endswith(".pdf") or file_bytes.startswith(b"%PDF"):
        return extract_text_from_pdf(file_bytes)
    if lower_name.endswith(".docx") or file_bytes.startswith(b"PK\x03\x04"):
        return extract_text_from_docx(file_bytes)
    if lower_name.endswith(".txt") or lower_name.endswith(".md"):
        text = file_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            raise ValueError("Text resume payload is empty.")
        return text
    raise ValueError(f"Unsupported resume file format for '{filename}'. Expected PDF, DOCX, or TXT.")


def _derive_ast_skill_signals(
    repo_analyses: Sequence[RepositoryASTAnalysis],
) -> dict[str, tuple[str, str, float, list[str]]]:
    """Compute `(display_name, category, confidence, evidence)` per skill from AST analyses."""
    signals: dict[str, tuple[str, str, float, list[str]]] = {}

    def _upsert(
        skill_name: str,
        category: str,
        confidence: float,
        evidence_item: str,
    ) -> None:
        sid = normalize_skill_id(skill_name)
        clamped = round(min(1.0, max(0.0, confidence)), 4)
        if sid in signals:
            prev_name, prev_cat, prev_conf, prev_ev = signals[sid]
            signals[sid] = (
                prev_name,
                prev_cat,
                max(prev_conf, clamped),
                [*prev_ev, evidence_item],
            )
        else:
            signals[sid] = (skill_name, category, clamped, [evidence_item])

    for repo in repo_analyses:
        repo_label = f"{repo.owner}/{repo.repo}"

        if repo.files_analyzed > 0:
            line_factor = min(1.0, repo.total_code_lines / 400.0)
            file_factor = min(1.0, repo.files_analyzed / 8.0)
            complexity_factor = min(1.0, repo.average_cyclomatic_complexity / 4.0)
            py_conf = 0.45 + 0.25 * line_factor + 0.15 * file_factor + 0.15 * complexity_factor
            _upsert(
                "Python",
                "programming",
                py_conf,
                f"{repo_label}: {repo.files_analyzed} Python files, {repo.total_code_lines} code lines",
            )

        if repo.total_fastapi_routes > 0:
            route_factor = min(1.0, repo.total_fastapi_routes / 6.0)
            fastapi_conf = 0.55 + 0.45 * route_factor
            _upsert(
                "FastAPI",
                "backend",
                fastapi_conf,
                f"{repo_label}: {repo.total_fastapi_routes} FastAPI route decorators detected",
            )
            _upsert(
                "RESTful API Design & HTTP",
                "backend",
                0.50 + 0.40 * route_factor,
                f"{repo_label}: {repo.total_fastapi_routes} HTTP/WebSocket endpoints",
            )

        if repo.total_async_functions > 0:
            async_conf = 0.45 + 0.35 * repo.async_ratio + 0.20 * min(1.0, repo.total_await_count / 10.0)
            _upsert(
                "Async Python (asyncio)",
                "programming",
                async_conf,
                f"{repo_label}: {repo.total_async_functions} async functions ({repo.async_ratio:.0%} ratio), {repo.total_await_count} awaits",
            )

        for tech, cat in zip(repo.database_technologies, repo.database_categories):
            _upsert(
                tech,
                cat,
                0.78,
                f"{repo_label}: verified import of {tech}",
            )

        if repo.primary_language:
            _upsert(
                repo.primary_language,
                "programming",
                0.70,
                f"{repo_label}: primary GitHub repository language",
            )

    return signals


def merge_resume_and_ast_skills(
    resume_skills: Sequence[ResumeSkillItem],
    repo_analyses: Sequence[RepositoryASTAnalysis] = (),
) -> list[MergedSkill]:
    """Merge Gemini-extracted resume skills with real GitHub AST verification signals."""
    ast_signals = _derive_ast_skill_signals(repo_analyses)
    has_ast_context = len(repo_analyses) > 0

    resume_by_id: dict[str, ResumeSkillItem] = {}
    for item in resume_skills:
        sid = normalize_skill_id(item.name)
        existing = resume_by_id.get(sid)
        if existing is None or item.resume_confidence > existing.resume_confidence:
            resume_by_id[sid] = item

    all_ids = list(dict.fromkeys([*resume_by_id.keys(), *ast_signals.keys()]))
    merged: list[MergedSkill] = []

    for sid in all_ids:
        r_item = resume_by_id.get(sid)
        a_item = ast_signals.get(sid)

        if r_item is not None and a_item is not None:
            _, ast_cat, ast_conf, ast_evidence = a_item
            merged_conf = round(min(1.0, 0.40 * r_item.resume_confidence + 0.60 * ast_conf), 4)
            evidence = [ev for ev in [r_item.evidence, *ast_evidence] if ev]
            merged.append(
                MergedSkill(
                    skill_id=sid,
                    display_name=r_item.name,
                    category=r_item.category or ast_cat,
                    resume_confidence=round(r_item.resume_confidence, 4),
                    ast_confidence=ast_conf,
                    merged_confidence=merged_conf,
                    verification_status="verified_by_code",
                    evidence=evidence,
                )
            )
        elif a_item is not None:
            ast_name, ast_cat, ast_conf, ast_evidence = a_item
            merged.append(
                MergedSkill(
                    skill_id=sid,
                    display_name=ast_name,
                    category=ast_cat,
                    resume_confidence=0.0,
                    ast_confidence=ast_conf,
                    merged_confidence=ast_conf,
                    verification_status="discovered_in_code",
                    evidence=ast_evidence,
                )
            )
        else:
            assert r_item is not None
            # Penalize unverified claims slightly when GitHub repositories were inspected.
            discount = 0.65 if has_ast_context else 1.0
            merged_conf = round(r_item.resume_confidence * discount, 4)
            evidence = [r_item.evidence] if r_item.evidence else []
            merged.append(
                MergedSkill(
                    skill_id=sid,
                    display_name=r_item.name,
                    category=r_item.category,
                    resume_confidence=round(r_item.resume_confidence, 4),
                    ast_confidence=0.0,
                    merged_confidence=merged_conf,
                    verification_status="resume_only",
                    evidence=evidence,
                )
            )

    merged.sort(key=lambda s: s.merged_confidence, reverse=True)
    return merged


class ProfilerAgent:
    """Extracts structured student skills from resumes + GitHub AST and persists to MongoDB."""

    def __init__(
        self,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
        db: AsyncIOMotorDatabase | None = None,
    ) -> None:
        self.gemini_api_key = gemini_api_key or settings.GEMINI_API_KEY
        self.gemini_model = gemini_model or settings.GEMINI_MODEL
        self._db = db

    def _get_genai_client(self) -> genai.Client:
        if not self.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Cannot run structured skill extraction."
            )
        return genai.Client(api_key=self.gemini_api_key)

    async def extract_skills_from_text(self, resume_text: str) -> GeminiExtractedProfile:
        """Call Gemini structured JSON output to extract student skills from resume text."""
        if not resume_text.strip():
            raise ValueError("Resume text cannot be empty.")

        client = self._get_genai_client()
        prompt = (
            "Analyze the following student resume text and extract all technical skills, "
            "programming languages, frameworks, databases, tools, education entries, and projects. "
            "Assign a realistic resume_confidence between 0.0 and 1.0 based strictly on concrete "
            "project/work evidence present in the resume.\n\n"
            f"RESUME TEXT:\n{resume_text}"
        )

        response = await retry_async_network_call(
            lambda: client.aio.models.generate_content(
                model=self.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=GeminiExtractedProfile,
                ),
            )
        )

        if getattr(response, "parsed", None) is not None:
            if isinstance(response.parsed, GeminiExtractedProfile):
                return response.parsed
            return GeminiExtractedProfile.model_validate(response.parsed)

        raw_text = response.text or ""
        if not raw_text.strip():
            raise RuntimeError("Gemini returned an empty response during resume skill extraction.")
        return GeminiExtractedProfile.model_validate(json.loads(raw_text))

    def _resolve_database(self) -> AsyncIOMotorDatabase:
        """Return injected Motor database or default singleton without truthiness checks."""
        return self._db if self._db is not None else get_database()

    async def persist_student_profile(
        self,
        profile: StudentProfileDocument,
    ) -> StudentProfileDocument:
        """Upsert the merged student profile into the MongoDB `students` collection."""
        database = self._resolve_database()
        payload = profile.model_dump(mode="python")
        payload["updated_at"] = datetime.now(timezone.utc)

        await database["students"].update_one(
            {"student_id": profile.student_id},
            {"$set": payload},
            upsert=True,
        )
        return profile

    async def profile_student(
        self,
        *,
        student_id: str,
        filename: str,
        file_bytes: bytes,
        github_repos: Sequence[str] = (),
        github_username: str | None = None,
        github_token: str | None = None,
        persist: bool = True,
    ) -> StudentProfileDocument:
        """Run full profiling pipeline: extract resume -> Gemini NER -> GitHub AST merge -> MongoDB."""
        resume_text = extract_resume_text(filename, file_bytes)
        extracted = await self.extract_skills_from_text(resume_text)

        repo_analyses: list[RepositoryASTAnalysis] = []
        analyzed_repo_names: list[str] = []
        for repo_identifier in github_repos:
            analysis = await analyze_github_repository(
                repo_identifier,
                token=github_token,
            )
            repo_analyses.append(analysis)
            analyzed_repo_names.append(f"{analysis.owner}/{analysis.repo}")

        merged_skills = merge_resume_and_ast_skills(
            extracted.skills,
            repo_analyses=repo_analyses,
        )

        profile = StudentProfileDocument(
            student_id=student_id,
            github_username=github_username,
            candidate_name=extracted.candidate_name,
            target_role=extracted.target_role,
            summary=extracted.summary,
            education=extracted.education,
            projects=extracted.projects,
            skills=merged_skills,
            analyzed_repositories=analyzed_repo_names,
        )

        if persist:
            await self.persist_student_profile(profile)
        return profile
