"""Industry Agent: Gemini NER skill extraction, text-embedding-004 embeddings, and Pinecone upsert."""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any

from google import genai
from google.genai import types
from pinecone import DocumentRecord, Pinecone
from pydantic import BaseModel, Field

from app.agents._retry import retry_async_network_call
from app.core.config import settings
from app.services.dag_engine import normalize_skill_id

EMBEDDING_MODEL = settings.GEMINI_EMBEDDING_MODEL


class IndustrySkillEntity(BaseModel):
    """Named skill entity extracted from a job description via Gemini NER."""

    skill_name: str
    canonical_name: str = ""
    category: str = "general"
    requirement_level: str = "required"  # required | preferred
    importance_weight: float = Field(default=0.8, ge=0.0, le=1.0)
    context_snippet: str = ""


class GeminiJobSkillNER(BaseModel):
    """Structured NER output schema for industry job requirements."""

    role_title: str
    seniority_level: str = "entry"
    skills: list[IndustrySkillEntity] = Field(default_factory=list)


class UpsertedSkillVector(BaseModel):
    """Record of an industry skill embedding upserted into Pinecone."""

    vector_id: str
    skill_id: str
    skill_name: str
    category: str
    requirement_level: str
    importance_weight: float
    embedding_dimension: int


class IndustryIngestionResult(BaseModel):
    """Summary returned after extracting, embedding, and indexing role requirements."""

    role_id: str
    role_title: str
    company: str | None = None
    namespace: str
    extracted_count: int
    upserted_count: int
    embedding_model: str = EMBEDDING_MODEL
    skills: list[UpsertedSkillVector] = Field(default_factory=list)


class IndustryAgent:
    """Extracts industry role skill NERs, embeds with text-embedding-004, and upserts to Pinecone."""

    def __init__(
        self,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
        pinecone_api_key: str | None = None,
        pinecone_index_name: str | None = None,
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
    ) -> None:
        self.gemini_api_key = gemini_api_key or settings.GEMINI_API_KEY
        self.gemini_model = gemini_model or settings.GEMINI_MODEL
        self.pinecone_api_key = pinecone_api_key or settings.PINECONE_API_KEY
        self.pinecone_index_name = pinecone_index_name or settings.PINECONE_INDEX_NAME
        self.embedding_model = embedding_model or settings.GEMINI_EMBEDDING_MODEL
        self.embedding_dimension = embedding_dimension or settings.GEMINI_EMBEDDING_DIMENSION

    def _get_genai_client(self) -> genai.Client:
        if not self.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Cannot run Gemini NER or embeddings."
            )
        return genai.Client(api_key=self.gemini_api_key)

    def _get_pinecone_client(self) -> Pinecone:
        if not self.pinecone_api_key:
            raise RuntimeError(
                "PINECONE_API_KEY is not configured. Cannot connect to Pinecone index."
            )
        return Pinecone(api_key=self.pinecone_api_key)

    def _get_pinecone_index(self) -> tuple[Any, bool]:
        pc = self._get_pinecone_client()
        desc = pc.describe_index(self.pinecone_index_name)
        uses_documents = bool(desc.to_dict().get("schema"))
        return pc.Index(self.pinecone_index_name), uses_documents

    async def extract_skill_entities(
        self,
        *,
        role_title: str,
        job_description: str,
    ) -> GeminiJobSkillNER:
        """Use Gemini NER structured generation to extract required/preferred skills."""
        if not job_description.strip():
            raise ValueError("Job description cannot be empty.")

        client = self._get_genai_client()
        prompt = (
            "Perform Named Entity Recognition (NER) on the following job description to extract "
            "every concrete technical skill, framework, language, database, cloud/DevOps tool, "
            "or engineering competency. Classify requirement_level as 'required' or 'preferred', "
            "and assign importance_weight between 0.0 and 1.0.\n\n"
            f"TARGET ROLE: {role_title}\n"
            f"JOB DESCRIPTION:\n{job_description}"
        )

        response = await retry_async_network_call(
            lambda: client.aio.models.generate_content(
                model=self.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=GeminiJobSkillNER,
                ),
            )
        )

        if getattr(response, "parsed", None) is not None:
            parsed = response.parsed
            if isinstance(parsed, GeminiJobSkillNER):
                ner = parsed
            else:
                ner = GeminiJobSkillNER.model_validate(parsed)
        else:
            raw_text = response.text or ""
            if not raw_text.strip():
                raise RuntimeError("Gemini returned an empty response during job skill NER.")
            ner = GeminiJobSkillNER.model_validate(json.loads(raw_text))

        for entity in ner.skills:
            if not entity.canonical_name:
                entity.canonical_name = normalize_skill_id(entity.skill_name)
        return ner

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Generate vector embeddings using Gemini embedding model."""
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

    @staticmethod
    def build_vector_id(role_id: str, skill_id: str) -> str:
        """Create a deterministic ASCII vector identifier for Pinecone."""
        digest = hashlib.sha256(f"{role_id}:{skill_id}".encode("utf-8")).hexdigest()[:16]
        return f"{role_id}__{skill_id}__{digest}"

    async def ingest_job_description(
        self,
        *,
        role_id: str,
        role_title: str,
        job_description: str,
        company: str | None = None,
        namespace: str = "industry_skills",
    ) -> IndustryIngestionResult:
        """Extract industry NER skills, embed via text-embedding-004, and upsert to Pinecone."""
        ner_result = await self.extract_skill_entities(
            role_title=role_title,
            job_description=job_description,
        )
        if not ner_result.skills:
            return IndustryIngestionResult(
                role_id=role_id,
                role_title=role_title,
                company=company,
                namespace=namespace,
                extracted_count=0,
                upserted_count=0,
            )

        texts_to_embed = [
            f"{skill.skill_name} ({skill.category}) for {role_title}: {skill.context_snippet}".strip()
            for skill in ner_result.skills
        ]
        vectors = await self.embed_texts(texts_to_embed, task_type="RETRIEVAL_DOCUMENT")
        if len(vectors) != len(ner_result.skills):
            raise RuntimeError(
                f"Embedding count mismatch: expected {len(ner_result.skills)}, got {len(vectors)}."
            )

        pinecone_records: list[dict[str, Any]] = []
        document_records: list[DocumentRecord] = []
        upserted_summaries: list[UpsertedSkillVector] = []

        for skill, embedding, chunk_text in zip(ner_result.skills, vectors, texts_to_embed):
            skill_id = normalize_skill_id(skill.canonical_name or skill.skill_name)
            vector_id = self.build_vector_id(role_id, skill_id)
            metadata = {
                "role_id": role_id,
                "role_title": role_title,
                "company": company or "",
                "skill_id": skill_id,
                "skill_name": skill.skill_name,
                "category": skill.category,
                "requirement_level": skill.requirement_level,
                "importance_weight": float(skill.importance_weight),
                "context_snippet": skill.context_snippet,
            }
            pinecone_records.append(
                {
                    "id": vector_id,
                    "values": embedding,
                    "metadata": metadata,
                }
            )
            document_records.append(
                DocumentRecord(
                    _id=vector_id,
                    title=f"{role_title} - {skill.skill_name}",
                    chunk_text=chunk_text,
                    **metadata,
                )
            )
            upserted_summaries.append(
                UpsertedSkillVector(
                    vector_id=vector_id,
                    skill_id=skill_id,
                    skill_name=skill.skill_name,
                    category=skill.category,
                    requirement_level=skill.requirement_level,
                    importance_weight=float(skill.importance_weight),
                    embedding_dimension=len(embedding),
                )
            )

        index, uses_documents = await asyncio.to_thread(self._get_pinecone_index)
        if uses_documents:
            upsert_response = await asyncio.to_thread(
                index.documents.upsert,
                namespace=namespace,
                documents=document_records,
            )
            usage = getattr(upsert_response, "usage", None)
            upserted_count = int(
                getattr(upsert_response, "upserted_count", None)
                or (len(document_records) if usage is not None else len(document_records))
            )
        else:
            upsert_response = await asyncio.to_thread(
                index.upsert,
                vectors=pinecone_records,
                namespace=namespace,
            )
            upserted_count = int(getattr(upsert_response, "upserted_count", len(pinecone_records)))

        return IndustryIngestionResult(
            role_id=role_id,
            role_title=role_title,
            company=company,
            namespace=namespace,
            extracted_count=len(ner_result.skills),
            upserted_count=upserted_count,
            embedding_model=self.embedding_model,
            skills=upserted_summaries,
        )
