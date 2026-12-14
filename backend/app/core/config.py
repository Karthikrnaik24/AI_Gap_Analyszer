"""Application settings loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    """Central configuration for the AI-Based Student Skill Gap Analyzer backend."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    PROJECT_NAME: str = "AI-Based Student Skill Gap Analyzer"
    API_V1_PREFIX: str = "/api/v1"
    ENVIRONMENT: str = Field(default="development")
    DEBUG: bool = Field(default=False)

    # MongoDB (async Motor)
    MONGODB_URI: str = Field(default="mongodb://localhost:27017")
    MONGODB_DB_NAME: str = Field(default="skill_gap_analyzer")
    MONGODB_MAX_POOL_SIZE: int = Field(default=50, ge=1)
    MONGODB_SERVER_SELECTION_TIMEOUT_MS: int = Field(default=5000, ge=100)

    # Pinecone Vector Database
    PINECONE_API_KEY: str | None = Field(default=None)
    PINECONE_INDEX_NAME: str = Field(default="skill-gap-embeddings")
    PINECONE_ENVIRONMENT: str | None = Field(default=None)

    # GitHub REST API
    GITHUB_API_BASE_URL: str = Field(default="https://api.github.com")
    GITHUB_TOKEN: str | None = Field(default=None)
    GITHUB_REQUEST_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0)
    GITHUB_MAX_FILES_PER_REPO: int = Field(default=100, ge=1, le=1000)
    GITHUB_MAX_CONCURRENT_REQUESTS: int = Field(default=8, ge=1, le=32)

    # Google Gemini API
    GEMINI_API_KEY: str | None = Field(default=None)
    GEMINI_MODEL: str = Field(default="gemini-3.5-flash-lite")
    GEMINI_EMBEDDING_MODEL: str = Field(default="gemini-embedding-001")
    GEMINI_EMBEDDING_DIMENSION: int = Field(default=768, ge=1)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
