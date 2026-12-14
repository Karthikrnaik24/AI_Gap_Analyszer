"""FastAPI application entrypoint for the AI-Based Student Skill Gap Analyzer."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from google.genai.errors import APIError as GeminiAPIError
from pymongo.errors import PyMongoError

from app.api.routes import market, profile, roadmap
from app.core.config import settings
from app.core.database import db_manager

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage Motor MongoDB client initialization and shutdown."""
    try:
        db_manager.connect()
    except PyMongoError as exc:
        logger.warning("MongoDB initial client setup deferred: %s", exc)
    try:
        yield
    finally:
        db_manager.close()


def create_app() -> FastAPI:
    """Instantiate and configure the FastAPI application."""
    application = FastAPI(
        title=settings.PROJECT_NAME,
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def catch_backend_errors_inside_cors(request: Request, call_next):
        """Ensure backend/service errors return JSON inside CORSMiddleware."""
        try:
            return await call_next(request)
        except PyMongoError as exc:
            logger.exception("MongoDB operation failed on %s", request.url.path)
            return JSONResponse(
                status_code=503,
                content={
                    "detail": (
                        f"MongoDB connection/operation failed: {exc}. "
                        "Verify MONGODB_URI in backend/.env and MongoDB Atlas Network Access."
                    )
                },
            )
        except GeminiAPIError as exc:
            logger.exception("Gemini API error on %s", request.url.path)
            return JSONResponse(
                status_code=502,
                content={"detail": f"Gemini API error: {exc}"},
            )
        except Exception as exc:
            logger.exception("Unhandled error on %s", request.url.path)
            detail_msg = str(exc) or str(exc.__cause__ or "") or "Upstream network connection failed"
            status_code = 502 if "Connect" in type(exc).__name__ or "Timeout" in type(exc).__name__ else 500
            return JSONResponse(
                status_code=status_code,
                content={"detail": f"{type(exc).__name__}: {detail_msg}"},
            )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/", tags=["health"])
    async def root() -> dict[str, object]:
        """Return API root metadata and useful endpoint links."""
        return {
            "status": "ok",
            "service": settings.PROJECT_NAME,
            "docs": "/docs",
            "openapi": "/openapi.json",
            "health": "/health",
            "api_prefix": settings.API_V1_PREFIX,
            "frontend_url": "http://localhost:3000",
        }

    @application.get("/health", tags=["health"])
    async def health_check() -> dict[str, str]:
        """Return service health status."""
        return {
            "status": "ok",
            "service": settings.PROJECT_NAME,
            "environment": settings.ENVIRONMENT,
        }

    application.include_router(profile.router, prefix=settings.API_V1_PREFIX)
    application.include_router(market.router, prefix=settings.API_V1_PREFIX)
    application.include_router(roadmap.router, prefix=settings.API_V1_PREFIX)

    return application


app = create_app()
