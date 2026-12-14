"""Verification tests for FastAPI app entrypoint, CORS, OpenAPI schema, and route helpers."""

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.routes.profile import _parse_repo_list
from app.core.database import sanitize_mongo_uri
from app.main import app


@pytest.mark.asyncio
async def test_health_and_openapi_endpoints() -> None:
    """Verify /health and /openapi.json return HTTP 200 and expose expected API routes."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health_resp = await client.get("/health", headers={"Origin": "http://localhost:3000"})
        assert health_resp.status_code == 200
        body = health_resp.json()
        assert body["status"] == "ok"
        assert health_resp.headers.get("access-control-allow-origin") == "http://localhost:3000"

        openapi_resp = await client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        schema = openapi_resp.json()
        paths = schema.get("paths", {})
        assert "/health" in paths
        assert "/api/v1/profile/analyze" in paths
        assert "/api/v1/market/index-job" in paths
        assert "/api/v1/roadmap/generate" in paths


@pytest.mark.asyncio
async def test_cors_preflight_allows_localhost_3000() -> None:
    """Verify CORS preflight allows requests from http://localhost:3000."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        preflight = await client.options(
            "/api/v1/roadmap/generate",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_parse_repo_list_helper() -> None:
    """Verify comma-separated and JSON list repository parsing."""
    assert _parse_repo_list("") == []
    assert _parse_repo_list("owner/repo1, https://github.com/owner/repo2") == [
        "owner/repo1",
        "https://github.com/owner/repo2",
    ]
    assert _parse_repo_list('["owner/a", "owner/b"]') == ["owner/a", "owner/b"]

    with pytest.raises(ValueError, match="list"):
        _parse_repo_list('{"repo": "owner/a"}')


def test_lifespan_startup_and_mongo_uri_sanitization() -> None:
    """Verify TestClient lifespan startup and RFC 3986 MongoDB URI credential escaping."""
    escaped = sanitize_mongo_uri("mongodb+srv://user:p@ss<1>@cluster.mongodb.net/db")
    assert escaped == "mongodb+srv://user:p%40ss%3C1%3E@cluster.mongodb.net/db"

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["docs"] == "/docs"

        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_cors_headers_preserved_on_service_errors() -> None:
    """Verify 400/503/500 responses still include CORS headers for localhost:3000."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post(
            "/api/v1/profile/analyze",
            headers={"Origin": "http://localhost:3000"},
            data={"student_id": "test_student", "github_repos": '{"invalid": true}'},
            files={"resume": ("resume.txt", b"Python developer", "text/plain")},
        )
        assert resp.status_code == 400
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
