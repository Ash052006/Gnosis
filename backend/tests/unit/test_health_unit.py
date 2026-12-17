"""Unit tests for /health and /ready endpoints without live dependencies."""

from __future__ import annotations

import httpx

from gnosis.api.app import create_app
from gnosis.core.config import Settings


async def test_health_endpoint_returns_ok() -> None:
    settings = Settings(
        env="test",
        database_url="postgresql+asyncpg://user:pass@127.0.0.1:59999/none",
        redis_url="redis://127.0.0.1:59999/0",
        db_connect_timeout_seconds=0.2,
        redis_timeout_seconds=0.2,
    )
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client,
    ):
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "service": "gnosis"}


async def test_ready_endpoint_returns_503_when_dependencies_down() -> None:
    settings = Settings(
        env="test",
        database_url="postgresql+asyncpg://user:pass@127.0.0.1:59999/none",
        redis_url="redis://127.0.0.1:59999/0",
        db_connect_timeout_seconds=0.2,
        redis_timeout_seconds=0.2,
    )
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client,
    ):
        resp = await client.get("/ready")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "not_ready"
        assert body["checks"]["postgres"] == "unavailable"
        assert body["checks"]["redis"] == "unavailable"
