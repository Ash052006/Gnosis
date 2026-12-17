"""Liveness (/health) and readiness (/ready) endpoints."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from redis.asyncio import Redis
from redis.exceptions import RedisError

from gnosis.core.config import Settings
from gnosis.tenancy.db import check_database_ready

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Liveness response payload."""

    status: str
    service: str


class ReadinessChecks(BaseModel):
    """Dependency readiness statuses."""

    postgres: str
    redis: str


class ReadinessResponse(BaseModel):
    """Readiness response payload."""

    status: str
    checks: ReadinessChecks


async def _check_redis_ready(redis_client: Redis | None, timeout_seconds: float) -> bool:
    if redis_client is None:
        return False
    try:
        async with asyncio.timeout(timeout_seconds):
            pong = await redis_client.ping()
        return bool(pong)
    except (OSError, TimeoutError, RedisError):
        return False


@router.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def health() -> HealthResponse:
    """Liveness check (process is running)."""
    return HealthResponse(status="ok", service="gnosis")


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
async def ready(request: Request) -> JSONResponse:
    """Readiness check (verifies PostgreSQL and Redis connectivity)."""
    settings: Settings = request.app.state.settings
    engine = request.app.state.engine
    redis_client: Redis | None = getattr(request.app.state, "redis_client", None)

    pg_ok, redis_ok = await asyncio.gather(
        check_database_ready(engine, settings.db_connect_timeout_seconds),
        _check_redis_ready(redis_client, settings.redis_timeout_seconds),
    )

    checks = ReadinessChecks(
        postgres="ok" if pg_ok else "unavailable",
        redis="ok" if redis_ok else "unavailable",
    )
    all_ok = pg_ok and redis_ok
    payload = ReadinessResponse(status="ready" if all_ok else "not_ready", checks=checks)

    if not all_ok:
        logger.warning(
            "Readiness check failed",
            extra={"postgres": checks.postgres, "redis": checks.redis},
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )

    return JSONResponse(status_code=status.HTTP_200_OK, content=payload.model_dump())
