"""Async SQLAlchemy 2 engine, session factory, and FastAPI dependency helpers."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Header, HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from gnosis.core.config import Settings
from gnosis.core.logging import log_context
from gnosis.tenancy.rls import set_tenant_context


def create_engine(settings: Settings, *, database_url: str | None = None) -> AsyncEngine:
    """Create an async SQLAlchemy engine with bounded pool and connect timeout."""
    url = database_url or settings.database_url
    return create_async_engine(
        url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_pre_ping=True,
        connect_args={"timeout": settings.db_connect_timeout_seconds},
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session maker."""
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


async def check_database_ready(engine: AsyncEngine, timeout_seconds: float) -> bool:
    """Execute a lightweight query within timeout to verify database readiness."""
    try:
        async with asyncio.timeout(timeout_seconds), engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except (OSError, TimeoutError, SQLAlchemyError):
        return False


def parse_tenant_header(
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-Id")] = None,
) -> uuid.UUID:
    """Parse and validate the X-Tenant-Id request header."""
    if not x_tenant_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing X-Tenant-Id header",
        )
    try:
        return uuid.UUID(x_tenant_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid X-Tenant-Id UUID",
        ) from exc


async def get_tenant_session(
    request: Request,
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-Id")] = None,
) -> AsyncIterator[AsyncSession]:
    """Yield a transaction-scoped AsyncSession with PostgreSQL RLS bound to the request tenant."""
    tenant_id = parse_tenant_header(x_tenant_id)
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    with log_context(tenant_id=str(tenant_id)):
        async with session_factory() as session, session.begin():
            await set_tenant_context(session, tenant_id)
            yield session
