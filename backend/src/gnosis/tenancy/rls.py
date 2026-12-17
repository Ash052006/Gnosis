"""PostgreSQL Row-Level Security (RLS) helpers."""

from __future__ import annotations

import uuid

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

TENANT_SETTING_KEY = "app.current_tenant_id"


async def set_tenant_context(session: AsyncSession, tenant_id: uuid.UUID) -> None:
    """Bind the active tenant UUID for the current database transaction."""
    # Validate UUID format explicitly and use parameterized set_config(..., is_local=true).
    normalized = str(uuid.UUID(str(tenant_id)))
    await session.execute(
        text("SELECT set_config(:setting_key, :tenant_id, true)"),
        {"setting_key": TENANT_SETTING_KEY, "tenant_id": normalized},
    )


async def clear_tenant_context(session: AsyncSession) -> None:
    """Clear the active tenant UUID for the current database transaction."""
    await session.execute(
        text("SELECT set_config(:setting_key, '', true)"),
        {"setting_key": TENANT_SETTING_KEY},
    )
