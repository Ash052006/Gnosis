"""Background worker process entrypoint."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gnosis.core.config import get_settings
from gnosis.core.logging import configure_logging
from gnosis.extraction.pipeline import EXTRACTION_PROMPT_VERSION
from gnosis.graph.models import MicroInterviewRecord
from gnosis.graph.projection import extract_interview_and_persist_claims
from gnosis.jobs.runner import DurableJobRunner, JobRegistry
from gnosis.llm.budget import TenantBudgetGuard
from gnosis.llm.registry import create_llm_provider
from gnosis.tenancy.db import create_engine, create_session_factory

logger = logging.getLogger(__name__)


async def _health_noop_handler(_session: AsyncSession, _payload: dict[str, Any]) -> None:
    """Built-in Phase 0 no-op job handler for smoke testing the worker."""
    return None


async def _run_extraction_job_handler(session: AsyncSession, payload: dict[str, Any]) -> None:
    """Durable background extraction + graph rebuild job for one interview."""
    tenant_id = uuid.UUID(str(payload["tenant_id"]))
    interview_id = uuid.UUID(str(payload["interview_id"]))
    settings = get_settings()
    budget = TenantBudgetGuard(budget_usd=settings.llm_tenant_budget_usd)
    llm = create_llm_provider(settings, budget_guard=budget)
    await extract_interview_and_persist_claims(
        session,
        tenant_id=tenant_id,
        interview_id=interview_id,
        llm=llm if payload.get("use_llm", True) else None,
        llm_timeout_seconds=settings.llm_timeout_seconds,
        rebuild_after=True,
    )


async def _schedule_micro_interview_handler(session: AsyncSession, payload: dict[str, Any]) -> None:
    """Mark disputed micro-interview record ready/active in worker."""
    disputed_key = str(payload.get("disputed_item_key", ""))
    process_name = str(payload.get("process_name", "accounts_payable"))
    if not disputed_key:
        return
    rec = (
        await session.execute(
            select(MicroInterviewRecord).where(
                MicroInterviewRecord.process_name == process_name,
                MicroInterviewRecord.disputed_item_key == disputed_key,
            )
        )
    ).scalar_one_or_none()
    if rec is not None and rec.status == "scheduled":
        logger.info(
            "Micro-interview queued and confirmed for disputed item",
            extra={
                "disputed_item_key": disputed_key,
                "prompt_version": EXTRACTION_PROMPT_VERSION,
            },
        )


def build_default_registry() -> JobRegistry:
    """Create the worker job handler registry."""
    registry = JobRegistry()
    registry.register("system.noop", _health_noop_handler)
    registry.register("extraction.run_interview", _run_extraction_job_handler)
    registry.register("interview.schedule_micro_interview", _schedule_micro_interview_handler)
    return registry


async def run_worker() -> None:
    """Start the durable job runner and wait for shutdown signal."""
    settings = get_settings()
    configure_logging(level=settings.log_level, json_format=settings.log_json)

    engine = create_engine(settings)
    session_factory = create_session_factory(engine)
    registry = build_default_registry()
    worker_id = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"

    runner = DurableJobRunner(
        session_factory,
        registry,
        worker_id=worker_id,
        base_backoff_seconds=settings.worker_base_backoff_seconds,
        max_backoff_seconds=settings.worker_max_backoff_seconds,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)

    logger.info("Starting Gnosis durable job worker", extra={"worker_id": worker_id})
    try:
        await runner.run_forever(
            stop_event,
            poll_interval_seconds=settings.worker_poll_interval_seconds,
        )
    finally:
        await engine.dispose()
        logger.info("Stopped Gnosis durable job worker", extra={"worker_id": worker_id})


def main() -> None:
    """CLI entrypoint."""
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
