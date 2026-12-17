"""Background worker process entrypoint."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from gnosis.core.config import get_settings
from gnosis.core.logging import configure_logging
from gnosis.jobs.runner import DurableJobRunner, JobRegistry
from gnosis.tenancy.db import create_engine, create_session_factory

logger = logging.getLogger(__name__)


async def _health_noop_handler(_session: AsyncSession, _payload: dict[str, object]) -> None:
    """Built-in Phase 0 no-op job handler for smoke testing the worker."""
    return None


def build_default_registry() -> JobRegistry:
    """Create the worker job handler registry."""
    registry = JobRegistry()
    registry.register("system.noop", _health_noop_handler)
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
