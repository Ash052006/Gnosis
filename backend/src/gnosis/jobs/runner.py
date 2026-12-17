"""Durable job enqueueing, claiming, retry with exponential backoff, and dead-lettering."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gnosis.core.logging import log_context, redact_string
from gnosis.jobs.models import Job, JobDeadLetter, JobStatus, OutboxEvent
from gnosis.tenancy.models import utcnow
from gnosis.tenancy.rls import set_tenant_context

logger = logging.getLogger(__name__)

JobHandler = Callable[[AsyncSession, dict[str, Any]], Awaitable[None]]


class UnknownJobTypeError(RuntimeError):
    """Raised when a claimed job has no registered handler."""


@dataclass(frozen=True)
class ClaimedJob:
    """Snapshot of a job claimed by a worker."""

    id: uuid.UUID
    tenant_id: uuid.UUID
    job_type: str
    idempotency_key: str
    payload: dict[str, Any]
    attempts: int
    max_attempts: int


def compute_backoff_seconds(
    attempt: int,
    *,
    base_seconds: float,
    max_seconds: float,
) -> float:
    """Compute bounded exponential backoff delay in seconds for the completed attempt."""
    exponent = max(0, attempt - 1)
    delay = base_seconds * (2**exponent)
    return float(min(max_seconds, delay))


async def enqueue_job(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    job_type: str,
    idempotency_key: str,
    payload: dict[str, Any] | None = None,
    max_attempts: int = 5,
    run_at: datetime | None = None,
) -> Job:
    """Idempotently enqueue a durable job within the current tenant transaction."""
    now = utcnow()
    stmt = (
        pg_insert(Job)
        .values(
            id=uuid.uuid4(),
            tenant_id=tenant_id,
            job_type=job_type,
            idempotency_key=idempotency_key,
            payload=payload or {},
            status=JobStatus.PENDING.value,
            attempts=0,
            max_attempts=max_attempts,
            next_run_at=run_at or now,
            created_at=now,
            updated_at=now,
        )
        .on_conflict_do_nothing(index_elements=["tenant_id", "idempotency_key"])
    )
    await session.execute(stmt)
    result = await session.execute(
        select(Job).where(Job.tenant_id == tenant_id, Job.idempotency_key == idempotency_key)
    )
    return result.scalar_one()


async def enqueue_outbox_event(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    aggregate_type: str,
    aggregate_id: str,
    event_type: str,
    idempotency_key: str,
    payload: dict[str, Any] | None = None,
) -> OutboxEvent:
    """Idempotently record an outbox event within the current tenant transaction."""
    now = utcnow()
    stmt = (
        pg_insert(OutboxEvent)
        .values(
            id=uuid.uuid4(),
            tenant_id=tenant_id,
            aggregate_type=aggregate_type,
            aggregate_id=aggregate_id,
            event_type=event_type,
            idempotency_key=idempotency_key,
            payload=payload or {},
            created_at=now,
        )
        .on_conflict_do_nothing(index_elements=["tenant_id", "idempotency_key"])
    )
    await session.execute(stmt)
    result = await session.execute(
        select(OutboxEvent).where(
            OutboxEvent.tenant_id == tenant_id,
            OutboxEvent.idempotency_key == idempotency_key,
        )
    )
    return result.scalar_one()


class JobRegistry:
    """Maps job_type names to async handler functions."""

    def __init__(self) -> None:
        self._handlers: dict[str, JobHandler] = {}

    def register(self, job_type: str, handler: JobHandler) -> None:
        """Register an async handler for a job type."""
        self._handlers[job_type] = handler

    def get(self, job_type: str) -> JobHandler | None:
        """Return handler for job_type if registered."""
        return self._handlers.get(job_type)


class DurableJobRunner:
    """Claims and executes Postgres-backed jobs with tenant RLS, backoff, and dead-lettering."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        registry: JobRegistry,
        *,
        worker_id: str,
        base_backoff_seconds: float = 2.0,
        max_backoff_seconds: float = 60.0,
        job_timeout_seconds: float = 30.0,
    ) -> None:
        self._session_factory = session_factory
        self._registry = registry
        self._worker_id = worker_id
        self._base_backoff_seconds = base_backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds
        self._job_timeout_seconds = job_timeout_seconds

    async def _claim_next(self, now: datetime) -> ClaimedJob | None:
        async with self._session_factory() as session, session.begin():
            row = (
                await session.execute(
                    text(
                        "SELECT id, tenant_id, job_type, idempotency_key, payload, "
                        "attempts, max_attempts "
                        "FROM claim_next_job(:worker_id, :now)"
                    ),
                    {"worker_id": self._worker_id, "now": now},
                )
            ).first()
            if row is None:
                return None
            return ClaimedJob(
                id=uuid.UUID(str(row.id)),
                tenant_id=uuid.UUID(str(row.tenant_id)),
                job_type=str(row.job_type),
                idempotency_key=str(row.idempotency_key),
                payload=dict(row.payload or {}),
                attempts=int(row.attempts),
                max_attempts=int(row.max_attempts),
            )

    async def _mark_succeeded(self, claimed: ClaimedJob, now: datetime) -> None:
        await self._update_job_in_tenant(
            claimed.tenant_id,
            claimed.id,
            status=JobStatus.SUCCEEDED.value,
            locked_at=None,
            locked_by=None,
            last_error=None,
            completed_at=now,
            updated_at=now,
        )

    async def _update_job_in_tenant(
        self,
        tenant_id: uuid.UUID,
        job_id: uuid.UUID,
        **values: Any,
    ) -> None:
        async with self._session_factory() as session, session.begin():
            await set_tenant_context(session, tenant_id)
            await session.execute(update(Job).where(Job.id == job_id).values(**values))

    async def _handle_failure(
        self,
        claimed: ClaimedJob,
        error_message: str,
        now: datetime,
    ) -> None:
        safe_error = redact_string(error_message)[:2000]
        async with self._session_factory() as session, session.begin():
            await set_tenant_context(session, claimed.tenant_id)
            if claimed.attempts >= claimed.max_attempts:
                await session.execute(
                    update(Job)
                    .where(Job.id == claimed.id)
                    .values(
                        status=JobStatus.DEAD_LETTER.value,
                        locked_at=None,
                        locked_by=None,
                        last_error=safe_error,
                        completed_at=now,
                        updated_at=now,
                    )
                )
                session.add(
                    JobDeadLetter(
                        id=uuid.uuid4(),
                        tenant_id=claimed.tenant_id,
                        job_id=claimed.id,
                        job_type=claimed.job_type,
                        idempotency_key=claimed.idempotency_key,
                        payload=claimed.payload,
                        attempts=claimed.attempts,
                        last_error=safe_error,
                        failed_at=now,
                    )
                )
                logger.error(
                    "Job exhausted retries and moved to dead letter",
                    extra={
                        "job_type": claimed.job_type,
                        "attempts": claimed.attempts,
                        "max_attempts": claimed.max_attempts,
                    },
                )
            else:
                delay = compute_backoff_seconds(
                    claimed.attempts,
                    base_seconds=self._base_backoff_seconds,
                    max_seconds=self._max_backoff_seconds,
                )
                next_run = now + timedelta(seconds=delay)
                await session.execute(
                    update(Job)
                    .where(Job.id == claimed.id)
                    .values(
                        status=JobStatus.RETRYING.value,
                        next_run_at=next_run,
                        locked_at=None,
                        locked_by=None,
                        last_error=safe_error,
                        updated_at=now,
                    )
                )
                logger.warning(
                    "Job failed; scheduled retry",
                    extra={
                        "job_type": claimed.job_type,
                        "attempts": claimed.attempts,
                        "max_attempts": claimed.max_attempts,
                        "backoff_seconds": delay,
                    },
                )

    async def process_next_job(self, *, now: datetime | None = None) -> bool:
        """Claim and process a single due job. Returns True if a job was processed."""
        claim_time = now or utcnow()
        claimed = await self._claim_next(claim_time)
        if claimed is None:
            return False

        with log_context(tenant_id=str(claimed.tenant_id), job_id=str(claimed.id)):
            handler = self._registry.get(claimed.job_type)
            if handler is None:
                await self._handle_failure(
                    claimed,
                    f"Unknown job_type: {claimed.job_type}",
                    now or utcnow(),
                )
                return True

            try:
                async with (
                    asyncio.timeout(self._job_timeout_seconds),
                    self._session_factory() as session,
                    session.begin(),
                ):
                    await set_tenant_context(session, claimed.tenant_id)
                    await handler(session, claimed.payload)
                await self._mark_succeeded(claimed, now or utcnow())
                logger.info("Job succeeded", extra={"job_type": claimed.job_type})
            except Exception as exc:
                await self._handle_failure(
                    claimed,
                    f"{type(exc).__name__}: {exc}",
                    now or utcnow(),
                )
            return True

    async def run_forever(
        self,
        stop_event: asyncio.Event,
        *,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        """Poll and execute jobs until stop_event is set."""
        while not stop_event.is_set():
            processed = False
            try:
                processed = await self.process_next_job()
            except (OSError, TimeoutError, SQLAlchemyError):
                logger.exception("Worker loop error while polling jobs")

            if not processed:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=poll_interval_seconds)
                except TimeoutError:
                    continue
