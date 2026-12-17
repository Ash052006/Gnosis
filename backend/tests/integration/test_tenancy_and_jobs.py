"""Integration tests for PostgreSQL RLS tenancy isolation, durable jobs, and /ready."""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy import delete, select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from gnosis.api.app import create_app
from gnosis.core.config import Settings
from gnosis.jobs.models import Job, JobDeadLetter, JobStatus, OutboxEvent
from gnosis.jobs.runner import DurableJobRunner, JobRegistry, enqueue_job, enqueue_outbox_event
from gnosis.tenancy.db import create_engine, create_session_factory
from gnosis.tenancy.models import Tenant
from gnosis.tenancy.rls import clear_tenant_context, set_tenant_context

pytestmark = pytest.mark.integration


def _test_settings() -> Settings:
    db_url = os.getenv(
        "GNOSIS_TEST_DATABASE_URL",
        "postgresql+asyncpg://gnosis_app:gnosis_local_dev_app_pw@localhost:5433/gnosis",
    )
    mig_url = os.getenv(
        "GNOSIS_TEST_MIGRATION_DATABASE_URL",
        "postgresql+asyncpg://gnosis_admin:gnosis_local_dev_admin_pw@localhost:5433/gnosis",
    )
    redis_url = os.getenv("GNOSIS_TEST_REDIS_URL", "redis://localhost:6379/0")
    return Settings(
        env="test",
        database_url=db_url,
        migration_database_url=mig_url,
        redis_url=redis_url,
        db_connect_timeout_seconds=3.0,
        redis_timeout_seconds=2.0,
    )


@pytest.fixture
async def db_engines() -> AsyncIterator[tuple[Settings, AsyncEngine, AsyncEngine]]:
    settings = _test_settings()
    app_engine = create_engine(settings, database_url=settings.database_url)
    admin_engine = create_engine(settings, database_url=settings.migration_database_url)
    try:
        yield settings, app_engine, admin_engine
    finally:
        await app_engine.dispose()
        await admin_engine.dispose()


async def _create_two_tenants(
    admin_factory: async_sessionmaker[AsyncSession],
) -> tuple[uuid.UUID, uuid.UUID]:
    t1 = uuid.uuid4()
    t2 = uuid.uuid4()
    async with admin_factory() as session, session.begin():
        session.add_all(
            [
                Tenant(id=t1, slug=f"tenant-a-{t1.hex[:8]}", name="Tenant A"),
                Tenant(id=t2, slug=f"tenant-b-{t2.hex[:8]}", name="Tenant B"),
            ]
        )
    return t1, t2


async def _cleanup_tenants(
    admin_factory: async_sessionmaker[AsyncSession],
    tenant_ids: list[uuid.UUID],
) -> None:
    async with admin_factory() as session, session.begin():
        await session.execute(delete(Tenant).where(Tenant.id.in_(tenant_ids)))


async def test_rls_prevents_cross_tenant_read_and_write_even_without_where_clause(
    db_engines: tuple[Settings, AsyncEngine, AsyncEngine],
) -> None:
    _, app_engine, admin_engine = db_engines
    app_factory = create_session_factory(app_engine)
    admin_factory = create_session_factory(admin_engine)

    # Verify the runtime DB role is NOT a superuser and does NOT bypass RLS.
    async with app_factory() as session:
        role_row = (
            await session.execute(
                text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
            )
        ).one()
        assert role_row.rolsuper is False
        assert role_row.rolbypassrls is False

    tenant_a, tenant_b = await _create_two_tenants(admin_factory)
    try:
        async with app_factory() as session, session.begin():
            await set_tenant_context(session, tenant_a)
            job_a = await enqueue_job(
                session,
                tenant_id=tenant_a,
                job_type="test.rls",
                idempotency_key="key-a",
                payload={"tenant": "A"},
            )
            await enqueue_outbox_event(
                session,
                tenant_id=tenant_a,
                aggregate_type="job",
                aggregate_id=str(job_a.id),
                event_type="job.created",
                idempotency_key="outbox-a",
            )

        async with app_factory() as session, session.begin():
            await set_tenant_context(session, tenant_b)
            job_b = await enqueue_job(
                session,
                tenant_id=tenant_b,
                job_type="test.rls",
                idempotency_key="key-b",
                payload={"tenant": "B"},
            )
            await enqueue_outbox_event(
                session,
                tenant_id=tenant_b,
                aggregate_type="job",
                aggregate_id=str(job_b.id),
                event_type="job.created",
                idempotency_key="outbox-b",
            )

        # Buggy application code simulation: SELECT without WHERE tenant_id = ...
        async with app_factory() as session, session.begin():
            await set_tenant_context(session, tenant_a)
            visible_jobs = (await session.execute(select(Job))).scalars().all()
            visible_outbox = (await session.execute(select(OutboxEvent))).scalars().all()
            assert [j.id for j in visible_jobs] == [job_a.id]
            assert all(e.tenant_id == tenant_a for e in visible_outbox)

            # Buggy UPDATE targeting tenant B's job by ID must affect 0 rows.
            upd_res = await session.execute(
                update(Job).where(Job.id == job_b.id).values(status="tampered").returning(Job.id)
            )
            assert upd_res.scalars().all() == []

            # Buggy DELETE targeting tenant B's job by ID must affect 0 rows.
            del_res = await session.execute(delete(Job).where(Job.id == job_b.id).returning(Job.id))
            assert del_res.scalars().all() == []

        # Buggy INSERT attempting to write a row for tenant B under tenant A context must fail.
        with pytest.raises(DBAPIError):
            async with app_factory() as session, session.begin():
                await set_tenant_context(session, tenant_a)
                session.add(
                    Job(
                        id=uuid.uuid4(),
                        tenant_id=tenant_b,
                        job_type="test.rls",
                        idempotency_key="cross-tenant-insert",
                        payload={},
                    )
                )
                await session.flush()

        # Fail-closed check: no tenant context set -> 0 rows visible, inserts rejected.
        async with app_factory() as session, session.begin():
            await clear_tenant_context(session)
            assert (await session.execute(select(Job))).scalars().all() == []

        with pytest.raises(DBAPIError):
            async with app_factory() as session, session.begin():
                await clear_tenant_context(session)
                session.add(
                    Job(
                        id=uuid.uuid4(),
                        tenant_id=tenant_a,
                        job_type="test.rls",
                        idempotency_key="no-context-insert",
                        payload={},
                    )
                )
                await session.flush()

        # Confirm tenant B's job remained intact.
        async with app_factory() as session, session.begin():
            await set_tenant_context(session, tenant_b)
            refreshed_b = (
                await session.execute(select(Job).where(Job.id == job_b.id))
            ).scalar_one()
            assert refreshed_b.status == JobStatus.PENDING.value
    finally:
        await _cleanup_tenants(admin_factory, [tenant_a, tenant_b])


async def test_durable_job_idempotency_retries_backoff_and_dead_letter(
    db_engines: tuple[Settings, AsyncEngine, AsyncEngine],
) -> None:
    _, app_engine, admin_engine = db_engines
    app_factory = create_session_factory(app_engine)
    admin_factory = create_session_factory(admin_engine)

    tenant_id, _ = await _create_two_tenants(admin_factory)
    try:
        t0 = datetime(2026, 12, 17, 12, 0, 0, tzinfo=UTC)
        async with app_factory() as session, session.begin():
            await set_tenant_context(session, tenant_id)
            first = await enqueue_job(
                session,
                tenant_id=tenant_id,
                job_type="test.always_fail",
                idempotency_key="same-idem-key",
                payload={"attempt_target": 3},
                max_attempts=3,
                run_at=t0,
            )
            second = await enqueue_job(
                session,
                tenant_id=tenant_id,
                job_type="test.always_fail",
                idempotency_key="same-idem-key",
                payload={"attempt_target": 3},
                max_attempts=3,
                run_at=t0,
            )
            assert first.id == second.id

        registry = JobRegistry()

        async def failing_handler(_session: AsyncSession, _payload: dict[str, object]) -> None:
            raise RuntimeError("simulated upstream failure with token=secret_xyz")

        registry.register("test.always_fail", failing_handler)
        runner = DurableJobRunner(
            app_factory,
            registry,
            worker_id="test-worker-1",
            base_backoff_seconds=10.0,
            max_backoff_seconds=60.0,
        )

        # Attempt 1 at t0 -> retrying with +10s backoff
        assert await runner.process_next_job(now=t0) is True
        async with app_factory() as session, session.begin():
            await set_tenant_context(session, tenant_id)
            job = (await session.execute(select(Job).where(Job.id == first.id))).scalar_one()
            assert job.status == JobStatus.RETRYING.value
            assert job.attempts == 1
            assert job.next_run_at == t0 + timedelta(seconds=10)
            assert job.last_error is not None
            assert "secret_xyz" not in job.last_error

        # Polling before backoff expires does nothing
        assert await runner.process_next_job(now=t0 + timedelta(seconds=5)) is False

        # Attempt 2 at t0 + 10s -> retrying with +20s backoff
        t1 = t0 + timedelta(seconds=10)
        assert await runner.process_next_job(now=t1) is True
        async with app_factory() as session, session.begin():
            await set_tenant_context(session, tenant_id)
            job = (await session.execute(select(Job).where(Job.id == first.id))).scalar_one()
            assert job.status == JobStatus.RETRYING.value
            assert job.attempts == 2
            assert job.next_run_at == t1 + timedelta(seconds=20)

        # Attempt 3 at t1 + 20s -> dead_letter and row in job_dead_letters
        t2 = t1 + timedelta(seconds=20)
        assert await runner.process_next_job(now=t2) is True
        async with app_factory() as session, session.begin():
            await set_tenant_context(session, tenant_id)
            job = (await session.execute(select(Job).where(Job.id == first.id))).scalar_one()
            assert job.status == JobStatus.DEAD_LETTER.value
            assert job.attempts == 3

            dlq = (
                await session.execute(select(JobDeadLetter).where(JobDeadLetter.job_id == first.id))
            ).scalar_one()
            assert dlq.attempts == 3
            assert dlq.job_type == "test.always_fail"
            assert "secret_xyz" not in dlq.last_error

        # No further retries after dead-lettering
        assert await runner.process_next_job(now=t2 + timedelta(hours=1)) is False
    finally:
        await _cleanup_tenants(admin_factory, [tenant_id])


async def test_durable_job_runs_handler_inside_tenant_rls_and_succeeds(
    db_engines: tuple[Settings, AsyncEngine, AsyncEngine],
) -> None:
    _, app_engine, admin_engine = db_engines
    app_factory = create_session_factory(app_engine)
    admin_factory = create_session_factory(admin_engine)

    tenant_a, tenant_b = await _create_two_tenants(admin_factory)
    try:
        t0 = datetime(2026, 12, 17, 12, 0, 0, tzinfo=UTC)
        async with app_factory() as session, session.begin():
            await set_tenant_context(session, tenant_b)
            await enqueue_job(
                session,
                tenant_id=tenant_b,
                job_type="test.other",
                idempotency_key="other-b",
                run_at=t0 + timedelta(hours=1),
            )

        async with app_factory() as session, session.begin():
            await set_tenant_context(session, tenant_a)
            job_a = await enqueue_job(
                session,
                tenant_id=tenant_a,
                job_type="test.emit_outbox",
                idempotency_key="emit-a",
                run_at=t0,
            )

        seen_job_ids: list[uuid.UUID] = []
        registry = JobRegistry()

        async def emit_handler(session: AsyncSession, _payload: dict[str, object]) -> None:
            # Query without WHERE tenant_id: RLS must isolate to tenant_a only.
            jobs_visible = (await session.execute(select(Job))).scalars().all()
            seen_job_ids.extend(j.id for j in jobs_visible)
            await enqueue_outbox_event(
                session,
                tenant_id=tenant_a,
                aggregate_type="job",
                aggregate_id=str(job_a.id),
                event_type="job.processed",
                idempotency_key="processed-a",
            )

        registry.register("test.emit_outbox", emit_handler)
        runner = DurableJobRunner(app_factory, registry, worker_id="test-worker-ok")

        assert await runner.process_next_job(now=t0) is True
        assert seen_job_ids == [job_a.id]

        async with app_factory() as session, session.begin():
            await set_tenant_context(session, tenant_a)
            refreshed = (await session.execute(select(Job).where(Job.id == job_a.id))).scalar_one()
            assert refreshed.status == JobStatus.SUCCEEDED.value
            events = (await session.execute(select(OutboxEvent))).scalars().all()
            assert len(events) == 1
            assert events[0].event_type == "job.processed"
    finally:
        await _cleanup_tenants(admin_factory, [tenant_a, tenant_b])


async def test_ready_endpoint_succeeds_with_live_postgres_and_redis(
    db_engines: tuple[Settings, AsyncEngine, AsyncEngine],
) -> None:
    settings, _, _ = db_engines
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client,
    ):
        resp = await client.get("/ready")
        assert resp.status_code == 200
        assert resp.json() == {
            "status": "ready",
            "checks": {"postgres": "ok", "redis": "ok"},
        }
