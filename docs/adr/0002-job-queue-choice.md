# ADR 0002: Durable Job Queue Choice (Postgres-Backed Queue vs Celery + Redis)

- **Status:** Accepted
- **Date:** 2026-12-17

## Context
Gnosis runs asynchronous background jobs (extraction pipelines, connector incremental syncs, graph rebuilds, retention deletions) that must be durable, idempotent, retryable with exponential backoff, and send exhausted jobs to a dead-letter store. They must also participate in the transactional outbox pattern alongside PostgreSQL domain writes.

## Decision
Use a **PostgreSQL-backed durable queue** (`jobs`, `job_dead_letters`, `outbox_events`) polled with `SELECT ... FOR UPDATE SKIP LOCKED`, with an explicit `idempotency_key` per tenant, exponential backoff (`next_run_at`), bounded `max_attempts`, and a dedicated `worker` service in Docker Compose. Keep Redis strictly for ephemeral session/pub-sub state and caching.

## Alternatives Considered
1. **Celery + Redis**: Mature task queue, but Redis persistence is not transactionally atomic with PostgreSQL domain writes without building an outbox relay anyway; adds Celery worker/broker serialization complexity and extra failure modes for a solo developer.
2. **Procrastinate (Postgres-backed Python library)**: Strong fit on Postgres, but a thin ~150-line custom `SKIP LOCKED` runner gives us direct control over tenant-scoped RLS context switching (`SET LOCAL app.current_tenant_id`), `job_dead_letters` schema, and `outbox_events` integration with zero third-party worker magic.
3. **Temporal**: Excellent durable execution engine, but excessive operational overhead for Phase 0–8 on a 16 GB dev laptop.

## Consequences
- **Positive:** Single transactional store for domain data, outbox events, jobs, and dead letters; zero lost tasks on broker crash; simpler `docker compose up`.
- **Negative:** Polling adds sub-second dispatch latency unless paired with `LISTEN/NOTIFY` later; throughput is bounded by PostgreSQL write IOPS (sufficient for single-tenant/pilot scale).
- **Revisit if:** Job throughput exceeds several hundred tasks/sec or long-running multi-day human-in-the-loop workflows demand Temporal.
