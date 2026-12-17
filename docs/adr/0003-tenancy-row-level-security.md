# ADR 0003: Multi-Tenant Isolation via PostgreSQL Row-Level Security

- **Status:** Accepted
- **Date:** 2026-12-17

## Context
Gnosis handles sensitive employee interview transcripts, connector metadata, and organizational process graphs across multiple customer tenants. Relying solely on application-level `WHERE tenant_id = ...` filters creates a high risk of cross-tenant data leakage if any query or ORM helper omits the filter.

## Decision
Enforce tenant isolation inside PostgreSQL using **Row-Level Security (RLS)**:
1. Every domain table includes a non-nullable `tenant_id` foreign key referencing `tenants(id)`.
2. Every tenant-scoped table enables **`ENABLE ROW LEVEL SECURITY`** and **`FORCE ROW LEVEL SECURITY`**.
3. Policies require `tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid` for both `USING` (reads/deletes) and `WITH CHECK` (inserts/updates). When the setting is unset or empty, the expression evaluates to `NULL` (fail-closed: zero rows visible, writes rejected).
4. The API and job execution sessions connect as a dedicated **non-superuser** role (`gnosis_app`, `NOSUPERUSER`, `NOBYPASSRLS`) and set `SET LOCAL app.current_tenant_id = '<uuid>'` inside each request/job transaction.

## Alternatives Considered
1. **Application-only `WHERE tenant_id` filtering / SQLAlchemy query hooks**: Too fragile; raw SQL, migrations, or missed hooks leak data.
2. **Schema-per-tenant or database-per-tenant**: High migration and connection-pooling overhead for Alembic and PgBouncer/SQLAlchemy at early stage.

## Consequences
- **Positive:** Database enforces isolation even when application code has a missing filter bug; fail-closed default when tenant context is missing.
- **Negative:** Background workers claiming jobs across tenants require a privileged claim path (e.g., `SECURITY DEFINER` claim function or worker role) before dropping into the tenant-scoped `SET LOCAL` execution context; migrations must carefully include RLS policies on every new table (verified by an automated test/check).
- **Revisit if:** Regulatory requirements mandate physical database-per-tenant isolation for specific enterprise customers.
