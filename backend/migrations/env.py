"""Alembic async environment configuration."""

from __future__ import annotations

import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool, text
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from gnosis.core.config import get_settings
from gnosis.evidence import models as _evidence_models  # noqa: F401
from gnosis.interview import models as _interview_models  # noqa: F401
from gnosis.jobs import models as _jobs_models  # noqa: F401
from gnosis.tenancy.models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _get_migration_url() -> str:
    settings = get_settings()
    return settings.migration_database_url or settings.database_url


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = _get_migration_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Configure context and run migrations synchronously inside async connection."""
    app_user = os.getenv("GNOSIS_APP_DB_USER", "gnosis_app")
    app_password = os.getenv("GNOSIS_APP_DB_PASSWORD", "gnosis_local_dev_app_pw")

    connection.execute(
        text("SELECT set_config('gnosis.app_user', :app_user, true)"),
        {"app_user": app_user},
    )
    connection.execute(
        text("SELECT set_config('gnosis.app_password', :app_password, true)"),
        {"app_password": app_password},
    )
    connection.execute(
        text(
            """
            DO $$
            DECLARE
                u text := current_setting('gnosis.app_user');
                p text := current_setting('gnosis.app_password');
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = u) THEN
                    EXECUTE format(
                        'CREATE ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB '
                        'NOCREATEROLE NOBYPASSRLS PASSWORD %L',
                        u,
                        p
                    );
                END IF;
            END
            $$;
            """
        )
    )

    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()

    connection.execute(
        text(
            """
            DO $$
            DECLARE
                u text := current_setting('gnosis.app_user');
            BEGIN
                EXECUTE format('GRANT USAGE ON SCHEMA public TO %I', u);
                EXECUTE format(
                    'GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO %I',
                    u
                );
                EXECUTE format(
                    'GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO %I',
                    u
                );
                IF to_regclass('public.evidence') IS NOT NULL THEN
                    EXECUTE format('REVOKE UPDATE ON TABLE evidence FROM %I', u);
                END IF;
            END
            $$;
            """
        )
    )


async def run_async_migrations() -> None:
    """Create async engine and run migrations."""
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = _get_migration_url()

    connectable = async_engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
        await connection.commit()

    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
