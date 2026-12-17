# Dependency Licences and Maintenance Status

All external libraries and container base images are checked before adoption per `AGENTS.md` Engineering Rule 11.

## Backend (Python 3.12, verified from installed package metadata)

| Package | Version | Licence | Role | Maintenance Status |
| --- | --- | --- | --- | --- |
| `fastapi` | `0.168.1` | MIT | HTTP / WebSocket API framework | Active |
| `uvicorn` | `0.58.0` | BSD-3-Clause | ASGI server | Active |
| `pydantic` | `2.14.4` | MIT | Schema validation | Active |
| `pydantic-settings` | `2.16.4` | MIT | Env-validated config | Active |
| `sqlalchemy` | `2.0.59` | MIT | Async ORM & SQL builder | Active |
| `asyncpg` | `0.32.0` | Apache-2.0 | Async PostgreSQL driver | Active |
| `alembic` | `1.20.1` | MIT | Schema & RLS migrations | Active |
| `redis` | `5.3.1` | MIT | Async Redis client | Active |
| `ruff` | `0.17.7` | MIT | Linter & formatter (dev) | Active |
| `mypy` | `2.5.0` | MIT | Strict static type checker (dev) | Active |
| `pytest` | `9.2.0` | MIT | Test runner (dev) | Active |
| `pytest-asyncio` | `1.5.0` | Apache-2.0 | Async pytest plugin (dev) | Active |
| `httpx` | `0.29.0` | BSD-3-Clause | ASGI/HTTP test client (dev) | Active |
| `pip-audit` | `2.10.1` | Apache-2.0 | Python vulnerability scanner (dev) | Active |
| `detect-secrets` | `1.5.0` | Apache-2.0 | Pre-commit secret scanner (dev) | Active |

## Frontend (Node / npm, verified from `node_modules/*/package.json`)

| Package | Version | Licence | Role | Maintenance Status |
| --- | --- | --- | --- | --- |
| `react` | `18.3.1` | MIT | UI library | Active |
| `react-dom` | `18.3.1` | MIT | DOM renderer | Active |
| `vite` | `6.4.6` | MIT | Dev server & bundler (dev) | Active |
| `typescript` | `5.6.3` | Apache-2.0 | Type checker (dev) | Active |
| `eslint` | `9.39.5` | MIT | JS/TS linter (dev) | Active |

## Infrastructure Images (Docker Compose)

| Image | Pinned Tag | Licence | Role |
| --- | --- | --- | --- |
| `postgres` | `16.6-alpine` | PostgreSQL License | Primary database + RLS + durable job queue |
| `redis` | `7.4.1-alpine` | RSALv2 / SSPLv1 (Redis 7.4) | Ephemeral session cache / pub-sub (local dev; evaluate Valkey for hosted/redistributed deployments) |
| `rustfs/rustfs` | `1.0.7` | Apache-2.0 | Local S3-compatible object storage (`minio` service; replaces discontinued MinIO community images) |
| `nginxinc/nginx-unprivileged` | `1.27.3-alpine` | 2-Clause BSD | Non-root static frontend & `/health` reverse proxy |
