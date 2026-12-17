# Gnosis

Voice-led process discovery and evidence-backed context graph platform.

## Quick Start (Under 10 Minutes)

### Prerequisites
- Docker and Docker Compose (`docker compose version`)
- Optional for local development/tests outside containers:
  - Python 3.12 + [`uv`](https://docs.astral.sh/uv/)
  - Node.js 22+ & `npm`

### 1. Clone and configure environment
```bash
cp .env.example .env
```

### 2. Start the full stack
```bash
docker compose up -d --build
```

This starts:
- `postgres` (`5433` host -> `5432` container) — PostgreSQL 16 with Row-Level Security (RLS)
- `redis` (`6379`) — Ephemeral state / readiness check
- `minio` (`9000` API, `9001` console) — Local S3-compatible object storage
- `migrate` — Applies Alembic migrations and creates the non-superuser `gnosis_app` role
- `backend` (`8000`) — FastAPI (`/health`, `/ready`)
- `worker` — Durable Postgres-backed job worker (`gnosis.jobs.worker`)
- `frontend` (`3000`) — React + TypeScript UI calling `/health`

### 3. Verify services
```bash
docker compose ps
curl -s http://localhost:8000/health
curl -s http://localhost:8000/ready
```
Open http://localhost:3000 in your browser to see the frontend health check card.

### 4. Local development & running tests
With `postgres` and `redis` running via `docker compose up -d postgres redis migrate`:

```bash
cd backend
uv sync --all-groups
uv run ruff check src tests migrations
uv run mypy src tests
uv run pytest
```

Frontend lint & build:
```bash
cd frontend
npm ci
npm run lint
npm run build
```

## Architecture & Docs
- [AGENTS.md](AGENTS.md) — Architecture, privacy (`K = 5`), and engineering rules
- [docs/slo.md](docs/slo.md) — SLO definitions (targets intentionally blank pending baseline runs)
- [docs/licences.md](docs/licences.md) — Verified dependency licences
- [docs/adr/](docs/adr/) — Architecture Decision Records (`0001`–`0004`)
