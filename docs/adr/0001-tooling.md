# ADR 0001: Python, Frontend, and Monorepo Tooling

- **Status:** Accepted
- **Date:** 2026-12-17

## Context
Gnosis requires a single-developer-friendly monorepo combining a typed async Python backend (ML/audio integrations, LLM orchestration, PostgreSQL RLS) and a React/TypeScript frontend, with fast reproducible installs, strict static checks, and secret scanning.

## Decision
1. **Python 3.12 + `uv`**: Manage Python dependencies, lockfile (`uv.lock`), and virtual environments via `uv`.
2. **FastAPI + Pydantic v2 + SQLAlchemy 2 (async) + Alembic**: Standardize typed API contracts, environment settings, and database migrations.
3. **Ruff + mypy (`strict = true`) + pytest (`pytest-asyncio`)**: Enforce formatting, linting (including security and async rules), strict static typing, and automated tests.
4. **React + TypeScript + Vite + ESLint**: Keep the frontend toolchain minimal and fast.
5. **pre-commit with `detect-secrets` and `gitleaks`**: Prevent accidental secret commits before CI.

## Alternatives Considered
- **Poetry / pip-tools**: Slower dependency resolution and environment management compared to `uv`.
- **Node/TypeScript backend**: Weak ecosystem for local ASR/VAD/TTS (`faster-whisper`, Silero VAD, Indic TTS) and process-mining libraries.
- **Unpinned `pip install`**: Non-reproducible builds across macOS dev and Windows benchmark machines.

## Consequences
- **Positive:** Fast deterministic lockfile installs across Mac, Linux CI, and Docker; strict type/lint catches bugs before runtime.
- **Negative:** Requires contributors to install `uv` and Node.js (or Docker).
- **Revisit if:** Team tooling standardizes on a different Python package manager or if voice pipelines are split into a separate service repo.
