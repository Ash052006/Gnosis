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
| `groq` | `1.7.0` | Apache-2.0 | Primary hosted LLM SDK (Phase 1) | Active |
| `google-genai` | `3.11.1` | Apache-2.0 | Gemini LLM adapter SDK (Phase 1) | Active |
| `faster-whisper` | `1.2.1` | MIT | Local CPU/CUDA Whisper ASR (Phase 1) | Active |
| `mlx-whisper` | `0.4.3` | MIT | Apple Silicon Metal Whisper ASR (Phase 1, macOS arm64 only) | Active |
| `silero-vad` | `6.3` | MIT | Local ONNX Voice Activity Detection (Phase 1) | Active |
| `kokoro-onnx` | `0.6.1` | MIT (package) / Apache-2.0 (model weights) | Local Hindi/English TTS wrapper (Phase 1) | Active |
| `espeakng-loader` / `phonemizer` | `0.2.4` / `3.6.0` | GPL-3.0-or-later | Phonemizer runtime dependency of `kokoro-onnx` | Active (note GPL-3.0 boundary for distribution) |
| `onnxruntime` | `1.32.0` | MIT | ONNX inference runtime for VAD & TTS | Active |
| `numpy` | `2.5.5` | BSD-3-Clause | PCM audio array processing | Active |
| `torch` | `2.15.0` | BSD-3-Clause | Tensor wrapper required by `silero-vad` | Active |
| `jiwer` | `4.0.0` | Apache-2.0 | WER/CER reference cross-check (dev, Phase 4) | Active |
| `rapidfuzz` | `4.0.1` | MIT | Post-ASR fuzzy domain vocabulary repair (Phase 4 dependency via runtime/dev) | Active |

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
