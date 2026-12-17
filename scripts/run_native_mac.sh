#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

# Keep Postgres, Redis, MinIO, and Worker running in Docker; run API natively on Apple Metal.
docker compose stop backend frontend >/dev/null 2>&1 || true
docker compose up -d postgres redis minio migrate worker

export GNOSIS_DATABASE_URL="postgresql+asyncpg://${GNOSIS_APP_DB_USER:-gnosis_app}:${GNOSIS_APP_DB_PASSWORD:-gnosis_local_dev_app_pw}@localhost:${POSTGRES_HOST_PORT:-5433}/${POSTGRES_DB:-gnosis}"
export GNOSIS_REDIS_URL="redis://localhost:${REDIS_PORT:-6379}/0"
export GNOSIS_ASR_PROVIDER="mlx_whisper"
export GNOSIS_TTS_KOKORO_MODEL_PATH="${ROOT_DIR}/.cache/gnosis/models/kokoro/kokoro-v1.0.onnx"
export GNOSIS_TTS_KOKORO_VOICES_PATH="${ROOT_DIR}/.cache/gnosis/models/kokoro/voices-v1.0.bin"
export GNOSIS_VOICE_PRELOAD="true"
export GNOSIS_CORS_ORIGINS='["http://localhost:3000","http://localhost:5173"]'

cd "${ROOT_DIR}/backend"
exec uv run uvicorn gnosis.api.app:create_app --factory --host 0.0.0.0 --port 8000
