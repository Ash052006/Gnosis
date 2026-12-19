"""Environment-validated Pydantic settings for Gnosis."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="GNOSIS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["development", "test", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_json: bool = True

    api_host: str = "0.0.0.0"  # noqa: S104
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://localhost:3000"]
    )

    database_url: str = (
        "postgresql+asyncpg://gnosis_app:"
        "gnosis_local_dev_app_pw@postgres:5432/gnosis"  # pragma: allowlist secret
    )
    migration_database_url: str | None = None
    db_connect_timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)
    db_pool_size: int = Field(default=10, ge=1, le=100)
    db_max_overflow: int = Field(default=10, ge=0, le=100)

    redis_url: str = "redis://redis:6379/0"
    redis_timeout_seconds: float = Field(default=3.0, gt=0.0, le=60.0)

    s3_endpoint_url: str = "http://minio:9000"
    s3_bucket: str = "gnosis-artifacts"

    worker_poll_interval_seconds: float = Field(default=1.0, gt=0.0, le=60.0)
    worker_max_attempts: int = Field(default=5, ge=1, le=50)
    worker_base_backoff_seconds: float = Field(default=2.0, gt=0.0, le=300.0)
    worker_max_backoff_seconds: float = Field(default=60.0, gt=0.0, le=3600.0)

    privacy_min_group_size: int = Field(default=5, ge=1, le=100)

    llm_primary_provider: Literal["groq", "gemini", "local"] = "groq"
    llm_model_groq: str = "qwen/qwen3.8-27b"
    llm_model_gemini: str = "gemini-2.5-flash"
    llm_model_local: str = "llama3.2:3b"
    llm_local_base_url: str = "http://localhost:11434/v1"
    llm_timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)
    llm_tenant_budget_usd: float = Field(default=5.0, gt=0.0, le=10000.0)
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    asr_provider: Literal["faster_whisper", "mlx_whisper"] = "faster_whisper"
    asr_model: str = "small"
    asr_device: Literal["auto", "cpu", "cuda"] = "cpu"
    asr_compute_type: str = "int8"
    asr_timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)
    asr_min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    asr_enable_vocab_biasing: bool = True

    tts_provider: Literal["kokoro"] = "kokoro"
    tts_kokoro_voice_en: str = "af_heart"
    tts_kokoro_voice_hi: str = "hf_alpha"
    tts_kokoro_model_path: str = ".cache/gnosis/models/kokoro/kokoro-v1.0.onnx"
    tts_kokoro_voices_path: str = ".cache/gnosis/models/kokoro/voices-v1.0.bin"
    tts_timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)

    vad_provider: Literal["silero"] = "silero"
    vad_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    vad_backchannel_silence_ms: int = Field(default=1200, ge=300, le=5000)
    vad_silence_ms: int = Field(default=2200, ge=200, le=10000)
    vad_min_speech_ms: int = Field(default=300, ge=100, le=5000)
    vad_max_turn_seconds: float = Field(default=45.0, ge=5.0, le=300.0)
    barge_in_grace_ms: int = Field(default=350, ge=0, le=3000)
    barge_in_min_speech_ms: int = Field(default=250, ge=50, le=2000)

    voice_preload: bool = False
    voice_queue_maxsize: int = Field(default=128, ge=8, le=2048)

    dialogue_max_questions: int = Field(default=12, ge=3, le=30)
    dialogue_probing_depth: Literal["shallow", "standard", "deep"] = "standard"
    dialogue_enable_paraphrase: bool = True

    @model_validator(mode="after")
    def _validate_and_resolve(self) -> Settings:
        dotenv_map: dict[str, str | None] | None = None
        if self.groq_api_key is None or self.gemini_api_key is None:
            from dotenv import dotenv_values

            dotenv_map = dotenv_values(".env")

        if self.groq_api_key is None:
            env_groq = os.getenv("GROQ_API_KEY") or (dotenv_map or {}).get("GROQ_API_KEY")
            if env_groq:
                self.groq_api_key = SecretStr(env_groq)
        if self.gemini_api_key is None:
            env_gemini = os.getenv("GEMINI_API_KEY") or (dotenv_map or {}).get("GEMINI_API_KEY")
            if env_gemini:
                self.gemini_api_key = SecretStr(env_gemini)
        if self.worker_max_backoff_seconds < self.worker_base_backoff_seconds:
            msg = "worker_max_backoff_seconds must be >= worker_base_backoff_seconds"
            raise ValueError(msg)
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear the cached settings instance (for tests)."""
    get_settings.cache_clear()
