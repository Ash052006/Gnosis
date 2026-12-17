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
        "postgresql+asyncpg://gnosis_app:gnosis_local_dev_app_pw@postgres:5432/gnosis"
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
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    @model_validator(mode="after")
    def _validate_and_resolve(self) -> Settings:
        if self.groq_api_key is None and (env_groq := os.getenv("GROQ_API_KEY")):
            self.groq_api_key = SecretStr(env_groq)
        if self.gemini_api_key is None and (env_gemini := os.getenv("GEMINI_API_KEY")):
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
