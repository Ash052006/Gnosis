"""Unit tests for Pydantic settings and structured JSON logging with redaction."""

from __future__ import annotations

import json
import logging

import pytest
from pydantic import SecretStr, ValidationError

from gnosis.core.config import Settings, clear_settings_cache
from gnosis.core.logging import JsonFormatter, RedactionFilter, log_context, redact_string


def test_settings_rejects_invalid_backoff_bounds() -> None:
    clear_settings_cache()
    with pytest.raises(ValidationError, match="worker_max_backoff_seconds"):
        Settings(worker_base_backoff_seconds=30.0, worker_max_backoff_seconds=10.0)


def test_settings_hides_api_keys_in_repr() -> None:
    settings = Settings(groq_api_key=SecretStr("gsk_super_secret_key_123456"))
    assert "gsk_super_secret_key_123456" not in repr(settings)
    assert "gsk_super_secret_key_123456" not in str(settings)


def test_redact_string_masks_common_secrets() -> None:
    raw = (
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc.def "
        "db=postgresql+asyncpg://gnosis:my_secret_pw@localhost:5432/gnosis "
        "groq=gsk_1234567890abcdef gemini=AIzaSyA1234567890abcdefg "
        "password=hunter2"
    )
    redacted = redact_string(raw)
    assert "eyJhbGciOiJIUzI1NiJ9" not in redacted
    assert "my_secret_pw" not in redacted
    assert "gsk_1234567890abcdef" not in redacted
    assert "AIzaSyA1234567890abcdefg" not in redacted
    assert "hunter2" not in redacted
    assert "[REDACTED]" in redacted


def test_json_logger_injects_context_and_redacts_sensitive_extras(
    capsys: pytest.CaptureFixture[str],
) -> None:
    test_logger = logging.getLogger("gnosis.test.redaction")
    test_logger.handlers.clear()
    test_logger.setLevel(logging.INFO)
    test_logger.propagate = False

    handler = logging.StreamHandler()
    handler.addFilter(RedactionFilter())
    handler.setFormatter(JsonFormatter())
    test_logger.addHandler(handler)

    with log_context(
        tenant_id="11111111-1111-1111-1111-111111111111",
        interview_id="22222222-2222-2222-2222-222222222222",
        turn_id="turn-4",
        job_id="33333333-3333-3333-3333-333333333333",
    ):
        test_logger.info(
            "Processed turn with token=secret_abc123",
            extra={
                "api_key": "gsk_should_not_leak_123456",
                "raw_transcript": "Invoice bina PO ke aaya toh hold pe rakhte hain",
                "employee_name": "Priya Sharma",
                "safe_duration_ms": 142,
            },
        )

    # Context must reset outside the block.
    test_logger.info("Outside context")

    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert len(lines) == 2

    first = lines[0]
    assert first["tenant_id"] == "11111111-1111-1111-1111-111111111111"
    assert first["interview_id"] == "22222222-2222-2222-2222-222222222222"
    assert first["turn_id"] == "turn-4"
    assert first["job_id"] == "33333333-3333-3333-3333-333333333333"
    assert first["api_key"] == "[REDACTED]"
    assert first["raw_transcript"] == "[REDACTED]"
    assert first["employee_name"] == "[REDACTED]"
    assert first["safe_duration_ms"] == 142
    assert "secret_abc123" not in first["message"]
    assert "gsk_should_not_leak_123456" not in json.dumps(first)
    assert "Priya Sharma" not in json.dumps(first)

    second = lines[1]
    assert second["tenant_id"] is None
    assert second["interview_id"] is None
    assert second["turn_id"] is None
    assert second["job_id"] is None
