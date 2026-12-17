"""Structured JSON logging with context fields and secret/PII redaction."""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import re
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

REDACTED = "[REDACTED]"

_tenant_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "tenant_id", default=None
)
_interview_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "interview_id", default=None
)
_turn_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("turn_id", default=None)
_job_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("job_id", default=None)

_SENSITIVE_KEY_TOKENS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "authorization",
        "auth",
        "credential",
        "transcript",
        "raw_transcript",
        "utterance",
        "audio",
        "audio_bytes",
        "employee_name",
        "full_name",
        "name",
        "email",
        "phone",
    }
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bearer tokens & JWTs
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]+"),
    # URLs with embedded user/password credentials
    re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://[^:/@\s]+:)[^@\s]+(@)"),  # pragma: allowlist secret
    # Common API key prefixes (Groq, OpenAI/sk-, Google AIza, GitHub ghp_/github_pat_)
    re.compile(r"\b(?:gsk|sk|ghp)_[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    # Key=value or key: value patterns for secrets/PII in free text
    re.compile(
        r"(?i)\b(password|passwd|secret|token|api_key|apikey|authorization|"
        r"transcript|raw_transcript|employee_name)\s*([=:])\s*([^\s,;]+)"
    ),
)

_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
        "tenant_id",
        "interview_id",
        "turn_id",
        "job_id",
    }
)


_SAFE_METRIC_KEYS = frozenset(
    {
        "llm_first_token_ms",
        "input_tokens",
        "output_tokens",
        "total_tokens",
    }
)


def _is_sensitive_key(key: str) -> bool:
    normalized = key.lower().strip()
    if normalized in _SAFE_METRIC_KEYS:
        return False
    if normalized in _SENSITIVE_KEY_TOKENS:
        return True
    sensitive_parts = ("password", "secret", "token", "api_key", "transcript")
    return any(tok in normalized for tok in sensitive_parts)


def redact_string(value: str) -> str:
    """Redact common secret and credential patterns from a string."""
    result = value
    result = _SECRET_PATTERNS[0].sub(rf"\1{REDACTED}", result)
    result = _SECRET_PATTERNS[1].sub(rf"\1{REDACTED}\2", result)
    result = _SECRET_PATTERNS[2].sub(REDACTED, result)
    result = _SECRET_PATTERNS[3].sub(REDACTED, result)
    result = _SECRET_PATTERNS[4].sub(rf"\1\2{REDACTED}", result)
    return result


def redact_value(value: Any, *, key_hint: str | None = None) -> Any:
    """Recursively redact sensitive keys and string secret patterns."""
    if key_hint is not None and _is_sensitive_key(key_hint):
        return REDACTED
    if isinstance(value, str):
        return redact_string(value)
    if isinstance(value, dict):
        return {k: redact_value(v, key_hint=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    return value


@contextlib.contextmanager
def log_context(
    *,
    tenant_id: str | None = None,
    interview_id: str | None = None,
    turn_id: str | None = None,
    job_id: str | None = None,
) -> Iterator[None]:
    """Bind structured logging context fields for the duration of a block."""
    tokens: list[tuple[contextvars.ContextVar[str | None], contextvars.Token[str | None]]] = []
    if tenant_id is not None:
        tokens.append((_tenant_id_var, _tenant_id_var.set(tenant_id)))
    if interview_id is not None:
        tokens.append((_interview_id_var, _interview_id_var.set(interview_id)))
    if turn_id is not None:
        tokens.append((_turn_id_var, _turn_id_var.set(turn_id)))
    if job_id is not None:
        tokens.append((_job_id_var, _job_id_var.set(job_id)))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


class RedactionFilter(logging.Filter):
    """Logging filter that injects context IDs and redacts secrets/sensitive fields."""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "tenant_id", None) is None:
            record.tenant_id = _tenant_id_var.get()
        if getattr(record, "interview_id", None) is None:
            record.interview_id = _interview_id_var.get()
        if getattr(record, "turn_id", None) is None:
            record.turn_id = _turn_id_var.get()
        if getattr(record, "job_id", None) is None:
            record.job_id = _job_id_var.get()

        # Render message safely before replacing args, then redact the rendered message.
        rendered = record.getMessage()
        record.msg = redact_string(rendered)
        record.args = ()

        for attr_name in list(record.__dict__.keys()):
            if attr_name in _STANDARD_RECORD_ATTRS:
                continue
            attr_val = record.__dict__[attr_name]
            record.__dict__[attr_name] = redact_value(attr_val, key_hint=attr_name)

        return True


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_string(record.getMessage()),
            "tenant_id": getattr(record, "tenant_id", None),
            "interview_id": getattr(record, "interview_id", None),
            "turn_id": getattr(record, "turn_id", None),
            "job_id": getattr(record, "job_id", None),
        }

        for attr_name, attr_val in record.__dict__.items():
            if attr_name in _STANDARD_RECORD_ATTRS or attr_name.startswith("_"):
                continue
            payload[attr_name] = redact_value(attr_val, key_hint=attr_name)

        if record.exc_info:
            payload["exception"] = redact_string(self.formatException(record.exc_info))

        return json.dumps(payload, default=str)


def configure_logging(*, level: str = "INFO", json_format: bool = True) -> None:
    """Configure root logger with structured JSON formatting and redaction."""
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(RedactionFilter())
    if json_format:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s "
                "[tenant=%(tenant_id)s job=%(job_id)s] %(message)s"
            )
        )
    root.addHandler(handler)
