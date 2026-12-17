"""Tenant-scoped ORM models for interviewees, consent, interviews, and turns."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from gnosis.tenancy.models import Base, TenantScopedMixin, utcnow

_JSON_TYPE = JSON().with_variant(JSONB(), "postgresql")


class InterviewStatus(StrEnum):
    """Persistent lifecycle status of an interview."""

    AWAITING_CONSENT = "awaiting_consent"
    READY = "ready"
    IN_PROGRESS = "in_progress"
    PAUSED = "paused"
    COMPLETED = "completed"
    STOPPED = "stopped"


class Interviewee(Base, TenantScopedMixin):
    """Pseudonymous interviewee profile (no real names stored)."""

    __tablename__ = "interviewees"
    __table_args__ = (
        UniqueConstraint("tenant_id", "pseudonym", name="uq_interviewees_tenant_pseudonym"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    pseudonym: Mapped[str] = mapped_column(String(128), nullable=False)
    role_label: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Interview(Base, TenantScopedMixin):
    """One voice/text discovery interview session."""

    __tablename__ = "interviews"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    interviewee_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("interviewees.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    process_name: Mapped[str] = mapped_column(
        String(200), nullable=False, default="accounts_payable"
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=InterviewStatus.AWAITING_CONSENT.value
    )
    dialogue_state_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON_TYPE, nullable=False, default=dict
    )
    total_cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class ConsentRecord(Base, TenantScopedMixin):
    """Immutable record of interviewee consent given prior to starting."""

    __tablename__ = "consent_records"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    interviewee_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("interviewees.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    interview_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("interviews.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    consent_version: Mapped[str] = mapped_column(String(32), nullable=False)
    notice_text: Mapped[str] = mapped_column(Text, nullable=False)
    accepted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    retention_days: Mapped[int] = mapped_column(Integer, nullable=False, default=90)
    allow_audio_storage: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    consented_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Turn(Base, TenantScopedMixin):
    """One conversational turn (agent question or interviewee answer)."""

    __tablename__ = "turns"
    __table_args__ = (
        UniqueConstraint("interview_id", "turn_index", name="uq_turns_interview_turn_index"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    interview_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("interviews.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    speaker: Mapped[str] = mapped_column(String(32), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(32), nullable=False, default="en")
    asr_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    timings_json: Mapped[dict[str, Any]] = mapped_column(_JSON_TYPE, nullable=False, default=dict)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
