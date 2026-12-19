"""Tenant-scoped ORM models for context graph projection, claims, gaps, and micro-interviews."""

from __future__ import annotations

import uuid
from datetime import datetime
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


class ExtractionRun(Base, TenantScopedMixin):
    """Metadata and provenance for one transcript/batch graph extraction run."""

    __tablename__ = "extraction_runs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    interview_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("interviews.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    process_name: Mapped[str] = mapped_column(
        String(200), nullable=False, default="accounts_payable"
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(64), nullable=False)
    parameters_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON_TYPE, nullable=False, default=dict
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="running")
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class EvidenceClaim(Base, TenantScopedMixin):
    """Immutable verified claim extracted from an Evidence row (source for graph rebuilds)."""

    __tablename__ = "evidence_claims"
    __table_args__ = (
        UniqueConstraint(
            "extraction_run_id",
            "evidence_id",
            "claim_hash",
            name="uq_evidence_claims_run_ev_hash",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    extraction_run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("extraction_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    evidence_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("evidence.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    process_name: Mapped[str] = mapped_column(
        String(200), nullable=False, default="accounts_payable"
    )
    claim_kind: Mapped[str] = mapped_column(String(16), nullable=False)  # "node" or "edge"
    claim_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    quote_text: Mapped[str] = mapped_column(Text, nullable=False)
    verbatim_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    entailment_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    payload_json: Mapped[dict[str, Any]] = mapped_column(_JSON_TYPE, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class GraphNodeRecord(Base, TenantScopedMixin):
    """Projected context graph node materialized from verified claims and evidence."""

    __tablename__ = "graph_nodes"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "process_name",
            "canonical_key",
            name="uq_graph_nodes_tenant_proc_key",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    process_name: Mapped[str] = mapped_column(
        String(200), nullable=False, default="accounts_payable"
    )
    canonical_key: Mapped[str] = mapped_column(String(256), nullable=False, index=True)
    node_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    label: Mapped[str] = mapped_column(String(256), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    aliases_json: Mapped[list[str]] = mapped_column(_JSON_TYPE, nullable=False, default=list)
    threshold_json: Mapped[dict[str, Any] | None] = mapped_column(_JSON_TYPE, nullable=True)
    attributes_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON_TYPE, nullable=False, default=dict
    )
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="proposed")
    extraction_model: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class GraphEdgeRecord(Base, TenantScopedMixin):
    """Projected context graph directed edge materialized from verified claims."""

    __tablename__ = "graph_edges"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "process_name",
            "edge_key",
            name="uq_graph_edges_tenant_proc_key",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    process_name: Mapped[str] = mapped_column(
        String(200), nullable=False, default="accounts_payable"
    )
    edge_key: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    edge_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_node_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("graph_nodes.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    target_node_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("graph_nodes.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    condition: Mapped[str | None] = mapped_column(Text, nullable=True)
    attributes_json: Mapped[dict[str, Any]] = mapped_column(
        _JSON_TYPE, nullable=False, default=dict
    )
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="proposed")
    extraction_model: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class NodeEvidenceLink(Base, TenantScopedMixin):
    """Link tying a projected GraphNodeRecord back to an immutable Evidence record."""

    __tablename__ = "node_evidence"
    __table_args__ = (
        UniqueConstraint("node_id", "evidence_id", "quote_hash", name="uq_node_ev_quote"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    node_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("graph_nodes.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    evidence_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("evidence.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    quote_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    quote_text: Mapped[str] = mapped_column(Text, nullable=False)
    turn_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    speaker_pseudonym: Mapped[str | None] = mapped_column(String(128), nullable=True)
    entailment_score: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class EdgeEvidenceLink(Base, TenantScopedMixin):
    """Link tying a projected GraphEdgeRecord back to an immutable Evidence record."""

    __tablename__ = "edge_evidence"
    __table_args__ = (
        UniqueConstraint("edge_id", "evidence_id", "quote_hash", name="uq_edge_ev_quote"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    edge_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("graph_edges.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    evidence_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("evidence.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    quote_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    quote_text: Mapped[str] = mapped_column(Text, nullable=False)
    turn_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    speaker_pseudonym: Mapped[str | None] = mapped_column(String(128), nullable=True)
    entailment_score: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class GraphStatusHistory(Base, TenantScopedMixin):
    """Audit trail recording node/edge status transitions and conflict flags."""

    __tablename__ = "graph_status_history"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    process_name: Mapped[str] = mapped_column(
        String(200), nullable=False, default="accounts_payable"
    )
    item_kind: Mapped[str] = mapped_column(String(16), nullable=False)  # "node" or "edge"
    item_key: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    old_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    new_status: Mapped[str] = mapped_column(String(32), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    details_json: Mapped[dict[str, Any]] = mapped_column(_JSON_TYPE, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class GraphGapRecord(Base, TenantScopedMixin):
    """Structured graph coverage gaps and flagged disputes feeding follow-up interviews."""

    __tablename__ = "graph_gaps"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "process_name",
            "gap_kind",
            "target_key",
            name="uq_graph_gaps_tenant_proc_kind_target",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    process_name: Mapped[str] = mapped_column(
        String(200), nullable=False, default="accounts_payable"
    )
    gap_kind: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target_key: Mapped[str] = mapped_column(String(512), nullable=False)
    target_label: Mapped[str] = mapped_column(String(256), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="open")
    details_json: Mapped[dict[str, Any]] = mapped_column(_JSON_TYPE, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class MicroInterviewRecord(Base, TenantScopedMixin):
    """Automatically scheduled targeted micro-interview for resolving flagged disputes."""

    __tablename__ = "micro_interviews"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "process_name",
            "disputed_item_key",
            name="uq_micro_interviews_tenant_proc_item",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    process_name: Mapped[str] = mapped_column(
        String(200), nullable=False, default="accounts_payable"
    )
    disputed_item_kind: Mapped[str] = mapped_column(String(16), nullable=False)
    disputed_item_key: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    disputed_item_label: Mapped[str] = mapped_column(String(256), nullable=False)
    conflict_summary: Mapped[str] = mapped_column(Text, nullable=False)
    question_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    competing_claims_json: Mapped[list[dict[str, Any]]] = mapped_column(
        _JSON_TYPE, nullable=False, default=list
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="scheduled")
    job_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    scheduled_for: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
