"""Interviewees, consent records, interviews, turns, and immutable evidence with RLS.

Revision ID: 20261217_0002
Revises: 20261217_0001
Create Date: 2026-12-17
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20261217_0002"
down_revision: str | Sequence[str] | None = "20261217_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TENANT_SCOPED_TABLES = (
    "interviewees",
    "interviews",
    "consent_records",
    "turns",
    "evidence",
)


def upgrade() -> None:
    op.create_table(
        "interviewees",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("pseudonym", sa.String(length=128), nullable=False),
        sa.Column("role_label", sa.String(length=128), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint("tenant_id", "pseudonym", name="uq_interviewees_tenant_pseudonym"),
    )
    op.create_index("ix_interviewees_tenant_id", "interviewees", ["tenant_id"])

    op.create_table(
        "interviews",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "interviewee_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("interviewees.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "process_name",
            sa.String(length=200),
            nullable=False,
            server_default="accounts_payable",
        ),
        sa.Column(
            "status",
            sa.String(length=32),
            nullable=False,
            server_default="awaiting_consent",
        ),
        sa.Column(
            "dialogue_state_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("total_cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_interviews_tenant_id", "interviews", ["tenant_id"])
    op.create_index("ix_interviews_interviewee_id", "interviews", ["interviewee_id"])

    op.create_table(
        "consent_records",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "interviewee_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("interviewees.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "interview_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("interviews.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("consent_version", sa.String(length=32), nullable=False),
        sa.Column("notice_text", sa.Text(), nullable=False),
        sa.Column("accepted", sa.Boolean(), nullable=False),
        sa.Column("retention_days", sa.Integer(), nullable=False, server_default="90"),
        sa.Column(
            "allow_audio_storage",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "consented_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_consent_records_tenant_id", "consent_records", ["tenant_id"])
    op.create_index("ix_consent_records_interviewee_id", "consent_records", ["interviewee_id"])

    op.create_table(
        "turns",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "interview_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("interviews.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("speaker", sa.String(length=32), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("language", sa.String(length=32), nullable=False, server_default="en"),
        sa.Column("asr_confidence", sa.Float(), nullable=True),
        sa.Column(
            "timings_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint("interview_id", "turn_index", name="uq_turns_interview_turn_index"),
    )
    op.create_index("ix_turns_tenant_id", "turns", ["tenant_id"])
    op.create_index("ix_turns_interview_id", "turns", ["interview_id"])

    op.create_table(
        "evidence",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "interview_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("interviews.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "turn_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("turns.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "source_type",
            sa.String(length=64),
            nullable=False,
            server_default="interview_turn",
        ),
        sa.Column("quote_text", sa.Text(), nullable=False),
        sa.Column("speaker_pseudonym", sa.String(length=128), nullable=False),
        sa.Column("language", sa.String(length=32), nullable=False, server_default="en"),
        sa.Column("asr_confidence", sa.Float(), nullable=True),
        sa.Column(
            "metadata_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_evidence_tenant_id", "evidence", ["tenant_id"])
    op.create_index("ix_evidence_interview_id", "evidence", ["interview_id"])
    op.create_index("ix_evidence_turn_id", "evidence", ["turn_id"])

    for table in _TENANT_SCOPED_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY;")
        op.execute(
            f"""
            CREATE POLICY {table}_tenant_isolation ON {table}
            USING (
                tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid
            );
            """
        )

    app_user = os.getenv("GNOSIS_APP_DB_USER", "gnosis_app")
    op.execute(f"REVOKE UPDATE ON TABLE evidence FROM {app_user};")


def downgrade() -> None:
    for table in reversed(_TENANT_SCOPED_TABLES):
        op.execute(f"DROP POLICY IF EXISTS {table}_tenant_isolation ON {table};")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY;")

    op.drop_index("ix_evidence_turn_id", table_name="evidence")
    op.drop_index("ix_evidence_interview_id", table_name="evidence")
    op.drop_index("ix_evidence_tenant_id", table_name="evidence")
    op.drop_table("evidence")

    op.drop_index("ix_turns_interview_id", table_name="turns")
    op.drop_index("ix_turns_tenant_id", table_name="turns")
    op.drop_table("turns")

    op.drop_index("ix_consent_records_interviewee_id", table_name="consent_records")
    op.drop_index("ix_consent_records_tenant_id", table_name="consent_records")
    op.drop_table("consent_records")

    op.drop_index("ix_interviews_interviewee_id", table_name="interviews")
    op.drop_index("ix_interviews_tenant_id", table_name="interviews")
    op.drop_table("interviews")

    op.drop_index("ix_interviewees_tenant_id", table_name="interviewees")
    op.drop_table("interviewees")
