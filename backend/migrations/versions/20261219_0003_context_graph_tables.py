"""Context graph projection tables, claims, gaps, and micro-interview scheduler with RLS.

Revision ID: 20261219_0003
Revises: 20261217_0002
Create Date: 2026-12-19
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20261219_0003"
down_revision: str | Sequence[str] | None = "20261217_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TENANT_SCOPED_TABLES = (
    "extraction_runs",
    "evidence_claims",
    "graph_nodes",
    "graph_edges",
    "node_evidence",
    "edge_evidence",
    "graph_status_history",
    "graph_gaps",
    "micro_interviews",
)


def upgrade() -> None:
    op.create_table(
        "extraction_runs",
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
            nullable=True,
        ),
        sa.Column(
            "process_name",
            sa.String(length=200),
            nullable=False,
            server_default="accounts_payable",
        ),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("prompt_version", sa.String(length=64), nullable=False),
        sa.Column(
            "parameters_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="running"),
        sa.Column("cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_extraction_runs_tenant_id", "extraction_runs", ["tenant_id"])
    op.create_index("ix_extraction_runs_interview_id", "extraction_runs", ["interview_id"])

    op.create_table(
        "evidence_claims",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "extraction_run_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("extraction_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "evidence_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("evidence.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "process_name",
            sa.String(length=200),
            nullable=False,
            server_default="accounts_payable",
        ),
        sa.Column("claim_kind", sa.String(length=16), nullable=False),
        sa.Column("claim_hash", sa.String(length=64), nullable=False),
        sa.Column("quote_text", sa.Text(), nullable=False),
        sa.Column(
            "verbatim_verified",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("entailment_score", sa.Float(), nullable=False, server_default="0"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="0.5"),
        sa.Column(
            "payload_json",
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
        sa.UniqueConstraint(
            "extraction_run_id",
            "evidence_id",
            "claim_hash",
            name="uq_evidence_claims_run_ev_hash",
        ),
    )
    op.create_index("ix_evidence_claims_tenant_id", "evidence_claims", ["tenant_id"])
    op.create_index(
        "ix_evidence_claims_extraction_run_id", "evidence_claims", ["extraction_run_id"]
    )
    op.create_index("ix_evidence_claims_evidence_id", "evidence_claims", ["evidence_id"])

    op.create_table(
        "graph_nodes",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "process_name",
            sa.String(length=200),
            nullable=False,
            server_default="accounts_payable",
        ),
        sa.Column("canonical_key", sa.String(length=256), nullable=False),
        sa.Column("node_type", sa.String(length=64), nullable=False),
        sa.Column("label", sa.String(length=256), nullable=False),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column(
            "aliases_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column("threshold_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "attributes_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="0.5"),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="proposed"),
        sa.Column("extraction_model", sa.String(length=128), nullable=False),
        sa.Column("prompt_version", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "process_name",
            "canonical_key",
            name="uq_graph_nodes_tenant_proc_key",
        ),
    )
    op.create_index("ix_graph_nodes_tenant_id", "graph_nodes", ["tenant_id"])
    op.create_index("ix_graph_nodes_canonical_key", "graph_nodes", ["canonical_key"])
    op.create_index("ix_graph_nodes_node_type", "graph_nodes", ["node_type"])

    op.create_table(
        "graph_edges",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "process_name",
            sa.String(length=200),
            nullable=False,
            server_default="accounts_payable",
        ),
        sa.Column("edge_key", sa.String(length=512), nullable=False),
        sa.Column("edge_type", sa.String(length=64), nullable=False),
        sa.Column(
            "source_node_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("graph_nodes.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "target_node_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("graph_nodes.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("condition", sa.Text(), nullable=True),
        sa.Column(
            "attributes_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="0.5"),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="proposed"),
        sa.Column("extraction_model", sa.String(length=128), nullable=False),
        sa.Column("prompt_version", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "process_name",
            "edge_key",
            name="uq_graph_edges_tenant_proc_key",
        ),
    )
    op.create_index("ix_graph_edges_tenant_id", "graph_edges", ["tenant_id"])
    op.create_index("ix_graph_edges_edge_key", "graph_edges", ["edge_key"])
    op.create_index("ix_graph_edges_edge_type", "graph_edges", ["edge_type"])
    op.create_index("ix_graph_edges_source_node_id", "graph_edges", ["source_node_id"])
    op.create_index("ix_graph_edges_target_node_id", "graph_edges", ["target_node_id"])

    op.create_table(
        "node_evidence",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "node_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("graph_nodes.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "evidence_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("evidence.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("quote_hash", sa.String(length=64), nullable=False),
        sa.Column("quote_text", sa.Text(), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=True),
        sa.Column("speaker_pseudonym", sa.String(length=128), nullable=True),
        sa.Column("entailment_score", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint("node_id", "evidence_id", "quote_hash", name="uq_node_ev_quote"),
    )
    op.create_index("ix_node_evidence_tenant_id", "node_evidence", ["tenant_id"])
    op.create_index("ix_node_evidence_node_id", "node_evidence", ["node_id"])
    op.create_index("ix_node_evidence_evidence_id", "node_evidence", ["evidence_id"])

    op.create_table(
        "edge_evidence",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "edge_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("graph_edges.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "evidence_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("evidence.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("quote_hash", sa.String(length=64), nullable=False),
        sa.Column("quote_text", sa.Text(), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=True),
        sa.Column("speaker_pseudonym", sa.String(length=128), nullable=True),
        sa.Column("entailment_score", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint("edge_id", "evidence_id", "quote_hash", name="uq_edge_ev_quote"),
    )
    op.create_index("ix_edge_evidence_tenant_id", "edge_evidence", ["tenant_id"])
    op.create_index("ix_edge_evidence_edge_id", "edge_evidence", ["edge_id"])
    op.create_index("ix_edge_evidence_evidence_id", "edge_evidence", ["evidence_id"])

    op.create_table(
        "graph_status_history",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "process_name",
            sa.String(length=200),
            nullable=False,
            server_default="accounts_payable",
        ),
        sa.Column("item_kind", sa.String(length=16), nullable=False),
        sa.Column("item_key", sa.String(length=512), nullable=False),
        sa.Column("old_status", sa.String(length=32), nullable=True),
        sa.Column("new_status", sa.String(length=32), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column(
            "details_json",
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
    op.create_index("ix_graph_status_history_tenant_id", "graph_status_history", ["tenant_id"])
    op.create_index("ix_graph_status_history_item_key", "graph_status_history", ["item_key"])

    op.create_table(
        "graph_gaps",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "process_name",
            sa.String(length=200),
            nullable=False,
            server_default="accounts_payable",
        ),
        sa.Column("gap_kind", sa.String(length=64), nullable=False),
        sa.Column("target_key", sa.String(length=512), nullable=False),
        sa.Column("target_label", sa.String(length=256), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="open"),
        sa.Column(
            "details_json",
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
        sa.UniqueConstraint(
            "tenant_id",
            "process_name",
            "gap_kind",
            "target_key",
            name="uq_graph_gaps_tenant_proc_kind_target",
        ),
    )
    op.create_index("ix_graph_gaps_tenant_id", "graph_gaps", ["tenant_id"])
    op.create_index("ix_graph_gaps_gap_kind", "graph_gaps", ["gap_kind"])

    op.create_table(
        "micro_interviews",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "process_name",
            sa.String(length=200),
            nullable=False,
            server_default="accounts_payable",
        ),
        sa.Column("disputed_item_kind", sa.String(length=16), nullable=False),
        sa.Column("disputed_item_key", sa.String(length=512), nullable=False),
        sa.Column("disputed_item_label", sa.String(length=256), nullable=False),
        sa.Column("conflict_summary", sa.Text(), nullable=False),
        sa.Column("question_prompt", sa.Text(), nullable=False),
        sa.Column(
            "competing_claims_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="scheduled"),
        sa.Column("job_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column(
            "scheduled_for",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "process_name",
            "disputed_item_key",
            name="uq_micro_interviews_tenant_proc_item",
        ),
    )
    op.create_index("ix_micro_interviews_tenant_id", "micro_interviews", ["tenant_id"])
    op.create_index(
        "ix_micro_interviews_disputed_item_key",
        "micro_interviews",
        ["disputed_item_key"],
    )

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


def downgrade() -> None:
    for table in reversed(_TENANT_SCOPED_TABLES):
        op.execute(f"DROP POLICY IF EXISTS {table}_tenant_isolation ON {table};")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY;")

    for table in reversed(_TENANT_SCOPED_TABLES):
        op.drop_table(table)
