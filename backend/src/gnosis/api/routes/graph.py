"""REST API endpoints for context graph extraction, querying, rebuild, gaps, and disputes."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gnosis.extraction.pipeline import EXTRACTION_PROMPT_VERSION
from gnosis.graph.models import GraphGapRecord, GraphStatusHistory, MicroInterviewRecord
from gnosis.graph.ontology import ContextGraph, GraphEdge, GraphNode
from gnosis.graph.projection import (
    extract_interview_and_persist_claims,
    load_projected_context_graph,
    rebuild_graph_from_evidence,
)
from gnosis.jobs.runner import enqueue_job
from gnosis.tenancy.db import get_tenant_session, parse_tenant_header

router = APIRouter(prefix="/api/v1/graph", tags=["context-graph"])


class ExtractTriggerResponse(BaseModel):
    """Response from triggering extraction (sync or queued durable job)."""

    status: str
    job_id: uuid.UUID | None = None
    extraction_run_id: uuid.UUID | None = None
    node_count: int | None = None
    edge_count: int | None = None
    disputed_count: int | None = None
    micro_interviews_scheduled: int | None = None


class RebuildResponse(BaseModel):
    """Summary returned after dropping & rebuilding the graph from evidence."""

    process_name: str
    node_count: int
    edge_count: int
    disputed_count: int
    gap_count: int
    micro_interviews_scheduled: int


class GraphQueryResponse(BaseModel):
    """Filtered context graph slice with nodes, connecting edges, and evidence."""

    process_name: str
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


class StatusHistoryItem(BaseModel):
    """One status history record for a node or edge."""

    item_kind: str
    item_key: str
    old_status: str | None
    new_status: str
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class GraphGapResponse(BaseModel):
    """Open or resolved gap discovered during graph projection."""

    id: uuid.UUID
    process_name: str
    gap_kind: str
    target_key: str
    target_label: str
    description: str
    status: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class MicroInterviewResponse(BaseModel):
    """Automatically scheduled targeted micro-interview for a flagged dispute."""

    id: uuid.UUID
    process_name: str
    disputed_item_kind: str
    disputed_item_key: str
    disputed_item_label: str
    conflict_summary: str
    question_prompt: str
    competing_claims: list[dict[str, Any]] = Field(default_factory=list)
    status: str
    job_id: uuid.UUID | None
    scheduled_for: datetime


@router.post("/interviews/{interview_id}/extract", response_model=ExtractTriggerResponse)
async def trigger_interview_extraction(
    interview_id: uuid.UUID,
    request: Request,
    tenant_id: Annotated[uuid.UUID, Depends(parse_tenant_header)],
    session: Annotated[AsyncSession, Depends(get_tenant_session)],
    run_sync: bool = Query(default=False),
    use_llm: bool = Query(default=True),
) -> ExtractTriggerResponse:
    """Enqueue durable extraction job or run extraction + rebuild immediately."""
    if not run_sync:
        job = await enqueue_job(
            session,
            tenant_id=tenant_id,
            job_type="extraction.run_interview",
            idempotency_key=f"extract:{interview_id}:{EXTRACTION_PROMPT_VERSION}",
            payload={
                "tenant_id": str(tenant_id),
                "interview_id": str(interview_id),
                "use_llm": use_llm,
            },
        )
        return ExtractTriggerResponse(status="queued", job_id=job.id)

    llm = request.app.state.llm_provider if use_llm else None
    try:
        run, summary = await extract_interview_and_persist_claims(
            session,
            tenant_id=tenant_id,
            interview_id=interview_id,
            llm=llm,
            llm_timeout_seconds=request.app.state.settings.llm_timeout_seconds,
            rebuild_after=True,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return ExtractTriggerResponse(
        status="completed",
        extraction_run_id=run.id,
        node_count=summary.node_count if summary else 0,
        edge_count=summary.edge_count if summary else 0,
        disputed_count=summary.disputed_count if summary else 0,
        micro_interviews_scheduled=summary.micro_interviews_scheduled if summary else 0,
    )


@router.post("/rebuild", response_model=RebuildResponse)
async def rebuild_graph_endpoint(
    tenant_id: Annotated[uuid.UUID, Depends(parse_tenant_header)],
    session: Annotated[AsyncSession, Depends(get_tenant_session)],
    process_name: str = Query(default="accounts_payable"),
) -> RebuildResponse:
    """Drop projected graph tables and deterministically rebuild from immutable evidence."""
    summary = await rebuild_graph_from_evidence(
        session,
        tenant_id=tenant_id,
        process_name=process_name,
    )
    return RebuildResponse(
        process_name=summary.process_name,
        node_count=summary.node_count,
        edge_count=summary.edge_count,
        disputed_count=summary.disputed_count,
        gap_count=summary.gap_count,
        micro_interviews_scheduled=summary.micro_interviews_scheduled,
    )


@router.get("", response_model=GraphQueryResponse)
async def query_graph_endpoint(
    session: Annotated[AsyncSession, Depends(get_tenant_session)],
    process_name: str = Query(default="accounts_payable"),
    role: str | None = Query(default=None),
    step: str | None = Query(default=None),
    exception: str | None = Query(default=None),
    tool: str | None = Query(default=None),
    node_status: str | None = Query(default=None, alias="status"),
) -> GraphQueryResponse:
    """Query projected graph nodes, connecting paths, and immutable evidence quotes."""
    full_graph: ContextGraph = await load_projected_context_graph(
        session, process_name=process_name
    )
    filters = [
        ("Role", role),
        ("Step", step),
        ("Exception", exception),
        ("Tool", tool),
    ]
    active_term_filters = [(nt, val.lower().strip()) for nt, val in filters if val and val.strip()]

    if not active_term_filters and not node_status:
        return GraphQueryResponse(
            process_name=process_name,
            nodes=full_graph.nodes,
            edges=full_graph.edges,
        )

    matched_ids: set[str] = set()
    for node in full_graph.nodes:
        status_ok = node_status is None or node.status.value == node_status
        if not status_ok:
            continue
        if not active_term_filters:
            matched_ids.add(node.id)
            continue
        searchable = " ".join([node.label, *node.aliases]).lower()
        if any(
            node.node_type.value == nt and term in searchable for nt, term in active_term_filters
        ):
            matched_ids.add(node.id)

    # Expand 1-hop neighborhood so queried entities return full incident paths + evidence.
    rel_edges = [
        e for e in full_graph.edges if e.source_id in matched_ids or e.target_id in matched_ids
    ]
    expanded_ids = set(matched_ids)
    for e in rel_edges:
        expanded_ids.add(e.source_id)
        expanded_ids.add(e.target_id)

    nodes_out = [n for n in full_graph.nodes if n.id in expanded_ids]
    return GraphQueryResponse(process_name=process_name, nodes=nodes_out, edges=rel_edges)


@router.get("/items/{item_key:path}/history", response_model=list[StatusHistoryItem])
async def get_item_history(
    item_key: str,
    session: Annotated[AsyncSession, Depends(get_tenant_session)],
) -> list[StatusHistoryItem]:
    """Return status & conflict history for one projected node or edge."""
    rows = (
        (
            await session.execute(
                select(GraphStatusHistory)
                .where(GraphStatusHistory.item_key == item_key)
                .order_by(GraphStatusHistory.created_at.asc())
            )
        )
        .scalars()
        .all()
    )
    return [
        StatusHistoryItem(
            item_kind=r.item_kind,
            item_key=r.item_key,
            old_status=r.old_status,
            new_status=r.new_status,
            reason=r.reason,
            details=dict(r.details_json),
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.get("/gaps", response_model=list[GraphGapResponse])
async def list_graph_gaps(
    session: Annotated[AsyncSession, Depends(get_tenant_session)],
    process_name: str = Query(default="accounts_payable"),
) -> list[GraphGapResponse]:
    """List open graph coverage gaps and flagged disputes."""
    rows = (
        (
            await session.execute(
                select(GraphGapRecord)
                .where(GraphGapRecord.process_name == process_name)
                .order_by(GraphGapRecord.created_at.asc())
            )
        )
        .scalars()
        .all()
    )
    return [
        GraphGapResponse(
            id=r.id,
            process_name=r.process_name,
            gap_kind=r.gap_kind,
            target_key=r.target_key,
            target_label=r.target_label,
            description=r.description,
            status=r.status,
            details=dict(r.details_json),
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.get("/micro-interviews", response_model=list[MicroInterviewResponse])
async def list_micro_interviews(
    session: Annotated[AsyncSession, Depends(get_tenant_session)],
    process_name: str = Query(default="accounts_payable"),
) -> list[MicroInterviewResponse]:
    """List automatically scheduled micro-interviews triggered by disputed claims."""
    rows = (
        (
            await session.execute(
                select(MicroInterviewRecord)
                .where(MicroInterviewRecord.process_name == process_name)
                .order_by(MicroInterviewRecord.created_at.asc())
            )
        )
        .scalars()
        .all()
    )
    return [
        MicroInterviewResponse(
            id=r.id,
            process_name=r.process_name,
            disputed_item_kind=r.disputed_item_kind,
            disputed_item_key=r.disputed_item_key,
            disputed_item_label=r.disputed_item_label,
            conflict_summary=r.conflict_summary,
            question_prompt=r.question_prompt,
            competing_claims=list(r.competing_claims_json),
            status=r.status,
            job_id=r.job_id,
            scheduled_for=r.scheduled_for,
        )
        for r in rows
    ]
