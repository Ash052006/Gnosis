"""Projection builder & rebuilder: materializes the context graph solely from immutable evidence."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from gnosis.evidence.models import Evidence
from gnosis.extraction.pipeline import (
    EXTRACTION_PROMPT_VERSION,
    extract_verified_claims_from_turns,
)
from gnosis.extraction.resolver import (
    MicroInterviewPlan,
    resolve_verified_claims_to_graph,
)
from gnosis.extraction.schemas import (
    TurnSourceRecord,
    VerifiedEdgeClaim,
    VerifiedNodeClaim,
)
from gnosis.extraction.verifier import verify_quote_verbatim
from gnosis.graph.models import (
    EdgeEvidenceLink,
    EvidenceClaim,
    ExtractionRun,
    GraphEdgeRecord,
    GraphGapRecord,
    GraphNodeRecord,
    GraphStatusHistory,
    MicroInterviewRecord,
    NodeEvidenceLink,
)
from gnosis.graph.ontology import (
    ContextGraph,
    EdgeType,
    EvidenceRef,
    GraphEdge,
    GraphNode,
    ItemStatus,
    NodeType,
    RuleThreshold,
)
from gnosis.interview.models import Interview, Interviewee, Turn
from gnosis.jobs.models import OutboxEvent
from gnosis.jobs.runner import enqueue_job
from gnosis.llm.base import LLMProvider
from gnosis.tenancy.models import utcnow


@dataclass(frozen=True)
class RebuildSummary:
    """Counts produced by rebuilding the graph projection from evidence."""

    process_name: str
    node_count: int
    edge_count: int
    disputed_count: int
    gap_count: int
    micro_interviews_scheduled: int


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _claim_hash(kind: str, payload: dict[str, Any], quote_text: str) -> str:
    canonical = json.dumps(
        {"kind": kind, "payload": payload, "quote": quote_text},
        sort_keys=True,
    )
    return _sha256_text(canonical)


async def extract_interview_and_persist_claims(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    interview_id: uuid.UUID,
    llm: LLMProvider | None = None,
    vocabulary_graph: ContextGraph | None = None,
    llm_timeout_seconds: float = 20.0,
    rebuild_after: bool = True,
) -> tuple[ExtractionRun, RebuildSummary | None]:
    """Extract verified claims from one interview's evidence rows and optionally rebuild graph."""
    iv_res = await session.execute(select(Interview).where(Interview.id == interview_id))
    interview = iv_res.scalar_one_or_none()
    if interview is None:
        msg = f"Interview {interview_id} not found for tenant {tenant_id}"
        raise LookupError(msg)

    ee_res = await session.execute(
        select(Interviewee).where(Interviewee.id == interview.interviewee_id)
    )
    interviewee = ee_res.scalar_one()

    ev_rows = (
        await session.execute(
            select(Evidence, Turn)
            .join(Turn, Evidence.turn_id == Turn.id)
            .where(Evidence.interview_id == interview_id)
            .order_by(Turn.turn_index.asc())
        )
    ).all()

    turn_sources: list[TurnSourceRecord] = [
        TurnSourceRecord(
            evidence_id=str(ev.id),
            interview_id=str(interview_id),
            turn_index=turn.turn_index,
            speaker_pseudonym=ev.speaker_pseudonym,
            role_label=interviewee.role_label,
            text=ev.quote_text,
            asr_confidence=ev.asr_confidence,
            process_name=interview.process_name,
        )
        for ev, turn in ev_rows
    ]

    model_name = llm.model_name if llm is not None else "offline-heuristic"
    # Idempotency: if a completed run for same (interview, model, prompt) exists, clean old run
    # claims before writing the fresh run cleanly without duplicating rows.
    existing_runs = (
        (
            await session.execute(
                select(ExtractionRun).where(
                    ExtractionRun.interview_id == interview_id,
                    ExtractionRun.model_name == model_name,
                    ExtractionRun.prompt_version == EXTRACTION_PROMPT_VERSION,
                )
            )
        )
        .scalars()
        .all()
    )
    for old_run in existing_runs:
        await session.delete(old_run)
    await session.flush()

    run = ExtractionRun(
        id=uuid.uuid4(),
        tenant_id=tenant_id,
        interview_id=interview_id,
        process_name=interview.process_name,
        model_name=model_name,
        prompt_version=EXTRACTION_PROMPT_VERSION,
        parameters_json={"llm_enabled": llm is not None},
        status="running",
    )
    session.add(run)
    await session.flush()

    batch = await extract_verified_claims_from_turns(
        turn_sources,
        llm=llm,
        tenant_id=tenant_id if llm is not None else None,
        vocabulary_graph=vocabulary_graph,
        llm_timeout_seconds=llm_timeout_seconds,
    )

    for nc in batch.nodes:
        if nc.evidence_id is None:
            continue
        payload: dict[str, Any] = {
            "node_type": nc.node_type.value,
            "label": nc.label,
            "description": nc.description,
            "aliases": nc.aliases,
            "threshold": nc.threshold.model_dump() if nc.threshold else None,
            "tacit": nc.tacit,
            "turn_index": nc.turn_index,
            "interview_id": nc.interview_id,
            "speaker_pseudonym": nc.speaker_pseudonym,
            "extraction_model": nc.extraction_model,
            "prompt_version": nc.prompt_version,
        }
        ch = _claim_hash("node", payload, nc.quote_text)
        stmt = (
            pg_insert(EvidenceClaim)
            .values(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                extraction_run_id=run.id,
                evidence_id=uuid.UUID(nc.evidence_id),
                process_name=interview.process_name,
                claim_kind="node",
                claim_hash=ch,
                quote_text=nc.quote_text,
                verbatim_verified=True,
                entailment_score=1.0,
                confidence=nc.confidence,
                payload_json=payload,
                created_at=utcnow(),
            )
            .on_conflict_do_nothing(
                index_elements=["extraction_run_id", "evidence_id", "claim_hash"]
            )
        )
        await session.execute(stmt)

    for ec in batch.edges:
        if ec.evidence_id is None:
            continue
        payload = {
            "edge_type": ec.edge_type.value,
            "source_label": ec.source_label,
            "source_type": ec.source_type.value,
            "target_label": ec.target_label,
            "target_type": ec.target_type.value,
            "condition": ec.condition,
            "turn_index": ec.turn_index,
            "interview_id": ec.interview_id,
            "speaker_pseudonym": ec.speaker_pseudonym,
            "extraction_model": ec.extraction_model,
            "prompt_version": ec.prompt_version,
        }
        ch = _claim_hash("edge", payload, ec.quote_text)
        stmt = (
            pg_insert(EvidenceClaim)
            .values(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                extraction_run_id=run.id,
                evidence_id=uuid.UUID(ec.evidence_id),
                process_name=interview.process_name,
                claim_kind="edge",
                claim_hash=ch,
                quote_text=ec.quote_text,
                verbatim_verified=True,
                entailment_score=ec.entailment_score,
                confidence=ec.confidence,
                payload_json=payload,
                created_at=utcnow(),
            )
            .on_conflict_do_nothing(
                index_elements=["extraction_run_id", "evidence_id", "claim_hash"]
            )
        )
        await session.execute(stmt)

    run.status = "completed"
    run.cost_usd = batch.cost_usd
    run.completed_at = utcnow()
    await session.flush()

    summary: RebuildSummary | None = None
    if rebuild_after:
        summary = await rebuild_graph_from_evidence(
            session,
            tenant_id=tenant_id,
            process_name=interview.process_name,
        )
    return run, summary


async def _clear_projection_tables(
    session: AsyncSession,
    *,
    process_name: str,
) -> None:
    """Drop derived graph projection tables for process_name while keeping immutable evidence."""
    node_ids_subq = select(GraphNodeRecord.id).where(GraphNodeRecord.process_name == process_name)
    edge_ids_subq = select(GraphEdgeRecord.id).where(GraphEdgeRecord.process_name == process_name)
    await session.execute(
        delete(NodeEvidenceLink).where(NodeEvidenceLink.node_id.in_(node_ids_subq))
    )
    await session.execute(
        delete(EdgeEvidenceLink).where(EdgeEvidenceLink.edge_id.in_(edge_ids_subq))
    )
    await session.execute(
        delete(GraphEdgeRecord).where(GraphEdgeRecord.process_name == process_name)
    )
    await session.execute(
        delete(GraphNodeRecord).where(GraphNodeRecord.process_name == process_name)
    )
    await session.execute(
        delete(GraphStatusHistory).where(GraphStatusHistory.process_name == process_name)
    )
    await session.execute(delete(GraphGapRecord).where(GraphGapRecord.process_name == process_name))
    await session.execute(
        delete(MicroInterviewRecord).where(MicroInterviewRecord.process_name == process_name)
    )
    await session.flush()


async def rebuild_graph_from_evidence(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    process_name: str = "accounts_payable",
) -> RebuildSummary:
    """Drop and deterministically rebuild the context graph projection from immutable evidence."""
    await _clear_projection_tables(session, process_name=process_name)

    # Pick the latest completed ExtractionRun per interview.
    runs = (
        (
            await session.execute(
                select(ExtractionRun)
                .where(
                    ExtractionRun.process_name == process_name,
                    ExtractionRun.status == "completed",
                )
                .order_by(ExtractionRun.created_at.desc())
            )
        )
        .scalars()
        .all()
    )

    latest_run_ids: list[uuid.UUID] = []
    seen_interviews: set[uuid.UUID | None] = set()
    for run in runs:
        if run.interview_id not in seen_interviews:
            seen_interviews.add(run.interview_id)
            latest_run_ids.append(run.id)

    if not latest_run_ids:
        return RebuildSummary(
            process_name=process_name,
            node_count=0,
            edge_count=0,
            disputed_count=0,
            gap_count=0,
            micro_interviews_scheduled=0,
        )

    claim_rows = (
        await session.execute(
            select(EvidenceClaim, Evidence)
            .join(Evidence, EvidenceClaim.evidence_id == Evidence.id)
            .where(
                EvidenceClaim.extraction_run_id.in_(latest_run_ids),
                EvidenceClaim.process_name == process_name,
            )
            .order_by(EvidenceClaim.created_at.asc(), EvidenceClaim.id.asc())
        )
    ).all()

    node_claims: list[VerifiedNodeClaim] = []
    edge_claims: list[VerifiedEdgeClaim] = []
    for claim_row, ev_row in claim_rows:
        # Programmatically re-verify verbatim presence in immutable Evidence on every rebuild.
        v_ok, canonical_quote = verify_quote_verbatim(claim_row.quote_text, ev_row.quote_text)
        if not v_ok:
            continue
        p = claim_row.payload_json
        if claim_row.claim_kind == "node":
            thresh_raw = p.get("threshold")
            thresh = RuleThreshold.model_validate(thresh_raw) if thresh_raw else None
            node_claims.append(
                VerifiedNodeClaim(
                    evidence_id=str(ev_row.id),
                    interview_id=str(p.get("interview_id", ev_row.interview_id)),
                    turn_index=int(p.get("turn_index", 0)),
                    speaker_pseudonym=str(p.get("speaker_pseudonym", ev_row.speaker_pseudonym)),
                    node_type=NodeType(str(p["node_type"])),
                    label=str(p["label"]),
                    description=str(p.get("description", "")),
                    aliases=[str(a) for a in p.get("aliases", [])],
                    threshold=thresh,
                    tacit=bool(p.get("tacit", False)),
                    quote_text=canonical_quote,
                    verbatim_verified=True,
                    confidence=claim_row.confidence,
                    extraction_model=str(p.get("extraction_model", "unknown")),
                    prompt_version=str(p.get("prompt_version", EXTRACTION_PROMPT_VERSION)),
                )
            )
        elif claim_row.claim_kind == "edge":
            edge_claims.append(
                VerifiedEdgeClaim(
                    evidence_id=str(ev_row.id),
                    interview_id=str(p.get("interview_id", ev_row.interview_id)),
                    turn_index=int(p.get("turn_index", 0)),
                    speaker_pseudonym=str(p.get("speaker_pseudonym", ev_row.speaker_pseudonym)),
                    edge_type=EdgeType(str(p["edge_type"])),
                    source_label=str(p["source_label"]),
                    source_type=NodeType(str(p["source_type"])),
                    target_label=str(p["target_label"]),
                    target_type=NodeType(str(p["target_type"])),
                    condition=p.get("condition"),
                    quote_text=canonical_quote,
                    verbatim_verified=True,
                    entailment_score=claim_row.entailment_score,
                    entailed=True,
                    confidence=claim_row.confidence,
                    extraction_model=str(p.get("extraction_model", "unknown")),
                    prompt_version=str(p.get("prompt_version", EXTRACTION_PROMPT_VERSION)),
                )
            )

    bundle = resolve_verified_claims_to_graph(
        process_name=process_name,
        node_claims=node_claims,
        edge_claims=edge_claims,
    )

    node_db_id_by_key: dict[str, uuid.UUID] = {}
    disputed_count = 0
    for node in bundle.graph.nodes:
        db_node_id = uuid.uuid4()
        node_db_id_by_key[node.id] = db_node_id
        if node.status == ItemStatus.DISPUTED:
            disputed_count += 1
        session.add(
            GraphNodeRecord(
                id=db_node_id,
                tenant_id=tenant_id,
                process_name=process_name,
                canonical_key=node.id,
                node_type=node.node_type.value,
                label=node.label,
                description=node.description,
                aliases_json=node.aliases,
                threshold_json=node.threshold.model_dump() if node.threshold else None,
                attributes_json=node.attributes,
                confidence=node.confidence,
                status=node.status.value,
                extraction_model=node.extraction_model or "unknown",
                prompt_version=node.prompt_version or EXTRACTION_PROMPT_VERSION,
            )
        )
        await session.flush()

        for ref in node.evidence_refs:
            if not ref.evidence_id:
                continue
            session.add(
                NodeEvidenceLink(
                    id=uuid.uuid4(),
                    tenant_id=tenant_id,
                    node_id=db_node_id,
                    evidence_id=uuid.UUID(ref.evidence_id),
                    quote_hash=_sha256_text(ref.quote_text),
                    quote_text=ref.quote_text,
                    turn_index=ref.turn_index,
                    speaker_pseudonym=ref.speaker_pseudonym,
                    entailment_score=1.0,
                )
            )

        session.add(
            GraphStatusHistory(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                process_name=process_name,
                item_kind="node",
                item_key=node.id,
                old_status=None,
                new_status=node.status.value,
                reason=(
                    "Conflicting threshold claims detected across evidence"
                    if node.status == ItemStatus.DISPUTED
                    else "Projected from verified evidence"
                ),
                details_json=node.attributes,
            )
        )

    for edge in bundle.graph.edges:
        src_db = node_db_id_by_key.get(edge.source_id)
        tgt_db = node_db_id_by_key.get(edge.target_id)
        if src_db is None or tgt_db is None:
            continue
        db_edge_id = uuid.uuid4()
        if edge.status == ItemStatus.DISPUTED:
            disputed_count += 1
        session.add(
            GraphEdgeRecord(
                id=db_edge_id,
                tenant_id=tenant_id,
                process_name=process_name,
                edge_key=edge.id,
                edge_type=edge.edge_type.value,
                source_node_id=src_db,
                target_node_id=tgt_db,
                condition=edge.condition,
                attributes_json=edge.attributes,
                confidence=edge.confidence,
                status=edge.status.value,
                extraction_model=edge.extraction_model or "unknown",
                prompt_version=edge.prompt_version or EXTRACTION_PROMPT_VERSION,
            )
        )
        await session.flush()

        for ref in edge.evidence_refs:
            if not ref.evidence_id:
                continue
            session.add(
                EdgeEvidenceLink(
                    id=uuid.uuid4(),
                    tenant_id=tenant_id,
                    edge_id=db_edge_id,
                    evidence_id=uuid.UUID(ref.evidence_id),
                    quote_hash=_sha256_text(ref.quote_text),
                    quote_text=ref.quote_text,
                    turn_index=ref.turn_index,
                    speaker_pseudonym=ref.speaker_pseudonym,
                    entailment_score=1.0,
                )
            )

        session.add(
            GraphStatusHistory(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                process_name=process_name,
                item_kind="edge",
                item_key=edge.id,
                old_status=None,
                new_status=edge.status.value,
                reason="Projected from verified + entailed evidence",
            )
        )

    for gap in bundle.gaps:
        session.add(
            GraphGapRecord(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                process_name=process_name,
                gap_kind=gap.gap_kind,
                target_key=gap.target_key,
                target_label=gap.target_label,
                description=gap.description,
                status="open",
                details_json=gap.details,
            )
        )

    scheduled_count = 0
    for plan in bundle.micro_interviews:
        micro_id, job_id = await _schedule_micro_interview(
            session,
            tenant_id=tenant_id,
            process_name=process_name,
            plan=plan,
        )
        _ = (micro_id, job_id)
        scheduled_count += 1

    await session.flush()
    return RebuildSummary(
        process_name=process_name,
        node_count=len(bundle.graph.nodes),
        edge_count=len(bundle.graph.edges),
        disputed_count=disputed_count,
        gap_count=len(bundle.gaps),
        micro_interviews_scheduled=scheduled_count,
    )


async def _schedule_micro_interview(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    process_name: str,
    plan: MicroInterviewPlan,
) -> tuple[uuid.UUID, uuid.UUID]:
    """Flag dispute in outbox and idempotently enqueue a follow-up micro-interview job."""
    job = await enqueue_job(
        session,
        tenant_id=tenant_id,
        job_type="interview.schedule_micro_interview",
        idempotency_key=f"micro:{process_name}:{plan.disputed_item_key}",
        payload={
            "process_name": process_name,
            "disputed_item_key": plan.disputed_item_key,
            "disputed_item_label": plan.disputed_item_label,
            "conflict_summary": plan.conflict_summary,
            "question_prompt": plan.question_prompt,
        },
    )
    record = MicroInterviewRecord(
        id=uuid.uuid4(),
        tenant_id=tenant_id,
        process_name=process_name,
        disputed_item_kind=plan.disputed_item_kind,
        disputed_item_key=plan.disputed_item_key,
        disputed_item_label=plan.disputed_item_label,
        conflict_summary=plan.conflict_summary,
        question_prompt=plan.question_prompt,
        competing_claims_json=plan.competing_claims,
        status="scheduled",
        job_id=job.id,
    )
    session.add(record)
    outbox_stmt = (
        pg_insert(OutboxEvent)
        .values(
            id=uuid.uuid4(),
            tenant_id=tenant_id,
            aggregate_type="micro_interview",
            aggregate_id=plan.disputed_item_key,
            event_type="graph.dispute_flagged",
            idempotency_key=f"dispute:{process_name}:{plan.disputed_item_key}",
            payload={
                "process_name": process_name,
                "disputed_item_key": plan.disputed_item_key,
                "disputed_item_label": plan.disputed_item_label,
                "conflict_summary": plan.conflict_summary,
                "micro_interview_id": str(record.id),
                "job_id": str(job.id),
            },
            created_at=utcnow(),
        )
        .on_conflict_do_nothing(index_elements=["tenant_id", "idempotency_key"])
    )
    await session.execute(outbox_stmt)
    return record.id, job.id


async def load_projected_context_graph(
    session: AsyncSession,
    *,
    process_name: str = "accounts_payable",
) -> ContextGraph:
    """Rehydrate a Pydantic ContextGraph with all EvidenceRefs from Postgres tables."""
    db_nodes = (
        (
            await session.execute(
                select(GraphNodeRecord)
                .where(GraphNodeRecord.process_name == process_name)
                .order_by(GraphNodeRecord.canonical_key.asc())
            )
        )
        .scalars()
        .all()
    )
    if not db_nodes:
        return ContextGraph(process_name=process_name, nodes=[], edges=[])

    node_ev_rows = (
        (
            await session.execute(
                select(NodeEvidenceLink).where(
                    NodeEvidenceLink.node_id.in_([n.id for n in db_nodes])
                )
            )
        )
        .scalars()
        .all()
    )
    ev_by_node: dict[uuid.UUID, list[EvidenceRef]] = {}
    for link in node_ev_rows:
        ev_by_node.setdefault(link.node_id, []).append(
            EvidenceRef(
                evidence_id=str(link.evidence_id),
                source_type="interview_turn",
                turn_index=link.turn_index,
                speaker_pseudonym=link.speaker_pseudonym,
                quote_text=link.quote_text,
            )
        )

    key_by_db_id = {n.id: n.canonical_key for n in db_nodes}
    nodes: list[GraphNode] = []
    for n in db_nodes:
        thresh = RuleThreshold.model_validate(n.threshold_json) if n.threshold_json else None
        nodes.append(
            GraphNode(
                id=n.canonical_key,
                node_type=NodeType(n.node_type),
                label=n.label,
                description=n.description,
                aliases=list(n.aliases_json),
                threshold=thresh,
                attributes=dict(n.attributes_json),
                evidence_refs=ev_by_node.get(n.id, []),
                confidence=n.confidence,
                status=ItemStatus(n.status),
                extraction_model=n.extraction_model,
                prompt_version=n.prompt_version,
            )
        )

    db_edges = (
        (
            await session.execute(
                select(GraphEdgeRecord)
                .where(GraphEdgeRecord.process_name == process_name)
                .order_by(GraphEdgeRecord.edge_key.asc())
            )
        )
        .scalars()
        .all()
    )
    edge_ev_rows = (
        (
            await session.execute(
                select(EdgeEvidenceLink).where(
                    EdgeEvidenceLink.edge_id.in_([e.id for e in db_edges])
                )
            )
        )
        .scalars()
        .all()
        if db_edges
        else []
    )
    ev_by_edge: dict[uuid.UUID, list[EvidenceRef]] = {}
    for e_link in edge_ev_rows:
        ev_by_edge.setdefault(e_link.edge_id, []).append(
            EvidenceRef(
                evidence_id=str(e_link.evidence_id),
                source_type="interview_turn",
                turn_index=e_link.turn_index,
                speaker_pseudonym=e_link.speaker_pseudonym,
                quote_text=e_link.quote_text,
            )
        )

    edges: list[GraphEdge] = []
    for e in db_edges:
        src_key = key_by_db_id.get(e.source_node_id)
        tgt_key = key_by_db_id.get(e.target_node_id)
        if src_key is None or tgt_key is None:
            continue
        edges.append(
            GraphEdge(
                id=e.edge_key,
                edge_type=EdgeType(e.edge_type),
                source_id=src_key,
                target_id=tgt_key,
                condition=e.condition,
                attributes=dict(e.attributes_json),
                evidence_refs=ev_by_edge.get(e.id, []),
                confidence=e.confidence,
                status=ItemStatus(e.status),
                extraction_model=e.extraction_model,
                prompt_version=e.prompt_version,
            )
        )

    return ContextGraph(process_name=process_name, nodes=nodes, edges=edges)
