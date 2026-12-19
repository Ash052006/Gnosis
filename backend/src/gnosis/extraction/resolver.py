"""Entity resolution, conflict/dispute detection, gap detection, and micro-interview planning."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from gnosis.extraction.schemas import VerifiedEdgeClaim, VerifiedNodeClaim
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

# High-precision alias clusters ("SAP" <-> "the ERP" <-> "our system") without fuzzy merges.
_CURATED_SYNONYMS: dict[tuple[NodeType, str], str] = {
    (NodeType.TOOL, "sap"): "tool:sap",
    (NodeType.TOOL, "sap erp"): "tool:sap",
    (NodeType.TOOL, "erp"): "tool:sap",
    (NodeType.TOOL, "the erp"): "tool:sap",
    (NodeType.TOOL, "our erp"): "tool:sap",
    (NodeType.TOOL, "our system"): "tool:sap",
    (NodeType.TOOL, "the system"): "tool:sap",
    (NodeType.RULE, "approval permission threshold"): "rule:approval_threshold",
    (NodeType.RULE, "approval above threshold"): "rule:approval_threshold",
    (NodeType.RULE, "approval threshold"): "rule:approval_threshold",
    (NodeType.RULE, "approval limit"): "rule:approval_threshold",
    (NodeType.RULE, "permission threshold"): "rule:approval_threshold",
    (NodeType.RULE, "permission limit"): "rule:approval_threshold",
}


class DetectedGraphGap(BaseModel):
    """Structured process-graph gap or dispute fed back to later interviews."""

    gap_kind: str
    target_key: str
    target_label: str
    description: str
    details: dict[str, Any] = Field(default_factory=dict)


class MicroInterviewPlan(BaseModel):
    """Targeted 1-question micro-interview automatically scheduled for a flagged dispute."""

    disputed_item_kind: str  # "node" or "edge"
    disputed_item_key: str
    disputed_item_label: str
    conflict_summary: str
    question_prompt: str
    competing_claims: list[dict[str, Any]] = Field(default_factory=list)


@dataclass
class ResolvedGraphBundle:
    """Resolved ContextGraph paired with flagged disputes, gaps, and micro-interview plans."""

    graph: ContextGraph
    gaps: list[DetectedGraphGap] = field(default_factory=list)
    micro_interviews: list[MicroInterviewPlan] = field(default_factory=list)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower().strip()).strip("_") or "item"


def _format_threshold(thresh: RuleThreshold) -> str:
    val = (
        f"{int(thresh.value):,}"
        if isinstance(thresh.value, float) and thresh.value.is_integer()
        else str(thresh.value)
    )
    unit = f" {thresh.unit}" if thresh.unit else ""
    return f"{thresh.operator} {val}{unit}".strip()


def _threshold_signature(thresh: RuleThreshold) -> str:
    val = (
        str(int(thresh.value))
        if isinstance(thresh.value, float) and thresh.value.is_integer()
        else str(thresh.value)
    )
    return f"{thresh.operator}:{val}:{(thresh.unit or '').upper()}"


_RULE_NUM_SUFFIX_RE = re.compile(
    r"\s*(?:\([^)]*\)|(?:at|above|over|below|under)\s+[\d,.]+\s*(?:k|lakh|inr|rs|rupees|%)?)\s*$",
    re.IGNORECASE,
)


def canonical_key_for_claim(
    node_type: NodeType,
    label: str,
    aliases: list[str] | None = None,
    *,
    alias_lookup: dict[tuple[NodeType, str], str] | None = None,
) -> str:
    """Resolve conservative canonical entity key from explicit synonyms or exact normalization."""
    candidates = [label, *(aliases or ())]
    for raw in candidates:
        norm = re.sub(r"\s+", " ", raw.lower().strip())
        if node_type == NodeType.RULE:
            norm = _RULE_NUM_SUFFIX_RE.sub("", norm).strip()
        if not norm:
            continue
        if (node_type, norm) in _CURATED_SYNONYMS:
            return _CURATED_SYNONYMS[(node_type, norm)]
        if alias_lookup is not None and (node_type, norm) in alias_lookup:
            return alias_lookup[(node_type, norm)]
    base_norm = _RULE_NUM_SUFFIX_RE.sub("", label).strip() if node_type == NodeType.RULE else label
    return f"{node_type.value.lower()}:{_slug(base_norm or label)}"


def resolve_verified_claims_to_graph(
    *,
    process_name: str,
    node_claims: list[VerifiedNodeClaim],
    edge_claims: list[VerifiedEdgeClaim],
) -> ResolvedGraphBundle:
    """Materialize a verified, conflict-aware ContextGraph + gaps + micro-interview plans."""
    alias_lookup: dict[tuple[NodeType, str], str] = {}
    node_buckets: dict[str, list[VerifiedNodeClaim]] = defaultdict(list)

    for claim in node_claims:
        key = canonical_key_for_claim(
            claim.node_type,
            claim.label,
            claim.aliases,
            alias_lookup=alias_lookup,
        )
        node_buckets[key].append(claim)
        for raw_alias in [claim.label, *claim.aliases]:
            norm = re.sub(r"\s+", " ", raw_alias.lower().strip())
            if norm:
                alias_lookup.setdefault((claim.node_type, norm), key)

    nodes_by_key: dict[str, GraphNode] = {}
    micro_interviews: list[MicroInterviewPlan] = []
    gaps: list[DetectedGraphGap] = []

    for key, claims in sorted(node_buckets.items()):
        # Ensure every node claim has verbatim verified evidence.
        verified_claims = [c for c in claims if c.verbatim_verified and c.quote_text.strip()]
        if not verified_claims:
            continue

        primary = max(verified_claims, key=lambda c: len(c.label))
        all_aliases = sorted(
            {
                a.strip()
                for c in verified_claims
                for a in [c.label, *c.aliases]
                if a.strip() and a.strip().lower() != primary.label.lower()
            }
        )
        evidence_refs: list[EvidenceRef] = []
        seen_ev: set[tuple[str | None, str, int, str]] = set()
        for c in verified_claims:
            ev_sig = (c.evidence_id, c.interview_id, c.turn_index, c.quote_text)
            if ev_sig not in seen_ev:
                seen_ev.add(ev_sig)
                evidence_refs.append(
                    EvidenceRef(
                        evidence_id=c.evidence_id,
                        source_type="interview_turn",
                        interview_id=c.interview_id,
                        turn_index=c.turn_index,
                        speaker_pseudonym=c.speaker_pseudonym,
                        quote_text=c.quote_text,
                    )
                )

        # Detect Rule threshold conflicts (e.g. 25,000 INR vs 50,000 INR).
        distinct_thresholds: dict[str, tuple[RuleThreshold, VerifiedNodeClaim]] = {}
        for c in verified_claims:
            if c.threshold is not None:
                sig = _threshold_signature(c.threshold)
                distinct_thresholds.setdefault(sig, (c.threshold, c))

        avg_conf = round(
            sum(c.confidence for c in verified_claims) / len(verified_claims),
            4,
        )
        status = ItemStatus.PROPOSED
        attrs: dict[str, Any] = {}
        chosen_threshold = primary.threshold or next(
            (c.threshold for c in verified_claims if c.threshold is not None), None
        )

        if len(distinct_thresholds) >= 2:
            status = ItemStatus.DISPUTED
            competing = [
                {
                    "threshold": _format_threshold(th),
                    "value": th.value,
                    "unit": th.unit,
                    "operator": th.operator,
                    "quote_text": c.quote_text,
                    "interview_id": c.interview_id,
                    "speaker_pseudonym": c.speaker_pseudonym,
                }
                for th, c in distinct_thresholds.values()
            ]
            attrs["conflicting_thresholds"] = competing
            limits_str = " vs ".join(str(item["threshold"]) for item in competing)
            summary = f"Conflicting thresholds claimed for '{primary.label}': {limits_str}"
            question = (
                f"We found conflicting limits for '{primary.label}' ({limits_str}). "
                "Could you clarify which condition, vendor type, or amount actually triggers each?"
            )
            gaps.append(
                DetectedGraphGap(
                    gap_kind="disputed_claim",
                    target_key=key,
                    target_label=primary.label,
                    description=summary,
                    details={"competing_claims": competing},
                )
            )
            micro_interviews.append(
                MicroInterviewPlan(
                    disputed_item_kind="node",
                    disputed_item_key=key,
                    disputed_item_label=primary.label,
                    conflict_summary=summary,
                    question_prompt=question,
                    competing_claims=competing,
                )
            )

        nodes_by_key[key] = GraphNode(
            id=key,
            node_type=primary.node_type,
            label=primary.label,
            description=primary.description,
            aliases=all_aliases,
            threshold=chosen_threshold,
            tacit=any(c.tacit for c in verified_claims),
            attributes=attrs,
            evidence_refs=evidence_refs,
            confidence=avg_conf,
            status=status,
            extraction_model=primary.extraction_model,
            prompt_version=primary.prompt_version,
        )

    # Resolve edges only where both endpoints exist AND edge is verbatim + entailed verified.
    edge_buckets: dict[tuple[str, str, str], list[VerifiedEdgeClaim]] = defaultdict(list)
    for e_claim in edge_claims:
        if not (e_claim.verbatim_verified and e_claim.entailed):
            continue
        src_key = canonical_key_for_claim(
            e_claim.source_type, e_claim.source_label, alias_lookup=alias_lookup
        )
        tgt_key = canonical_key_for_claim(
            e_claim.target_type, e_claim.target_label, alias_lookup=alias_lookup
        )
        if src_key not in nodes_by_key or tgt_key not in nodes_by_key:
            continue
        edge_buckets[(e_claim.edge_type.value, src_key, tgt_key)].append(e_claim)

    edges_list: list[GraphEdge] = []
    # Track multiple governance targets across interviews cleanly.
    outgoing_by_src_rel: dict[tuple[str, str], set[str]] = defaultdict(set)
    for (etype, src_key, tgt_key), _e_list in edge_buckets.items():
        if etype in {EdgeType.GOVERNED_BY.value}:
            outgoing_by_src_rel[(src_key, etype)].add(tgt_key)

    for (etype, src_key, tgt_key), e_claims in sorted(edge_buckets.items()):
        refs: list[EvidenceRef] = []
        seen_e: set[tuple[str | None, str, int, str]] = set()
        for ec in e_claims:
            edge_ev_sig = (ec.evidence_id, ec.interview_id, ec.turn_index, ec.quote_text)
            if edge_ev_sig not in seen_e:
                seen_e.add(edge_ev_sig)
                refs.append(
                    EvidenceRef(
                        evidence_id=ec.evidence_id,
                        source_type="interview_turn",
                        interview_id=ec.interview_id,
                        turn_index=ec.turn_index,
                        speaker_pseudonym=ec.speaker_pseudonym,
                        quote_text=ec.quote_text,
                    )
                )
        if not refs:
            continue

        avg_conf = round(sum(ec.confidence for ec in e_claims) / len(e_claims), 4)
        conditions = sorted({ec.condition for ec in e_claims if ec.condition})
        edge_status = ItemStatus.PROPOSED
        if len(conditions) >= 2:
            edge_status = ItemStatus.DISPUTED

        edge_id = f"{etype.lower()}:{src_key}->{tgt_key}"
        edges_list.append(
            GraphEdge(
                id=edge_id,
                edge_type=EdgeType(etype),
                source_id=src_key,
                target_id=tgt_key,
                condition="; ".join(conditions) if conditions else None,
                evidence_refs=refs,
                confidence=avg_conf,
                status=edge_status,
                extraction_model=e_claims[0].extraction_model,
                prompt_version=e_claims[0].prompt_version,
            )
        )

    # Structural gap detection (feeds later interviews / Phase 8 planner)
    exc_with_handler = {e.source_id for e in edges_list if e.edge_type == EdgeType.HANDLED_BY}
    step_with_exception = {
        e.source_id for e in edges_list if e.edge_type in {EdgeType.TRIGGERS, EdgeType.HANDLED_BY}
    } | {e.target_id for e in edges_list if e.edge_type == EdgeType.HANDLED_BY}

    for node in nodes_by_key.values():
        if node.node_type == NodeType.EXCEPTION and node.id not in exc_with_handler:
            gaps.append(
                DetectedGraphGap(
                    gap_kind="exception_no_handler",
                    target_key=node.id,
                    target_label=node.label,
                    description=(
                        f"Exception '{node.label}' has no documented HANDLED_BY resolution."
                    ),
                )
            )
        elif node.node_type == NodeType.STEP and node.id not in step_with_exception:
            gaps.append(
                DetectedGraphGap(
                    gap_kind="step_no_exceptions",
                    target_key=node.id,
                    target_label=node.label,
                    description=f"Step '{node.label}' has no exception or failure handling mapped.",
                )
            )
        elif node.node_type == NodeType.RULE and node.threshold is None:
            gaps.append(
                DetectedGraphGap(
                    gap_kind="rule_no_threshold",
                    target_key=node.id,
                    target_label=node.label,
                    description=(
                        f"Rule '{node.label}' lacks an explicit numeric threshold or limit."
                    ),
                )
            )

    graph = ContextGraph(
        process_name=process_name,
        nodes=list(nodes_by_key.values()),
        edges=edges_list,
    )
    return ResolvedGraphBundle(graph=graph, gaps=gaps, micro_interviews=micro_interviews)
