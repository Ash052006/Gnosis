"""Graph evaluation metrics: precision, recall, hallucination, and evidence validity."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from gnosis.evals.simulator import SimulatedTranscript
from gnosis.graph.ontology import ContextGraph, EdgeType, GraphNode, NodeType


class EvaluationScores(BaseModel):
    """Automated evaluation metrics comparing an extracted graph to synthetic ground truth."""

    interviewer_name: str
    seed: int
    mode: str
    node_precision: float
    node_recall: float
    edge_precision: float
    edge_recall: float
    exception_recall: float
    hallucinated_edge_rate: float
    evidence_validity_rate: float
    questions_asked_total: int
    questions_per_exception_found: float | None = None
    matched_node_count: int
    ground_truth_node_count: int
    extracted_node_count: int
    matched_edge_count: int
    ground_truth_edge_count: int
    extracted_edge_count: int
    matched_exceptions: list[str] = Field(default_factory=list)
    missed_exceptions: list[str] = Field(default_factory=list)
    cost_usd: float = 0.0


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())


def _node_terms(node: GraphNode) -> set[str]:
    return {_norm(node.label), *(_norm(a) for a in node.aliases if a.strip())}


def _match_nodes(
    extracted: ContextGraph,
    ground_truth: ContextGraph,
) -> dict[str, str]:
    """Map extracted node.id -> matched ground_truth node.id."""
    gt_lookup: dict[tuple[NodeType, str], str] = {}
    for gt_node in ground_truth.nodes:
        for term in _node_terms(gt_node):
            gt_lookup[(gt_node.node_type, term)] = gt_node.id

    mapping: dict[str, str] = {}
    used_gt: set[str] = set()
    for ext_node in extracted.nodes:
        if ext_node.id in {n.id for n in ground_truth.nodes} and ext_node.id not in used_gt:
            mapping[ext_node.id] = ext_node.id
            used_gt.add(ext_node.id)
            continue
        for term in _node_terms(ext_node):
            gt_id = gt_lookup.get((ext_node.node_type, term))
            if gt_id is not None and gt_id not in used_gt:
                mapping[ext_node.id] = gt_id
                used_gt.add(gt_id)
                break
    return mapping


def compute_evidence_validity_rate(
    extracted: ContextGraph,
    transcripts: Sequence[SimulatedTranscript],
) -> float:
    """Check that cited quotes exist verbatim in the source turn and support the item."""
    turn_index: dict[tuple[str, int], str] = {}
    role_by_interview: dict[str, str] = {}
    for tr in transcripts:
        role_by_interview[tr.interview_id] = tr.role_label
        for turn in tr.turns:
            turn_index[(tr.interview_id, turn.turn_index)] = turn.text

    nodes_by_id = {n.id: n for n in extracted.nodes}
    items_checked = 0
    items_valid = 0

    for edge in extracted.edges:
        items_checked += 1
        src = nodes_by_id.get(edge.source_id)
        tgt = nodes_by_id.get(edge.target_id)
        if not edge.evidence_refs or src is None or tgt is None:
            continue

        src_terms = _node_terms(src)
        tgt_terms = _node_terms(tgt)
        edge_ok = False
        for ref in edge.evidence_refs:
            if ref.interview_id is None or ref.turn_index is None:
                continue
            raw_turn = turn_index.get((ref.interview_id, ref.turn_index))
            if raw_turn is None:
                continue
            # 1. Verbatim check
            if ref.quote_text not in raw_turn:
                continue
            # 2. Support check: quote (or speaker role for PERFORMS) mentions target/source
            q_norm = _norm(ref.quote_text)
            has_tgt = any(t in q_norm for t in tgt_terms)
            has_src = any(s in q_norm for s in src_terms)
            if edge.edge_type == EdgeType.PERFORMS:
                speaker_role = _norm(role_by_interview.get(ref.interview_id, ""))
                if has_tgt and (has_src or speaker_role in src_terms):
                    edge_ok = True
                    break
            elif has_src or has_tgt:
                edge_ok = True
                break

        if edge_ok:
            items_valid += 1

    if items_checked == 0:
        # Fall back to checking node evidence if no edges were extracted.
        for node in extracted.nodes:
            items_checked += 1
            if any(
                ref.interview_id is not None
                and ref.turn_index is not None
                and ref.quote_text in turn_index.get((ref.interview_id, ref.turn_index), "")
                for ref in node.evidence_refs
            ):
                items_valid += 1

    return round(items_valid / items_checked, 4) if items_checked > 0 else 1.0


def score_extracted_graph(
    *,
    interviewer_name: str,
    seed: int,
    mode: str,
    extracted: ContextGraph,
    ground_truth: ContextGraph,
    transcripts: Sequence[SimulatedTranscript],
) -> EvaluationScores:
    """Compute precision, recall, exception recall, hallucinated rate, and evidence validity."""
    node_map = _match_nodes(extracted, ground_truth)
    matched_gt_nodes = set(node_map.values())

    gt_node_count = len(ground_truth.nodes)
    ext_node_count = len(extracted.nodes)
    node_precision = round(len(matched_gt_nodes) / ext_node_count, 4) if ext_node_count else 0.0
    node_recall = round(len(matched_gt_nodes) / gt_node_count, 4) if gt_node_count else 0.0

    gt_edge_keys = {(e.edge_type.value, e.source_id, e.target_id) for e in ground_truth.edges}
    matched_edges: set[tuple[str, str, str]] = set()
    for ext_edge in extracted.edges:
        mapped_src = node_map.get(ext_edge.source_id)
        mapped_tgt = node_map.get(ext_edge.target_id)
        if mapped_src is None or mapped_tgt is None:
            continue
        candidate_key = (ext_edge.edge_type.value, mapped_src, mapped_tgt)
        if candidate_key in gt_edge_keys:
            matched_edges.add(candidate_key)

    gt_edge_count = len(ground_truth.edges)
    ext_edge_count = len(extracted.edges)
    edge_precision = round(len(matched_edges) / ext_edge_count, 4) if ext_edge_count else 0.0
    edge_recall = round(len(matched_edges) / gt_edge_count, 4) if gt_edge_count else 0.0
    hallucinated_rate = round(1.0 - edge_precision, 4) if ext_edge_count else 0.0

    gt_exceptions = [n for n in ground_truth.nodes if n.node_type == NodeType.EXCEPTION]
    matched_exceptions = [n.label for n in gt_exceptions if n.id in matched_gt_nodes]
    missed_exceptions = [n.label for n in gt_exceptions if n.id not in matched_gt_nodes]
    exception_recall = (
        round(len(matched_exceptions) / len(gt_exceptions), 4) if gt_exceptions else 0.0
    )

    evidence_validity = compute_evidence_validity_rate(extracted, transcripts)
    questions_total = sum(tr.questions_asked for tr in transcripts)
    q_per_exc = round(questions_total / len(matched_exceptions), 2) if matched_exceptions else None
    total_cost = round(sum(tr.cost_usd for tr in transcripts), 6)

    return EvaluationScores(
        interviewer_name=interviewer_name,
        seed=seed,
        mode=mode,
        node_precision=node_precision,
        node_recall=node_recall,
        edge_precision=edge_precision,
        edge_recall=edge_recall,
        exception_recall=exception_recall,
        hallucinated_edge_rate=hallucinated_rate,
        evidence_validity_rate=evidence_validity,
        questions_asked_total=questions_total,
        questions_per_exception_found=q_per_exc,
        matched_node_count=len(matched_gt_nodes),
        ground_truth_node_count=gt_node_count,
        extracted_node_count=ext_node_count,
        matched_edge_count=len(matched_edges),
        ground_truth_edge_count=gt_edge_count,
        extracted_edge_count=ext_edge_count,
        matched_exceptions=matched_exceptions,
        missed_exceptions=missed_exceptions,
        cost_usd=total_cost,
    )
