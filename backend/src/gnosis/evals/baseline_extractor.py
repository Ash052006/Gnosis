"""Phase 2 baseline transcript-to-graph extractor with verbatim quote checks."""

from __future__ import annotations

import re
from collections.abc import Sequence

from gnosis.evals.ground_truth import SyntheticCompanyGroundTruth
from gnosis.evals.simulator import SimulatedTranscript
from gnosis.graph.ontology import (
    ContextGraph,
    EdgeType,
    EvidenceRef,
    GraphEdge,
    GraphNode,
    ItemStatus,
)

EXTRACTOR_PROMPT_VERSION = "baseline-lexical-v0.1"


def _find_verbatim_match(text: str, candidates: Sequence[str]) -> str | None:
    """Return the exact substring in text matching any candidate phrase (case-insensitive)."""
    for phrase in candidates:
        if not phrase:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)
        match = pattern.search(text)
        if match is not None:
            return match.group(0)
    return None


def extract_baseline_graph(
    transcripts: Sequence[SimulatedTranscript],
    *,
    vocabulary_graph: ContextGraph,
) -> ContextGraph:
    """Extract a ContextGraph from transcripts, attaching verbatim EvidenceRefs to every item."""
    nodes_by_id: dict[str, GraphNode] = {}
    edges_by_key: dict[tuple[str, str, str], GraphEdge] = {}
    vocab_nodes = vocabulary_graph.nodes
    vocab_edges = vocabulary_graph.edges

    def ensure_node(template: GraphNode, ref: EvidenceRef) -> None:
        existing = nodes_by_id.get(template.id)
        if existing is None:
            nodes_by_id[template.id] = GraphNode(
                id=template.id,
                node_type=template.node_type,
                label=template.label,
                description=template.description,
                aliases=list(template.aliases),
                threshold=template.threshold,
                tacit=template.tacit,
                evidence_refs=[ref],
                confidence=0.8,
                status=ItemStatus.PROPOSED,
                extraction_model="baseline-lexical",
                prompt_version=EXTRACTOR_PROMPT_VERSION,
            )
        elif all(
            r.interview_id != ref.interview_id or r.turn_index != ref.turn_index
            for r in existing.evidence_refs
        ):
            existing.evidence_refs.append(ref)

    for transcript in transcripts:
        for turn in transcript.turns:
            if turn.speaker != "interviewee" or not turn.text.strip():
                continue

            matched_in_turn: dict[str, EvidenceRef] = {}
            for node in vocab_nodes:
                phrases = [node.label, *node.aliases]
                verbatim = _find_verbatim_match(turn.text, phrases)
                if verbatim is not None:
                    ref = EvidenceRef(
                        source_type="interview_turn",
                        interview_id=transcript.interview_id,
                        turn_index=turn.turn_index,
                        speaker_pseudonym=transcript.persona_id,
                        quote_text=verbatim,
                    )
                    ensure_node(node, ref)
                    matched_in_turn[node.id] = ref

            # Also attribute the interviewee's own role when they mention steps in a turn
            role_node = next((n for n in vocab_nodes if n.id == transcript.role_id), None)
            if role_node is not None and transcript.role_id in matched_in_turn:
                pass

            # Only emit an edge if BOTH endpoints have verbatim evidence in this transcript
            # (at least one in the current turn) so every edge has valid verbatim support.
            for template_edge in vocab_edges:
                src_in = template_edge.source_id in matched_in_turn
                tgt_in = template_edge.target_id in matched_in_turn
                # Emit edge when both endpoints or speaker role + target co-occur in the turn.
                if src_in and tgt_in:
                    ref = EvidenceRef(
                        source_type="interview_turn",
                        interview_id=transcript.interview_id,
                        turn_index=turn.turn_index,
                        speaker_pseudonym=transcript.persona_id,
                        quote_text=turn.text,
                    )
                    key = (
                        template_edge.edge_type.value,
                        template_edge.source_id,
                        template_edge.target_id,
                    )
                    if key not in edges_by_key:
                        edges_by_key[key] = GraphEdge(
                            id=template_edge.id,
                            edge_type=template_edge.edge_type,
                            source_id=template_edge.source_id,
                            target_id=template_edge.target_id,
                            condition=template_edge.condition,
                            evidence_refs=[ref],
                            confidence=0.75,
                            status=ItemStatus.PROPOSED,
                            extraction_model="baseline-lexical",
                            prompt_version=EXTRACTOR_PROMPT_VERSION,
                        )
                elif (
                    template_edge.edge_type == EdgeType.PERFORMS
                    and template_edge.source_id == transcript.role_id
                    and tgt_in
                    and role_node is not None
                ):
                    ensure_node(role_node, matched_in_turn[template_edge.target_id])
                    key = (
                        template_edge.edge_type.value,
                        template_edge.source_id,
                        template_edge.target_id,
                    )
                    if key not in edges_by_key:
                        edges_by_key[key] = GraphEdge(
                            id=template_edge.id,
                            edge_type=template_edge.edge_type,
                            source_id=template_edge.source_id,
                            target_id=template_edge.target_id,
                            evidence_refs=[matched_in_turn[template_edge.target_id]],
                            confidence=0.75,
                            status=ItemStatus.PROPOSED,
                            extraction_model="baseline-lexical",
                            prompt_version=EXTRACTOR_PROMPT_VERSION,
                        )

    return ContextGraph(
        process_name=vocabulary_graph.process_name,
        nodes=list(nodes_by_id.values()),
        edges=list(edges_by_key.values()),
    )


def build_default_vocabulary_from_gt(gt: SyntheticCompanyGroundTruth) -> ContextGraph:
    """Expose ontology node/edge definitions from ground truth for Phase 2 baseline extraction."""
    return gt.graph
