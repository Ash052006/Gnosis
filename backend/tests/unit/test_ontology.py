"""Unit tests for Ontology v0 models and integrity validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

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


def test_context_graph_accepts_valid_ontology_items() -> None:
    graph = ContextGraph(
        process_name="accounts_payable",
        nodes=[
            GraphNode(
                id="r1",
                node_type=NodeType.ROLE,
                label="AP Clerk",
                evidence_refs=[EvidenceRef(quote_text="I am an AP Clerk")],
                confidence=0.9,
                status=ItemStatus.CONFIRMED,
            ),
            GraphNode(
                id="s1",
                node_type=NodeType.STEP,
                label="Check Invoice",
                evidence_refs=[EvidenceRef(quote_text="I check the invoice")],
                confidence=0.85,
                status=ItemStatus.PROPOSED,
            ),
            GraphNode(
                id="ru1",
                node_type=NodeType.RULE,
                label="Threshold Rule",
                threshold=RuleThreshold(field="amount", operator=">", value=50000, unit="INR"),
                evidence_refs=[EvidenceRef(quote_text="over 50000 goes to controller")],
                status=ItemStatus.DISPUTED,
            ),
        ],
        edges=[
            GraphEdge(
                id="e1",
                edge_type=EdgeType.PERFORMS,
                source_id="r1",
                target_id="s1",
                evidence_refs=[EvidenceRef(quote_text="I check the invoice")],
            ),
            GraphEdge(
                id="e2",
                edge_type=EdgeType.GOVERNED_BY,
                source_id="s1",
                target_id="ru1",
                condition="amount > 50000",
                evidence_refs=[EvidenceRef(quote_text="over 50000 goes to controller")],
            ),
        ],
    )
    assert len(graph.nodes) == 3
    assert len(graph.edges) == 2


def test_context_graph_rejects_dangling_edge_or_duplicate_node_id() -> None:
    with pytest.raises(ValidationError, match="missing endpoint"):
        ContextGraph(
            process_name="ap",
            nodes=[GraphNode(id="s1", node_type=NodeType.STEP, label="Step 1")],
            edges=[
                GraphEdge(
                    id="e1",
                    edge_type=EdgeType.NEXT,
                    source_id="s1",
                    target_id="missing_node",
                )
            ],
        )

    with pytest.raises(ValidationError, match="Duplicate node IDs"):
        ContextGraph(
            process_name="ap",
            nodes=[
                GraphNode(id="s1", node_type=NodeType.STEP, label="Step 1"),
                GraphNode(id="s1", node_type=NodeType.STEP, label="Duplicate"),
            ],
        )
