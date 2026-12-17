"""Unit tests for synthetic ground truth and event-log generators."""

from __future__ import annotations

from gnosis.evals.event_log import generate_synthetic_event_log
from gnosis.evals.ground_truth import build_accounts_payable_ground_truth
from gnosis.graph.ontology import NodeType


def test_ground_truth_meets_ap_scale_and_synthetic_labels() -> None:
    gt = build_accounts_payable_ground_truth()
    assert gt.synthetic is True
    assert "SYNTHETIC" in gt.label

    steps = [n for n in gt.graph.nodes if n.node_type == NodeType.STEP]
    exceptions = [n for n in gt.graph.nodes if n.node_type == NodeType.EXCEPTION]
    roles = [n for n in gt.graph.nodes if n.node_type == NodeType.ROLE]
    tools = [n for n in gt.graph.nodes if n.node_type == NodeType.TOOL]
    tacit_nodes = [n for n in gt.graph.nodes if n.tacit]

    assert len(steps) == 25
    assert len(exceptions) == 10
    assert 4 <= len(roles) <= 5
    assert len(tools) == 3
    assert len(tacit_nodes) >= 3
    assert len(gt.personas) == len(roles)


def test_event_log_generator_is_seeded_and_covers_all_exceptions() -> None:
    gt = build_accounts_payable_ground_truth()
    log1 = generate_synthetic_event_log(gt, num_cases=40, seed=42)
    log2 = generate_synthetic_event_log(gt, num_cases=40, seed=42)

    assert log1.synthetic is True
    assert "SYNTHETIC" in log1.label
    assert log1.model_dump() == log2.model_dump()

    seen_exceptions = {
        ev.attributes["exception_id"] for ev in log1.events if "exception_id" in ev.attributes
    }
    expected_exceptions = {n.id for n in gt.graph.nodes if n.node_type == NodeType.EXCEPTION}
    assert seen_exceptions == expected_exceptions
