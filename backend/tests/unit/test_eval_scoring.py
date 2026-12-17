"""Unit tests for evaluation scoring, verbatim evidence check, and reproducible CLI runs."""

from __future__ import annotations

from gnosis.evals.runner import run_evaluation
from gnosis.evals.scoring import compute_evidence_validity_rate, score_extracted_graph
from gnosis.evals.simulator import SimulatedTranscript, SimulatedTurn
from gnosis.graph.ontology import (
    ContextGraph,
    EdgeType,
    EvidenceRef,
    GraphEdge,
    GraphNode,
    NodeType,
)


def test_evidence_validity_rejects_fabricated_quote() -> None:
    transcript = SimulatedTranscript(
        interview_id="iv-1",
        persona_id="sim_ap_clerk",
        role_id="role_ap_clerk",
        role_label="AP Clerk",
        interviewer_name="fixed_script",
        seed=1,
        mode="scripted",
        llm_prompt_version="v0",
        simulator_prompt_version="v0",
        turns=[
            SimulatedTurn(
                turn_index=1,
                speaker="interviewee",
                text="When there is Missing Purchase Order we put it on hold.",
                topic="exceptions",
            )
        ],
    )
    graph = ContextGraph(
        process_name="accounts_payable",
        nodes=[
            GraphNode(id="r1", node_type=NodeType.ROLE, label="AP Clerk"),
            GraphNode(id="e1", node_type=NodeType.EXCEPTION, label="Missing Purchase Order"),
            GraphNode(id="s1", node_type=NodeType.STEP, label="Magic Step"),
        ],
        edges=[
            GraphEdge(
                id="edge_valid",
                edge_type=EdgeType.PERFORMS,
                source_id="r1",
                target_id="e1",
                evidence_refs=[
                    EvidenceRef(
                        interview_id="iv-1",
                        turn_index=1,
                        quote_text="When there is Missing Purchase Order we put it on hold.",
                    )
                ],
            ),
            GraphEdge(
                id="edge_fake",
                edge_type=EdgeType.NEXT,
                source_id="e1",
                target_id="s1",
                evidence_refs=[
                    EvidenceRef(
                        interview_id="iv-1",
                        turn_index=1,
                        quote_text="THIS QUOTE DOES NOT EXIST IN TRANSCRIPT",
                    )
                ],
            ),
        ],
    )
    rate = compute_evidence_validity_rate(graph, [transcript])
    assert rate == 0.5


def test_score_extracted_graph_reports_hallucinated_edge_rate() -> None:
    gt = ContextGraph(
        process_name="ap",
        nodes=[
            GraphNode(id="r1", node_type=NodeType.ROLE, label="AP Clerk"),
            GraphNode(id="e1", node_type=NodeType.EXCEPTION, label="Missing Purchase Order"),
        ],
        edges=[
            GraphEdge(
                id="ge1",
                edge_type=EdgeType.HANDLED_BY,
                source_id="e1",
                target_id="r1",
            )
        ],
    )
    ext = ContextGraph(
        process_name="ap",
        nodes=[
            GraphNode(id="x1", node_type=NodeType.ROLE, label="AP Clerk"),
            GraphNode(id="x2", node_type=NodeType.EXCEPTION, label="Missing Purchase Order"),
            GraphNode(id="x3", node_type=NodeType.STEP, label="Invented Step"),
        ],
        edges=[
            GraphEdge(
                id="ee1",
                edge_type=EdgeType.HANDLED_BY,
                source_id="x2",
                target_id="x1",
            ),
            GraphEdge(
                id="ee_hallucinated",
                edge_type=EdgeType.NEXT,
                source_id="x1",
                target_id="x3",
            ),
        ],
    )
    scores = score_extracted_graph(
        interviewer_name="test",
        seed=1,
        mode="scripted",
        extracted=ext,
        ground_truth=gt,
        transcripts=[],
    )
    assert scores.exception_recall == 1.0
    assert scores.edge_precision == 0.5
    assert scores.hallucinated_edge_rate == 0.5


async def test_evaluation_runner_is_reproducible_for_same_seed() -> None:
    r1, _ = await run_evaluation(interviewers=["fixed_script"], seed=42, mode="scripted")
    r2, _ = await run_evaluation(interviewers=["fixed_script"], seed=42, mode="scripted")
    assert r1.scores == r2.scores
    assert r1.scores[0].evidence_validity_rate == 1.0
    assert r1.scores[0].exception_recall >= 0.5
