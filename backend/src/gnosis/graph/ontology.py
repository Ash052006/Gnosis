"""Process-agnostic Ontology v0 Pydantic models for the context graph."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class NodeType(StrEnum):
    """Core ontology v0 node types."""

    ROLE = "Role"
    TEAM = "Team"
    PROCESS = "Process"
    STEP = "Step"
    RULE = "Rule"
    EXCEPTION = "Exception"
    TOOL = "Tool"
    DOCUMENT = "Document"
    METRIC = "Metric"


class EdgeType(StrEnum):
    """Core ontology v0 edge types."""

    PERFORMS = "PERFORMS"
    PART_OF = "PART_OF"
    NEXT = "NEXT"
    GOVERNED_BY = "GOVERNED_BY"
    TRIGGERS = "TRIGGERS"
    HANDLED_BY = "HANDLED_BY"
    USES = "USES"
    PRODUCES = "PRODUCES"
    CONSUMES = "CONSUMES"
    HANDS_OFF_TO = "HANDS_OFF_TO"


class ItemStatus(StrEnum):
    """Verification status for graph nodes and edges."""

    PROPOSED = "proposed"
    CONFIRMED = "confirmed"
    DISPUTED = "disputed"


class EvidenceRef(BaseModel):
    """Reference tying a graph item back to immutable source evidence."""

    evidence_id: str | None = None
    source_type: str = "interview_turn"
    interview_id: str | None = None
    turn_index: int | None = None
    speaker_pseudonym: str | None = None
    quote_text: str = Field(min_length=1)


class RuleThreshold(BaseModel):
    """Structured threshold attached to Rule nodes (e.g., > 50000 INR)."""

    field: str
    operator: str
    value: float | str
    unit: str | None = None


class GraphNode(BaseModel):
    """A single node in the process-agnostic context graph."""

    id: str = Field(min_length=1)
    node_type: NodeType
    label: str = Field(min_length=1)
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    threshold: RuleThreshold | None = None
    tacit: bool = False
    attributes: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    status: ItemStatus = ItemStatus.PROPOSED
    extraction_model: str | None = None
    prompt_version: str | None = None


class GraphEdge(BaseModel):
    """A directed, evidence-backed relationship between two GraphNodes."""

    id: str = Field(min_length=1)
    edge_type: EdgeType
    source_id: str = Field(min_length=1)
    target_id: str = Field(min_length=1)
    condition: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    status: ItemStatus = ItemStatus.PROPOSED
    extraction_model: str | None = None
    prompt_version: str | None = None


class ContextGraph(BaseModel):
    """Validated collection of GraphNodes and GraphEdges."""

    schema_version: str = "ontology-v0"
    process_name: str
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_graph_integrity(self) -> ContextGraph:
        node_ids = {n.id for n in self.nodes}
        if len(node_ids) != len(self.nodes):
            msg = "Duplicate node IDs detected in ContextGraph"
            raise ValueError(msg)
        for edge in self.edges:
            if edge.source_id not in node_ids or edge.target_id not in node_ids:
                msg = (
                    f"Edge {edge.id} references missing endpoint(s): "
                    f"{edge.source_id} -> {edge.target_id}"
                )
                raise ValueError(msg)
        return self
