"""Pydantic schemas for LLM-structured extraction, verification, and claim provenance."""

from __future__ import annotations

from pydantic import BaseModel, Field

from gnosis.graph.ontology import EdgeType, NodeType, RuleThreshold


class ExtractedNodeClaim(BaseModel):
    """Single node claim proposed by an extractor from one interviewee utterance."""

    node_type: NodeType
    label: str = Field(min_length=1, max_length=200)
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    threshold: RuleThreshold | None = None
    tacit: bool = False
    quote_text: str = Field(min_length=1)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class ExtractedEdgeClaim(BaseModel):
    """Single directed relationship claim tied to an interviewee quote."""

    edge_type: EdgeType
    source_label: str = Field(min_length=1, max_length=200)
    source_type: NodeType
    target_label: str = Field(min_length=1, max_length=200)
    target_type: NodeType
    condition: str | None = None
    quote_text: str = Field(min_length=1)
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)


class ExtractedTurnClaims(BaseModel):
    """Bounded structured-output payload extracted from one turn or small turn batch."""

    nodes: list[ExtractedNodeClaim] = Field(default_factory=list, max_length=30)
    edges: list[ExtractedEdgeClaim] = Field(default_factory=list, max_length=40)


class TurnSourceRecord(BaseModel):
    """Immutable turn/evidence source record passed into the extraction pipeline."""

    evidence_id: str | None = None
    interview_id: str
    turn_index: int
    speaker_pseudonym: str
    role_label: str | None = None
    text: str
    asr_confidence: float | None = None
    process_name: str = "accounts_payable"


class VerifiedNodeClaim(BaseModel):
    """Node claim that passed verbatim quote verification and confidence weighting."""

    evidence_id: str | None = None
    interview_id: str
    turn_index: int
    speaker_pseudonym: str
    node_type: NodeType
    label: str
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    threshold: RuleThreshold | None = None
    tacit: bool = False
    quote_text: str
    verbatim_verified: bool
    confidence: float = Field(ge=0.0, le=1.0)
    extraction_model: str
    prompt_version: str


class VerifiedEdgeClaim(BaseModel):
    """Edge claim that passed both verbatim quote check and entailment verification."""

    evidence_id: str | None = None
    interview_id: str
    turn_index: int
    speaker_pseudonym: str
    edge_type: EdgeType
    source_label: str
    source_type: NodeType
    target_label: str
    target_type: NodeType
    condition: str | None = None
    quote_text: str
    verbatim_verified: bool
    entailment_score: float = Field(ge=0.0, le=1.0)
    entailed: bool
    confidence: float = Field(ge=0.0, le=1.0)
    extraction_model: str
    prompt_version: str
