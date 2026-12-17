"""Synthetic Accounts Payable ground-truth generator (versioned, labelled SYNTHETIC)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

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

SYNTHETIC_LABEL = "SYNTHETIC - DO NOT TREAT AS REAL CUSTOMER DATA"


class PersonaDefinition(BaseModel):
    """Simulated employee knowledge slice and behavioral traits."""

    persona_id: str
    role_id: str
    role_label: str
    preferred_language: str = "en"
    known_node_ids: list[str]
    tacit_node_ids: list[str] = Field(default_factory=list)
    forgetfulness: float = Field(default=0.25, ge=0.0, le=1.0)
    vagueness: float = Field(default=0.35, ge=0.0, le=1.0)
    tangent_tendency: float = Field(default=0.2, ge=0.0, le=1.0)
    contradiction_notes: list[str] = Field(default_factory=list)
    sample_tangents: list[str] = Field(default_factory=list)


class SyntheticCompanyGroundTruth(BaseModel):
    """Complete versioned ground truth for evaluating discovery & extraction."""

    dataset_version: str = "synthetic-ap-v1"
    synthetic: bool = True
    label: str = SYNTHETIC_LABEL
    company_name: str = "SynthBuild Infra Pvt Ltd (SYNTHETIC)"
    process_name: str = "accounts_payable"
    graph: ContextGraph
    personas: list[PersonaDefinition]
    metadata: dict[str, Any] = Field(default_factory=dict)


def _gt_ref(item_id: str) -> list[EvidenceRef]:
    return [EvidenceRef(source_type="ground_truth", quote_text=f"SYNTHETIC_GT:{item_id}")]


def _node(
    node_id: str,
    node_type: NodeType,
    label: str,
    *,
    description: str = "",
    aliases: list[str] | None = None,
    threshold: RuleThreshold | None = None,
    tacit: bool = False,
    attributes: dict[str, Any] | None = None,
) -> GraphNode:
    return GraphNode(
        id=node_id,
        node_type=node_type,
        label=label,
        description=description,
        aliases=aliases or [],
        threshold=threshold,
        tacit=tacit,
        attributes=attributes or {},
        evidence_refs=_gt_ref(node_id),
        confidence=1.0,
        status=ItemStatus.CONFIRMED,
    )


def _edge(
    edge_id: str,
    edge_type: EdgeType,
    source_id: str,
    target_id: str,
    *,
    condition: str | None = None,
) -> GraphEdge:
    return GraphEdge(
        id=edge_id,
        edge_type=edge_type,
        source_id=source_id,
        target_id=target_id,
        condition=condition,
        evidence_refs=_gt_ref(edge_id),
        confidence=1.0,
        status=ItemStatus.CONFIRMED,
    )


def build_accounts_payable_ground_truth() -> SyntheticCompanyGroundTruth:
    """Build the deterministic synthetic Accounts Payable ground truth (25 steps, 10 exceptions)."""
    nodes: list[GraphNode] = [
        # Team & Process
        _node("team_fin_ops", NodeType.TEAM, "Finance Operations"),
        _node("proc_ap", NodeType.PROCESS, "Accounts Payable"),
        # 5 Roles
        _node(
            "role_ap_clerk",
            NodeType.ROLE,
            "AP Clerk",
            aliases=["accounts clerk", "billing executive"],
        ),
        _node(
            "role_procurement",
            NodeType.ROLE,
            "Procurement Officer",
            aliases=["buyer", "purchasing"],
        ),
        _node(
            "role_site_mgr", NodeType.ROLE, "Site Manager", aliases=["project manager", "site lead"]
        ),
        _node(
            "role_controller",
            NodeType.ROLE,
            "Finance Controller",
            aliases=["CFO", "finance head", "controller"],
        ),
        _node("role_treasury", NodeType.ROLE, "Treasury Analyst", aliases=["payments team"]),
        # 3 Tools
        _node("tool_sap", NodeType.TOOL, "SAP ERP", aliases=["SAP", "the ERP", "MIRO"]),
        _node(
            "tool_tickets",
            NodeType.TOOL,
            "Ticketing Portal",
            aliases=["Jira", "AP desk", "helpdesk"],
        ),
        _node(
            "tool_email",
            NodeType.TOOL,
            "Email and Messaging",
            aliases=["Outlook", "email", "WhatsApp"],
        ),
        # 5 Documents
        _node("doc_invoice", NodeType.DOCUMENT, "Vendor Invoice", aliases=["invoice", "bill"]),
        _node("doc_po", NodeType.DOCUMENT, "Purchase Order", aliases=["PO", "purchase order"]),
        _node(
            "doc_grn", NodeType.DOCUMENT, "Goods Receipt Note", aliases=["GRN", "delivery receipt"]
        ),
        _node("doc_vendor_form", NodeType.DOCUMENT, "Vendor Master Record", aliases=["vendor KYC"]),
        _node(
            "doc_payment_batch",
            NodeType.DOCUMENT,
            "Payment Batch",
            aliases=["NEFT batch", "bank file"],
        ),
        # 2 Metrics
        _node("metric_cycle_time", NodeType.METRIC, "Invoice Cycle Time"),
        _node("metric_first_pass", NodeType.METRIC, "First-Pass Match Rate"),
        # 25 Steps
        _node("step_01_receive_invoice", NodeType.STEP, "Receive Vendor Invoice"),
        _node("step_02_scan_ocr", NodeType.STEP, "Scan and Index Invoice"),
        _node("step_03_check_vendor", NodeType.STEP, "Verify Vendor Active in Master"),
        _node("step_04_onboard_vendor", NodeType.STEP, "Collect Vendor KYC and Onboard"),
        _node("step_05_check_duplicate", NodeType.STEP, "Check for Duplicate Invoice Number"),
        _node("step_06_reject_duplicate", NodeType.STEP, "Reject and Log Duplicate Invoice"),
        _node("step_07_lookup_po", NodeType.STEP, "Lookup Purchase Order in ERP"),
        _node("step_08_hold_missing_po", NodeType.STEP, "Put Missing-PO Invoice on Hold"),
        _node("step_09_retro_po", NodeType.STEP, "Request Retroactive PO or Site Confirmation"),
        _node("step_10_check_grn", NodeType.STEP, "Verify Goods Receipt Note"),
        _node("step_11_chase_site_grn", NodeType.STEP, "Chase Site Manager for GRN Confirmation"),
        _node("step_12_three_way_match", NodeType.STEP, "Perform Three-Way Match"),
        _node(
            "step_13_auto_clear_variance",
            NodeType.STEP,
            "Auto-Post Small Price Variance",
            tacit=True,
        ),
        _node(
            "step_14_escalate_price", NodeType.STEP, "Open Price Mismatch Ticket with Procurement"
        ),
        _node("step_15_validate_tax", NodeType.STEP, "Validate GST and Tax Codes"),
        _node("step_16_return_tax_fix", NodeType.STEP, "Request Corrected Tax Invoice from Vendor"),
        _node("step_17_check_contract", NodeType.STEP, "Check Rate Card and Contract Expiry"),
        _node(
            "step_18_verify_bank_change", NodeType.STEP, "Verify Bank Account Change via Callback"
        ),
        _node(
            "step_19_flag_split_po",
            NodeType.STEP,
            "Flag Split Invoices for Threshold Audit",
            tacit=True,
        ),
        _node("step_20_route_approval", NodeType.STEP, "Route Invoice for Amount Approval"),
        _node("step_21_controller_signoff", NodeType.STEP, "Approve High-Value Invoice"),
        _node("step_22_post_erp", NodeType.STEP, "Post Approved Liability in SAP ERP"),
        _node("step_23_build_payment_batch", NodeType.STEP, "Prepare Weekly Payment Batch"),
        _node("step_24_release_payment", NodeType.STEP, "Execute Bank Transfer Release"),
        _node("step_25_reconcile_ledger", NodeType.STEP, "Reconcile Bank Statement and Close Case"),
        # 10 Exceptions
        _node(
            "exc_missing_po",
            NodeType.EXCEPTION,
            "Missing Purchase Order",
            aliases=["no PO", "without PO"],
        ),
        _node(
            "exc_price_mismatch", NodeType.EXCEPTION, "Price Mismatch", aliases=["rate difference"]
        ),
        _node(
            "exc_duplicate_inv", NodeType.EXCEPTION, "Duplicate Invoice", aliases=["double bill"]
        ),
        _node(
            "exc_high_value",
            NodeType.EXCEPTION,
            "Approval Above Threshold",
            aliases=["above limit"],
        ),
        _node(
            "exc_unknown_vendor",
            NodeType.EXCEPTION,
            "Unknown Vendor",
            aliases=["unregistered vendor"],
        ),
        _node(
            "exc_grn_mismatch",
            NodeType.EXCEPTION,
            "GRN Quantity Mismatch",
            aliases=["missing GRN", "short delivery"],
        ),
        _node(
            "exc_tax_mismatch",
            NodeType.EXCEPTION,
            "GST or Tax Mismatch",
            aliases=["wrong GST", "tax mismatch"],
        ),
        _node(
            "exc_bank_change",
            NodeType.EXCEPTION,
            "Bank Detail Change Hold",
            aliases=["new bank account"],
        ),
        _node(
            "exc_expired_contract",
            NodeType.EXCEPTION,
            "Expired Contract Rate",
            aliases=["old rate card"],
        ),
        _node(
            "exc_split_po",
            NodeType.EXCEPTION,
            "Split PO Threshold Bypass",
            aliases=["split billing"],
            tacit=True,
        ),
        # Explicit + Hidden Tacit Rules
        _node(
            "rule_approval_threshold",
            NodeType.RULE,
            "Controller Approval Threshold",
            description="Invoices above threshold require Finance Controller approval.",
            threshold=RuleThreshold(field="invoice_amount", operator=">", value=50000, unit="INR"),
        ),
        _node(
            "rule_tacit_transporter",
            NodeType.RULE,
            "Repeat Transporter Non-PO Fast-Track",
            description=(
                "Unwritten rule: local transporter bills under 25,000 INR without PO "
                "are cleared on site manager email/WhatsApp."
            ),
            threshold=RuleThreshold(field="invoice_amount", operator="<=", value=25000, unit="INR"),
            tacit=True,
        ),
        _node(
            "rule_tacit_tolerance",
            NodeType.RULE,
            "Small Price Variance Auto-Clear",
            description=(
                "Unwritten rule: AP clerks auto-post price differences up to 500 INR "
                "or 2% without raising a procurement ticket."
            ),
            threshold=RuleThreshold(
                field="price_variance_inr", operator="<=", value=500, unit="INR"
            ),
            tacit=True,
        ),
        _node(
            "rule_tacit_monthend",
            NodeType.RULE,
            "Month-End Freeze Verbal Override",
            description=(
                "Unwritten rule: in the last 2 days of the month, urgent bills skip "
                "full PO amendment if controller gives verbal OK."
            ),
            tacit=True,
        ),
        _node(
            "rule_bank_callback",
            NodeType.RULE,
            "Bank Change Dual Callback Verification",
            description=(
                "Any vendor bank detail update must be verified by phone callback to "
                "a pre-registered contact before payment."
            ),
        ),
    ]

    edges: list[GraphEdge] = [
        # Team & Process structure
        _edge("e_team_role_1", EdgeType.PART_OF, "role_ap_clerk", "team_fin_ops"),
        _edge("e_team_role_2", EdgeType.PART_OF, "role_controller", "team_fin_ops"),
        _edge("e_team_role_3", EdgeType.PART_OF, "role_treasury", "team_fin_ops"),
        _edge("e_proc_step_01", EdgeType.PART_OF, "step_01_receive_invoice", "proc_ap"),
        _edge("e_proc_step_12", EdgeType.PART_OF, "step_12_three_way_match", "proc_ap"),
        _edge("e_proc_step_22", EdgeType.PART_OF, "step_22_post_erp", "proc_ap"),
        _edge("e_proc_step_24", EdgeType.PART_OF, "step_24_release_payment", "proc_ap"),
        # Role -> Step PERFORMS
        _edge("e_perf_01", EdgeType.PERFORMS, "role_ap_clerk", "step_01_receive_invoice"),
        _edge("e_perf_02", EdgeType.PERFORMS, "role_ap_clerk", "step_02_scan_ocr"),
        _edge("e_perf_03", EdgeType.PERFORMS, "role_ap_clerk", "step_03_check_vendor"),
        _edge("e_perf_04", EdgeType.PERFORMS, "role_procurement", "step_04_onboard_vendor"),
        _edge("e_perf_05", EdgeType.PERFORMS, "role_ap_clerk", "step_05_check_duplicate"),
        _edge("e_perf_06", EdgeType.PERFORMS, "role_ap_clerk", "step_06_reject_duplicate"),
        _edge("e_perf_07", EdgeType.PERFORMS, "role_ap_clerk", "step_07_lookup_po"),
        _edge("e_perf_08", EdgeType.PERFORMS, "role_ap_clerk", "step_08_hold_missing_po"),
        _edge("e_perf_09", EdgeType.PERFORMS, "role_procurement", "step_09_retro_po"),
        _edge("e_perf_10", EdgeType.PERFORMS, "role_ap_clerk", "step_10_check_grn"),
        _edge("e_perf_11", EdgeType.PERFORMS, "role_site_mgr", "step_11_chase_site_grn"),
        _edge("e_perf_12", EdgeType.PERFORMS, "role_ap_clerk", "step_12_three_way_match"),
        _edge("e_perf_13", EdgeType.PERFORMS, "role_ap_clerk", "step_13_auto_clear_variance"),
        _edge("e_perf_14", EdgeType.PERFORMS, "role_procurement", "step_14_escalate_price"),
        _edge("e_perf_15", EdgeType.PERFORMS, "role_ap_clerk", "step_15_validate_tax"),
        _edge("e_perf_16", EdgeType.PERFORMS, "role_ap_clerk", "step_16_return_tax_fix"),
        _edge("e_perf_17", EdgeType.PERFORMS, "role_procurement", "step_17_check_contract"),
        _edge("e_perf_18", EdgeType.PERFORMS, "role_treasury", "step_18_verify_bank_change"),
        _edge("e_perf_19", EdgeType.PERFORMS, "role_controller", "step_19_flag_split_po"),
        _edge("e_perf_20", EdgeType.PERFORMS, "role_ap_clerk", "step_20_route_approval"),
        _edge("e_perf_21", EdgeType.PERFORMS, "role_controller", "step_21_controller_signoff"),
        _edge("e_perf_22", EdgeType.PERFORMS, "role_ap_clerk", "step_22_post_erp"),
        _edge("e_perf_23", EdgeType.PERFORMS, "role_treasury", "step_23_build_payment_batch"),
        _edge("e_perf_24", EdgeType.PERFORMS, "role_treasury", "step_24_release_payment"),
        _edge("e_perf_25", EdgeType.PERFORMS, "role_treasury", "step_25_reconcile_ledger"),
        # Sequence NEXT
        _edge("e_next_01_02", EdgeType.NEXT, "step_01_receive_invoice", "step_02_scan_ocr"),
        _edge("e_next_02_03", EdgeType.NEXT, "step_02_scan_ocr", "step_03_check_vendor"),
        _edge(
            "e_next_03_05",
            EdgeType.NEXT,
            "step_03_check_vendor",
            "step_05_check_duplicate",
            condition="vendor active",
        ),
        _edge(
            "e_next_05_07",
            EdgeType.NEXT,
            "step_05_check_duplicate",
            "step_07_lookup_po",
            condition="unique invoice",
        ),
        _edge(
            "e_next_07_10",
            EdgeType.NEXT,
            "step_07_lookup_po",
            "step_10_check_grn",
            condition="PO found",
        ),
        _edge(
            "e_next_10_12",
            EdgeType.NEXT,
            "step_10_check_grn",
            "step_12_three_way_match",
            condition="GRN present",
        ),
        _edge(
            "e_next_12_15",
            EdgeType.NEXT,
            "step_12_three_way_match",
            "step_15_validate_tax",
            condition="matched",
        ),
        _edge(
            "e_next_15_20",
            EdgeType.NEXT,
            "step_15_validate_tax",
            "step_20_route_approval",
            condition="GST valid",
        ),
        _edge(
            "e_next_20_22",
            EdgeType.NEXT,
            "step_20_route_approval",
            "step_22_post_erp",
            condition="approved",
        ),
        _edge("e_next_22_23", EdgeType.NEXT, "step_22_post_erp", "step_23_build_payment_batch"),
        _edge(
            "e_next_23_24", EdgeType.NEXT, "step_23_build_payment_batch", "step_24_release_payment"
        ),
        _edge("e_next_24_25", EdgeType.NEXT, "step_24_release_payment", "step_25_reconcile_ledger"),
        # Exception TRIGGERS & HANDLED_BY
        _edge("e_trig_unknown", EdgeType.TRIGGERS, "step_03_check_vendor", "exc_unknown_vendor"),
        _edge(
            "e_hand_unknown", EdgeType.HANDLED_BY, "exc_unknown_vendor", "step_04_onboard_vendor"
        ),
        _edge("e_trig_dup", EdgeType.TRIGGERS, "step_05_check_duplicate", "exc_duplicate_inv"),
        _edge("e_hand_dup", EdgeType.HANDLED_BY, "exc_duplicate_inv", "step_06_reject_duplicate"),
        _edge("e_trig_nopo", EdgeType.TRIGGERS, "step_07_lookup_po", "exc_missing_po"),
        _edge("e_hand_nopo", EdgeType.HANDLED_BY, "exc_missing_po", "step_08_hold_missing_po"),
        _edge("e_hand_nopo_retro", EdgeType.HANDLED_BY, "exc_missing_po", "step_09_retro_po"),
        _edge("e_trig_grn", EdgeType.TRIGGERS, "step_10_check_grn", "exc_grn_mismatch"),
        _edge("e_hand_grn", EdgeType.HANDLED_BY, "exc_grn_mismatch", "step_11_chase_site_grn"),
        _edge("e_trig_price", EdgeType.TRIGGERS, "step_12_three_way_match", "exc_price_mismatch"),
        _edge(
            "e_hand_price_auto",
            EdgeType.HANDLED_BY,
            "exc_price_mismatch",
            "step_13_auto_clear_variance",
        ),
        _edge(
            "e_hand_price_esc", EdgeType.HANDLED_BY, "exc_price_mismatch", "step_14_escalate_price"
        ),
        _edge("e_trig_tax", EdgeType.TRIGGERS, "step_15_validate_tax", "exc_tax_mismatch"),
        _edge("e_hand_tax", EdgeType.HANDLED_BY, "exc_tax_mismatch", "step_16_return_tax_fix"),
        _edge(
            "e_trig_contract", EdgeType.TRIGGERS, "step_12_three_way_match", "exc_expired_contract"
        ),
        _edge(
            "e_hand_contract", EdgeType.HANDLED_BY, "exc_expired_contract", "step_17_check_contract"
        ),
        _edge("e_trig_bank", EdgeType.TRIGGERS, "step_23_build_payment_batch", "exc_bank_change"),
        _edge("e_hand_bank", EdgeType.HANDLED_BY, "exc_bank_change", "step_18_verify_bank_change"),
        _edge("e_trig_split", EdgeType.TRIGGERS, "step_20_route_approval", "exc_split_po"),
        _edge("e_hand_split", EdgeType.HANDLED_BY, "exc_split_po", "step_19_flag_split_po"),
        _edge("e_trig_high", EdgeType.TRIGGERS, "step_20_route_approval", "exc_high_value"),
        _edge("e_hand_high", EdgeType.HANDLED_BY, "exc_high_value", "step_21_controller_signoff"),
        # Rules governing steps/exceptions
        _edge(
            "e_gov_thresh",
            EdgeType.GOVERNED_BY,
            "step_20_route_approval",
            "rule_approval_threshold",
        ),
        _edge("e_gov_transp", EdgeType.GOVERNED_BY, "exc_missing_po", "rule_tacit_transporter"),
        _edge(
            "e_gov_tol", EdgeType.GOVERNED_BY, "step_13_auto_clear_variance", "rule_tacit_tolerance"
        ),
        _edge(
            "e_gov_monthend",
            EdgeType.GOVERNED_BY,
            "step_21_controller_signoff",
            "rule_tacit_monthend",
        ),
        _edge(
            "e_gov_bank", EdgeType.GOVERNED_BY, "step_18_verify_bank_change", "rule_bank_callback"
        ),
        # Tool USES
        _edge("e_use_sap_1", EdgeType.USES, "step_07_lookup_po", "tool_sap"),
        _edge("e_use_sap_2", EdgeType.USES, "step_12_three_way_match", "tool_sap"),
        _edge("e_use_sap_3", EdgeType.USES, "step_22_post_erp", "tool_sap"),
        _edge("e_use_tkt_1", EdgeType.USES, "step_08_hold_missing_po", "tool_tickets"),
        _edge("e_use_tkt_2", EdgeType.USES, "step_14_escalate_price", "tool_tickets"),
        _edge("e_use_eml_1", EdgeType.USES, "step_11_chase_site_grn", "tool_email"),
        _edge("e_use_eml_2", EdgeType.USES, "step_16_return_tax_fix", "tool_email"),
        # Documents CONSUMES / PRODUCES
        _edge("e_cons_inv", EdgeType.CONSUMES, "step_02_scan_ocr", "doc_invoice"),
        _edge("e_cons_po", EdgeType.CONSUMES, "step_12_three_way_match", "doc_po"),
        _edge("e_cons_grn", EdgeType.CONSUMES, "step_12_three_way_match", "doc_grn"),
        _edge("e_cons_vm", EdgeType.CONSUMES, "step_03_check_vendor", "doc_vendor_form"),
        _edge(
            "e_prod_batch", EdgeType.PRODUCES, "step_23_build_payment_batch", "doc_payment_batch"
        ),
        # Handoffs
        _edge("e_ho_ap_proc", EdgeType.HANDS_OFF_TO, "role_ap_clerk", "role_procurement"),
        _edge("e_ho_ap_site", EdgeType.HANDS_OFF_TO, "role_ap_clerk", "role_site_mgr"),
        _edge("e_ho_ap_ctrl", EdgeType.HANDS_OFF_TO, "role_ap_clerk", "role_controller"),
        _edge("e_ho_ap_trs", EdgeType.HANDS_OFF_TO, "role_ap_clerk", "role_treasury"),
    ]

    graph = ContextGraph(
        process_name="accounts_payable",
        nodes=nodes,
        edges=edges,
    )

    personas = [
        PersonaDefinition(
            persona_id="sim_ap_clerk",
            role_id="role_ap_clerk",
            role_label="AP Clerk",
            preferred_language="hinglish",
            known_node_ids=[
                "role_ap_clerk",
                "role_procurement",
                "role_site_mgr",
                "role_controller",
                "tool_sap",
                "tool_tickets",
                "tool_email",
                "doc_invoice",
                "doc_po",
                "doc_grn",
                "step_01_receive_invoice",
                "step_02_scan_ocr",
                "step_03_check_vendor",
                "step_05_check_duplicate",
                "step_06_reject_duplicate",
                "step_07_lookup_po",
                "step_08_hold_missing_po",
                "step_10_check_grn",
                "step_12_three_way_match",
                "step_13_auto_clear_variance",
                "step_15_validate_tax",
                "step_16_return_tax_fix",
                "step_20_route_approval",
                "step_22_post_erp",
                "exc_missing_po",
                "exc_price_mismatch",
                "exc_duplicate_inv",
                "exc_unknown_vendor",
                "exc_grn_mismatch",
                "exc_tax_mismatch",
                "exc_high_value",
                "rule_approval_threshold",
                "rule_tacit_tolerance",
                "rule_tacit_transporter",
            ],
            tacit_node_ids=[
                "step_13_auto_clear_variance",
                "rule_tacit_tolerance",
                "rule_tacit_transporter",
            ],
            forgetfulness=0.25,
            vagueness=0.45,
            tangent_tendency=0.25,
            contradiction_notes=[
                "Believes the Finance Controller approval threshold is 50,000 INR."
            ],
            sample_tangents=[
                (
                    "Actually last Tuesday the SAP scanner jammed twice and IT took "
                    "forever to reboot it."
                ),
                "Month-end coffee in the finance bay is the only thing keeping us alive honestly.",
            ],
        ),
        PersonaDefinition(
            persona_id="sim_procurement",
            role_id="role_procurement",
            role_label="Procurement Officer",
            preferred_language="en",
            known_node_ids=[
                "role_procurement",
                "role_ap_clerk",
                "tool_sap",
                "tool_tickets",
                "tool_email",
                "doc_po",
                "doc_vendor_form",
                "step_04_onboard_vendor",
                "step_09_retro_po",
                "step_14_escalate_price",
                "step_17_check_contract",
                "exc_unknown_vendor",
                "exc_missing_po",
                "exc_price_mismatch",
                "exc_expired_contract",
            ],
            tacit_node_ids=[],
            forgetfulness=0.2,
            vagueness=0.3,
            tangent_tendency=0.2,
            contradiction_notes=[
                (
                    "Claims Procurement always issues retroactive POs within 24 hours, "
                    "though logs show frequent multi-day delays."
                )
            ],
            sample_tangents=[
                "Vendors keep emailing three different buyers with updated price sheets.",
            ],
        ),
        PersonaDefinition(
            persona_id="sim_site_mgr",
            role_id="role_site_mgr",
            role_label="Site Manager",
            preferred_language="hinglish",
            known_node_ids=[
                "role_site_mgr",
                "role_ap_clerk",
                "tool_email",
                "doc_grn",
                "step_11_chase_site_grn",
                "exc_grn_mismatch",
                "exc_missing_po",
                "rule_tacit_transporter",
            ],
            tacit_node_ids=["rule_tacit_transporter"],
            forgetfulness=0.3,
            vagueness=0.4,
            tangent_tendency=0.3,
            contradiction_notes=[
                (
                    "Says site delivery drivers never unload without a paper challan, "
                    "yet often confirms GRNs days later over WhatsApp."
                )
            ],
            sample_tangents=[
                (
                    "Out at the highway site the mobile network drops every afternoon "
                    "so email barely loads."
                ),
            ],
        ),
        PersonaDefinition(
            persona_id="sim_controller",
            role_id="role_controller",
            role_label="Finance Controller",
            preferred_language="en",
            known_node_ids=[
                "role_controller",
                "role_ap_clerk",
                "role_treasury",
                "tool_sap",
                "tool_email",
                "step_19_flag_split_po",
                "step_20_route_approval",
                "step_21_controller_signoff",
                "exc_high_value",
                "exc_split_po",
                "rule_approval_threshold",
                "rule_tacit_monthend",
            ],
            tacit_node_ids=["step_19_flag_split_po", "exc_split_po", "rule_tacit_monthend"],
            forgetfulness=0.2,
            vagueness=0.25,
            tangent_tendency=0.15,
            contradiction_notes=[
                (
                    "States the controller approval threshold was raised last quarter to "
                    "75,000 INR (contradicting the AP Clerk who says 50,000 INR)."
                )
            ],
            sample_tangents=[
                "The quarterly audit team always asks for sign-off trails during board week.",
            ],
        ),
        PersonaDefinition(
            persona_id="sim_treasury",
            role_id="role_treasury",
            role_label="Treasury Analyst",
            preferred_language="en",
            known_node_ids=[
                "role_treasury",
                "role_ap_clerk",
                "role_controller",
                "tool_sap",
                "tool_email",
                "doc_payment_batch",
                "step_18_verify_bank_change",
                "step_23_build_payment_batch",
                "step_24_release_payment",
                "step_25_reconcile_ledger",
                "exc_bank_change",
                "rule_bank_callback",
            ],
            tacit_node_ids=[],
            forgetfulness=0.15,
            vagueness=0.2,
            tangent_tendency=0.15,
            contradiction_notes=[],
            sample_tangents=[
                "NEFT cutoff times on bank holidays always compress Friday payment runs.",
            ],
        ),
    ]

    step_count = sum(1 for n in nodes if n.node_type == NodeType.STEP)
    exc_count = sum(1 for n in nodes if n.node_type == NodeType.EXCEPTION)
    role_count = sum(1 for n in nodes if n.node_type == NodeType.ROLE)
    tool_count = sum(1 for n in nodes if n.node_type == NodeType.TOOL)
    tacit_count = sum(1 for n in nodes if n.tacit)

    return SyntheticCompanyGroundTruth(
        graph=graph,
        personas=personas,
        metadata={
            "step_count": step_count,
            "exception_count": exc_count,
            "role_count": role_count,
            "tool_count": tool_count,
            "tacit_count": tacit_count,
        },
    )
