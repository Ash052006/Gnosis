"""Synthetic ERP and ticketing event-log generator derived from ground truth."""

from __future__ import annotations

import random
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field

from gnosis.evals.ground_truth import SYNTHETIC_LABEL, SyntheticCompanyGroundTruth


class SyntheticEvent(BaseModel):
    """One synthetic ticket or ERP lifecycle event."""

    case_id: str
    activity: str
    timestamp: str
    actor_role: str
    tool: str
    attributes: dict[str, Any] = Field(default_factory=dict)


class SyntheticEventLog(BaseModel):
    """Collection of synthetic process events clearly labelled SYNTHETIC."""

    dataset_version: str = "synthetic-ap-events-v1"
    synthetic: bool = True
    label: str = SYNTHETIC_LABEL
    seed: int
    process_name: str
    num_cases: int
    events: list[SyntheticEvent]


def generate_synthetic_event_log(
    gt: SyntheticCompanyGroundTruth,
    *,
    num_cases: int = 60,
    seed: int = 42,
) -> SyntheticEventLog:
    """Generate seeded synthetic ERP/ticket events with rework loops, delays, and exceptions."""
    rng = random.Random(seed)  # noqa: S311
    base_start = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
    events: list[SyntheticEvent] = []

    exception_paths: list[tuple[str, str, str, str]] = [
        ("exc_missing_po", "Put Missing-PO Invoice on Hold", "AP Clerk", "Ticketing Portal"),
        (
            "exc_grn_mismatch",
            "Chase Site Manager for GRN Confirmation",
            "Site Manager",
            "Email and Messaging",
        ),
        (
            "exc_price_mismatch",
            "Open Price Mismatch Ticket with Procurement",
            "Procurement Officer",
            "Ticketing Portal",
        ),
        ("exc_duplicate_inv", "Reject and Log Duplicate Invoice", "AP Clerk", "SAP ERP"),
        (
            "exc_unknown_vendor",
            "Collect Vendor KYC and Onboard",
            "Procurement Officer",
            "Ticketing Portal",
        ),
        (
            "exc_tax_mismatch",
            "Request Corrected Tax Invoice from Vendor",
            "AP Clerk",
            "Email and Messaging",
        ),
        (
            "exc_expired_contract",
            "Check Rate Card and Contract Expiry",
            "Procurement Officer",
            "SAP ERP",
        ),
        (
            "exc_bank_change",
            "Verify Bank Account Change via Callback",
            "Treasury Analyst",
            "Email and Messaging",
        ),
        (
            "exc_split_po",
            "Flag Split Invoices for Threshold Audit",
            "Finance Controller",
            "SAP ERP",
        ),
        ("exc_high_value", "Approve High-Value Invoice", "Finance Controller", "SAP ERP"),
    ]

    for case_idx in range(1, num_cases + 1):
        case_id = f"SYNTH-INV-{case_idx:04d}"
        ts = base_start + timedelta(hours=rng.randint(0, 720))
        amount = rng.choice([12000, 22000, 48000, 52000, 85000, 140000])
        vendor_id = f"SYNTH-VND-{rng.randint(1, 15):03d}"

        def add_event(
            activity: str,
            role: str,
            tool: str,
            delay_hours: float,
            extra: dict[str, Any] | None = None,
            *,
            _case_id: str = case_id,
            _vendor_id: str = vendor_id,
            _amount: int = amount,
        ) -> datetime:
            nonlocal ts
            ts = ts + timedelta(hours=delay_hours)
            events.append(
                SyntheticEvent(
                    case_id=_case_id,
                    activity=activity,
                    timestamp=ts.isoformat(),
                    actor_role=role,
                    tool=tool,
                    attributes={
                        "vendor_pseudonym": _vendor_id,
                        "invoice_amount_inr": _amount,
                        **(extra or {}),
                    },
                )
            )
            return ts

        add_event("Receive Vendor Invoice", "AP Clerk", "Email and Messaging", 0.0)
        add_event("Scan and Index Invoice", "AP Clerk", "SAP ERP", rng.uniform(0.2, 2.0))
        add_event("Verify Vendor Active in Master", "AP Clerk", "SAP ERP", rng.uniform(0.1, 1.0))

        # Inject deterministic + seeded exception paths and rework loops
        chosen_exc: tuple[str, str, str, str] | None = None
        if case_idx <= len(exception_paths):
            # Guarantee every planted exception appears at least once in the log.
            chosen_exc = exception_paths[case_idx - 1]
        elif rng.random() < 0.45:
            chosen_exc = rng.choice(exception_paths)

        if chosen_exc is not None:
            exc_id, exc_step, exc_role, exc_tool = chosen_exc
            if exc_id == "exc_duplicate_inv":
                add_event("Check for Duplicate Invoice Number", "AP Clerk", "SAP ERP", 0.5)
                add_event(
                    exc_step, exc_role, exc_tool, 1.0, {"exception_id": exc_id, "terminal": True}
                )
                continue

            if exc_id in {"exc_missing_po", "exc_grn_mismatch"}:
                loops = rng.randint(1, 3)
                for loop_i in range(loops):
                    add_event(
                        exc_step,
                        exc_role,
                        exc_tool,
                        rng.uniform(12.0, 48.0),
                        {"exception_id": exc_id, "rework_iteration": loop_i + 1},
                    )
                    add_event(
                        "Perform Three-Way Match",
                        "AP Clerk",
                        "SAP ERP",
                        rng.uniform(2.0, 8.0),
                    )
            else:
                add_event(
                    exc_step,
                    exc_role,
                    exc_tool,
                    rng.uniform(4.0, 36.0),
                    {"exception_id": exc_id},
                )

        add_event("Perform Three-Way Match", "AP Clerk", "SAP ERP", rng.uniform(0.5, 3.0))
        add_event("Validate GST and Tax Codes", "AP Clerk", "SAP ERP", rng.uniform(0.2, 1.5))
        add_event("Route Invoice for Amount Approval", "AP Clerk", "SAP ERP", rng.uniform(0.5, 4.0))
        if amount > 50000:
            add_event(
                "Approve High-Value Invoice",
                "Finance Controller",
                "SAP ERP",
                rng.uniform(8.0, 48.0),
            )
        add_event(
            "Post Approved Liability in SAP ERP", "AP Clerk", "SAP ERP", rng.uniform(0.5, 3.0)
        )
        add_event(
            "Prepare Weekly Payment Batch", "Treasury Analyst", "SAP ERP", rng.uniform(4.0, 24.0)
        )
        add_event(
            "Execute Bank Transfer Release", "Treasury Analyst", "SAP ERP", rng.uniform(1.0, 6.0)
        )
        add_event(
            "Reconcile Bank Statement and Close Case",
            "Treasury Analyst",
            "SAP ERP",
            rng.uniform(2.0, 12.0),
        )

    _ = uuid.uuid4
    return SyntheticEventLog(
        seed=seed,
        process_name=gt.process_name,
        num_cases=num_cases,
        events=events,
    )
