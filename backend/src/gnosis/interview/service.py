"""Service layer for interview creation, consent gating, and transcript/evidence storage."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from gnosis.evidence.repository import append_turn_evidence
from gnosis.interview.dialogue import DialogueState
from gnosis.interview.models import (
    ConsentRecord,
    Interview,
    Interviewee,
    InterviewStatus,
    Turn,
)
from gnosis.tenancy.models import utcnow

CONSENT_VERSION = "v1.0"
CONSENT_NOTICE_TEXT = (
    "Gnosis records a text transcript of this interview to map how work processes run. "
    "Raw microphone audio is NOT stored by default. Your name is replaced with a pseudonym, "
    "and aggregate patterns are suppressed unless at least 5 people share them. "
    "Only you and authorized process owners/auditors can review your transcript. "
    "Default retention is 90 days. You may skip any question, pause, or stop at any time."
)


class ConsentRequiredError(PermissionError):
    """Raised when an interview action is attempted without recorded consent."""


class InterviewNotFoundError(LookupError):
    """Raised when an interview is not visible for the current tenant."""


async def get_or_create_interviewee(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    pseudonym: str,
    role_label: str,
) -> Interviewee:
    """Fetch existing pseudonymous interviewee or create one."""
    existing = (
        await session.execute(
            select(Interviewee).where(
                Interviewee.tenant_id == tenant_id,
                Interviewee.pseudonym == pseudonym,
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    interviewee = Interviewee(
        id=uuid.uuid4(),
        tenant_id=tenant_id,
        pseudonym=pseudonym,
        role_label=role_label,
    )
    session.add(interviewee)
    await session.flush()
    return interviewee


async def create_interview(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    pseudonym: str,
    role_label: str,
    process_name: str = "accounts_payable",
    language: str = "en",
) -> Interview:
    """Create a new interview awaiting explicit consent."""
    interviewee = await get_or_create_interviewee(
        session,
        tenant_id=tenant_id,
        pseudonym=pseudonym,
        role_label=role_label,
    )
    initial_state = DialogueState(process_name=process_name, language=language)
    interview = Interview(
        id=uuid.uuid4(),
        tenant_id=tenant_id,
        interviewee_id=interviewee.id,
        process_name=process_name,
        status=InterviewStatus.AWAITING_CONSENT.value,
        dialogue_state_json=initial_state.model_dump(),
    )
    session.add(interview)
    await session.flush()
    return interview


async def record_consent(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    interview_id: uuid.UUID,
    accepted: bool,
    retention_days: int = 90,
    allow_audio_storage: bool = False,
) -> ConsentRecord:
    """Record explicit interviewee consent prior to starting the interview."""
    interview = (
        await session.execute(select(Interview).where(Interview.id == interview_id))
    ).scalar_one_or_none()
    if interview is None:
        msg = f"Interview {interview_id} not found"
        raise InterviewNotFoundError(msg)

    existing = (
        await session.execute(
            select(ConsentRecord).where(ConsentRecord.interview_id == interview_id)
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    record = ConsentRecord(
        id=uuid.uuid4(),
        tenant_id=tenant_id,
        interviewee_id=interview.interviewee_id,
        interview_id=interview.id,
        consent_version=CONSENT_VERSION,
        notice_text=CONSENT_NOTICE_TEXT,
        accepted=accepted,
        retention_days=retention_days,
        allow_audio_storage=allow_audio_storage,
        consented_at=utcnow(),
    )
    session.add(record)
    if accepted:
        interview.status = InterviewStatus.READY.value
    else:
        interview.status = InterviewStatus.STOPPED.value
        interview.ended_at = utcnow()
    await session.flush()
    return record


async def require_consent(session: AsyncSession, *, interview_id: uuid.UUID) -> ConsentRecord:
    """Verify accepted consent exists before asking the first question."""
    record = (
        await session.execute(
            select(ConsentRecord).where(ConsentRecord.interview_id == interview_id)
        )
    ).scalar_one_or_none()
    if record is None or not record.accepted:
        msg = f"Explicit accepted consent is required before starting interview {interview_id}"
        raise ConsentRequiredError(msg)
    return record


async def next_turn_index(session: AsyncSession, *, interview_id: uuid.UUID) -> int:
    """Return the next monotonic turn index for an interview."""
    current_max = (
        await session.execute(
            select(func.max(Turn.turn_index)).where(Turn.interview_id == interview_id)
        )
    ).scalar_one()
    return 0 if current_max is None else int(current_max) + 1


async def save_turn(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    interview_id: uuid.UUID,
    speaker: str,
    text: str,
    language: str,
    asr_confidence: float | None = None,
    timings: dict[str, Any] | None = None,
    speaker_pseudonym: str = "interviewee",
    create_evidence: bool = False,
) -> Turn:
    """Persist a turn and optionally append an immutable evidence row."""
    idx = await next_turn_index(session, interview_id=interview_id)
    now = utcnow()
    turn = Turn(
        id=uuid.uuid4(),
        tenant_id=tenant_id,
        interview_id=interview_id,
        turn_index=idx,
        speaker=speaker,
        text=text,
        language=language,
        asr_confidence=asr_confidence,
        timings_json=timings or {},
        started_at=now,
        ended_at=now,
    )
    session.add(turn)
    await session.flush()

    if create_evidence and text.strip():
        await append_turn_evidence(
            session,
            tenant_id=tenant_id,
            interview_id=interview_id,
            turn=turn,
            speaker_pseudonym=speaker_pseudonym,
        )
    return turn


async def get_interview_bundle(
    session: AsyncSession,
    *,
    interview_id: uuid.UUID,
) -> tuple[Interview, Interviewee, ConsentRecord | None, list[Turn]]:
    """Fetch interview, interviewee, consent record, and ordered turns."""
    interview = (
        await session.execute(select(Interview).where(Interview.id == interview_id))
    ).scalar_one_or_none()
    if interview is None:
        msg = f"Interview {interview_id} not found"
        raise InterviewNotFoundError(msg)

    interviewee = (
        await session.execute(select(Interviewee).where(Interviewee.id == interview.interviewee_id))
    ).scalar_one()
    consent = (
        await session.execute(
            select(ConsentRecord).where(ConsentRecord.interview_id == interview_id)
        )
    ).scalar_one_or_none()
    turns = list(
        (
            await session.execute(
                select(Turn)
                .where(Turn.interview_id == interview_id)
                .order_by(Turn.turn_index.asc())
            )
        )
        .scalars()
        .all()
    )
    return interview, interviewee, consent, turns
