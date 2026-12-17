"""REST endpoints for tenant setup, interview creation, consent, and text turns."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gnosis.evidence.models import Evidence
from gnosis.interview.dialogue import DialogueManager, DialogueState
from gnosis.interview.models import Interview, InterviewStatus
from gnosis.interview.service import (
    CONSENT_NOTICE_TEXT,
    CONSENT_VERSION,
    ConsentRequiredError,
    InterviewNotFoundError,
    create_interview,
    get_interview_bundle,
    record_consent,
    require_consent,
    save_turn,
)
from gnosis.tenancy.db import get_tenant_session, parse_tenant_header
from gnosis.tenancy.models import Tenant, utcnow

router = APIRouter(prefix="/api/v1", tags=["interviews"])


class CreateTenantRequest(BaseModel):
    """Request to create or fetch a tenant (dev/Phase 1 bootstrap)."""

    slug: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9-]+$")
    name: str = Field(min_length=1, max_length=200)


class TenantResponse(BaseModel):
    """Tenant summary."""

    id: uuid.UUID
    slug: str
    name: str


class CreateInterviewRequest(BaseModel):
    """Request to create a new pseudonymous interview session."""

    pseudonym: str = Field(min_length=2, max_length=128)
    role_label: str = Field(min_length=2, max_length=128)
    process_name: str = Field(default="accounts_payable", min_length=1, max_length=200)
    language: str = Field(default="en", min_length=2, max_length=32)


class CreateInterviewResponse(BaseModel):
    """Response with interview ID and plain-language consent notice."""

    interview_id: uuid.UUID
    status: str
    consent_version: str
    consent_notice: str


class RecordConsentRequest(BaseModel):
    """Explicit interviewee consent payload."""

    accepted: bool
    retention_days: int = Field(default=90, ge=1, le=3650)
    allow_audio_storage: bool = False


class RecordConsentResponse(BaseModel):
    """Persisted consent confirmation."""

    interview_id: uuid.UUID
    status: str
    accepted: bool
    consent_version: str
    allow_audio_storage: bool
    consented_at: datetime


class TextTurnRequest(BaseModel):
    """Text-channel turn input for channel-independent dialogue."""

    action: Literal["start", "answer", "skip", "stop"] = "answer"
    text: str | None = None
    language: str | None = None


class TextTurnResponse(BaseModel):
    """Dialogue response for a text turn."""

    agent_text: str
    topic: str
    language: str
    ended: bool
    llm_first_token_ms: float


class TurnSummary(BaseModel):
    """Serialized interview turn."""

    id: uuid.UUID
    turn_index: int
    speaker: str
    text: str
    language: str
    asr_confidence: float | None
    timings_json: dict[str, object]
    created_at: datetime


class InterviewDetailResponse(BaseModel):
    """Full interview details, consent status, turns, and evidence count."""

    id: uuid.UUID
    pseudonym: str
    role_label: str
    process_name: str
    status: str
    consent_accepted: bool
    consent_version: str | None
    evidence_count: int
    total_cost_usd: float
    turns: list[TurnSummary]


@router.post("/tenants", response_model=TenantResponse, status_code=status.HTTP_201_CREATED)
async def create_or_get_tenant(
    body: CreateTenantRequest,
    request: Request,
) -> TenantResponse:
    """Create a tenant by slug or return the existing tenant (dev helper)."""
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with session_factory() as session, session.begin():
        existing = (
            await session.execute(select(Tenant).where(Tenant.slug == body.slug))
        ).scalar_one_or_none()
        if existing is not None:
            return TenantResponse(id=existing.id, slug=existing.slug, name=existing.name)

        tenant = Tenant(id=uuid.uuid4(), slug=body.slug, name=body.name)
        session.add(tenant)
        await session.flush()
        return TenantResponse(id=tenant.id, slug=tenant.slug, name=tenant.name)


@router.post(
    "/interviews",
    response_model=CreateInterviewResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_interview_endpoint(
    body: CreateInterviewRequest,
    tenant_id: Annotated[uuid.UUID, Depends(parse_tenant_header)],
    session: Annotated[AsyncSession, Depends(get_tenant_session)],
) -> CreateInterviewResponse:
    """Create a new interview awaiting consent."""
    interview = await create_interview(
        session,
        tenant_id=tenant_id,
        pseudonym=body.pseudonym,
        role_label=body.role_label,
        process_name=body.process_name,
        language=body.language,
    )
    return CreateInterviewResponse(
        interview_id=interview.id,
        status=interview.status,
        consent_version=CONSENT_VERSION,
        consent_notice=CONSENT_NOTICE_TEXT,
    )


@router.post(
    "/interviews/{interview_id}/consent",
    response_model=RecordConsentResponse,
)
async def record_consent_endpoint(
    interview_id: uuid.UUID,
    body: RecordConsentRequest,
    tenant_id: Annotated[uuid.UUID, Depends(parse_tenant_header)],
    session: Annotated[AsyncSession, Depends(get_tenant_session)],
) -> RecordConsentResponse:
    """Record explicit interviewee consent prior to starting."""
    try:
        consent = await record_consent(
            session,
            tenant_id=tenant_id,
            interview_id=interview_id,
            accepted=body.accepted,
            retention_days=body.retention_days,
            allow_audio_storage=body.allow_audio_storage,
        )
    except InterviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    interview = (
        await session.execute(select(Interview).where(Interview.id == interview_id))
    ).scalar_one()
    return RecordConsentResponse(
        interview_id=interview.id,
        status=interview.status,
        accepted=consent.accepted,
        consent_version=consent.consent_version,
        allow_audio_storage=consent.allow_audio_storage,
        consented_at=consent.consented_at,
    )


@router.post("/interviews/{interview_id}/turns", response_model=TextTurnResponse)
async def post_text_turn(
    interview_id: uuid.UUID,
    body: TextTurnRequest,
    request: Request,
    tenant_id: Annotated[uuid.UUID, Depends(parse_tenant_header)],
    session: Annotated[AsyncSession, Depends(get_tenant_session)],
) -> TextTurnResponse:
    """Advance an interview via text using the channel-independent DialogueManager."""
    try:
        await require_consent(session, interview_id=interview_id)
        interview, interviewee, _, _ = await get_interview_bundle(
            session, interview_id=interview_id
        )
    except ConsentRequiredError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CONSENT_REQUIRED",
        ) from exc
    except InterviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    if body.action == "answer" and (body.text is None or not body.text.strip()):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="text is required when action is 'answer'",
        )

    state = DialogueState.model_validate(interview.dialogue_state_json or {})
    dialogue: DialogueManager = request.app.state.dialogue_manager

    if body.action == "answer" and body.text is not None:
        await save_turn(
            session,
            tenant_id=tenant_id,
            interview_id=interview.id,
            speaker="interviewee",
            text=body.text.strip(),
            language=body.language or state.language,
            speaker_pseudonym=interviewee.pseudonym,
            create_evidence=True,
        )

    result = await dialogue.next_turn(
        body.text,
        state,
        tenant_id=tenant_id,
        action=body.action,
        detected_language=body.language,
    )
    await save_turn(
        session,
        tenant_id=tenant_id,
        interview_id=interview.id,
        speaker="agent",
        text=result.agent_text,
        language=result.language,
        timings={"llm_first_token_ms": result.llm_first_token_ms},
    )

    if interview.started_at is None:
        interview.started_at = utcnow()
    interview.dialogue_state_json = result.state.model_dump()
    if result.llm_usage is not None:
        interview.total_cost_usd += result.llm_usage.cost_usd
    if result.ended:
        interview.status = (
            InterviewStatus.STOPPED.value
            if body.action == "stop"
            else InterviewStatus.COMPLETED.value
        )
        interview.ended_at = utcnow()
    else:
        interview.status = InterviewStatus.IN_PROGRESS.value

    return TextTurnResponse(
        agent_text=result.agent_text,
        topic=result.topic,
        language=result.language,
        ended=result.ended,
        llm_first_token_ms=result.llm_first_token_ms,
    )


@router.get("/interviews/{interview_id}", response_model=InterviewDetailResponse)
async def get_interview_detail(
    interview_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_tenant_session)],
) -> InterviewDetailResponse:
    """Fetch interview transcript, consent state, and evidence count."""
    try:
        interview, interviewee, consent, turns = await get_interview_bundle(
            session, interview_id=interview_id
        )
    except InterviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    ev_count = int(
        (
            await session.execute(
                select(func.count(Evidence.id)).where(Evidence.interview_id == interview.id)
            )
        ).scalar_one()
    )
    return InterviewDetailResponse(
        id=interview.id,
        pseudonym=interviewee.pseudonym,
        role_label=interviewee.role_label,
        process_name=interview.process_name,
        status=interview.status,
        consent_accepted=bool(consent and consent.accepted),
        consent_version=consent.consent_version if consent else None,
        evidence_count=ev_count,
        total_cost_usd=interview.total_cost_usd,
        turns=[
            TurnSummary(
                id=t.id,
                turn_index=t.turn_index,
                speaker=t.speaker,
                text=t.text,
                language=t.language,
                asr_confidence=t.asr_confidence,
                timings_json=dict(t.timings_json or {}),
                created_at=t.created_at,
            )
            for t in turns
        ],
    )
