"""Append-only repository for immutable interview evidence."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from gnosis.evidence.models import Evidence
from gnosis.interview.models import Turn


async def append_turn_evidence(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    interview_id: uuid.UUID,
    turn: Turn,
    speaker_pseudonym: str,
    metadata: dict[str, Any] | None = None,
) -> Evidence:
    """Append an immutable evidence row for a single interviewee turn."""
    row = Evidence(
        id=uuid.uuid4(),
        tenant_id=tenant_id,
        interview_id=interview_id,
        turn_id=turn.id,
        source_type="interview_turn",
        quote_text=turn.text,
        speaker_pseudonym=speaker_pseudonym,
        language=turn.language,
        asr_confidence=turn.asr_confidence,
        metadata_json=metadata or {},
    )
    session.add(row)
    await session.flush()
    return row
