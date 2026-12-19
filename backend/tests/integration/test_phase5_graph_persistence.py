"""Integration tests for Phase 5 Postgres persistence, rebuild determinism, disputes, and RLS."""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator, Sequence

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine

from gnosis.api.app import create_app
from gnosis.core.config import Settings
from gnosis.evidence.models import Evidence
from gnosis.graph.models import (
    EvidenceClaim,
    GraphGapRecord,
    GraphNodeRecord,
    MicroInterviewRecord,
)
from gnosis.graph.projection import load_projected_context_graph
from gnosis.interview.dialogue import DialogueManager
from gnosis.interview.models import ConsentRecord, Interview, Interviewee, InterviewStatus, Turn
from gnosis.jobs.models import Job, OutboxEvent
from gnosis.tenancy.db import create_engine, create_session_factory
from gnosis.tenancy.models import Tenant
from gnosis.tenancy.rls import set_tenant_context
from gnosis.voice.base import ASRSegment, TranscriptionResult, TTSChunk
from gnosis.voice.registry import VoiceProviderBundle
from gnosis.voice.vad_silero import SileroVADProvider

pytestmark = pytest.mark.integration


def _test_settings() -> Settings:
    return Settings(
        env="test",
        database_url=os.getenv(
            "GNOSIS_TEST_DATABASE_URL",
            "postgresql+asyncpg://gnosis_app:"
            "gnosis_local_dev_app_pw@localhost:5433/gnosis",  # pragma: allowlist secret
        ),
        migration_database_url=os.getenv(
            "GNOSIS_TEST_MIGRATION_DATABASE_URL",
            "postgresql+asyncpg://gnosis_admin:"
            "gnosis_local_dev_admin_pw@localhost:5433/gnosis",  # pragma: allowlist secret
        ),
        redis_url=os.getenv("GNOSIS_TEST_REDIS_URL", "redis://localhost:6379/0"),
        voice_preload=False,
    )


class _NoopVoiceBundleASR:
    @property
    def provider_name(self) -> str:
        return "noop_asr"

    async def warmup(self) -> None:
        return None

    async def transcribe(
        self,
        audio_pcm: bytes,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
        hotwords: Sequence[str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> TranscriptionResult:
        _ = (audio_pcm, sample_rate, language, hotwords, timeout_seconds)
        return TranscriptionResult(text="", language="en", confidence=0.0, duration_ms=0.0)

    async def stream(
        self,
        audio_chunks: AsyncIterator[bytes],
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> AsyncIterator[ASRSegment]:
        _ = (audio_chunks, sample_rate, language)
        yield ASRSegment(text="", is_final=True, language="en", confidence=0.0)


class _NoopTTS:
    @property
    def provider_name(self) -> str:
        return "noop_tts"

    async def warmup(self) -> None:
        return None

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
        timeout_seconds: float = 20.0,
    ) -> tuple[bytes, int]:
        _ = (text, language, timeout_seconds)
        return b"", 24000

    async def stream(
        self,
        text: str,
        *,
        language: str = "en",
        timeout_seconds: float = 20.0,
    ) -> AsyncIterator[TTSChunk]:
        _ = (text, language, timeout_seconds)
        yield TTSChunk(audio_pcm=b"", sample_rate=24000, is_final=True)


async def _seed_two_conflicting_interviews(
    app_engine: AsyncEngine,
    tenant_id: uuid.UUID,
) -> tuple[uuid.UUID, uuid.UUID]:
    sf = create_session_factory(app_engine)
    iv1_id = uuid.uuid4()
    iv2_id = uuid.uuid4()
    async with sf() as session, session.begin():
        await set_tenant_context(session, tenant_id)
        ee1 = Interviewee(
            id=uuid.uuid4(), tenant_id=tenant_id, pseudonym="emp_one", role_label="AP Clerk"
        )
        ee2 = Interviewee(
            id=uuid.uuid4(), tenant_id=tenant_id, pseudonym="emp_two", role_label="AP Lead"
        )
        session.add_all([ee1, ee2])
        await session.flush()

        for iv_id, ee, quote in (
            (iv1_id, ee1, "Our approval permission limit is at 25k INR inside SAP."),
            (iv2_id, ee2, "Approval permission threshold is 50k INR in our ERP."),
        ):
            session.add(
                Interview(
                    id=iv_id,
                    tenant_id=tenant_id,
                    interviewee_id=ee.id,
                    process_name="accounts_payable",
                    status=InterviewStatus.COMPLETED.value,
                )
            )
            await session.flush()
            session.add(
                ConsentRecord(
                    id=uuid.uuid4(),
                    tenant_id=tenant_id,
                    interviewee_id=ee.id,
                    interview_id=iv_id,
                    consent_version="v1",
                    notice_text="consent",
                    accepted=True,
                )
            )
            t = Turn(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                interview_id=iv_id,
                turn_index=0,
                speaker="interviewee",
                text=quote,
                asr_confidence=0.95,
            )
            session.add(t)
            await session.flush()
            session.add(
                Evidence(
                    id=uuid.uuid4(),
                    tenant_id=tenant_id,
                    interview_id=iv_id,
                    turn_id=t.id,
                    source_type="interview_turn",
                    quote_text=quote,
                    speaker_pseudonym=ee.pseudonym,
                    asr_confidence=0.95,
                )
            )
    return iv1_id, iv2_id


async def test_phase5_dispute_schedules_micro_interview_rebuilds_identically_and_enforces_rls() -> (
    None
):
    settings = _test_settings()
    admin_engine = create_engine(settings, database_url=settings.migration_database_url)
    app_engine = create_engine(settings, database_url=settings.database_url)
    tenant_a = uuid.uuid4()
    tenant_b = uuid.uuid4()

    admin_sf = create_session_factory(admin_engine)
    async with admin_sf() as session, session.begin():
        session.add_all(
            [
                Tenant(id=tenant_a, slug=f"p5-a-{tenant_a.hex[:6]}", name="Phase5 Tenant A"),
                Tenant(id=tenant_b, slug=f"p5-b-{tenant_b.hex[:6]}", name="Phase5 Tenant B"),
            ]
        )

    try:
        iv1_id, iv2_id = await _seed_two_conflicting_interviews(app_engine, tenant_a)
        bundle = VoiceProviderBundle(
            asr=_NoopVoiceBundleASR(),
            tts=_NoopTTS(),
            vad=SileroVADProvider(threshold=0.5),
        )
        app = create_app(
            settings,
            voice_bundle=bundle,
            dialogue_manager=DialogueManager(llm=None),
        )

        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client,
        ):
            # Extract interview 1, then interview 2 (idempotently)
            r1 = await client.post(
                f"/api/v1/graph/interviews/{iv1_id}/extract?run_sync=true&use_llm=false",
                headers={"X-Tenant-Id": str(tenant_a)},
            )
            assert r1.status_code == 200
            r2 = await client.post(
                f"/api/v1/graph/interviews/{iv2_id}/extract?run_sync=true&use_llm=false",
                headers={"X-Tenant-Id": str(tenant_a)},
            )
            assert r2.status_code == 200
            assert r2.json()["disputed_count"] == 1
            assert r2.json()["micro_interviews_scheduled"] == 1

            # Re-running extraction for iv2 must stay idempotent (no duplicate claims/nodes/jobs)
            r2_again = await client.post(
                f"/api/v1/graph/interviews/{iv2_id}/extract?run_sync=true&use_llm=false",
                headers={"X-Tenant-Id": str(tenant_a)},
            )
            assert r2_again.status_code == 200
            assert r2_again.json()["node_count"] == r2.json()["node_count"]

            # Query disputed rule & micro-interview schedule via API
            g_resp = await client.get(
                "/api/v1/graph?status=disputed",
                headers={"X-Tenant-Id": str(tenant_a)},
            )
            assert g_resp.status_code == 200
            disputed_nodes = g_resp.json()["nodes"]
            assert len(disputed_nodes) == 1
            assert disputed_nodes[0]["status"] == "disputed"
            assert len(disputed_nodes[0]["evidence_refs"]) == 2

            mi_resp = await client.get(
                "/api/v1/graph/micro-interviews",
                headers={"X-Tenant-Id": str(tenant_a)},
            )
            assert mi_resp.status_code == 200
            micros = mi_resp.json()
            assert len(micros) == 1
            assert micros[0]["status"] == "scheduled"
            assert "25,000" in micros[0]["conflict_summary"]
            assert "50,000" in micros[0]["conflict_summary"]
            assert micros[0]["job_id"] is not None

            # Cross-tenant isolation via API (Tenant B sees 0 nodes, 0 gaps, 0 micro-interviews)
            tb_graph = await client.get("/api/v1/graph", headers={"X-Tenant-Id": str(tenant_b)})
            assert tb_graph.status_code == 200
            assert tb_graph.json()["nodes"] == []
            tb_micros = await client.get(
                "/api/v1/graph/micro-interviews",
                headers={"X-Tenant-Id": str(tenant_b)},
            )
            assert tb_micros.status_code == 200
            assert tb_micros.json() == []

            # Snapshot before rebuild -> trigger full drop & rebuild -> verify identical graph!
            app_sf = create_session_factory(app_engine)
            async with app_sf() as s_before, s_before.begin():
                await set_tenant_context(s_before, tenant_a)
                before_graph = await load_projected_context_graph(
                    s_before, process_name="accounts_payable"
                )
                ev_count_before = len((await s_before.execute(select(Evidence))).scalars().all())
                job_count_before = len((await s_before.execute(select(Job))).scalars().all())

            reb_resp = await client.post(
                "/api/v1/graph/rebuild",
                headers={"X-Tenant-Id": str(tenant_a)},
            )
            assert reb_resp.status_code == 200

            async with app_sf() as s_after, s_after.begin():
                await set_tenant_context(s_after, tenant_a)
                after_graph = await load_projected_context_graph(
                    s_after, process_name="accounts_payable"
                )
                ev_count_after = len((await s_after.execute(select(Evidence))).scalars().all())
                job_count_after = len((await s_after.execute(select(Job))).scalars().all())
                outbox_events = (
                    (
                        await s_after.execute(
                            select(OutboxEvent).where(
                                OutboxEvent.event_type == "graph.dispute_flagged"
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                assert len(outbox_events) >= 1

            # Graph rebuild produces bit-for-bit equivalent ContextGraph & leaves Evidence untouched
            assert before_graph.model_dump() == after_graph.model_dump()
            assert ev_count_before == ev_count_after == 2
            assert job_count_before == job_count_after == 1

            # Direct DB RLS check on Tenant B across graph tables
            async with app_sf() as s_b, s_b.begin():
                await set_tenant_context(s_b, tenant_b)
                assert (await s_b.execute(select(GraphNodeRecord))).scalars().all() == []
                assert (await s_b.execute(select(EvidenceClaim))).scalars().all() == []
                assert (await s_b.execute(select(GraphGapRecord))).scalars().all() == []
                assert (await s_b.execute(select(MicroInterviewRecord))).scalars().all() == []
    finally:
        async with admin_sf() as session, session.begin():
            from sqlalchemy import delete

            await session.execute(delete(Tenant).where(Tenant.id.in_([tenant_a, tenant_b])))
        await app_engine.dispose()
        await admin_engine.dispose()
