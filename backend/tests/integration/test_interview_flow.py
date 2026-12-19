"""Integration tests for consent gate, RLS on interview tables, immutability, and WAV WS turn."""

from __future__ import annotations

import os
import uuid
import wave
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import httpx
import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.testclient import TestClient

from gnosis.api.app import create_app
from gnosis.core.config import Settings
from gnosis.evidence.models import Evidence
from gnosis.interview.dialogue import DialogueManager
from gnosis.interview.models import ConsentRecord, Interview, Turn
from gnosis.tenancy.db import create_engine, create_session_factory
from gnosis.tenancy.models import Tenant
from gnosis.tenancy.rls import set_tenant_context
from gnosis.voice.base import ASRSegment, TranscriptionResult, TTSChunk
from gnosis.voice.registry import VoiceProviderBundle
from gnosis.voice.vad_silero import SileroVADProvider

pytestmark = pytest.mark.integration

_WAV_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_ap_turn_16k.wav"


class _DeterministicFixtureASR:
    @property
    def provider_name(self) -> str:
        return "fixture_asr"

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
        _ = (sample_rate, language, hotwords, timeout_seconds)
        assert len(audio_pcm) > 0
        return TranscriptionResult(
            text=(
                "When a purchase order is missing, I put the invoice on hold and email procurement."
            ),
            language="en",
            confidence=0.94,
            duration_ms=15.0,
        )

    async def stream(
        self,
        audio_chunks: AsyncIterator[bytes],
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> AsyncIterator[ASRSegment]:
        _ = (sample_rate, language)
        async for _ in audio_chunks:
            pass
        yield ASRSegment(
            text="When a purchase order is missing, I put the invoice on hold.",
            is_final=True,
            language="en",
            confidence=0.94,
        )


class _DeterministicFixtureTTS:
    @property
    def provider_name(self) -> str:
        return "fixture_tts"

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
        return b"\x00\x01" * 2400, 24000

    async def stream(
        self,
        text: str,
        *,
        language: str = "en",
        timeout_seconds: float = 20.0,
    ) -> AsyncIterator[TTSChunk]:
        _ = (text, language, timeout_seconds)
        yield TTSChunk(audio_pcm=b"\x00\x01" * 1200, sample_rate=24000, is_final=False)
        yield TTSChunk(audio_pcm=b"", sample_rate=24000, is_final=True)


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


async def _create_tenant(admin_engine: AsyncEngine) -> uuid.UUID:
    tid = uuid.uuid4()
    admin_factory = create_session_factory(admin_engine)
    async with admin_factory() as session, session.begin():
        session.add(Tenant(id=tid, slug=f"int-test-{tid.hex[:8]}", name="Interview Test Tenant"))
    return tid


async def _cleanup_tenants(admin_engine: AsyncEngine, tenant_ids: list[uuid.UUID]) -> None:
    admin_factory = create_session_factory(admin_engine)
    async with admin_factory() as session, session.begin():
        await session.execute(delete(Tenant).where(Tenant.id.in_(tenant_ids)))


async def test_consent_required_before_first_question_and_rls_and_evidence_immutable() -> None:
    settings = _test_settings()
    app_engine = create_engine(settings, database_url=settings.database_url)
    admin_engine = create_engine(settings, database_url=settings.migration_database_url)
    tenant_a = await _create_tenant(admin_engine)
    tenant_b = await _create_tenant(admin_engine)

    try:
        bundle = VoiceProviderBundle(
            asr=_DeterministicFixtureASR(),
            tts=_DeterministicFixtureTTS(),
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
            create_resp = await client.post(
                "/api/v1/interviews",
                headers={"X-Tenant-Id": str(tenant_a)},
                json={"pseudonym": "ap_user_1", "role_label": "AP Clerk"},
            )
            assert create_resp.status_code == 201
            interview_id = create_resp.json()["interview_id"]
            assert create_resp.json()["status"] == "awaiting_consent"

            # Attempt to ask/start BEFORE consent -> 403 CONSENT_REQUIRED.
            blocked_resp = await client.post(
                f"/api/v1/interviews/{interview_id}/turns",
                headers={"X-Tenant-Id": str(tenant_a)},
                json={"action": "start"},
            )
            assert blocked_resp.status_code == 403
            assert blocked_resp.json()["detail"] == "CONSENT_REQUIRED"

            # Record consent.
            consent_resp = await client.post(
                f"/api/v1/interviews/{interview_id}/consent",
                headers={"X-Tenant-Id": str(tenant_a)},
                json={"accepted": True, "retention_days": 90, "allow_audio_storage": False},
            )
            assert consent_resp.status_code == 200
            assert consent_resp.json()["accepted"] is True
            assert consent_resp.json()["allow_audio_storage"] is False

            # Start + answer one text turn.
            start_resp = await client.post(
                f"/api/v1/interviews/{interview_id}/turns",
                headers={"X-Tenant-Id": str(tenant_a)},
                json={"action": "start"},
            )
            assert start_resp.status_code == 200

            ans_resp = await client.post(
                f"/api/v1/interviews/{interview_id}/turns",
                headers={"X-Tenant-Id": str(tenant_a)},
                json={"action": "answer", "text": "I verify invoices against POs in ERP."},
            )
            assert ans_resp.status_code == 200

            detail = await client.get(
                f"/api/v1/interviews/{interview_id}",
                headers={"X-Tenant-Id": str(tenant_a)},
            )
            assert detail.status_code == 200
            assert detail.json()["evidence_count"] == 1

            # Tenant B cannot access Tenant A's interview via API or DB.
            cross_resp = await client.get(
                f"/api/v1/interviews/{interview_id}",
                headers={"X-Tenant-Id": str(tenant_b)},
            )
            assert cross_resp.status_code == 404

        app_factory = create_session_factory(app_engine)
        async with app_factory() as session, session.begin():
            await set_tenant_context(session, tenant_b)
            assert (await session.execute(select(Interview))).scalars().all() == []
            assert (await session.execute(select(Turn))).scalars().all() == []
            assert (await session.execute(select(Evidence))).scalars().all() == []
            assert (await session.execute(select(ConsentRecord))).scalars().all() == []

        # Evidence row cannot be updated by runtime role gnosis_app.
        with pytest.raises(DBAPIError):
            async with app_factory() as session, session.begin():
                await set_tenant_context(session, tenant_a)
                await session.execute(text("UPDATE evidence SET quote_text = 'tampered'"))
    finally:
        await _cleanup_tenants(admin_engine, [tenant_a, tenant_b])
        await app_engine.dispose()
        await admin_engine.dispose()


def test_websocket_full_turn_from_wav_fixture_without_microphone() -> None:
    assert _WAV_FIXTURE.exists(), f"Missing WAV fixture: {_WAV_FIXTURE}"
    settings = _test_settings()
    import asyncio

    async def _setup_tenant() -> uuid.UUID:
        eng = create_engine(settings, database_url=settings.migration_database_url)
        try:
            return await _create_tenant(eng)
        finally:
            await eng.dispose()

    async def _teardown_tenant(tid: uuid.UUID) -> None:
        eng = create_engine(settings, database_url=settings.migration_database_url)
        try:
            await _cleanup_tenants(eng, [tid])
        finally:
            await eng.dispose()

    tenant_id = asyncio.run(_setup_tenant())
    try:
        bundle = VoiceProviderBundle(
            asr=_DeterministicFixtureASR(),
            tts=_DeterministicFixtureTTS(),
            vad=SileroVADProvider(threshold=0.35),
        )
        app = create_app(
            settings,
            voice_bundle=bundle,
            dialogue_manager=DialogueManager(llm=None),
        )
        with TestClient(app) as client:
            create_resp = client.post(
                "/api/v1/interviews",
                headers={"X-Tenant-Id": str(tenant_id)},
                json={"pseudonym": "wav_user", "role_label": "AP Lead"},
            )
            assert create_resp.status_code == 201
            interview_id = create_resp.json()["interview_id"]

            # WebSocket rejects connection before consent.
            with client.websocket_connect(
                f"/ws/interview?tenant_id={tenant_id}&interview_id={interview_id}"
            ) as ws_blocked:
                err_msg = ws_blocked.receive_json()
                assert err_msg["type"] == "error"
                assert err_msg["code"] == "CONSENT_REQUIRED"

            consent_resp = client.post(
                f"/api/v1/interviews/{interview_id}/consent",
                headers={"X-Tenant-Id": str(tenant_id)},
                json={"accepted": True},
            )
            assert consent_resp.status_code == 200

            with client.websocket_connect(
                f"/ws/interview?tenant_id={tenant_id}&interview_id={interview_id}"
            ) as ws:
                ready = ws.receive_json()
                assert ready["type"] == "session_ready"

                ws.send_json({"type": "start"})
                seen_types: list[str] = []
                got_tts_bytes = False
                while True:
                    msg = ws.receive()
                    if "bytes" in msg and msg["bytes"] is not None:
                        got_tts_bytes = True
                        continue
                    data = __import__("json").loads(msg["text"])
                    seen_types.append(data["type"])
                    if data["type"] == "state_change" and data["state"] == "LISTENING":
                        break
                assert "agent_caption" in seen_types
                assert "timing" in seen_types
                assert got_tts_bytes is True

                # Stream 16 kHz mono PCM from the WAV fixture (no live microphone).
                with wave.open(str(_WAV_FIXTURE), "rb") as wf:
                    assert wf.getframerate() == 16000
                    assert wf.getnchannels() == 1
                    assert wf.getsampwidth() == 2
                    pcm_all = wf.readframes(wf.getnframes())

                chunk_size = 3200  # 100ms chunks
                for offset in range(0, len(pcm_all), chunk_size):
                    ws.send_bytes(pcm_all[offset : offset + chunk_size])
                ws.send_json({"type": "end_of_speech"})

                turn_events: list[dict[str, object]] = []
                turn_audio = bytearray()
                while True:
                    msg = ws.receive()
                    if "bytes" in msg and msg["bytes"] is not None:
                        turn_audio.extend(msg["bytes"])
                        continue
                    data = __import__("json").loads(msg["text"])
                    turn_events.append(data)
                    if data["type"] == "state_change" and data["state"] == "LISTENING":
                        break

                types_after = [e["type"] for e in turn_events]
                assert "user_caption" in types_after
                assert "agent_caption" in types_after
                assert "timing" in types_after
                assert len(turn_audio) > 0

                timing_ev = next(e for e in turn_events if e["type"] == "timing")
                assert float(str(timing_ev["asr_ms"])) >= 0.0
                assert float(str(timing_ev["total_ms"])) > 0.0

                ws.send_json({"type": "stop"})
                while True:
                    msg = ws.receive()
                    if "text" in msg and msg["text"] is not None:
                        data = __import__("json").loads(msg["text"])
                        if data.get("type") == "state_change" and data.get("state") == "ENDED":
                            break

            detail = client.get(
                f"/api/v1/interviews/{interview_id}",
                headers={"X-Tenant-Id": str(tenant_id)},
            )
            assert detail.status_code == 200
            assert detail.json()["evidence_count"] >= 1
            assert detail.json()["status"] == "stopped"
    finally:
        asyncio.run(_teardown_tenant(tenant_id))


def test_websocket_low_confidence_asr_prompts_repeat_without_polluting_evidence() -> None:
    assert _WAV_FIXTURE.exists()
    settings = _test_settings()
    settings.asr_min_confidence = 0.50
    import asyncio

    class _LowConfidenceASR(_DeterministicFixtureASR):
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
            return TranscriptionResult(
                text="garbled background blur",
                language="en",
                confidence=0.18,
                duration_ms=10.0,
            )

    async def _setup_tenant() -> uuid.UUID:
        eng = create_engine(settings, database_url=settings.migration_database_url)
        try:
            return await _create_tenant(eng)
        finally:
            await eng.dispose()

    async def _teardown_tenant(tid: uuid.UUID) -> None:
        eng = create_engine(settings, database_url=settings.migration_database_url)
        try:
            await _cleanup_tenants(eng, [tid])
        finally:
            await eng.dispose()

    tenant_id = asyncio.run(_setup_tenant())
    try:
        bundle = VoiceProviderBundle(
            asr=_LowConfidenceASR(),
            tts=_DeterministicFixtureTTS(),
            vad=SileroVADProvider(threshold=0.35),
        )
        app = create_app(
            settings,
            voice_bundle=bundle,
            dialogue_manager=DialogueManager(llm=None),
        )
        with TestClient(app) as client:
            create_resp = client.post(
                "/api/v1/interviews",
                headers={"X-Tenant-Id": str(tenant_id)},
                json={"pseudonym": "lowconf_user", "role_label": "AP Clerk"},
            )
            interview_id = create_resp.json()["interview_id"]
            client.post(
                f"/api/v1/interviews/{interview_id}/consent",
                headers={"X-Tenant-Id": str(tenant_id)},
                json={"accepted": True},
            )
            with client.websocket_connect(
                f"/ws/interview?tenant_id={tenant_id}&interview_id={interview_id}"
            ) as ws:
                ws.receive_json()  # session_ready
                ws.send_json({"type": "start"})
                while True:
                    msg = ws.receive()
                    if "text" in msg and msg["text"] is not None:
                        ev = __import__("json").loads(msg["text"])
                        if ev.get("type") == "state_change" and ev.get("state") == "LISTENING":
                            break

                with wave.open(str(_WAV_FIXTURE), "rb") as wf:
                    pcm_all = wf.readframes(wf.getnframes())
                for off in range(0, len(pcm_all), 3200):
                    ws.send_bytes(pcm_all[off : off + 3200])
                ws.send_json({"type": "end_of_speech"})

                saw_clarify = False
                while True:
                    msg = ws.receive()
                    if "text" in msg and msg["text"] is not None:
                        ev = __import__("json").loads(msg["text"])
                        if ev.get("type") == "clarify_repeat":
                            saw_clarify = True
                        if ev.get("type") == "state_change" and ev.get("state") == "LISTENING":
                            break
                assert saw_clarify is True

                ws.send_json({"type": "stop"})
                while True:
                    msg = ws.receive()
                    if "text" in msg and msg["text"] is not None:
                        ev = __import__("json").loads(msg["text"])
                        if ev.get("type") == "state_change" and ev.get("state") == "ENDED":
                            break

            detail = client.get(
                f"/api/v1/interviews/{interview_id}",
                headers={"X-Tenant-Id": str(tenant_id)},
            )
            assert detail.status_code == 200
            assert detail.json()["evidence_count"] == 0
    finally:
        asyncio.run(_teardown_tenant(tenant_id))
