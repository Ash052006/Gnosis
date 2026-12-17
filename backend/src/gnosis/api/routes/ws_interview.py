"""WebSocket /ws/interview endpoint orchestrating voice & text turns."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gnosis.core.config import Settings
from gnosis.core.logging import log_context
from gnosis.interview.dialogue import DialogueManager, DialogueState
from gnosis.interview.models import InterviewStatus
from gnosis.interview.service import (
    ConsentRequiredError,
    InterviewNotFoundError,
    get_interview_bundle,
    require_consent,
    save_turn,
)
from gnosis.interview.state_machine import (
    InvalidStateTransitionError,
    SessionState,
    SessionStateMachine,
)
from gnosis.tenancy.models import utcnow
from gnosis.tenancy.rls import set_tenant_context
from gnosis.voice.registry import VoiceProviderBundle

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ws-interview"])

PROTOCOL_VERSION = "1.0"
_SAMPLE_RATE = 16000
_BYTES_PER_SECOND_16K_PCM16 = _SAMPLE_RATE * 2
_MAX_UTTERANCE_BYTES = _BYTES_PER_SECOND_16K_PCM16 * 60


@dataclass
class _TurnTimings:
    end_of_speech_ms: float = 0.0
    asr_ms: float = 0.0
    llm_first_token_ms: float = 0.0
    tts_first_chunk_ms: float = 0.0
    total_ms: float = 0.0


async def _send_json(ws: WebSocket, msg_type: str, **fields: Any) -> None:
    await ws.send_json({"protocol_version": PROTOCOL_VERSION, "type": msg_type, **fields})


async def _emit_state(
    ws: WebSocket,
    machine: SessionStateMachine,
    target: SessionState,
) -> int:
    gen_id = machine.transition(target)
    await _send_json(ws, "state_change", state=machine.state.value, generation_id=gen_id)
    return gen_id


async def _respond_and_speak(
    *,
    ws: WebSocket,
    session_factory: async_sessionmaker[AsyncSession],
    tenant_id: uuid.UUID,
    interview_id: uuid.UUID,
    dialogue: DialogueManager,
    voice_bundle: VoiceProviderBundle,
    settings: Settings,
    machine: SessionStateMachine,
    gen_id: int,
    user_text: str | None,
    action: Literal["start", "answer", "skip", "stop"],
    detected_language: str | None,
    asr_confidence: float | None,
    timings: _TurnTimings,
    turn_started: float,
) -> bool:
    """Persist turns/evidence, advance dialogue, stream TTS, and emit timing readout."""
    if machine.is_stale(gen_id):
        return False

    async with session_factory() as db_session, db_session.begin():
        await set_tenant_context(db_session, tenant_id)
        interview, interviewee, _, _ = await get_interview_bundle(
            db_session, interview_id=interview_id
        )
        state = DialogueState.model_validate(interview.dialogue_state_json or {})

        if action == "answer" and user_text is not None and user_text.strip():
            user_turn = await save_turn(
                db_session,
                tenant_id=tenant_id,
                interview_id=interview_id,
                speaker="interviewee",
                text=user_text.strip(),
                language=detected_language or state.language,
                asr_confidence=asr_confidence,
                speaker_pseudonym=interviewee.pseudonym,
                create_evidence=True,
            )
            await _send_json(
                ws,
                "user_caption",
                text=user_turn.text,
                language=user_turn.language,
                asr_confidence=asr_confidence,
                turn_index=user_turn.turn_index,
            )

        if machine.is_stale(gen_id):
            return False

        result = await dialogue.next_turn(
            user_text,
            state,
            tenant_id=tenant_id,
            action=action,
            detected_language=detected_language,
        )
        timings.llm_first_token_ms = result.llm_first_token_ms

        if machine.is_stale(gen_id):
            return False

        agent_turn = await save_turn(
            db_session,
            tenant_id=tenant_id,
            interview_id=interview_id,
            speaker="agent",
            text=result.agent_text,
            language=result.language,
            timings={
                "end_of_speech_ms": round(timings.end_of_speech_ms, 2),
                "asr_ms": round(timings.asr_ms, 2),
                "llm_first_token_ms": round(timings.llm_first_token_ms, 2),
            },
        )
        if interview.started_at is None:
            interview.started_at = utcnow()
        interview.dialogue_state_json = result.state.model_dump()
        if result.llm_usage is not None:
            interview.total_cost_usd += result.llm_usage.cost_usd
        if result.ended:
            interview.status = (
                InterviewStatus.STOPPED.value
                if action == "stop"
                else InterviewStatus.COMPLETED.value
            )
            interview.ended_at = utcnow()
        else:
            interview.status = InterviewStatus.IN_PROGRESS.value

    if machine.is_stale(gen_id):
        return False

    await _send_json(
        ws,
        "agent_caption",
        text=result.agent_text,
        language=result.language,
        topic=result.topic,
        generation_id=gen_id,
        turn_index=agent_turn.turn_index,
        ended=result.ended,
    )

    if action == "stop":
        await _emit_state(ws, machine, SessionState.ENDED)
        return True

    await _emit_state(ws, machine, SessionState.SPEAKING)
    tts_started = time.perf_counter()
    tts_started_sent = False
    try:
        async for chunk in voice_bundle.tts.stream(
            result.agent_text,
            language=result.language,
            timeout_seconds=settings.tts_timeout_seconds,
        ):
            if machine.is_stale(gen_id):
                await _send_json(ws, "flush_audio", generation_id=gen_id)
                return False
            if chunk.audio_pcm:
                if not tts_started_sent:
                    timings.tts_first_chunk_ms = (time.perf_counter() - tts_started) * 1000.0
                    await _send_json(
                        ws,
                        "tts_start",
                        generation_id=gen_id,
                        sample_rate=chunk.sample_rate,
                        channels=1,
                        sample_width_bytes=2,
                    )
                    tts_started_sent = True
                await ws.send_bytes(chunk.audio_pcm)
    except (FileNotFoundError, TimeoutError, RuntimeError, OSError) as exc:
        logger.warning(
            "TTS stream unavailable; continuing with captions only",
            extra={"reason": type(exc).__name__},
        )
    if tts_started_sent:
        await _send_json(ws, "tts_end", generation_id=gen_id)

    timings.total_ms = (time.perf_counter() - turn_started) * 1000.0
    await _send_json(
        ws,
        "timing",
        generation_id=gen_id,
        end_of_speech_ms=round(timings.end_of_speech_ms, 2),
        asr_ms=round(timings.asr_ms, 2),
        llm_first_token_ms=round(timings.llm_first_token_ms, 2),
        tts_first_chunk_ms=round(timings.tts_first_chunk_ms, 2),
        total_ms=round(timings.total_ms, 2),
    )

    if result.ended:
        await _emit_state(ws, machine, SessionState.ENDED)
        return True

    if machine.state == SessionState.SPEAKING:
        await _emit_state(ws, machine, SessionState.LISTENING)
    return False


@router.websocket("/ws/interview")
async def interview_ws(
    websocket: WebSocket,
    tenant_id: str = Query(...),
    interview_id: str = Query(...),
) -> None:
    """Real-time interview WebSocket supporting 16 kHz PCM audio and typed fallback."""
    await websocket.accept()

    try:
        tenant_uuid = uuid.UUID(tenant_id)
        interview_uuid = uuid.UUID(interview_id)
    except ValueError:
        await _send_json(
            websocket, "error", code="BAD_MESSAGE", message="Invalid tenant_id or interview_id"
        )
        await websocket.close(code=1008)
        return

    settings: Settings = websocket.app.state.settings
    session_factory: async_sessionmaker[AsyncSession] = websocket.app.state.session_factory
    dialogue: DialogueManager = websocket.app.state.dialogue_manager
    voice_bundle: VoiceProviderBundle = websocket.app.state.voice_bundle

    with log_context(tenant_id=str(tenant_uuid), interview_id=str(interview_uuid)):
        try:
            async with session_factory() as db_session, db_session.begin():
                await set_tenant_context(db_session, tenant_uuid)
                await get_interview_bundle(db_session, interview_id=interview_uuid)
                await require_consent(db_session, interview_id=interview_uuid)
        except InterviewNotFoundError:
            await _send_json(websocket, "error", code="NOT_FOUND", message="Interview not found")
            await websocket.close(code=1008)
            return
        except ConsentRequiredError:
            await _send_json(
                websocket,
                "error",
                code="CONSENT_REQUIRED",
                message="Consent must be recorded before starting interview",
            )
            await websocket.close(code=1008)
            return

        machine = SessionStateMachine(SessionState.IDLE)
        voice_bundle.vad.reset()
        audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue(
            maxsize=settings.voice_queue_maxsize
        )
        turn_lock = asyncio.Lock()

        await _send_json(
            websocket,
            "session_ready",
            interview_id=str(interview_uuid),
            state=machine.state.value,
            generation_id=machine.generation_id,
            llm_provider=settings.llm_primary_provider
            if (
                settings.llm_primary_provider == "local"
                or settings.groq_api_key
                or settings.gemini_api_key
            )
            else "fallback",
            asr_provider=voice_bundle.asr.provider_name,
            tts_provider=voice_bundle.tts.provider_name,
        )

        async def _process_utterance(pcm_bytes: bytes, eos_ms: float) -> None:
            min_bytes = int((settings.vad_min_speech_ms / 1000.0) * _BYTES_PER_SECOND_16K_PCM16)
            if not pcm_bytes or len(pcm_bytes) < min_bytes:
                return
            async with turn_lock:
                initial_state = machine.state
                if initial_state not in {SessionState.LISTENING, SessionState.IDLE}:
                    return
                turn_started = time.perf_counter()
                gen_id = await _emit_state(websocket, machine, SessionState.THINKING)
                asr_started = time.perf_counter()

                async with session_factory() as lang_sess, lang_sess.begin():
                    await set_tenant_context(lang_sess, tenant_uuid)
                    iv_obj, _, _, _ = await get_interview_bundle(
                        lang_sess, interview_id=interview_uuid
                    )
                    pref_lang = str((iv_obj.dialogue_state_json or {}).get("language", "en"))
                asr_lang_hint: str | None = (
                    "en" if pref_lang == "en" else ("hi" if pref_lang == "hi" else None)
                )

                try:
                    asr_res = await voice_bundle.asr.transcribe(
                        pcm_bytes,
                        sample_rate=_SAMPLE_RATE,
                        language=asr_lang_hint,
                        timeout_seconds=settings.asr_timeout_seconds,
                    )
                except (TimeoutError, RuntimeError, OSError) as exc:
                    logger.warning("ASR transcription failed", extra={"reason": type(exc).__name__})
                    await _send_json(
                        websocket, "error", code="ASR_ERROR", message="Could not transcribe audio"
                    )
                    if machine.state == SessionState.THINKING:
                        await _emit_state(websocket, machine, SessionState.LISTENING)
                    return

                asr_ms = (time.perf_counter() - asr_started) * 1000.0
                if not asr_res.text.strip():
                    if machine.state == SessionState.THINKING:
                        await _emit_state(websocket, machine, SessionState.LISTENING)
                    return

                timings = _TurnTimings(end_of_speech_ms=eos_ms, asr_ms=asr_ms)
                await _respond_and_speak(
                    ws=websocket,
                    session_factory=session_factory,
                    tenant_id=tenant_uuid,
                    interview_id=interview_uuid,
                    dialogue=dialogue,
                    voice_bundle=voice_bundle,
                    settings=settings,
                    machine=machine,
                    gen_id=gen_id,
                    user_text=asr_res.text,
                    action="answer",
                    detected_language=asr_res.language,
                    asr_confidence=asr_res.confidence,
                    timings=timings,
                    turn_started=turn_started,
                )

        async def _audio_consumer() -> None:
            speech_buf = bytearray()
            speech_active = False
            silence_started_at: float | None = None

            try:
                while True:
                    item = await audio_queue.get()
                    if item is None:
                        # Explicit flush (end_of_speech or shutdown)
                        if speech_buf:
                            pcm = bytes(speech_buf)
                            speech_buf.clear()
                            speech_active = False
                            silence_started_at = None
                            voice_bundle.vad.reset()
                            await _process_utterance(pcm, 0.0)
                        continue

                    if machine.state != SessionState.LISTENING:
                        continue

                    vad_res = await voice_bundle.vad.detect_speech(item, sample_rate=_SAMPLE_RATE)
                    if vad_res.is_speech:
                        speech_active = True
                        silence_started_at = None
                        if len(speech_buf) + len(item) <= _MAX_UTTERANCE_BYTES:
                            speech_buf.extend(item)
                    elif speech_active:
                        if len(speech_buf) + len(item) <= _MAX_UTTERANCE_BYTES:
                            speech_buf.extend(item)
                        now_perf = time.perf_counter()
                        if silence_started_at is None:
                            silence_started_at = now_perf
                        elapsed_ms = (now_perf - silence_started_at) * 1000.0
                        if elapsed_ms >= settings.vad_silence_ms:
                            pcm = bytes(speech_buf)
                            speech_buf.clear()
                            speech_active = False
                            silence_started_at = None
                            voice_bundle.vad.reset()
                            await _process_utterance(pcm, elapsed_ms)
            except WebSocketDisconnect:
                logger.info("Audio consumer stopped on WebSocket disconnect")

        consumer_task = asyncio.create_task(_audio_consumer())
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break

                if message.get("bytes") is not None:
                    chunk: bytes = message["bytes"]
                    if audio_queue.full():
                        with contextlib.suppress(asyncio.QueueEmpty):
                            audio_queue.get_nowait()
                        logger.warning("Audio queue full; dropped oldest frame")
                    audio_queue.put_nowait(chunk)
                    continue

                raw_text = message.get("text")
                if raw_text is None:
                    continue

                try:
                    data = json.loads(raw_text)
                    msg_type = str(data.get("type", ""))
                except ValueError:
                    await _send_json(
                        websocket, "error", code="BAD_MESSAGE", message="Malformed JSON frame"
                    )
                    continue

                if msg_type == "end_of_speech":
                    if audio_queue.full():
                        with contextlib.suppress(asyncio.QueueEmpty):
                            audio_queue.get_nowait()
                    audio_queue.put_nowait(None)
                    continue

                async with turn_lock:
                    try:
                        if msg_type == "start":
                            t0 = time.perf_counter()
                            gen_id = await _emit_state(websocket, machine, SessionState.THINKING)
                            await _respond_and_speak(
                                ws=websocket,
                                session_factory=session_factory,
                                tenant_id=tenant_uuid,
                                interview_id=interview_uuid,
                                dialogue=dialogue,
                                voice_bundle=voice_bundle,
                                settings=settings,
                                machine=machine,
                                gen_id=gen_id,
                                user_text=None,
                                action="start",
                                detected_language=None,
                                asr_confidence=None,
                                timings=_TurnTimings(),
                                turn_started=t0,
                            )
                        elif msg_type == "text_input":
                            text_val = str(data.get("text", "")).strip()
                            if not text_val:
                                continue
                            t0 = time.perf_counter()
                            if machine.state == SessionState.SPEAKING:
                                await _send_json(
                                    websocket, "flush_audio", generation_id=machine.generation_id
                                )
                            gen_id = await _emit_state(websocket, machine, SessionState.THINKING)
                            await _respond_and_speak(
                                ws=websocket,
                                session_factory=session_factory,
                                tenant_id=tenant_uuid,
                                interview_id=interview_uuid,
                                dialogue=dialogue,
                                voice_bundle=voice_bundle,
                                settings=settings,
                                machine=machine,
                                gen_id=gen_id,
                                user_text=text_val,
                                action="answer",
                                detected_language=data.get("language"),
                                asr_confidence=None,
                                timings=_TurnTimings(),
                                turn_started=t0,
                            )
                        elif msg_type == "pause":
                            gen_id = await _emit_state(websocket, machine, SessionState.PAUSED)
                            await _send_json(websocket, "flush_audio", generation_id=gen_id)
                        elif msg_type == "resume":
                            await _emit_state(websocket, machine, SessionState.LISTENING)
                        elif msg_type == "skip":
                            t0 = time.perf_counter()
                            gen_id = await _emit_state(websocket, machine, SessionState.THINKING)
                            await _respond_and_speak(
                                ws=websocket,
                                session_factory=session_factory,
                                tenant_id=tenant_uuid,
                                interview_id=interview_uuid,
                                dialogue=dialogue,
                                voice_bundle=voice_bundle,
                                settings=settings,
                                machine=machine,
                                gen_id=gen_id,
                                user_text=None,
                                action="skip",
                                detected_language=None,
                                asr_confidence=None,
                                timings=_TurnTimings(),
                                turn_started=t0,
                            )
                        elif msg_type == "stop":
                            t0 = time.perf_counter()
                            gen_id = await _emit_state(websocket, machine, SessionState.THINKING)
                            await _respond_and_speak(
                                ws=websocket,
                                session_factory=session_factory,
                                tenant_id=tenant_uuid,
                                interview_id=interview_uuid,
                                dialogue=dialogue,
                                voice_bundle=voice_bundle,
                                settings=settings,
                                machine=machine,
                                gen_id=gen_id,
                                user_text=None,
                                action="stop",
                                detected_language=None,
                                asr_confidence=None,
                                timings=_TurnTimings(),
                                turn_started=t0,
                            )
                            break
                        else:
                            await _send_json(
                                websocket,
                                "error",
                                code="BAD_MESSAGE",
                                message=f"Unsupported message type: {msg_type}",
                            )
                    except InvalidStateTransitionError as exc:
                        await _send_json(websocket, "error", code="INVALID_STATE", message=str(exc))
        except WebSocketDisconnect:
            logger.info("Interview WebSocket disconnected")
        finally:
            consumer_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await consumer_task
