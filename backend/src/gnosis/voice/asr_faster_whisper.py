"""faster-whisper ASR provider (CPU on Mac/CI, CUDA on RTX GPU)."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

import numpy as np

from gnosis.voice.base import ASRSegment, TranscriptionResult
from gnosis.voice.vocab import apply_post_asr_vocab_correction, build_asr_initial_prompt


def pcm16_bytes_to_float32(audio_pcm: bytes) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Convert signed 16-bit mono PCM bytes to normalized float32 waveform."""
    if not audio_pcm:
        return np.zeros(0, dtype=np.float32)
    samples_i16 = np.frombuffer(audio_pcm, dtype=np.int16)
    return (samples_i16.astype(np.float32) / 32768.0).copy()


class FasterWhisperASRProvider:
    """ASRProvider backed by SYSTRAN faster-whisper (CTranslate2)."""

    def __init__(
        self,
        *,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model: Any = None
        self._lock = asyncio.Lock()

    @property
    def provider_name(self) -> str:
        return f"faster_whisper:{self._device}"

    def _load_model_sync(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )
        return self._model

    def _transcribe_sync(
        self,
        audio_f32: np.ndarray[Any, np.dtype[np.float32]],
        language: str | None,
        hotwords: Sequence[str] | None = None,
    ) -> TranscriptionResult:
        started = time.perf_counter()
        model = self._load_model_sync()
        kwargs: dict[str, Any] = {
            "language": language,
            "vad_filter": False,
        }
        prompt = build_asr_initial_prompt(hotwords, language=language)
        if prompt is not None:
            kwargs["initial_prompt"] = prompt
        if hotwords:
            kwargs["hotwords"] = ", ".join(h.strip() for h in hotwords if h.strip())

        try:
            segments, info = model.transcribe(audio_f32, **kwargs)
        except TypeError:
            # Older CTranslate2/faster-whisper versions may omit hotwords kwarg.
            kwargs.pop("hotwords", None)
            segments, info = model.transcribe(audio_f32, **kwargs)

        texts: list[str] = []
        confidences: list[float] = []
        for seg in segments:
            text = str(seg.text).strip()
            if text:
                texts.append(text)
            avg_logprob = float(getattr(seg, "avg_logprob", -1.0))
            confidences.append(min(1.0, max(0.0, math.exp(avg_logprob))))

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        detected_lang = str(getattr(info, "language", language or "en"))
        raw_text = " ".join(texts).strip()
        if hotwords is not None and raw_text:
            raw_text, _ = apply_post_asr_vocab_correction(raw_text, hotwords)
        return TranscriptionResult(
            text=raw_text,
            language=detected_lang,
            confidence=round(avg_conf, 4),
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )

    async def warmup(self) -> None:
        """Load model once and run a 0.25s silent pass."""
        async with self._lock:
            silence = np.zeros(4000, dtype=np.float32)
            await asyncio.to_thread(self._transcribe_sync, silence, "en", None)

    async def transcribe(
        self,
        audio_pcm: bytes,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
        hotwords: Sequence[str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> TranscriptionResult:
        _ = sample_rate
        audio_f32 = pcm16_bytes_to_float32(audio_pcm)
        if audio_f32.size == 0:
            return TranscriptionResult(
                text="",
                language=language or "en",
                confidence=0.0,
                duration_ms=0.0,
            )
        async with self._lock, asyncio.timeout(timeout_seconds):
            return await asyncio.to_thread(self._transcribe_sync, audio_f32, language, hotwords)

    async def stream(
        self,
        audio_chunks: AsyncIterator[bytes],
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> AsyncIterator[ASRSegment]:
        buf = bytearray()
        async for chunk in audio_chunks:
            buf.extend(chunk)
        result = await self.transcribe(
            bytes(buf),
            sample_rate=sample_rate,
            language=language,
        )
        yield ASRSegment(
            text=result.text,
            is_final=True,
            language=result.language,
            confidence=result.confidence,
        )
