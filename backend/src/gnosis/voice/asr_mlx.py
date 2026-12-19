"""Apple Silicon Metal/MLX Whisper ASR provider."""

from __future__ import annotations

import asyncio
import math
import platform
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

import numpy as np

from gnosis.voice.asr_faster_whisper import pcm16_bytes_to_float32
from gnosis.voice.base import ASRSegment, TranscriptionResult
from gnosis.voice.vocab import apply_post_asr_vocab_correction, build_asr_initial_prompt

_MODEL_REPO_MAP: dict[str, str] = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}


class MlxWhisperASRProvider:
    """ASRProvider using mlx-whisper on Apple Silicon Metal GPU."""

    def __init__(self, *, model_size_or_repo: str = "small") -> None:
        self._repo = _MODEL_REPO_MAP.get(model_size_or_repo, model_size_or_repo)
        self._lock = asyncio.Lock()

    @property
    def provider_name(self) -> str:
        return "mlx_whisper"

    def _ensure_apple_silicon(self) -> Any:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            msg = "MlxWhisperASRProvider requires macOS on Apple Silicon (arm64)"
            raise RuntimeError(msg)
        import mlx_whisper

        return mlx_whisper

    def _transcribe_sync(
        self,
        audio_f32: np.ndarray[Any, np.dtype[np.float32]],
        language: str | None,
        hotwords: Sequence[str] | None = None,
    ) -> TranscriptionResult:
        started = time.perf_counter()
        mlx_whisper = self._ensure_apple_silicon()
        kwargs: dict[str, Any] = {"path_or_hf_repo": self._repo}
        if language is not None:
            kwargs["language"] = language
        prompt = build_asr_initial_prompt(hotwords, language=language)
        if prompt is not None:
            kwargs["initial_prompt"] = prompt
        raw = mlx_whisper.transcribe(audio_f32, **kwargs)
        segments = raw.get("segments") or []
        confidences: list[float] = []
        for seg in segments:
            avg_logprob = float(seg.get("avg_logprob", -1.0))
            confidences.append(min(1.0, max(0.0, math.exp(avg_logprob))))
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        raw_text = str(raw.get("text", "")).strip()
        if hotwords is not None and raw_text:
            raw_text, _ = apply_post_asr_vocab_correction(raw_text, hotwords)
        return TranscriptionResult(
            text=raw_text,
            language=str(raw.get("language", language or "en")),
            confidence=round(avg_conf, 4),
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )

    async def warmup(self) -> None:
        """Warm up Metal/MLX weights with 0.25s silence."""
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
