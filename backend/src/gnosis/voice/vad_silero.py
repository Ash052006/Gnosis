"""Silero VAD provider running ONNX on CPU."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np

from gnosis.voice.asr_faster_whisper import pcm16_bytes_to_float32
from gnosis.voice.base import VADResult


class SileroVADProvider:
    """VADProvider backed by snakers4/silero-vad ONNX model."""

    _WINDOW_SAMPLES_16K = 512

    def __init__(self, *, threshold: float = 0.5) -> None:
        self._threshold = threshold
        self._model: Any = None
        self._lock = asyncio.Lock()
        self._pending = np.zeros(0, dtype=np.float32)

    @property
    def provider_name(self) -> str:
        return "silero_vad"

    def _load_model_sync(self) -> Any:
        if self._model is None:
            from silero_vad import load_silero_vad

            self._model = load_silero_vad(onnx=True)
        return self._model

    def _score_sync(
        self, samples: np.ndarray[Any, np.dtype[np.float32]], sample_rate: int
    ) -> float:
        import torch

        model = self._load_model_sync()
        combined = np.concatenate([self._pending, samples])
        max_prob = 0.0
        idx = 0
        while idx + self._WINDOW_SAMPLES_16K <= combined.size:
            frame = combined[idx : idx + self._WINDOW_SAMPLES_16K]
            prob = float(model(torch.from_numpy(frame), sample_rate).item())
            if prob > max_prob:
                max_prob = prob
            idx += self._WINDOW_SAMPLES_16K
        self._pending = combined[idx:].copy()
        return max_prob

    async def warmup(self) -> None:
        """Load ONNX VAD model and score a silent frame."""
        async with self._lock:
            silence = np.zeros(self._WINDOW_SAMPLES_16K, dtype=np.float32)
            await asyncio.to_thread(self._score_sync, silence, 16000)
            self.reset()

    async def detect_speech(
        self,
        pcm_chunk: bytes,
        *,
        sample_rate: int = 16000,
    ) -> VADResult:
        samples = pcm16_bytes_to_float32(pcm_chunk)
        if samples.size == 0:
            return VADResult(is_speech=False, speech_probability=0.0)
        async with self._lock:
            prob = await asyncio.to_thread(self._score_sync, samples, sample_rate)
        return VADResult(is_speech=prob >= self._threshold, speech_probability=round(prob, 4))

    def reset(self) -> None:
        """Clear pending audio buffer and reset Silero recurrent states."""
        self._pending = np.zeros(0, dtype=np.float32)
        if self._model is not None and hasattr(self._model, "reset_states"):
            self._model.reset_states()
