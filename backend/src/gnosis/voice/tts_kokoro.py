"""Kokoro ONNX local TTS provider supporting English and Hindi."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from gnosis.voice.base import TTSChunk
from gnosis.voice.tts_normalizer import normalize_text_for_tts

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_PCM16_CHUNK_BYTES = 4800  # 100ms of 24 kHz 16-bit mono PCM


def _split_tts_phrases(text: str) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts or [cleaned]


KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)


def float32_to_pcm16_bytes(samples: np.ndarray[Any, np.dtype[np.float32]]) -> bytes:
    """Convert normalized float32 samples [-1.0, 1.0] to signed 16-bit PCM bytes."""
    if samples.size == 0:
        return b""
    clipped = np.clip(samples, -1.0, 1.0)
    return bytes((clipped * 32767.0).astype(np.int16).tobytes())


def _missing_kokoro_downloads(
    model_path: Path,
    voices_path: Path,
) -> list[tuple[str, Path]]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    voices_path.parent.mkdir(parents=True, exist_ok=True)
    downloads: list[tuple[str, Path]] = []
    if not model_path.exists():
        downloads.append((KOKORO_MODEL_URL, model_path))
    if not voices_path.exists():
        downloads.append((KOKORO_VOICES_URL, voices_path))
    return downloads


async def ensure_kokoro_files(
    model_path: Path,
    voices_path: Path,
    *,
    timeout_seconds: float = 120.0,
) -> None:
    """Download Kokoro ONNX model and voices binary if missing locally."""
    downloads = await asyncio.to_thread(_missing_kokoro_downloads, model_path, voices_path)
    if not downloads:
        return

    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout_seconds) as client:
        for url, target in downloads:
            tmp_path = target.with_suffix(target.suffix + ".tmp")
            async with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as handle:
                    async for chunk in resp.aiter_bytes(chunk_size=65536):
                        await asyncio.to_thread(handle.write, chunk)
            await asyncio.to_thread(tmp_path.replace, target)


class KokoroTTSProvider:
    """TTSProvider backed by kokoro-onnx (Kokoro-82M)."""

    def __init__(
        self,
        *,
        model_path: str,
        voices_path: str,
        voice_en: str = "af_heart",
        voice_hi: str = "hf_alpha",
        auto_download: bool = False,
    ) -> None:
        self._model_path = Path(model_path)
        self._voices_path = Path(voices_path)
        self._voice_en = voice_en
        self._voice_hi = voice_hi
        self._auto_download = auto_download
        self._kokoro: Any = None
        self._lock = asyncio.Lock()

    @property
    def provider_name(self) -> str:
        return "kokoro_onnx"

    def _voice_and_lang(self, language: str) -> tuple[str, str]:
        norm = language.lower().strip()
        if norm.startswith("hi"):
            return self._voice_hi, "hi"
        return self._voice_en, "en-us"

    def _load_sync(self) -> Any:
        if self._kokoro is None:
            if not self._model_path.exists() or not self._voices_path.exists():
                msg = (
                    f"Kokoro model files not found at {self._model_path} / {self._voices_path}. "
                    "Run scripts/download_models.py or enable auto-download."
                )
                raise FileNotFoundError(msg)
            from kokoro_onnx import Kokoro

            self._kokoro = Kokoro(str(self._model_path), str(self._voices_path))
        return self._kokoro

    async def _ensure_loaded(self) -> Any:
        if self._kokoro is not None:
            return self._kokoro
        if self._auto_download:
            await ensure_kokoro_files(self._model_path, self._voices_path)
        return await asyncio.to_thread(self._load_sync)

    async def warmup(self) -> None:
        """Load Kokoro ONNX model and synthesize a short warmup phrase."""
        async with self._lock:
            kokoro = await self._ensure_loaded()
            await asyncio.to_thread(kokoro.create, "Ready.", self._voice_en, 1.0, "en-us")

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
        timeout_seconds: float = 20.0,
    ) -> tuple[bytes, int]:
        spoken = normalize_text_for_tts(text, language=language)
        if not spoken:
            return b"", 24000
        voice, lang = self._voice_and_lang(language)
        async with self._lock, asyncio.timeout(timeout_seconds):
            kokoro = await self._ensure_loaded()
            samples, sample_rate = await asyncio.to_thread(
                kokoro.create,
                spoken,
                voice,
                1.0,
                lang,
            )
        return float32_to_pcm16_bytes(samples), int(sample_rate)

    async def stream(
        self,
        text: str,
        *,
        language: str = "en",
        timeout_seconds: float = 20.0,
    ) -> AsyncIterator[TTSChunk]:
        spoken = normalize_text_for_tts(text, language=language)
        phrases = _split_tts_phrases(spoken)
        if not phrases:
            return
        voice, lang = self._voice_and_lang(language)
        async with self._lock, asyncio.timeout(timeout_seconds):
            kokoro = await self._ensure_loaded()
            for phrase in phrases:
                async for samples, sample_rate in kokoro.create_stream(
                    phrase,
                    voice=voice,
                    speed=1.0,
                    lang=lang,
                ):
                    pcm = float32_to_pcm16_bytes(samples)
                    for offset in range(0, len(pcm), _PCM16_CHUNK_BYTES):
                        sub = pcm[offset : offset + _PCM16_CHUNK_BYTES]
                        if sub:
                            yield TTSChunk(
                                audio_pcm=sub,
                                sample_rate=int(sample_rate),
                                is_final=False,
                            )
        yield TTSChunk(audio_pcm=b"", sample_rate=24000, is_final=True)
