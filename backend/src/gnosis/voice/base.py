"""Provider-agnostic voice interfaces (ASRProvider, TTSProvider, VADProvider)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class TranscriptionResult:
    """Result from transcribing a complete utterance."""

    text: str
    language: str
    confidence: float
    duration_ms: float


@dataclass(frozen=True)
class ASRSegment:
    """Streaming ASR hypothesis or finalized segment."""

    text: str
    is_final: bool
    language: str
    confidence: float


@dataclass(frozen=True)
class TTSChunk:
    """Chunk of synthesized 16-bit mono PCM audio."""

    audio_pcm: bytes
    sample_rate: int
    is_final: bool = False


@dataclass(frozen=True)
class VADResult:
    """Voice activity detection result for one audio frame."""

    is_speech: bool
    speech_probability: float


@runtime_checkable
class ASRProvider(Protocol):
    """Automatic Speech Recognition provider interface."""

    @property
    def provider_name(self) -> str:
        """Provider identifier."""
        ...

    async def warmup(self) -> None:
        """Load and warm up underlying speech model."""
        ...

    async def transcribe(
        self,
        audio_pcm: bytes,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
        hotwords: Sequence[str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> TranscriptionResult:
        """Transcribe raw 16-bit signed mono PCM audio."""
        ...

    def stream(
        self,
        audio_chunks: AsyncIterator[bytes],
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> AsyncIterator[ASRSegment]:
        """Stream partial/final transcription segments from audio chunks."""
        ...


@runtime_checkable
class TTSProvider(Protocol):
    """Text-to-Speech provider interface."""

    @property
    def provider_name(self) -> str:
        """Provider identifier."""
        ...

    async def warmup(self) -> None:
        """Load and warm up underlying TTS model."""
        ...

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "en",
        timeout_seconds: float = 20.0,
    ) -> tuple[bytes, int]:
        """Synthesize full 16-bit signed mono PCM audio and sample rate."""
        ...

    def stream(
        self,
        text: str,
        *,
        language: str = "en",
        timeout_seconds: float = 20.0,
    ) -> AsyncIterator[TTSChunk]:
        """Stream synthesized 16-bit signed mono PCM audio chunks."""
        ...


@runtime_checkable
class VADProvider(Protocol):
    """Voice Activity Detection provider interface."""

    @property
    def provider_name(self) -> str:
        """Provider identifier."""
        ...

    async def warmup(self) -> None:
        """Load and warm up underlying VAD model."""
        ...

    async def detect_speech(
        self,
        pcm_chunk: bytes,
        *,
        sample_rate: int = 16000,
    ) -> VADResult:
        """Return whether a 16-bit mono PCM chunk contains speech."""
        ...

    def reset(self) -> None:
        """Reset streaming VAD state between utterances."""
        ...
