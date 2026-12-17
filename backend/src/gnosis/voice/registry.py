"""Config-driven registry for ASR, TTS, and VAD providers."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from gnosis.core.config import Settings
from gnosis.voice.asr_faster_whisper import FasterWhisperASRProvider
from gnosis.voice.asr_mlx import MlxWhisperASRProvider
from gnosis.voice.base import ASRProvider, TTSProvider, VADProvider
from gnosis.voice.tts_kokoro import KokoroTTSProvider
from gnosis.voice.vad_silero import SileroVADProvider

logger = logging.getLogger(__name__)


@dataclass
class VoiceProviderBundle:
    """Active voice providers resolved from application configuration."""

    asr: ASRProvider
    tts: TTSProvider
    vad: VADProvider


def create_voice_providers(
    settings: Settings,
    *,
    auto_download_tts: bool = False,
) -> VoiceProviderBundle:
    """Construct configured ASR, TTS, and VAD providers."""
    asr: ASRProvider
    if settings.asr_provider == "mlx_whisper":
        asr = MlxWhisperASRProvider(model_size_or_repo=settings.asr_model)
    else:
        asr = FasterWhisperASRProvider(
            model_size=settings.asr_model,
            device=settings.asr_device,
            compute_type=settings.asr_compute_type,
        )

    tts: TTSProvider = KokoroTTSProvider(
        model_path=settings.tts_kokoro_model_path,
        voices_path=settings.tts_kokoro_voices_path,
        voice_en=settings.tts_kokoro_voice_en,
        voice_hi=settings.tts_kokoro_voice_hi,
        auto_download=auto_download_tts,
    )

    vad: VADProvider = SileroVADProvider(threshold=settings.vad_threshold)

    return VoiceProviderBundle(asr=asr, tts=tts, vad=vad)


async def warmup_voice_providers(bundle: VoiceProviderBundle) -> None:
    """Load and warm up voice models once at application startup."""
    logger.info(
        "Warming up voice providers",
        extra={
            "asr_provider": bundle.asr.provider_name,
            "tts_provider": bundle.tts.provider_name,
            "vad_provider": bundle.vad.provider_name,
        },
    )
    await bundle.vad.warmup()
    await bundle.asr.warmup()
    await bundle.tts.warmup()
    logger.info("Voice providers warmed up")
