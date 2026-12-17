"""Unit tests for voice provider registry, PCM conversion, and Silero VAD."""

from __future__ import annotations

import numpy as np

from gnosis.core.config import Settings
from gnosis.voice.asr_faster_whisper import FasterWhisperASRProvider, pcm16_bytes_to_float32
from gnosis.voice.asr_mlx import MlxWhisperASRProvider
from gnosis.voice.registry import create_voice_providers
from gnosis.voice.tts_kokoro import KokoroTTSProvider, float32_to_pcm16_bytes
from gnosis.voice.vad_silero import SileroVADProvider


def test_pcm16_float32_roundtrip() -> None:
    orig = np.array([0.0, 0.5, -0.5, 0.99], dtype=np.float32)
    pcm = float32_to_pcm16_bytes(orig)
    restored = pcm16_bytes_to_float32(pcm)
    assert np.allclose(orig, restored, atol=1e-3)


def test_voice_provider_registry_selects_configured_backends() -> None:
    bundle_fw = create_voice_providers(Settings(asr_provider="faster_whisper"))
    assert isinstance(bundle_fw.asr, FasterWhisperASRProvider)
    assert isinstance(bundle_fw.tts, KokoroTTSProvider)
    assert isinstance(bundle_fw.vad, SileroVADProvider)

    bundle_mlx = create_voice_providers(Settings(asr_provider="mlx_whisper"))
    assert isinstance(bundle_mlx.asr, MlxWhisperASRProvider)


async def test_silero_vad_scores_silence_as_non_speech() -> None:
    vad = SileroVADProvider(threshold=0.5)
    await vad.warmup()
    silence_pcm = np.zeros(1024, dtype=np.int16).tobytes()
    res = await vad.detect_speech(silence_pcm, sample_rate=16000)
    assert res.is_speech is False
    assert 0.0 <= res.speech_probability < 0.5
