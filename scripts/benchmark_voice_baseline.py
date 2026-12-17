"""Measure Phase 1 voice stage latencies on local hardware and generate synthetic WAV fixture."""

from __future__ import annotations

import asyncio
import time
import wave
from pathlib import Path

import numpy as np

from gnosis.core.config import get_settings
from gnosis.voice.asr_faster_whisper import FasterWhisperASRProvider
from gnosis.voice.asr_mlx import MlxWhisperASRProvider
from gnosis.voice.tts_kokoro import KokoroTTSProvider
from gnosis.voice.vad_silero import SileroVADProvider

FIXTURE_PATH = Path("backend/tests/fixtures/synthetic_ap_turn_16k.wav")
EN_PROMPT = (
    "When a purchase order is missing, I put the invoice on hold and email procurement."
)
HI_PROMPT = "जब परचेज ऑर्डर नहीं होता है, तो हम इनवॉइस को होल्ड पर रखते हैं।"


def _resample_24k_to_16k_pcm16(pcm_24k: bytes) -> bytes:
    samples = np.frombuffer(pcm_24k, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return b""
    target_len = int(samples.size * 16000 / 24000)
    src_x = np.linspace(0, samples.size - 1, num=samples.size)
    dst_x = np.linspace(0, samples.size - 1, num=target_len)
    resampled = np.interp(dst_x, src_x, samples)
    return np.clip(resampled, -32768, 32767).astype(np.int16).tobytes()


async def main() -> None:
    settings = get_settings()
    tts = KokoroTTSProvider(
        model_path=settings.tts_kokoro_model_path,
        voices_path=settings.tts_kokoro_voices_path,
        voice_en=settings.tts_kokoro_voice_en,
        voice_hi=settings.tts_kokoro_voice_hi,
        auto_download=True,
    )

    t0 = time.perf_counter()
    await tts.warmup()
    tts_warmup_ms = (time.perf_counter() - t0) * 1000.0

    # Measure Kokoro English streaming first-chunk latency and synthesize WAV fixture
    t_en = time.perf_counter()
    en_first_ms = 0.0
    en_buf = bytearray()
    async for chunk in tts.stream(EN_PROMPT, language="en"):
        if chunk.audio_pcm:
            if en_first_ms == 0.0:
                en_first_ms = (time.perf_counter() - t_en) * 1000.0
            en_buf.extend(chunk.audio_pcm)
    en_total_ms = (time.perf_counter() - t_en) * 1000.0

    # Measure Kokoro Hindi streaming first-chunk latency
    t_hi = time.perf_counter()
    hi_first_ms = 0.0
    hi_buf = bytearray()
    async for chunk in tts.stream(HI_PROMPT, language="hi"):
        if chunk.audio_pcm:
            if hi_first_ms == 0.0:
                hi_first_ms = (time.perf_counter() - t_hi) * 1000.0
            hi_buf.extend(chunk.audio_pcm)
    hi_total_ms = (time.perf_counter() - t_hi) * 1000.0

    pcm_16k = _resample_24k_to_16k_pcm16(bytes(en_buf))
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(FIXTURE_PATH), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm_16k)

    # Measure Silero VAD on the 16 kHz fixture
    vad = SileroVADProvider(threshold=0.5)
    t_vad_w = time.perf_counter()
    await vad.warmup()
    vad_warmup_ms = (time.perf_counter() - t_vad_w) * 1000.0

    t_vad = time.perf_counter()
    vad_res = await vad.detect_speech(pcm_16k, sample_rate=16000)
    vad_ms = (time.perf_counter() - t_vad) * 1000.0

    # Measure faster-whisper CPU (int8)
    fw = FasterWhisperASRProvider(model_size="small", device="cpu", compute_type="int8")
    t_fw_w = time.perf_counter()
    await fw.warmup()
    fw_warmup_ms = (time.perf_counter() - t_fw_w) * 1000.0

    t_fw = time.perf_counter()
    fw_res = await fw.transcribe(pcm_16k, sample_rate=16000, language="en")
    fw_ms = (time.perf_counter() - t_fw) * 1000.0

    # Measure mlx-whisper Metal GPU
    mlx_asr = MlxWhisperASRProvider(model_size_or_repo="small")
    t_mlx_w = time.perf_counter()
    await mlx_asr.warmup()
    mlx_warmup_ms = (time.perf_counter() - t_mlx_w) * 1000.0

    t_mlx = time.perf_counter()
    mlx_res = await mlx_asr.transcribe(pcm_16k, sample_rate=16000, language="en")
    mlx_ms = (time.perf_counter() - t_mlx) * 1000.0

    print("=== VOICE BASELINE MEASUREMENTS ===")
    print(f"Fixture: {FIXTURE_PATH} ({len(pcm_16k) / 32000:.2f}s @ 16kHz)")
    print(f"Kokoro warmup: {tts_warmup_ms:.1f} ms")
    print(f"Kokoro EN first chunk: {en_first_ms:.1f} ms | total: {en_total_ms:.1f} ms")
    print(f"Kokoro HI first chunk: {hi_first_ms:.1f} ms | total: {hi_total_ms:.1f} ms")
    print(f"Silero VAD warmup: {vad_warmup_ms:.1f} ms | scan: {vad_ms:.1f} ms | prob={vad_res.speech_probability}")
    print(f"faster-whisper (small, cpu/int8) warmup: {fw_warmup_ms:.1f} ms | transcribe: {fw_ms:.1f} ms | conf={fw_res.confidence} | text={fw_res.text!r}")
    print(f"mlx-whisper (small, Metal) warmup: {mlx_warmup_ms:.1f} ms | transcribe: {mlx_ms:.1f} ms | conf={mlx_res.confidence} | text={mlx_res.text!r}")


if __name__ == "__main__":
    asyncio.run(main())
