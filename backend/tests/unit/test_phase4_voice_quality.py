"""Unit tests for Phase 4 voice quality: metrics, vocab biasing, endpointing, barge-in, TTS."""

from __future__ import annotations

import json
import wave
from pathlib import Path

from gnosis.voice.benchmark import run_barge_in_stress_test, run_endpointing_sweep
from gnosis.voice.endpointing import (
    BargeInTracker,
    EndpointingAction,
    EndpointingPolicy,
    EndpointingTracker,
    low_confidence_repeat_prompt,
    still_thinking_cue,
)
from gnosis.voice.metrics import (
    compute_cer,
    compute_rtf,
    compute_wer,
    cross_check_with_jiwer,
    load_asr_manifest,
    normalize_asr_text,
    validate_audio_clip,
)
from gnosis.voice.tts_normalizer import normalize_text_for_tts
from gnosis.voice.vocab import apply_post_asr_vocab_correction, build_asr_initial_prompt

_WAV_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_ap_turn_16k.wav"


def test_wer_cer_matches_jiwer_and_handles_devanagari() -> None:
    pairs = [
        ("Put the missing PO on hold.", "put the missing po on hold"),
        ("When a PO is missing, email procurement.", "When a purchase order is missing email team"),
        ("पचास हज़ार रुपये का बिल।", "पचास हज़ार रुपये बिल"),
        ("Agar PO missing hota hai toh hold karte hain.", "Agar P O missing hota hai"),
    ]
    for ref, hyp in pairs:
        our_wer = compute_wer(ref, hyp)
        our_cer = compute_cer(ref, hyp)
        jw_wer, jw_cer = cross_check_with_jiwer(ref, hyp)
        assert abs(our_wer - jw_wer) <= 1e-4
        assert abs(our_cer - jw_cer) <= 1e-4

    assert compute_rtf(250.0, 1000.0) == 0.25
    assert "हज़ार" in normalize_asr_text("पचास हज़ार रुपये!")


def test_manifest_validator_accepts_16k_fixture_and_flags_errors(tmp_path: Path) -> None:
    good_manifest = tmp_path / "good.jsonl"
    good_manifest.write_text(
        json.dumps(
            {
                "id": "fixture_1",
                "category": "ap_vocab",
                "language": "en",
                "audio_path": str(_WAV_FIXTURE),
                "reference": "When a purchase order is missing I put the invoice on hold.",
                "target_terms": ["purchase order", "invoice"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    specs = load_asr_manifest(good_manifest)
    res = validate_audio_clip(specs[0])
    assert res.valid is True
    assert res.sample_rate == 16000
    assert res.duration_ms > 0

    # Wrong sample rate clip (8000 Hz) fails validation cleanly.
    bad_wav = tmp_path / "bad_8k.wav"
    with wave.open(str(bad_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * 800)
    bad_manifest = tmp_path / "bad.jsonl"
    bad_manifest.write_text(
        json.dumps(
            {
                "id": "bad_clip",
                "category": "english",
                "language": "en",
                "audio_path": str(bad_wav),
                "reference": "hello",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    bad_specs = load_asr_manifest(bad_manifest)
    bad_res = validate_audio_clip(bad_specs[0])
    assert bad_res.valid is False
    assert any("16000 Hz" in e for e in bad_res.errors)


def test_vocab_biasing_repairs_jargon_without_corrupting_common_words() -> None:
    repaired, changes = apply_post_asr_vocab_correction(
        "We saw a green mismatch in p o and opened jeera for the wender."
    )
    assert "GRN mismatch" in repaired
    assert "PO" in repaired
    assert "Jira" in repaired
    assert "vendor" in repaired
    assert len(changes) >= 3

    # Ordinary prose words must remain intact.
    clean, clean_changes = apply_post_asr_vocab_correction(
        "Please check the small green folder and email the order before Friday."
    )
    assert clean == "Please check the small green folder and email the order before Friday."
    assert clean_changes == []

    prompt = build_asr_initial_prompt(["PO", "GRN", "<bad>", "SAP"], language="hinglish")
    assert prompt is not None
    assert "PO" in prompt and "<bad>" not in prompt


def test_endpointing_three_settings_and_backchannel_behavior() -> None:
    sweep = run_endpointing_sweep()
    by_preset = {s.preset: s for s in sweep}
    assert by_preset["fast"].premature_cutoffs > by_preset["patient"].premature_cutoffs
    assert by_preset["patient"].premature_cutoffs == 0
    assert by_preset["patient"].backchannels_emitted >= 1

    policy = EndpointingPolicy(
        backchannel_silence_ms=500,
        end_of_speech_ms=1000,
        min_speech_ms=100,
        max_turn_seconds=5.0,
    )
    tracker = EndpointingTracker(policy=policy)
    assert tracker.step(is_speech=True, frame_ms=200.0) == EndpointingAction.CONTINUE
    assert tracker.step(is_speech=False, frame_ms=400.0) == EndpointingAction.CONTINUE
    assert tracker.step(is_speech=False, frame_ms=150.0) == EndpointingAction.BACKCHANNEL
    assert tracker.step(is_speech=False, frame_ms=500.0) == EndpointingAction.END_OF_SPEECH


def test_barge_in_echo_guard_requires_grace_window_and_sustained_speech() -> None:
    policy = EndpointingPolicy(barge_in_grace_ms=350, barge_in_min_speech_ms=250)
    guard = BargeInTracker(policy=policy)
    guard.notify_agent_speaking(now_ms=1000.0)

    # Inside grace window -> ignored even if speaker echo registers speech
    assert guard.step(is_speech=True, frame_ms=100.0, now_ms=1100.0) is False
    assert guard.step(is_speech=True, frame_ms=150.0, now_ms=1300.0) is False

    # Short transient noise after grace window -> ignored (< 250ms sustained)
    assert guard.step(is_speech=True, frame_ms=120.0, now_ms=1500.0) is False
    assert guard.step(is_speech=False, frame_ms=50.0, now_ms=1550.0) is False

    # Sustained user speech >= 250ms after grace -> barge-in confirmed
    assert guard.step(is_speech=True, frame_ms=150.0, now_ms=1700.0) is False
    assert guard.step(is_speech=True, frame_ms=120.0, now_ms=1820.0) is True


async def test_barge_in_200_interruptions_zero_stale_chunks() -> None:
    res = await run_barge_in_stress_test(iterations=200)
    assert res.interruptions_tested == 200
    assert res.stale_chunks_emitted == 0
    assert res.echo_false_triggers_blocked == 200
    assert res.max_cancel_latency_ms < 250.0


def test_tts_normalizer_and_multilingual_prompts() -> None:
    en_spoken = normalize_text_for_tts(
        "Check PO & GRN for ₹50,000 invoices with 2% variance—or escalate to CFO.",
        language="en",
    )
    assert "P O" in en_spoken
    assert "G R N" in en_spoken
    assert "50000 rupees" in en_spoken
    assert "2 percent" in en_spoken

    hg_spoken = normalize_text_for_tts("₹25,000 ke upar PO hold karte hain", language="hinglish")
    assert "25000 rupaye" in hg_spoken
    assert "P O" in hg_spoken

    assert "clarify" not in low_confidence_repeat_prompt("en").lower()
    assert "repeat" in low_confidence_repeat_prompt("hinglish").lower()
    assert "दोहरा" in low_confidence_repeat_prompt("hi")
    assert "time" in still_thinking_cue("en").lower()
    assert "batayein" in still_thinking_cue("hinglish").lower()
