"""ASR evaluation metrics (WER, CER, RTF), normalization, and manifest validation."""

from __future__ import annotations

import json
import re
import unicodedata
import wave
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

_PUNCT_SPACE_RE = re.compile(r"[^\w\s\u0900-\u097F]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

_CATEGORY_TYPE = Literal["english", "hindi", "hinglish", "ap_vocab"]


class AudioClipSpec(BaseModel):
    """Validated metadata for one recorded ASR benchmark clip."""

    id: str
    category: _CATEGORY_TYPE
    language: str
    audio_path: str
    reference: str = Field(min_length=1)
    reference_roman: str | None = None
    speaker_env: str = "unspecified"
    target_terms: list[str] = Field(default_factory=list)


class ClipValidationResult(BaseModel):
    """Validation result for one clip in an ASR manifest."""

    clip_id: str
    audio_path: str
    valid: bool
    duration_ms: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    sample_width: int = 0
    errors: list[str] = Field(default_factory=list)


def normalize_asr_text(text: str) -> str:
    """Normalize text for WER/CER while preserving Devanagari script and matras."""
    nfc = unicodedata.normalize("NFC", text)
    # Remove punctuation (including Devanagari danda '|'/ '।') but keep letters, digits, marks.
    cleaned_chars: list[str] = []
    for ch in nfc:
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "S")):
            cleaned_chars.append(" ")
        else:
            cleaned_chars.append(ch.lower())
    joined = "".join(cleaned_chars)
    return _WHITESPACE_RE.sub(" ", joined).strip()


def _levenshtein_distance(seq_a: list[str], seq_b: list[str]) -> int:
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, tok_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, tok_b in enumerate(seq_b, start=1):
            cost = 0 if tok_a == tok_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate after standard normalization."""
    ref_tokens = normalize_asr_text(reference).split()
    hyp_tokens = normalize_asr_text(hypothesis).split()
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    edits = _levenshtein_distance(ref_tokens, hyp_tokens)
    return round(edits / len(ref_tokens), 4)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate on normalized non-empty strings."""
    ref_chars = list(normalize_asr_text(reference))
    hyp_chars = list(normalize_asr_text(hypothesis))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    edits = _levenshtein_distance(ref_chars, hyp_chars)
    return round(edits / len(ref_chars), 4)


def compute_rtf(processing_ms: float, audio_duration_ms: float) -> float:
    """Compute Real-Time Factor (processing time / audio duration)."""
    if audio_duration_ms <= 0.0:
        return 0.0
    return round(processing_ms / audio_duration_ms, 4)


def cross_check_with_jiwer(reference: str, hypothesis: str) -> tuple[float, float]:
    """Cross-check WER and CER using jiwer on identically normalized strings."""
    import jiwer

    norm_ref = normalize_asr_text(reference)
    norm_hyp = normalize_asr_text(hypothesis)
    if not norm_ref:
        return (0.0 if not norm_hyp else 1.0), (0.0 if not norm_hyp else 1.0)
    w = float(jiwer.wer(norm_ref, norm_hyp))
    c = float(jiwer.cer(norm_ref, norm_hyp))
    return round(w, 4), round(c, 4)


def load_asr_manifest(manifest_path: Path) -> list[AudioClipSpec]:
    """Load JSONL manifest entries into validated AudioClipSpec models."""
    specs: list[AudioClipSpec] = []
    for line_no, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            payload = json.loads(stripped)
            specs.append(AudioClipSpec.model_validate(payload))
        except (json.JSONDecodeError, ValueError) as exc:
            msg = f"Invalid manifest row at line {line_no}: {exc}"
            raise ValueError(msg) from exc
    return specs


def validate_audio_clip(
    spec: AudioClipSpec, *, base_dir: Path | None = None
) -> ClipValidationResult:
    """Validate that an audio clip exists and matches 16 kHz mono PCM WAV specs."""
    path = Path(spec.audio_path)
    if not path.is_absolute() and base_dir is not None and (base_dir / path).exists():
        path = base_dir / path

    errors: list[str] = []
    if not path.exists():
        errors.append(f"Audio file not found: {spec.audio_path}")
        return ClipValidationResult(
            clip_id=spec.id,
            audio_path=str(path),
            valid=False,
            errors=errors,
        )

    try:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            frames = wf.getnframes()
    except (wave.Error, OSError) as exc:
        errors.append(f"Unreadable WAV file: {exc}")
        return ClipValidationResult(
            clip_id=spec.id,
            audio_path=str(path),
            valid=False,
            errors=errors,
        )

    duration_ms = (frames / float(sample_rate) * 1000.0) if sample_rate > 0 else 0.0
    if channels != 1:
        errors.append(f"Expected 1 mono channel, got {channels}")
    if sample_width != 2:
        errors.append(f"Expected 16-bit PCM (width=2), got {sample_width}")
    if sample_rate != 16000:
        errors.append(f"Expected 16000 Hz sample rate, got {sample_rate}")
    if frames <= 0:
        errors.append("Audio file has 0 frames")

    return ClipValidationResult(
        clip_id=spec.id,
        audio_path=str(path),
        valid=len(errors) == 0,
        duration_ms=round(duration_ms, 2),
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        errors=errors,
    )
