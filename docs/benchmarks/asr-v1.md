# Gnosis ASR Quality Benchmark (`asr-v1`)

> **Integrity Rule (`AGENTS.md` Rule 10):** Real voice recordings are never fabricated or substituted with synthetic TTS when reporting human ASR accuracy. Real clip numbers below remain `Pending real user clips` until recorded using [asr-recording-guide.md](../asr-recording-guide.md).

---

## 1. Benchmark Method & Metrics

- **Runner:** `backend/.venv/bin/python -m gnosis.voice.benchmark --manifest <path> --providers <specs> --with-vocab-biasing --output docs/benchmarks/asr-v1.md`
- **Metrics (`gnosis.voice.metrics`):**
  - **WER & CER:** Implemented directly via word/character Levenshtein edit distance after NFC + Devanagari-safe punctuation normalization, cross-checked against `jiwer==4.0.0` (verified to within `1e-4` across English, Hindi Devanagari, and Hinglish test pairs in `tests/unit/test_phase4_voice_quality.py`).
  - **RTF (Real-Time Factor):** Processing time divided by clip duration (`< 1.0` means faster than real-time).
  - **Peak Memory:** `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` reported sequentially (one heavy model loaded at a time per hardware constraint).
- **Vocabulary Biasing (`gnosis.voice.vocab`):** Compares unguided Whisper (`with_vocab_biasing=False`) against Whisper guided with `build_asr_initial_prompt(DEFAULT_DOMAIN_VOCABULARY)` + deterministic/fuzzy repair `apply_post_asr_vocab_correction` (`rapidfuzz`, strict ASCII `len >= 6` safety guard).

---

## 2. Recorded Human-Clip Benchmark Matrix

Record the 24 suggested clips in [asr-recording-guide.md](../asr-recording-guide.md) across your two development machines and populate via the CLI command above:

| Provider | Machine | Vocab Biasing | `english` WER | `hindi` WER | `hinglish` WER | `ap_vocab` WER | Mean RTF | Peak RSS |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mlx_whisper:small` | MacBook 16 GB (Apple Silicon) | Off / On | *Pending user clips* | *Pending user clips* | *Pending user clips* | *Pending user clips* | — | — |
| `faster_whisper:small` | MacBook 16 GB (CPU `int8`) | Off / On | *Pending user clips* | *Pending user clips* | *Pending user clips* | *Pending user clips* | — | — |
| `faster_whisper:small@cuda` | Windows RTX 3050 (6 GB VRAM) | Off / On | *Pending user clips* | *Pending user clips* | *Pending user clips* | *Pending user clips* | — | — |

---

## 3. Known Weakest Conditions (Anticipated & Guarded)

1. **Devanagari vs. Roman Script Mixing in Hinglish:** Whisper frequently alternates between Latin (`"invoice"`) and Devanagari (`"इन्वॉइस"`) on identical words; `AudioClipSpec.reference_roman` allows measuring strict script-matched WER separately from script-fair comparison.
2. **Short Spoken Acronyms (`PO`, `GRN`, `TDS`):** Unguided Whisper frequently renders `"GRN mismatch"` as `"green mismatch"` or `"PO"` as `"p o"`; `apply_post_asr_vocab_correction` repairs these deterministically while guarding short/common words against corruption.
3. **Speaker-Mic Echo & Ambient Noise:** Guarded upstream by `BargeInTracker` (`350 ms` grace + `250 ms` sustained speech) and downstream by `GNOSIS_ASR_MIN_CONFIDENCE=0.35` repeat prompts.
