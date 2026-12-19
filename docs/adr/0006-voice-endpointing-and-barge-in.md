# ADR 0006: Patient Interview Endpointing, Echo-Safe Barge-In, and Low-Confidence Gate

- **Status:** Accepted (Phase 4)
- **Date:** 2026-12-19

## Context

In Phase 1 (`ws_interview.py`), voice turns were finalized after a single fixed silence timeout (`1800 ms`), the WebSocket audio consumer discarded audio frames while the session state was `THINKING` or `SPEAKING` (preventing real barge-in), `SessionStateMachine` only incremented `generation_id` on `THINKING`/`PAUSED`/`ENDED` transitions (not `LISTENING`), and low-confidence ASR transcripts were committed directly into the immutable `Evidence` ledger.

Real employee discovery interviews differ from short voice-assistant commands:
1. Employees pause 1.0–2.0 seconds mid-sentence to recall edge cases and exceptions.
2. Speaker playback (when headphones are not worn) can trigger VAD momentarily right after TTS begins.
3. Mixed Hinglish + AP jargon (`PO`, `GRN`, `TDS`, `GST`) requires vocabulary biasing and careful TTS acronym normalization.

## Decision

1. **Three-stage `EndpointingPolicy` (`patient` preset default):**
   - `backchannel_silence_ms = 1200`: emits a non-blocking `backchannel` cue (`"Mm-hmm, take your time..."` / Hinglish / Hindi) without ending the turn.
   - `end_of_speech_ms = 2200`: finalizes the utterance after sustained pause (`0%` premature cutoffs on pauses up to `1.9 s` in `docs/benchmarks/endpointing-v1.md`).
   - `max_turn_seconds = 45.0`: bounds audio accumulation per turn.
2. **Echo-safe Barge-In with Non-Blocking `active_turn_task` Cancellation:**
   - `_audio_consumer` evaluates VAD frames during `THINKING` and `SPEAKING` through `BargeInTracker`, requiring `barge_in_grace_ms = 350` after `tts_start` and `barge_in_min_speech_ms = 250` of sustained speech before interrupting.
   - On barge-in, `ws_interview.py` cancels the in-flight turn task, explicitly calls `machine.invalidate_generation()`, transitions to `LISTENING`, and sends `flush_audio`. `FlushablePlaybackQueue` on the client rejects any out-of-order `tts_start` or PCM chunk below the flushed generation.
3. **Low-Confidence Gate (`asr_min_confidence = 0.35`):**
   - Non-empty transcripts below `asr_min_confidence` emit `clarify_repeat` + spoken repeat prompt and do not write polluted evidence or advance `DialogueManager`.
4. **Domain Vocab Biasing & Pre-TTS Normalization:**
   - `ASRProvider.transcribe` accepts optional `hotwords` (`initial_prompt` + safe post-ASR fuzzy repair via `gnosis.voice.vocab`), while `KokoroTTSProvider` normalizes acronyms and Indian currency symbols via `gnosis.voice.tts_normalizer`.

## Alternatives Considered

- **Short `800–1000 ms` command endpointing:** Rejected; caused `66.67%` premature cutoffs in our synthetic mid-sentence pause sweep (`endpointing-v1.md`).
- **Allowing single-frame barge-in without a grace window:** Rejected; speaker playback frequently leaks transient acoustic spikes into laptop microphones.
- **Replacing client playback timestamps alone without `invalidate_generation()` on `LISTENING`:** Rejected; out-of-order backend chunks could still slip into WebSocket send buffers without backend generation invalidation + task cancellation.

## Consequences

- **Positive:** Zero premature cutoffs on 1.9 s thinking pauses, `0` stale audio chunks across 200 scripted interruptions, cleaner transcripts entering `Evidence`, and natural acronym/rupee pronunciation in TTS.
- **Negative / Tradeoffs:** Adds ~`400 ms` extra end-of-speech wait compared to `1800 ms` (or `+1200 ms` vs a `1000 ms` fast command bot), and requires ~`250 ms` of sustained user speech before barge-in stops agent audio.
