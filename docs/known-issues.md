# Known Issues (Phase 1 — Voice Interview Thin Slice)

This document lists honestly what is still crude in Phase 1 and deferred to Phases 3–4:

1. **Topic script with basic follow-up (`DialogueManager v0.2`):** The LLM now decides whether a topic was answered or needs follow-up probing (up to 3 turns per topic) across 5 fixed topics (`role → steps → exceptions → handoffs → tools`), without full entity-graph gap coverage (deferred to Phase 3).
2. **Simple silence endpointing & no mid-turn barge-in yet:** Audio is finalized after `GNOSIS_VAD_SILENCE_MS` (default `1800 ms`, min speech `300 ms`) or manual `end_of_speech`. Kokoro now streams 100 ms PCM chunks sentence-by-sentence, while full long-pause backchannels and acoustic barge-in echo defenses are deferred to Phase 4.
3. **No Hinglish ASR vocabulary biasing or fuzzy correction yet:** General Whisper models (`small`) occasionally misspell domain acronyms (`PO`, `GRN`, `ERP`) or Devanagari/Romanize Hinglish inconsistently; systematic WER/CER evaluation and domain biasing belong to Phase 4.
4. **Kokoro-82M Hinglish / Devanagari text normalization:** Kokoro handles English (`en-us`) and Devanagari Hindi (`hi`), but raw mixed-script Hinglish (Roman Hindi words inside English sentences) or unexpanded acronyms (`PO`, `GRN`) can sound awkward without speech text normalization (Phase 4).
5. **Docker on macOS cannot use Apple Metal (`mlx-whisper`):** Inside Docker Linux containers on macOS, `faster-whisper` runs on CPU (`int8`); `mlx-whisper` requires running the backend natively on macOS via `uv`.
6. **Development tenant/interview endpoints are unauthenticated:** `POST /api/v1/tenants` and `X-Tenant-Id` headers are temporary Phase 1 dev scaffolding until OIDC + RBAC land in Phase 6 / Phase 9.
