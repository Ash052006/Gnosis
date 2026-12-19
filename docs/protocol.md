# Gnosis WebSocket Interview Protocol (`v1.0`)

Endpoint: `ws://<host>/ws/interview?tenant_id=<uuid>&interview_id=<uuid>`

All JSON control messages carry `"protocol_version": "1.0"`.

## Connection & Consent Gate
1. Client connects with `tenant_id` and `interview_id` query parameters.
2. Server enforces PostgreSQL Row-Level Security (`app.current_tenant_id = tenant_id`) and checks `consent_records`.
3. If accepted consent does not exist, server sends an `error` frame with `"code": "CONSENT_REQUIRED"` and closes with WebSocket code `1008`.
4. Otherwise server sends `session_ready`.

## Client → Server Frames

### JSON Text Frames
| `type` | Fields | Description |
| --- | --- | --- |
| `start` | — | Requests the opening interview question (`IDLE -> THINKING -> SPEAKING -> LISTENING`). |
| `text_input` | `text: string` | Typed-input fallback; skips VAD/ASR and passes `text` directly to `DialogueManager`. |
| `end_of_speech` | — | Optional explicit signal to finalize buffered PCM audio immediately. |
| `pause` | — | Pauses session (`-> PAUSED`), increments `generation_id`, emits `flush_audio`. |
| `resume` | — | Resumes paused session (`PAUSED -> LISTENING`). |
| `skip` | — | Skips current topic (`DialogueManager` advances without recording an answer). |
| `stop` | — | Ends interview (`-> ENDED`), persists closing state, and closes connection. |

### Binary Frames
- Raw **16 kHz, 16-bit signed little-endian mono PCM** audio captured by browser `AudioWorklet`.
- Server buffers incoming frames in a bounded queue (`GNOSIS_VOICE_QUEUE_MAXSIZE`) and bounded utterance buffer (max 60 s).

## Server → Client Frames

### JSON Text Frames
| `type` | Fields | Description |
| --- | --- | --- |
| `session_ready` | `interview_id`, `state`, `generation_id` | Sent once after consent verification. |
| `state_change` | `state`, `generation_id` | Emitted on every `SessionStateMachine` transition (`IDLE`, `LISTENING`, `THINKING`, `SPEAKING`, `PAUSED`, `ENDED`). |
| `user_caption` | `text`, `language`, `asr_confidence`, `turn_index` | Transcript of interviewee utterance (from ASR or `text_input`). |
| `agent_caption` | `text`, `language`, `topic`, `generation_id`, `turn_index`, `ended` | Interviewer question or closing text. |
| `tts_start` | `generation_id`, `sample_rate`, `channels`, `sample_width_bytes` | Precedes binary TTS PCM frames for `generation_id`. |
| `tts_end` | `generation_id` | Signals all TTS binary frames for `generation_id` were sent. |
| `flush_audio` | `generation_id` | Instructs client to drop queued playback audio from stale generations (`<= generation_id`). |
| `backchannel` | `text`, `language` | Short patient listening cue emitted after `GNOSIS_VAD_BACKCHANNEL_SILENCE_MS` pause without ending turn. |
| `clarify_repeat` | `text`, `language`, `asr_confidence`, `generation_id` | Polite repeat prompt when ASR confidence is below `GNOSIS_ASR_MIN_CONFIDENCE` (does not persist corrupt evidence). |
| `timing` | `generation_id`, `end_of_speech_ms`, `asr_ms`, `llm_first_token_ms`, `tts_first_chunk_ms`, `total_ms` | Per-turn latency breakdown. |
| `error` | `code`, `message` | Structured error (`CONSENT_REQUIRED`, `NOT_FOUND`, `INVALID_STATE`, `BAD_MESSAGE`). |

### Binary Frames
- Synthesized **16-bit signed little-endian mono PCM** audio chunks at the `sample_rate` announced in `tts_start` (24 kHz for Kokoro).
- Server stops sending immediately if `generation_id` becomes stale (`pause`, `stop`, or barge-in).
