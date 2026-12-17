# Service Level Objectives (SLOs)

> **Policy:** Targets remain intentionally blank until measured baselines are recorded on documented hardware in `docs/benchmarks/`. Never invent targets without baseline measurements.

| Metric | Definition | Scope | Target | Measurement Method |
| --- | --- | --- | --- | --- |
| Interview turn latency | End-of-speech (VAD/endpointing) to first synthesized TTS audio chunk played on client (`p50`, `p95`, `p99`) | Voice interview turn |  | Per-turn stage timestamps (`end_of_speech`, `asr_done`, `llm_first_token`, `tts_first_chunk`) |
| Ingestion lag | Time from source event availability/sync trigger to minimized canonical event persistence | Read-only connectors |  | Sync run start vs completion timestamps and source watermark delta |
| Extraction freshness | Time from interview completion (or new evidence arrival) to updated graph projection availability | Extraction pipeline |  | Outbox event enqueue time to graph projection commit timestamp |
| Job success rate | Percentage of enqueued durable jobs completing without moving to `job_dead_letters` within retry limit | Background worker |  | `jobs` vs `job_dead_letters` counts over rolling window |
