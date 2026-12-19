# Gnosis Endpointing & Barge-In Benchmark (`endpointing-v1`)

- **Generated at:** `2026-12-19T08:40:20.553390+00:00`
- **Platform:** `Darwin arm64`
- **Note:** Endpointing timelines use deterministic synthetic mid-sentence pauses (0.5 s to 1.9 s) to isolate premature cutoff vs. reply latency tradeoffs.

## Endpointing Policy Comparison (3 Settings)

| Preset | Backchannel (ms) | End-of-Speech (ms) | Cases | Premature Cutoffs | Cutoff Rate | Avg Added Latency (ms) | Backchannels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fast` | 700 | 1000 | 6 | 4 | 66.67% | 1000.0 | 5 |
| `balanced` | 1100 | 1700 | 6 | 1 | 16.67% | 1700.0 | 4 |
| `patient` | 1200 | 2200 | 6 | 0 | 0.00% | 2200.0 | 3 |

## Chosen Defaults (`EndpointingPolicy`)
- **Selected preset:** `patient` (`backchannel_silence_ms=1200`, `end_of_speech_ms=2200`, `max_turn_seconds=45.0`).
- **Why:** Achieves **0% premature cutoffs** even across 1.9 s mid-sentence thinking pauses while keeping user engagement via the `1200 ms` backchannel cue.

## Barge-In Stress Test
- **Interruptions tested:** `200`
- **Stale audio chunks emitted after cancellation:** **0** (target: 0)
- **Echo / grace-window false triggers blocked:** `200` / `200`
- **Cancellation latency:** mean `0.0641 ms`, max `1.5460 ms`
