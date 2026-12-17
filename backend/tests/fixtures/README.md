# Test Audio Fixtures

All files in this directory are **SYNTHETIC** fixtures generated for deterministic automated tests (never fabricated human recordings).

- `synthetic_ap_turn_16k.wav` (**SYNTHETIC**): 16 kHz, 16-bit signed mono PCM WAV synthesized with `kokoro-onnx` (`Kokoro-82M`) for testing VAD, ASR, and the WebSocket `/ws/interview` pipeline without a live microphone.
