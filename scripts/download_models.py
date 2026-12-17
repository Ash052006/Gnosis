"""Download local Kokoro ONNX TTS model files into the local cache directory."""

from __future__ import annotations

import asyncio
from pathlib import Path

from gnosis.core.config import get_settings
from gnosis.voice.tts_kokoro import ensure_kokoro_files


async def main() -> None:
    settings = get_settings()
    model_path = Path(settings.tts_kokoro_model_path)
    voices_path = Path(settings.tts_kokoro_voices_path)
    print(f"Ensuring Kokoro files at {model_path} and {voices_path}...")
    await ensure_kokoro_files(model_path, voices_path, timeout_seconds=300.0)
    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
