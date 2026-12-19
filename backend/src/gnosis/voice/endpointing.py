"""Patient interview endpointing, backchannel timing, and echo-safe barge-in tracking."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, Field

from gnosis.interview.state_machine import SessionStateMachine
from gnosis.voice.base import TTSChunk


class EndpointingAction(StrEnum):
    """Action emitted after advancing endpointing state on a frame."""

    CONTINUE = "continue"
    BACKCHANNEL = "backchannel"
    END_OF_SPEECH = "end_of_speech"
    MAX_TURN_REACHED = "max_turn_reached"


class EndpointingPolicy(BaseModel):
    """Configurable interview endpointing and echo-safe barge-in parameters."""

    backchannel_silence_ms: int = Field(default=1200, ge=300, le=5000)
    end_of_speech_ms: int = Field(default=2200, ge=600, le=10000)
    min_speech_ms: int = Field(default=300, ge=100, le=3000)
    max_turn_seconds: float = Field(default=45.0, ge=5.0, le=300.0)
    barge_in_grace_ms: int = Field(default=350, ge=0, le=3000)
    barge_in_min_speech_ms: int = Field(default=250, ge=50, le=2000)

    @classmethod
    def preset(cls, name: str) -> EndpointingPolicy:
        """Return one of the named tuning presets ('fast', 'balanced', 'patient')."""
        presets: dict[str, EndpointingPolicy] = {
            "fast": cls(backchannel_silence_ms=700, end_of_speech_ms=1000),
            "balanced": cls(backchannel_silence_ms=1100, end_of_speech_ms=1700),
            "patient": cls(backchannel_silence_ms=1200, end_of_speech_ms=2200),
        }
        if name not in presets:
            msg = f"Unknown endpointing preset '{name}'; expected one of {tuple(presets)}"
            raise ValueError(msg)
        return presets[name]


@dataclass
class EndpointingTracker:
    """Deterministic tracker for long thinking pauses, backchannels, and turn limits."""

    policy: EndpointingPolicy
    speech_active: bool = False
    speech_ms: float = 0.0
    total_turn_ms: float = 0.0
    silence_ms: float = 0.0
    backchannel_sent: bool = False

    def reset(self) -> None:
        self.speech_active = False
        self.speech_ms = 0.0
        self.total_turn_ms = 0.0
        self.silence_ms = 0.0
        self.backchannel_sent = False

    def step(self, *, is_speech: bool, frame_ms: float) -> EndpointingAction:
        """Advance state by one audio frame and decide whether turn ends or backchannels."""
        if is_speech:
            self.speech_active = True
            self.speech_ms += frame_ms
            self.total_turn_ms += frame_ms
            self.silence_ms = 0.0
            self.backchannel_sent = False
            if self.total_turn_ms >= self.policy.max_turn_seconds * 1000.0:
                return EndpointingAction.MAX_TURN_REACHED
            return EndpointingAction.CONTINUE

        if not self.speech_active:
            return EndpointingAction.CONTINUE

        self.total_turn_ms += frame_ms
        self.silence_ms += frame_ms
        if self.total_turn_ms >= self.policy.max_turn_seconds * 1000.0:
            return EndpointingAction.MAX_TURN_REACHED

        if (
            self.speech_ms >= self.policy.min_speech_ms
            and self.silence_ms >= self.policy.end_of_speech_ms
        ):
            return EndpointingAction.END_OF_SPEECH

        if (
            not self.backchannel_sent
            and self.speech_ms >= self.policy.min_speech_ms
            and self.silence_ms >= self.policy.backchannel_silence_ms
        ):
            self.backchannel_sent = True
            return EndpointingAction.BACKCHANNEL

        return EndpointingAction.CONTINUE


@dataclass
class BargeInTracker:
    """Echo- and false-trigger-resistant detector for user interruption during agent output."""

    policy: EndpointingPolicy
    agent_started_at_ms: float | None = None
    consecutive_speech_ms: float = 0.0

    def notify_agent_speaking(self, now_ms: float) -> None:
        """Mark the timestamp when TTS playback began to enforce echo grace window."""
        self.agent_started_at_ms = now_ms
        self.consecutive_speech_ms = 0.0

    def reset(self) -> None:
        self.agent_started_at_ms = None
        self.consecutive_speech_ms = 0.0

    def step(self, *, is_speech: bool, frame_ms: float, now_ms: float) -> bool:
        """Return True only when sustained speech outside grace window confirms barge-in."""
        if not is_speech:
            self.consecutive_speech_ms = 0.0
            return False
        if (
            self.agent_started_at_ms is not None
            and (now_ms - self.agent_started_at_ms) < self.policy.barge_in_grace_ms
        ):
            # Ignore echo/transient spikes immediately after agent audio starts.
            self.consecutive_speech_ms = 0.0
            return False

        self.consecutive_speech_ms += frame_ms
        if self.consecutive_speech_ms >= self.policy.barge_in_min_speech_ms:
            self.consecutive_speech_ms = 0.0
            return True
        return False


def still_thinking_cue(language: str) -> str:
    """Short non-intrusive backchannel cue when an employee pauses to think."""
    if language == "hinglish":
        return "Haan, aaram se soch kar batayein..."
    if language.startswith("hi"):
        return "जी, आराम से सोचकर बताएं..."
    return "Mm-hmm, take your time..."


def low_confidence_repeat_prompt(language: str) -> str:
    """Polite repeat/clarification request when ASR confidence is below threshold."""
    if language == "hinglish":
        return "Sorry, awaaz thodi unclear thi—kya aap apni baat ek baar aur repeat kar sakte hain?"
    if language.startswith("hi"):
        return "क्षमा करें, आवाज़ स्पष्ट नहीं थी—क्या आप कृपया फिर से दोहरा सकते हैं?"
    return "Sorry, I didn't catch that clearly—could you please repeat that?"


async def stream_tts_with_generation_guard(
    chunks: AsyncIterator[TTSChunk],
    *,
    machine: SessionStateMachine,
    gen_id: int,
    on_start: Callable[[int, int], Awaitable[None]],
    on_chunk: Callable[[bytes, int], Awaitable[None]],
) -> tuple[bool, int]:
    """Stream TTS chunks while guaranteeing zero stale chunks after generation invalidation.

    Returns ``(tts_started, emitted_chunks)``.
    """
    tts_started = False
    emitted_chunks = 0
    async for chunk in chunks:
        if machine.is_stale(gen_id):
            break
        if not chunk.audio_pcm:
            continue
        if not tts_started:
            if machine.is_stale(gen_id):
                break
            await on_start(gen_id, chunk.sample_rate)
            tts_started = True
        if machine.is_stale(gen_id):
            break
        await on_chunk(chunk.audio_pcm, gen_id)
        emitted_chunks += 1
    return tts_started, emitted_chunks
