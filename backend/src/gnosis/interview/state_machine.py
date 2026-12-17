"""Explicit session state machine with generation_id tracking for stale-output dropping."""

from __future__ import annotations

from enum import StrEnum


class SessionState(StrEnum):
    """Allowed live interview session states."""

    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    PAUSED = "PAUSED"
    ENDED = "ENDED"


ALLOWED_TRANSITIONS: dict[SessionState, frozenset[SessionState]] = {
    SessionState.IDLE: frozenset(
        {
            SessionState.LISTENING,
            SessionState.THINKING,
            SessionState.PAUSED,
            SessionState.ENDED,
        }
    ),
    SessionState.LISTENING: frozenset(
        {
            SessionState.THINKING,
            SessionState.PAUSED,
            SessionState.ENDED,
        }
    ),
    SessionState.THINKING: frozenset(
        {
            SessionState.SPEAKING,
            SessionState.LISTENING,
            SessionState.PAUSED,
            SessionState.ENDED,
        }
    ),
    SessionState.SPEAKING: frozenset(
        {
            SessionState.LISTENING,
            SessionState.THINKING,
            SessionState.PAUSED,
            SessionState.ENDED,
        }
    ),
    SessionState.PAUSED: frozenset(
        {
            SessionState.LISTENING,
            SessionState.THINKING,
            SessionState.ENDED,
        }
    ),
    SessionState.ENDED: frozenset(),
}


class InvalidStateTransitionError(ValueError):
    """Raised when attempting a transition disallowed by ALLOWED_TRANSITIONS."""


class SessionStateMachine:
    """Enforces valid session transitions and increments generation_id to drop stale responses."""

    def __init__(self, initial_state: SessionState = SessionState.IDLE) -> None:
        self._state: SessionState = initial_state
        self._generation_id: int = 0

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def generation_id(self) -> int:
        return self._generation_id

    def transition(self, target: SessionState) -> int:
        """Transition to target state or raise InvalidStateTransitionError."""
        allowed = ALLOWED_TRANSITIONS[self._state]
        if target not in allowed:
            msg = f"Illegal session state transition: {self._state.value} -> {target.value}"
            raise InvalidStateTransitionError(msg)

        self._state = target
        if target in {SessionState.THINKING, SessionState.PAUSED, SessionState.ENDED}:
            self._generation_id += 1
        return self._generation_id

    def invalidate_generation(self) -> int:
        """Increment generation_id so in-flight responses are treated as stale."""
        self._generation_id += 1
        return self._generation_id

    def is_stale(self, generation_id: int) -> bool:
        """Return True if generation_id is older than the active generation."""
        return generation_id != self._generation_id
