"""Unit tests for every allowed and disallowed SessionStateMachine transition."""

from __future__ import annotations

import pytest

from gnosis.interview.state_machine import (
    ALLOWED_TRANSITIONS,
    InvalidStateTransitionError,
    SessionState,
    SessionStateMachine,
)


@pytest.mark.parametrize("from_state", list(SessionState))
@pytest.mark.parametrize("to_state", list(SessionState))
def test_every_state_transition_pair(
    from_state: SessionState,
    to_state: SessionState,
) -> None:
    machine = SessionStateMachine(initial_state=from_state)
    initial_gen = machine.generation_id
    allowed = ALLOWED_TRANSITIONS[from_state]

    if to_state in allowed:
        new_gen = machine.transition(to_state)
        assert machine.state == to_state
        if to_state in {SessionState.THINKING, SessionState.PAUSED, SessionState.ENDED}:
            assert new_gen == initial_gen + 1
        else:
            assert new_gen == initial_gen
    else:
        with pytest.raises(InvalidStateTransitionError):
            machine.transition(to_state)
        assert machine.state == from_state
        assert machine.generation_id == initial_gen


def test_generation_invalidation_marks_older_generations_stale() -> None:
    machine = SessionStateMachine(SessionState.IDLE)
    g1 = machine.transition(SessionState.THINKING)
    assert not machine.is_stale(g1)

    g2 = machine.invalidate_generation()
    assert g2 == g1 + 1
    assert machine.is_stale(g1)
    assert not machine.is_stale(g2)
