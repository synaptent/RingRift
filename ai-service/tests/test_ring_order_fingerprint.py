"""Ordered parity keys in TS order. Python stores the reverse."""

import pytest

from app.db.replay_serialization import _compute_state_hash
from app.models import GamePhase, GameStatus, Position, RingStack
from app.rules.core import hash_game_state
from app.training.initial_state import create_initial_state


def position(top_first):
    state = create_initial_state()
    state.board.stacks["1,2"] = RingStack(
        position=Position(x=1, y=2),
        rings=top_first[::-1],
        stackHeight=len(top_first),
        capHeight=1,
        controllingPlayer=1,
    )
    return state


@pytest.mark.parametrize(
    "first,second", [([1, 2, 1], [1, 2, 2]), ([1, 2, 2, 1], [1, 2, 1, 2])]
)
def test_buried_rings(first, second):
    a, b = position(first), position(second)
    assert hash_game_state(a) != hash_game_state(b)
    assert _compute_state_hash(a) != _compute_state_hash(b)


def test_cursor_and_terminal_seat():
    state = position([1, 2, 1, 2])
    state.current_phase = GamePhase.MOVEMENT
    before = _compute_state_hash(state)
    state.must_move_from_stack_key = "1,2"
    assert before != _compute_state_hash(state)
    state.current_phase = GamePhase.GAME_OVER
    state.game_status = GameStatus.COMPLETED
    state.winner = 1
    first = _compute_state_hash(state)
    state.winner = 2
    assert first != _compute_state_hash(state)


def test_snapshot_must_agree_even_with_matching_v1_hash():
    from app.db.replay_serialization import _simple_hash
    from app.db.validation import _matches_snapshot
    from app.rules.core import legacy_game_fingerprint

    state = position([1, 2, 1])
    other = position([1, 2, 2])
    old = _simple_hash(legacy_game_fingerprint(state))
    assert old == _simple_hash(legacy_game_fingerprint(other))
    for digest in (old, _compute_state_hash(state), None):
        assert _matches_snapshot({"hash": digest}, state, state)
        assert not _matches_snapshot({"hash": digest}, state, other)
    assert not _matches_snapshot({"hash": "corrupt"}, state, state)
