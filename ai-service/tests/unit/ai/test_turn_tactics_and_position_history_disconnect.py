"""Regression tests for disconnect cancellation propagation in turn_tactics and position_history."""

from __future__ import annotations

import time

import numpy as np
import pytest

from app.ai import position_history, turn_tactics
from app.ai.turn_budget import cancellation_signal
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state


def _play_moves(n: int):
    state = create_initial_state(BoardType.SQUARE8, 2)
    for _ in range(n):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            assert req is not None
            move = GameEngine.synthesize_bookkeeping_move(req, state)
        state = GameEngine.apply_move(state, move, trace_mode=True)
    return state


def test_turn_tactics_search_turn_aborts_immediately_on_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_search_turn / find_turn_win must raise TimeoutError on cancellation instead of burning until deadline."""
    state = create_initial_state(BoardType.SQUARE8, 2)
    apply_calls = 0
    real_apply = GameEngine.apply_move

    with cancellation_signal() as stop:
        def counting_apply(s, m, **kwargs):
            nonlocal apply_calls
            apply_calls += 1
            stop.set()
            return real_apply(s, m, **kwargs)

        monkeypatch.setattr(GameEngine, "apply_move", staticmethod(counting_apply))
        with pytest.raises(TimeoutError, match="search was cancelled"):
            turn_tactics.find_turn_win(state, 1, deadline=time.time() + 0.3, node_limit=20000)

    assert apply_calls == 1


def test_turn_tactics_turn_end_verdict_aborts_on_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """turn_end_verdict must raise TimeoutError on cancellation instead of returning None or continuing."""
    state = create_initial_state(BoardType.SQUARE8, 2)
    move = GameEngine.get_valid_moves(state, 1)[0]
    after = GameEngine.apply_move(state, move, trace_mode=True)

    with cancellation_signal() as stop:
        stop.set()
        with pytest.raises(TimeoutError, match="search was cancelled"):
            turn_tactics.turn_end_verdict(after, 1, deadline=time.time() + 0.3)


def test_turn_tactics_finish_forced_steps_aborts_on_disconnect() -> None:
    """finish_forced_steps must raise TimeoutError when cancelled."""
    state = create_initial_state(BoardType.SQUARE8, 2)
    with cancellation_signal() as stop:
        stop.set()
        with pytest.raises(TimeoutError, match="search was cancelled"):
            turn_tactics.finish_forced_steps(state, 1)


def test_turn_tactics_expired_deadline_without_cancel_still_returns_none() -> None:
    """Negative control: ordinary deadline expiry without cancellation still returns None."""
    state = create_initial_state(BoardType.SQUARE8, 2)
    assert turn_tactics.find_turn_win(state, 1, deadline=time.time() - 1.0) is None
    assert turn_tactics.turn_end_verdict(state, 1, deadline=time.time() - 1.0) is None


def test_position_history_replay_aborts_on_disconnect_without_retry_or_failed_stat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PositionHistory._replay must re-raise TimeoutError on disconnect instead of retrying trace_mode=False."""
    state = _play_moves(4)
    apply_calls = 0
    real_apply = GameEngine.apply_move

    def encode(s):
        return np.full((1, 2, 2), float(len(s.move_history)), dtype=np.float32), np.zeros((1,), dtype=np.float32)

    hist = position_history.PositionHistory(encode, length=3)

    with cancellation_signal() as stop:
        def interrupt_apply(s, m, **kwargs):
            nonlocal apply_calls
            apply_calls += 1
            stop.set()
            return real_apply(s, m, **kwargs)

        monkeypatch.setattr(GameEngine, "apply_move", staticmethod(interrupt_apply))
        with pytest.raises(TimeoutError, match="search was cancelled"):
            hist.begin(state)

    assert apply_calls == 1
    assert hist.stats["failed_replays"] == 0


def test_position_history_frame_replay_aborts_on_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PositionHistory._frame must raise TimeoutError when cancelled during multi-step path replay."""
    root = create_initial_state(BoardType.SQUARE8, 2)
    child = _play_moves(3)

    def encode(s):
        return np.full((1, 2, 2), float(len(s.move_history)), dtype=np.float32), np.zeros((1,), dtype=np.float32)

    hist = position_history.PositionHistory(encode, length=3)
    hist.begin(root)

    apply_calls = 0
    real_apply = GameEngine.apply_move
    with cancellation_signal() as stop:
        def interrupt_apply(s, m, **kwargs):
            nonlocal apply_calls
            apply_calls += 1
            stop.set()
            return real_apply(s, m, **kwargs)

        monkeypatch.setattr(GameEngine, "apply_move", staticmethod(interrupt_apply))
        with pytest.raises(TimeoutError, match="search was cancelled"):
            hist.frames(child, encode(child)[0])

    assert apply_calls == 1


def test_position_history_ordinary_replay_error_still_falls_back_to_blanks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control: ordinary ValueError during replay still falls back to blank frames as documented."""
    state = _play_moves(2)

    def encode(s):
        return np.full((1, 2, 2), float(len(s.move_history)), dtype=np.float32), np.zeros((1,), dtype=np.float32)

    hist = position_history.PositionHistory(encode, length=2)
    monkeypatch.setattr(GameEngine, "apply_move", staticmethod(lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad"))))
    hist.begin(state)
    assert hist.stats["failed_replays"] == 1
