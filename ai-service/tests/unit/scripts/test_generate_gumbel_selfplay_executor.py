"""Regression tests for move_executor cleanup and timeout handling in generate_gumbel_selfplay."""

from __future__ import annotations

import concurrent.futures
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import scripts.generate_gumbel_selfplay as ggs
from app.models import GameStatus


class _FakeState:
    def __init__(self) -> None:
        self.game_status = GameStatus.ACTIVE
        self.current_player = 1
        self.winner = None
        self.players = []
        self.board = SimpleNamespace(stacks={})
        self.current_phase = SimpleNamespace(value="ring_placement")

    def copy(self, deep: bool = True):
        return self


class _FakeEnv:
    def __init__(self, *, legal_moves_exc: BaseException | None = None) -> None:
        self._state = _FakeState()
        self._legal_moves_exc = legal_moves_exc

    def reset(self, seed: int | None = None):
        return self._state

    def legal_moves(self):
        if self._legal_moves_exc is not None:
            raise self._legal_moves_exc
        return ["m1", "m2"]


def test_generate_game_shuts_down_executor_on_loop_exception() -> None:
    """Any exception inside the game loop must still shut down move_executor."""
    shutdown_calls: list[tuple[bool, bool]] = []

    class _TrackingExecutor:
        def __init__(self, max_workers: int = 1) -> None:
            self.max_workers = max_workers

        def submit(self, fn, *args, **kwargs):
            raise AssertionError("submit should not be reached when legal_moves raises")

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))

    config = ggs.GumbelSelfplayConfig(board_type="square8", num_players=2, seed=42, max_moves=5)
    env = _FakeEnv(legal_moves_exc=RuntimeError("env crashed"))
    ai_players = {1: SimpleNamespace(player_number=1), 2: SimpleNamespace(player_number=2)}

    with (
        patch.object(concurrent.futures, "ThreadPoolExecutor", _TrackingExecutor),
        patch("app.rules.core.compute_progress_snapshot", return_value={"S": 0, "markers": 0, "collapsed": 0, "eliminated": 0}),
        pytest.raises(RuntimeError, match="env crashed"),
    ):
        ggs.generate_game(env, ai_players, config, game_idx=0)

    assert shutdown_calls == [(False, True)]


def test_generate_game_handles_timeout_and_shuts_down_executor() -> None:
    """Per-move timeout must stop the game with search_time_limit and shut down move_executor."""
    shutdown_calls: list[tuple[bool, bool]] = []

    class _DistinctFuturesTimeout(Exception):
        pass

    class _TimeoutFuture:
        def result(self, timeout=None):
            raise _DistinctFuturesTimeout("search hung")

    class _TrackingExecutor:
        def __init__(self, max_workers: int = 1) -> None:
            self.max_workers = max_workers

        def submit(self, fn, *args, **kwargs):
            return _TimeoutFuture()

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))

    config = ggs.GumbelSelfplayConfig(board_type="square8", num_players=2, seed=42, max_moves=5)
    env = _FakeEnv()
    ai_players = {1: SimpleNamespace(player_number=1), 2: SimpleNamespace(player_number=2)}

    with (
        patch.object(concurrent.futures, "ThreadPoolExecutor", _TrackingExecutor),
        patch.object(concurrent.futures, "TimeoutError", _DistinctFuturesTimeout),
        patch.object(ggs, "EXPLORATION_NOISE_PROB", 0.0),
        patch("app.rules.core.compute_progress_snapshot", return_value={"S": 0, "markers": 0, "collapsed": 0, "eliminated": 0}),
    ):
        result = ggs.generate_game(env, ai_players, config, game_idx=0)

    assert result.stopped == "search_time_limit"
    assert shutdown_calls == [(False, True)]
