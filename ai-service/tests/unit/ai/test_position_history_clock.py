"""Rebuilding earlier positions counts against the move's own time."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from app.ai import (
    descent_ai,
    mcts_ai,
    position_history as ph,
)
from app.ai.canonical_move_encoding import encode_move_for_board, get_encoder_for_board
from app.ai.descent_ai import DescentAI
from app.ai.mcts_ai import MCTSAI
from app.ai.neural_net import NeuralNetAI
from app.models import AIConfig, BoardType
from app.rules.default_engine import DefaultRulesEngine
from app.training.initial_state import create_initial_state

THINK = 2.0  # seconds
STEP = 0.05  # each look at the clock


class _Clock:
    """Time that passes only when someone looks, or when a rebuild says so."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.looks = 0

    def __call__(self) -> float:
        self.looks += 1
        self.now += STEP
        return self.now


class _Network:
    """Every position is even; a rebuild takes ``seconds`` (None: the option is off)."""

    def __init__(self, clock: _Clock, seconds: float | None) -> None:
        self.clock, self.seconds = clock, seconds

    def begin_search(self, state):
        if self.seconds is None:
            return 0.0
        self.clock.now += self.seconds
        return self.seconds

    def evaluate_batch(self, states, value_head=None):
        size = get_encoder_for_board(states[0].board.type).policy_size
        return [0.0] * len(states), np.full((len(states), size), 1 / size, dtype=np.float32)

    @staticmethod
    def encode_move(move, board):
        return encode_move_for_board(move, board)


@pytest.mark.parametrize(("limit", "spent", "left"), [
    (2.0, 0.0, 2.0),
    (2.0, 0.5, 1.5),
    (2.0, 1.99, ph.MIN_SEARCH_SECONDS),
    (2.0, 9.0, ph.MIN_SEARCH_SECONDS),
    (0.01, 9.0, 0.01),
    (0.0, 0.0, 0.0),
])
def test_time_left(limit, spent, left) -> None:
    assert ph.time_left(limit, spent) == pytest.approx(left)


@pytest.mark.parametrize("mode", [None, "blank", "copies"])
def test_the_network_reports_no_time_while_real_positions_are_off(monkeypatch, mode) -> None:
    nn = NeuralNetAI(1, AIConfig(difficulty=6, network_history=mode))
    monkeypatch.setattr(sys.modules[NeuralNetAI.begin_search.__module__].time, "perf_counter", lambda: pytest.fail("the clock was read"))
    assert ph.begin_search(nn, create_initial_state(BoardType.SQUARE8, 2)) == 0.0


def test_the_network_reports_the_rebuilding_but_not_its_loading(monkeypatch) -> None:
    nn, now = NeuralNetAI(1, AIConfig(difficulty=6, network_history="real")), [50.0]

    def takes(seconds):
        def work(*args, **kwargs):
            now[0] += seconds
        return work

    monkeypatch.setattr(sys.modules[NeuralNetAI.begin_search.__module__].time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(nn, "_ensure_model_initialized", takes(30.0))
    monkeypatch.setattr(ph.PositionHistory, "begin", takes(0.25))
    assert ph.begin_search(nn, create_initial_state(BoardType.SQUARE8, 2)) == pytest.approx(0.25)


def test_a_network_without_the_option_costs_nothing() -> None:
    class Old:
        def begin_search(self, state) -> None: ...

    assert ph.begin_search(None, None) == ph.begin_search(object(), None) == ph.begin_search(Old(), None) == 0.0


def _search(monkeypatch, cls, module, clock_name, incremental, seconds) -> tuple[int, float]:
    """Looks at the clock and seconds from the start of the move to its end."""
    clock = _Clock()
    monkeypatch.setattr(module.time, clock_name, clock)
    player = cls(1, AIConfig(difficulty=6, think_time=int(THINK * 1000), randomness=0, rngSeed=1,
                             use_neural_net=False, use_incremental_search=incremental))
    player.neural_net = _Network(clock, seconds)
    state = create_initial_state(BoardType.SQUARE8, 2)
    started = clock.now
    move = player.select_move(state)
    assert move is not None
    assert any(move.to == m.to for m in DefaultRulesEngine().get_valid_moves(state, 1))
    return clock.looks, clock.now - started


@pytest.mark.parametrize("incremental", [True, False])
@pytest.mark.parametrize(("cls", "module", "clock_name"), [
    (MCTSAI, mcts_ai, "monotonic"),
    (DescentAI, descent_ai, "time"),
])
def test_the_move_ends_at_the_same_time_with_and_without_rebuilding(monkeypatch, cls, module, clock_name, incremental) -> None:
    off, off_time = _search(monkeypatch, cls, module, clock_name, incremental, None)
    zero, zero_time = _search(monkeypatch, cls, module, clock_name, incremental, 0.0)
    real, real_time = _search(monkeypatch, cls, module, clock_name, incremental, 0.5)
    assert (zero, zero_time) == (off, off_time)
    assert real < off
    assert real_time == pytest.approx(off_time, abs=3 * STEP)
