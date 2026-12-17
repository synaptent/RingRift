"""Descent: running out of time in the middle of expanding a new node.

The expansion loop stopped at the deadline and then stored and returned the
node's running best value. When the deadline hit before any child was
evaluated, that value was the +/-inf sentinel: the node went into the
transposition table with no children, and +inf (an opponent node) reached our
side as a fake forced win. RingRift turns contain many single-move steps
(no_line_action, no_territory_action, ...), so the sentinel could climb to the
root and decide the move. A half-expanded node also lost its unexpanded moves
for every later iteration.

Now a node cut short by the deadline is not stored and returns the position's
static evaluation, as the deadline check at the top of the function does.
"""

from __future__ import annotations

import math

import pytest

import app.ai.descent_ai as descent_mod
from app.ai.descent_ai import DescentAI
from app.models import AIConfig, BoardType
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


class _Clock:
    """Fake clock: 0 until `tripped`, then far past any deadline."""

    def __init__(self) -> None:
        self.tripped = False

    def __call__(self) -> float:
        return 1000.0 if self.tripped else 0.0


def _ai(player: int) -> DescentAI:
    cfg = AIConfig(difficulty=6, think_time=500, randomness=0.0, rngSeed=1, use_neural_net=False)
    ai = DescentAI(player, cfg)
    ai.neural_net = None
    return ai


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    c = _Clock()
    monkeypatch.setattr(descent_mod.time, "time", c)
    return c


@pytest.mark.parametrize("player", [1, 2])
def test_legacy_expansion_cut_by_deadline_returns_finite_and_is_not_stored(
    clock: _Clock, player: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    ai = _ai(player)
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    real_apply = ai.rules_engine.apply_move

    def apply_and_trip(s, m):
        out = real_apply(s, m)
        clock.tripped = True  # the deadline passes while the first child is built
        return out

    monkeypatch.setattr(ai.rules_engine, "apply_move", apply_and_trip)
    val = ai._descent_iteration(state, depth=0, deadline=500.0)

    assert math.isfinite(val)
    assert ai.transposition_table.get(ai._get_state_key(state)) is None


@pytest.mark.parametrize("player", [1, 2])
def test_incremental_expansion_cut_by_deadline_returns_finite_and_is_not_stored(
    clock: _Clock, player: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    ai = _ai(player)
    state = MutableGameState.from_immutable(
        create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    )
    real_make = state.make_move

    def make_and_trip(m):
        undo = real_make(m)
        clock.tripped = True
        return undo

    monkeypatch.setattr(state, "make_move", make_and_trip)
    val = ai._descent_iteration_mutable(state, depth=0, deadline=500.0)

    assert math.isfinite(val)
    assert ai.transposition_table.get(descent_mod.tt_key(state, state.zobrist_hash)) is None
