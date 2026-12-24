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
from types import SimpleNamespace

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


class _SlowNetwork:
    """A clock that only the scoring moves on, by 0.02 s for each position."""

    def __init__(self, ai: DescentAI, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 0.0
        self.fixed = 0.0
        self.calls: list[int] = []
        ai.neural_net = object()
        monkeypatch.setattr(ai, "_batch_evaluate_positions", self.score)
        monkeypatch.setattr(ai, "_move_probabilities", lambda state, moves: {})
        monkeypatch.setattr(ai, "evaluate_position", lambda state: 0.5)
        monkeypatch.setattr(ai, "_evaluate_mutable", lambda state: 0.5)
        monkeypatch.setattr(descent_mod.time, "time", lambda: self.now)

    def score(self, states) -> list[float]:
        self.calls.append(len(states))
        self.now += self.fixed + 0.02 * len(states)
        return [0.0] * len(states)


def _open(ai: DescentAI, incremental: bool, depth: int, deadline: float, board=BoardType.SQUARE8, players=2):
    state = create_initial_state(board_type=board, num_players=players)
    if incremental:
        mutable = MutableGameState.from_immutable(state)
        value = ai._descent_iteration_mutable(mutable, depth=depth, deadline=deadline)
        key = descent_mod.tt_key(mutable, mutable.zobrist_hash)
    else:
        value = ai._descent_iteration(state, depth=depth, deadline=deadline)
        key = ai._get_state_key(state)
    return value, ai.transposition_table.get(key)


@pytest.mark.parametrize("incremental", [False, True])
def test_scoring_that_does_not_fit_stops_soon_after_the_deadline(incremental, monkeypatch) -> None:
    ai = _ai(1)
    network = _SlowNetwork(ai, monkeypatch)
    ai._seconds_per_child = 0.02
    value, stored = _open(ai, incremental, depth=1, deadline=1.0)

    assert 1.0 <= network.now <= 1.0 + descent_mod.SECONDS_BETWEEN_CLOCK_CHECKS
    assert value == 0.5 and stored is None


@pytest.mark.parametrize("incremental", [False, True])
def test_root_gets_all_its_scores_even_past_the_deadline(incremental, monkeypatch) -> None:
    ai = _ai(1)
    network = _SlowNetwork(ai, monkeypatch)
    ai._seconds_per_child = 0.02
    _, stored = _open(ai, incremental, depth=0, deadline=1.0)

    assert network.now > 1.0 and len(network.calls) == 1
    assert len(ai._unpack_tt_entry(stored)[1]) == network.calls[0]


@pytest.mark.parametrize("deadline", [60.0, 3.0])  # ends in time, or 0.84 s late
@pytest.mark.parametrize("incremental", [False, True])
def test_scoring_that_fits_stays_one_call(incremental, deadline, monkeypatch) -> None:
    ai = _ai(1)
    network = _SlowNetwork(ai, monkeypatch)
    ai._seconds_per_child = 0.02
    _, stored = _open(ai, incremental, depth=1, deadline=deadline)

    assert len(network.calls) == 1 and stored is not None


@pytest.mark.parametrize("incremental", [False, True])
def test_stopped_scoring_leaves_the_parents_moves_as_they_were(incremental, monkeypatch) -> None:
    """No move is judged on a part of its replies: the parent keeps its old scores."""
    ai = _ai(1)
    network = _SlowNetwork(ai, monkeypatch)
    monkeypatch.setattr(descent_mod, "SCORING_GRACE_SECONDS", 0.0)
    # Every position is worth the same however it is scored, as with the real network.
    monkeypatch.setattr(ai, "evaluate_position", lambda state: 0.0)
    monkeypatch.setattr(ai, "_evaluate_mutable", lambda state: 0.0)
    _, stored = _open(ai, incremental, depth=0, deadline=1000.0)
    before = {key: child[1] for key, child in ai._unpack_tt_entry(stored)[1].items()}
    size = len(ai.transposition_table)

    _, stored = _open(ai, incremental, depth=0, deadline=network.now + 0.25)

    assert 0 < network.calls[1] < 21  # some of the 21 replies were scored, then the time ran out
    assert {key: child[1] for key, child in ai._unpack_tt_entry(stored)[1].items()} == before
    assert len(ai.transposition_table) == size


def _score(ai: DescentAI, count: int, deadline: float, board=BoardType.SQUARE8):
    state = SimpleNamespace(board=SimpleNamespace(type=board))
    return ai._score_children([state] * count, 1, deadline)


def test_a_small_slow_call_does_not_split_a_large_one_that_fits(monkeypatch) -> None:
    ai = _ai(1)
    network = _SlowNetwork(ai, monkeypatch)
    ai._seconds_per_child = 0.02
    network.fixed = 0.5  # each call costs this much more
    _score(ai, 3, deadline=100.0)
    _score(ai, 160, deadline=network.now + 4.0)

    assert network.calls == [3, 160]


def test_split_scoring_finds_the_real_pace_and_finishes_in_one_call(monkeypatch) -> None:
    ai = _ai(1)
    network = _SlowNetwork(ai, monkeypatch)
    ai._seconds_per_child = 0.04  # twice too slow, as after a stall
    values = _score(ai, 160, deadline=4.0)

    assert values == [0.0] * 160
    assert network.calls == [7, 153] and network.now < 4.0


def test_split_scoring_that_ends_in_time_returns_every_score(monkeypatch) -> None:
    ai = _ai(1)
    network = _SlowNetwork(ai, monkeypatch)
    monkeypatch.setattr(descent_mod, "SCORING_GRACE_SECONDS", -0.5)
    ai._seconds_per_child = 0.02
    values = _score(ai, 30, deadline=0.8)

    assert values == [0.0] * 30 and len(network.calls) > 1


@pytest.mark.parametrize("count", [160, 8])  # 8: all that square19 scores at a time
def test_a_server_that_gets_slower_raises_the_pace(count, monkeypatch) -> None:
    ai = _ai(1)
    _SlowNetwork(ai, monkeypatch)
    ai._seconds_per_child = 0.01
    _score(ai, count, deadline=100.0)

    assert ai._seconds_per_child == pytest.approx(0.02)


@pytest.mark.parametrize("board", list(BoardType))
def test_only_hexagonal_scores_past_the_deadline_in_one_call(board, monkeypatch) -> None:
    """Hexagonal plays as it did before scoring looked at the clock."""
    ai = _ai(1)
    network = _SlowNetwork(ai, monkeypatch)
    ai._seconds_per_child = 0.02
    values = _score(ai, 160, deadline=1.0, board=board)

    if board == BoardType.HEXAGONAL:
        assert values == [0.0] * 160 and network.calls == [160]
    else:
        assert values is None and len(network.calls) > 1


@pytest.mark.parametrize("players", [2, 3, 4])
@pytest.mark.parametrize("incremental", [False, True])
def test_hexagonal_keeps_a_position_scored_late(incremental, players, monkeypatch) -> None:
    ai = _ai(1)
    network = _SlowNetwork(ai, monkeypatch)
    ai._seconds_per_child = 5.0  # by this pace nothing fits
    _, stored = _open(ai, incremental, 1, deadline=0.01, board=BoardType.HEXAGONAL, players=players)

    assert network.now > 0.01 and len(network.calls) == 1
    assert len(ai._unpack_tt_entry(stored)[1]) == network.calls[0]
