"""The CPU search that takes over from a failed tree search keeps the caller's deadline."""

import time
from types import SimpleNamespace

import pytest

from app.ai import gumbel_mcts_ai, turn_budget
from app.ai.gumbel_common import GumbelAction
from app.ai.gumbel_mcts_ai import GumbelMCTSAI

STATE = SimpleNamespace(board_type=SimpleNamespace(value="hex8"), move_history=[], players=[1, 2])


class _Position:
    current_player, winner = 1, None

    @classmethod
    def from_immutable(cls, _state):
        return cls()

    def make_move(self, _move):
        return None

    def unmake_move(self, _undo):
        return None

    def is_game_over(self):
        return False

    def to_immutable(self):
        return None


def _player(monkeypatch, *, sim_seconds=0.0, hard_ms=None):
    """A tree player whose tree search fails; its CPU search plans 64 simulations."""
    monkeypatch.setattr(gumbel_mcts_ai, "RulesSearchState", _Position)
    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai.config = SimpleNamespace(think_time=None, hard_deadline_ms=hard_ms, gpu_tree_eval_mode="nn")
    ai.simulation_budget, ai.move_count, ai.player_number = 64, 0, 1
    ai.neural_net, ai._use_gpu_tree, ai._gpu_available = None, True, False
    ai.sims, ai.rates = [], []
    ai.get_valid_moves = lambda _: list("abcdefgh")
    ai.maybe_select_swap_move = lambda *_: None
    ai._begin_mp_search = ai._get_policy_logits = lambda *_: None
    ai._ensure_gpu_available = lambda: None
    ai._get_adaptive_budget = lambda _: 64
    ai._record_time_per_sim = lambda _key, _seconds, sims: ai.rates.append(sims)
    ai._gumbel_top_k_sample = lambda moves, _: [
        GumbelAction(move=m, policy_logit=0.0, gumbel_noise=0.0, perturbed_value=-i)
        for i, m in enumerate(moves)
    ]

    def simulate(_state, _root, max_depth=10):
        ai.sims.append(1)
        time.sleep(sim_seconds)
        return 0.01 * len(ai.sims) % 1.0

    def fail(*_):
        raise RuntimeError("tree failed")

    ai._run_tree_simulation = simulate
    ai._gumbel_mcts_search_gpu_tree = fail
    return ai


def _visits(ai):
    return [(a.move, a.visit_count, a.total_value) for a in ai._last_search_actions]


def test_the_fallback_stops_at_the_callers_deadline(monkeypatch):
    ai = _player(monkeypatch, sim_seconds=0.01)
    start = time.perf_counter()
    with turn_budget.selection_deadline(150):
        move = ai.select_move(STATE)
    assert time.perf_counter() - start < 0.15 + 0.01 + 0.1
    assert move in "abcdefgh"
    assert 1 <= len(ai.sims) < 56
    assert sum(visits for _, visits, _ in _visits(ai)) == len(ai.sims)
    assert ai.rates == [None]  # says nothing about the tree's speed
    assert ai._hard_deadline_at is None


def test_a_fallback_that_finishes_in_time_is_unchanged(monkeypatch):
    free, timed = _player(monkeypatch), _player(monkeypatch)
    expected = free.select_move(STATE)
    with turn_budget.selection_deadline(60_000):
        assert timed.select_move(STATE) == expected
    assert _visits(timed) == _visits(free)
    assert len(timed.sims) == len(free.sims) == 56
    assert timed.rates == free.rates == [64]


@pytest.mark.parametrize(("hard_ms", "allowed_ms"), [(100, 60_000), (60_000, 100)])
def test_the_earlier_of_two_limits_counts(monkeypatch, hard_ms, allowed_ms):
    ai = _player(monkeypatch, sim_seconds=0.01, hard_ms=hard_ms)
    with turn_budget.selection_deadline(allowed_ms):
        ai.select_move(STATE)
    assert len(ai.sims) < 40


def test_a_deadline_already_past_still_gives_a_move(monkeypatch):
    ai = _player(monkeypatch)
    with turn_budget.selection_deadline(0):
        assert ai.select_move(STATE) == "a"
