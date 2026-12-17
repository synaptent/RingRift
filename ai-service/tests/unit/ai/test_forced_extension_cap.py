"""Forced-move extensions must be capped.

Chains of single forced moves can cycle (blocked seats in 3-4 player games
passing in turn). The uncapped extension recursed without spending depth until
RecursionError (seen in 3 of 80 four-player level-4 games, 15 Dec 2026).
"""
from types import SimpleNamespace

import app.ai.maxn_ai as maxn_mod
import app.ai.minimax_ai as mm_mod
from app.ai.maxn_ai import MaxNAI
from app.ai.minimax_ai import MinimaxAI
from app.models import AIConfig


class _CyclingState:
    """Every position has exactly one legal move; turns rotate forever."""

    def __init__(self, n_players=4):
        self.n = n_players
        self.current_player = 1
        self.zobrist_hash = 0
        self.plies = 0

    def is_game_over(self):
        return False

    def to_immutable(self):
        return self

    def make_move(self, move):
        self.plies += 1
        self.zobrist_hash += 1
        prev = self.current_player
        self.current_player = prev % self.n + 1
        return prev

    def unmake_move(self, undo):
        self.plies -= 1
        self.zobrist_hash -= 1
        self.current_player = undo


def _one_move_engine():
    return SimpleNamespace(get_valid_moves=lambda state, player: ["pass"])


def test_minimax_forced_chain_terminates(monkeypatch):
    ai = MinimaxAI(1, AIConfig(difficulty=4, think_time=60_000, randomness=0.0, use_neural_net=False))
    ai.rules_engine = _one_move_engine()
    ai.quiescence_enabled = False
    ai._evaluate_mutable = lambda state: 0.0
    ai._order_moves_with_killers = lambda moves, depth, state: list(moves)
    ai.forced_move_extension = True
    ai.nodes_visited = 0
    ai.start_time = 10**12  # never time out
    ai.time_limit = 10**9
    monkeypatch.setattr(mm_mod, "tt_key", lambda state, h: ("k", h))
    score = ai._alpha_beta_mutable(_CyclingState(), 3, float("-inf"), float("inf"), True)
    assert score == 0.0
    assert getattr(ai, "_forced_ext_chain", 0) == 0


def test_maxn_forced_chain_terminates(monkeypatch):
    if hasattr(maxn_mod, "tt_key"):
        monkeypatch.setattr(maxn_mod, "tt_key", lambda state, h: ("k", h))
    ai = MaxNAI(1, AIConfig(difficulty=4, think_time=60_000, randomness=0.0, use_neural_net=False))
    ai.rules_engine = _one_move_engine()
    ai._evaluate_all_players = lambda state: {p: 0.0 for p in range(1, 5)}
    ai.forced_move_extension = True
    ai.nodes_visited = 0
    ai.start_time = 10**12
    ai.time_limit = 10**9
    result = ai._maxn_search(_CyclingState(), 3)
    assert set(result) == {1, 2, 3, 4}
    assert maxn_mod.MAX_FORCED_EXTENSIONS >= 1
