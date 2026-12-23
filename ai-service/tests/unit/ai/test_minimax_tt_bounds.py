"""Transposition-table entries must not change search results.

Bound flags were computed against alpha/beta after the move loop had
narrowed them, so beta cutoffs (lower bounds) were stored as upper bounds
and later probes cut off with wrong values. With no clock and a fixed
move set, root scores with the table must equal those without it.
"""

import random

import pytest

from app.ai.minimax_ai import MinimaxAI
from app.models import AIConfig, BoardType
from app.rules.mutable_state import MutableGameState
from app.training.env import RingRiftEnv


class _NoTable:
    def get(self, _k):
        return None

    def put(self, _k, _v):
        pass

    def clear(self):
        pass


def _root_scores(ai, state, depth, use_table):
    ai.start_time = 0.0
    ai.time_limit = float("inf")
    ai._search_aborted = False
    ai.transposition_table.clear()
    ai.killer_moves.clear()
    saved = ai.transposition_table
    if not use_table:
        ai.transposition_table = _NoTable()
    try:
        ms = MutableGameState.from_immutable(state)
        scores = []
        for move in ai.rules_engine.get_valid_moves(state, state.current_player)[:6]:
            undo = ms.make_move(move)
            scores.append(round(ai._alpha_beta_mutable(
                ms, depth - 1, float("-inf"), float("inf"), ms.current_player == ai.player_number), 6))
            ms.unmake_move(undo)
        return scores
    finally:
        ai.transposition_table = saved


def _position(seed):
    env = RingRiftEnv(board_type=BoardType.SQUARE8, num_players=2, default_seed=seed)
    s = env.reset(seed=seed)
    rng = random.Random(seed)
    for _ in range(14):
        s, *_ = env.step(rng.choice(env.legal_moves()))
    ai = MinimaxAI(s.current_player, AIConfig(difficulty=4, randomness=0.0, rngSeed=1, use_neural_net=False,
                                              use_incremental_search=True))
    ai.quiescence_enabled = False
    ai.max_branching_factor = None
    return ai, s


# Seed 3 is the position where the old flags changed a root score (seeds
# 1, 2 and 4 agreed either way). That finding was made with the simplified
# make/unmake model (one action per turn), so the regression keeps it: under
# the exact rules the same depth-3 search walks every line and territory
# step and takes far longer. About 3 CPU-minutes, so marked slow.
@pytest.mark.slow
@pytest.mark.timeout(600)
@pytest.mark.parametrize("seed", [3])
def test_table_does_not_change_root_scores(seed, monkeypatch):
    monkeypatch.setenv("RINGRIFT_MUTABLE_SIMPLIFIED_SEARCH", "1")
    ai, s = _position(seed)
    assert _root_scores(ai, s, 3, True) == _root_scores(ai, s, 3, False)


# The same check with the exact make/unmake (the default), where depth counts
# turns and the table key carries the same-turn step count.
@pytest.mark.slow
@pytest.mark.timeout(600)
@pytest.mark.parametrize("seed", [3])
def test_table_does_not_change_root_scores_exact_rules(seed, monkeypatch):
    monkeypatch.delenv("RINGRIFT_MUTABLE_SIMPLIFIED_SEARCH", raising=False)
    ai, s = _position(seed)
    assert _root_scores(ai, s, 2, True) == _root_scores(ai, s, 2, False)
