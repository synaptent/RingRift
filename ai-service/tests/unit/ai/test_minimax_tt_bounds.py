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
from app.rules.exact_mutable_state import ExactMutableGameState
from app.rules.mutable_state import MutableGameState
from app.training.env import RingRiftEnv


class _NoTable:
    def get(self, _k):
        return None

    def put(self, _k, _v):
        pass

    def clear(self):
        pass


def _root_scores(ai, state, depth, use_table, state_cls=MutableGameState):
    ai.start_time = 0.0
    ai.time_limit = float("inf")
    ai._search_aborted = False
    ai.transposition_table.clear()
    ai.killer_moves.clear()
    saved = ai.transposition_table
    if not use_table:
        ai.transposition_table = _NoTable()
    try:
        ms = state_cls.from_immutable(state)
        scores = []
        for move in ai.rules_engine.get_valid_moves(state, state.current_player)[:6]:
            undo = ms.make_move(move)
            scores.append(round(ai._alpha_beta_mutable(
                ms, depth - 1, float("-inf"), float("inf"), ms.current_player == ai.player_number), 6))
            ms.unmake_move(undo)
        return scores
    finally:
        ai.transposition_table = saved


# Seed 3 is the position where the old flags changed a root score (seeds
# 1, 2 and 4 agreed either way).
@pytest.mark.parametrize("seed", [3])
# Depth 3 takes several minutes, so that case is marked slow and runs nightly.
# The exact variant walks every line and territory step, so it searches one
# turn less.
@pytest.mark.parametrize("state_cls,depth", [
    pytest.param(MutableGameState, 3, marks=[pytest.mark.slow, pytest.mark.timeout(1000)]),
    (ExactMutableGameState, 2),
])
def test_table_does_not_change_root_scores(seed, state_cls, depth):
    env = RingRiftEnv(board_type=BoardType.SQUARE8, num_players=2, default_seed=seed)
    s = env.reset(seed=seed)
    rng = random.Random(seed)
    for _ in range(14):
        s, *_ = env.step(rng.choice(env.legal_moves()))
    ai = MinimaxAI(s.current_player, AIConfig(difficulty=4, randomness=0.0, rngSeed=1, use_neural_net=False,
                                              use_incremental_search=True))
    ai.quiescence_enabled = False
    ai.max_branching_factor = None
    assert _root_scores(ai, s, depth, True, state_cls) == _root_scores(
        ai, s, depth, False, state_cls
    )
