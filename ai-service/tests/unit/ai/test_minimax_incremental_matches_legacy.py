"""Incremental (make/unmake) and legacy minimax are the same search.

The incremental path used to extend every forced move without spending depth.
The bookkeeping step that ends a turn is forced, so whole turns were free and
a depth-1 search ran several turns deep.
"""

import random

import pytest

from app.ai.mcts_tree import _move_key
from app.ai.minimax_ai import MinimaxAI
from app.models import AIConfig, BoardType
from app.rules.factory import get_rules_engine
from app.training.initial_state import create_initial_state


@pytest.mark.parametrize(
    "board,players,plies,seed",
    [(BoardType.SQUARE8, 2, 0, 1), (BoardType.HEX8, 2, 12, 2), (BoardType.SQUARE8, 3, 9, 3)],
)
def test_same_nodes_and_move(board, players, plies, seed):
    engine, rng = get_rules_engine(), random.Random(seed)
    state = create_initial_state(board, players)
    for _ in range(plies):
        state = engine.apply_move(state, rng.choice(engine.get_valid_moves(state, state.current_player)))

    results = []
    for incremental in (False, True):
        ai = MinimaxAI(state.current_player, AIConfig(
            difficulty=4, think_time=600_000, randomness=0.0, rngSeed=1,
            use_neural_net=False, use_incremental_search=incremental))
        ai._get_max_depth = lambda: 1
        move = ai.select_move(state)
        results.append((_move_key(move), ai.nodes_visited, ai.quiescence_nodes))
    assert results[0] == results[1]
