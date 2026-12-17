"""Depth 1 at the root covers the whole turn, as it does below the root.

Interior nodes only use up a depth unit when the player changes, but the
root always did, so a depth-1 search evaluated right after a placement,
before the movement that completes the turn.
"""

from app.ai.minimax_ai import MinimaxAI
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state


def test_depth_one_searches_past_a_placement():
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    ai = MinimaxAI(1, AIConfig(difficulty=4, think_time=600000, randomness=0.0, rngSeed=1, use_neural_net=False,
                                  use_incremental_search=True))
    ai.quiescence_enabled = False
    ai.max_branching_factor = 8
    ai._get_max_depth = lambda *_a, **_k: 1
    root_moves = len(ai.get_valid_moves(state))
    assert ai.select_move(state) is not None
    # Old behaviour: one node per root placement and nothing below it.
    assert ai.nodes_visited > root_moves + 8, (ai.nodes_visited, root_moves)
