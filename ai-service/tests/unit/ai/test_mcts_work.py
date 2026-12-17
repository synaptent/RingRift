"""Private comparisons count complete opponent turns, not individual actions."""
from types import SimpleNamespace

import pytest

from app.ai.mcts_ai import MCTSAI
from app.ai.mcts_work import current_work, observe_mcts
from app.models import AIConfig, GameStatus
from app.training.initial_state import create_initial_state


def test_reused_visits_and_partial_turns_are_excluded():
    moves = [SimpleNamespace(player=p) for p in (1, 1, 2, 2, 1, 2)]
    first, second = SimpleNamespace(visits=5), SimpleNamespace(visits=4)
    root = SimpleNamespace(children=[first, second], visits=9)
    with observe_mcts() as work:
        work.begin(root, "legacy")
        work.path(moves, 1, False, GameStatus.ACTIVE)
        work.path(moves, 1, False, GameStatus.COMPLETED)
        work.path(moves[:4], 1, True, GameStatus.ACTIVE)
        first.visits += 3
        root.visits += 3
        work.finish(root, 2)
    assert current_work.get() is None
    assert work.candidates_visited == 1
    assert work.total_simulations == 3
    assert work.nodes_expanded == 2
    assert work.depth_counts == {6: 2, 4: 1}
    assert work.opponent_turn_counts == {1: 2, 2: 1}


@pytest.mark.parametrize("incremental", [True, False])
def test_fresh_search_has_one_path_per_backup(incremental):
    state = create_initial_state()
    ai = MCTSAI(1, AIConfig(difficulty=7, think_time=100, randomness=0.0, rngSeed=1,
                            use_incremental_search=incremental, use_neural_net=False))
    with observe_mcts() as work:
        assert ai.select_move(state)
    assert work.search_mode == ("incremental" if incremental else "legacy")
    assert work.candidates_visited > 0
    assert work.nodes_expanded >= work.candidates_visited
    assert sum(work.depth_counts.values()) == work.total_simulations > 0
    assert sum(work.opponent_turn_counts.values()) == work.total_simulations
