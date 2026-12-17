"""Descent and MCTS return a lone legal move without searching.

A forced bookkeeping step (no_line_action and friends) has exactly one legal
move. Both AIs used to spend their whole think time on it (7-14 s per step on
square19/hexagonal at levels 5-8).
"""

from unittest.mock import patch

from app.ai.descent_ai import DescentAI
from app.ai.mcts_ai import MCTSAI
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state


def _state():
    return create_initial_state(BoardType.SQUARE8, 2)


def _one_move(state):
    from app.game_engine import GameEngine

    return GameEngine.get_valid_moves(state, state.current_player)[0]


def _cfg():
    return AIConfig(difficulty=6, think_time=5000, randomness=0.0, use_neural_net=False)


def test_descent_returns_the_only_move_without_searching():
    st = _state()
    only = _one_move(st)
    ai = DescentAI(st.current_player, _cfg())
    with patch.object(ai, "get_valid_moves", return_value=[only]), \
         patch.object(ai, "_select_move_legacy", side_effect=AssertionError("searched")), \
         patch.object(ai, "_select_move_incremental", side_effect=AssertionError("searched")):
        assert ai.select_move(st) == only


def test_descent_still_searches_when_collecting_training_data():
    st = _state()
    only = _one_move(st)
    ai = DescentAI(st.current_player, _cfg())
    ai.collect_training_data = True
    with patch.object(ai, "get_valid_moves", return_value=[only]), \
         patch.object(ai, "_select_move_legacy", return_value=only) as legacy:
        assert ai.select_move(st) == only
    assert legacy.called


def test_mcts_returns_the_only_move_without_searching():
    st = _state()
    only = _one_move(st)
    ai = MCTSAI(st.current_player, _cfg())
    with patch.object(ai, "get_valid_moves", return_value=[only]), \
         patch.object(ai, "_search_legacy", side_effect=AssertionError("searched")), \
         patch.object(ai, "_search_incremental", side_effect=AssertionError("searched")):
        move, policy = ai.select_move_and_policy(st)
    assert move == only
    assert policy == {str(only): 1.0}
