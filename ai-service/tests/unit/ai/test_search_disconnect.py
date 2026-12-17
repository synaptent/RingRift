"""A disconnected client should cost at most the current unit of CPU work."""

import time
from functools import partial

import pytest

from app.ai import heuristic_ai
from app.ai.descent_ai import DescentAI
from app.ai.gumbel_mcts_ai import GumbelMCTSAI
from app.ai.heuristic_ai import HeuristicAI
from app.ai.minimax_ai import MinimaxAI
from app.ai.turn_budget import cancellation_signal
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


@pytest.fixture
def opening():
    state = create_initial_state(BoardType.SQUARE8, 2)
    config = AIConfig(difficulty=6, think_time=5000, use_neural_net=False, randomness=0.0, rngSeed=1)
    return state, GameEngine.get_valid_moves(state, 1), config


def cancel_during_evaluation(perform, attach):
    calls = 0
    with cancellation_signal() as stop:
        def interrupt(*args, **kwargs):
            nonlocal calls
            calls += 1
            stop.set()
            return 0.25

        attach(interrupt)
        with pytest.raises(TimeoutError, match="search was cancelled"):
            perform()
    assert calls == 1


def test_minimax_can_stop_during_ordering(opening, monkeypatch):
    state, moves, config = opening
    ai = MinimaxAI(1, config)
    ai.time_limit = 5
    ai.start_time = time.time()
    cancel_during_evaluation(
        lambda: ai._score_and_sort_moves(state, moves),
        lambda hook: monkeypatch.setattr(ai, "evaluate_position", hook),
    )


@pytest.mark.parametrize("incremental", [True, False])
def test_descent_can_stop_during_expansion(opening, monkeypatch, incremental):
    state, _, config = opening
    ai = DescentAI(1, config)
    if incremental:
        mutable = MutableGameState.from_immutable(state)
        perform = partial(ai._descent_iteration_mutable, mutable)
        evaluator = "_evaluate_mutable"
    else:
        perform = partial(ai._descent_iteration, state)
        evaluator = "evaluate_position"
    cancel_during_evaluation(perform, lambda hook: monkeypatch.setattr(ai, evaluator, hook))


def test_gumbel_can_stop_between_simulations(opening, monkeypatch):
    state, moves, config = opening
    monkeypatch.setattr("app.ai.gumbel_mcts_ai.NeuralNetAI", lambda *args, **kwargs: object())
    ai = GumbelMCTSAI(1, config)
    cancel_during_evaluation(
        lambda: ai._simulate_action(state, moves[0], 32),
        lambda hook: monkeypatch.setattr(ai, "_run_tree_simulation", hook),
    )


@pytest.mark.parametrize("fast", [True, False])
def test_heuristic_can_stop_between_candidates(opening, monkeypatch, fast):
    state, _, config = opening
    ai = HeuristicAI(1, config)
    monkeypatch.setattr(heuristic_ai, "USE_MAKE_UNMAKE", fast)
    monkeypatch.setattr(heuristic_ai, "USE_BATCH_EVAL", False)
    monkeypatch.setattr(ai, "_should_use_parallel", lambda *args: False)
    monkeypatch.setattr(ai, "should_pick_random_move", lambda: False)
    cancel_during_evaluation(
        lambda: ai.select_move(state),
        lambda hook: monkeypatch.setattr(
            heuristic_ai if fast else ai, "evaluate_position_light" if fast else "evaluate_position", hook
        ),
    )
