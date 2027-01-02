"""A disconnected client should cost at most the current unit of CPU work."""

import time
from functools import partial

import pytest

from app.ai import heuristic_ai
from app.ai.descent_ai import DescentAI
from app.ai.gumbel_mcts_ai import GumbelMCTSAI
from app.ai.heuristic_ai import HeuristicAI
from app.ai.inference_evidence import observe_search
from app.ai.maxn_ai import BRSAI, MaxNAI
from app.ai.minimax_ai import MinimaxAI
from app.ai.turn_budget import cancellation_signal
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType
from app.rules.exact_mutable_state import ExactMutableGameState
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


@pytest.mark.parametrize("completed_only", [False, True])
def test_maxn_can_stop_on_disconnect(monkeypatch, completed_only):
    state = create_initial_state(BoardType.SQUARE8, 3)
    config = AIConfig(difficulty=5, think_time=300, use_neural_net=False, randomness=0.0, rngSeed=1)
    ai = MaxNAI(1, config)
    ai._gpu_enabled = False
    ai.completed_depth_only = completed_only
    calls = 0
    with cancellation_signal() as stop:
        def interrupt(*args, **kwargs):
            nonlocal calls
            calls += 1
            stop.set()
            return {1: 0.25, 2: 0.0, 3: 0.0}

        monkeypatch.setattr(ai, "_evaluate_all_players", interrupt)
        with pytest.raises(TimeoutError, match="search was cancelled"):
            ai.select_move(state)
    assert calls == 1


def test_maxn_flush_leaf_buffer_propagates_timeout_without_cpu_fallback(monkeypatch):
    state = create_initial_state(BoardType.SQUARE8, 3)
    config = AIConfig(difficulty=5, think_time=5000, use_neural_net=False, randomness=0.0, rngSeed=1)
    ai = MaxNAI(1, config)
    ai._detect_board_config(state)
    ai._gpu_available = True
    ai._leaf_buffer.append((state, 12345))

    cpu_called = False

    def fail_cpu(*args, **kwargs):
        nonlocal cpu_called
        cpu_called = True
        return {1: 0.0, 2: 0.0, 3: 0.0}

    monkeypatch.setattr(ai, "_evaluate_all_players_cpu", fail_cpu)
    with cancellation_signal() as stop:
        stop.set()
        with pytest.raises(TimeoutError, match="search was cancelled"):
            ai._flush_leaf_buffer()
    assert not cpu_called
    assert not ai._leaf_buffer


def test_brs_can_stop_on_disconnect(monkeypatch):
    state = create_initial_state(BoardType.SQUARE8, 3)
    config = AIConfig(difficulty=4, think_time=300, use_neural_net=False, randomness=0.0, rngSeed=1)
    ai = BRSAI(1, config)
    cancel_during_evaluation(
        lambda: ai.select_move(state),
        lambda hook: monkeypatch.setattr(ai, "_evaluate_for_me", hook),
    )


@pytest.mark.parametrize("mutable", [False, True])
def test_minimax_nnue_timeout_not_swallowed_or_disabling_nnue(opening, mutable):
    state, _, config = opening
    ai = MinimaxAI(1, config)
    ai.use_nnue = True

    class CancellingNNUE:
        def evaluate_gamestate(self, _state):
            raise TimeoutError("search was cancelled")

        def evaluate_mutable(self, _state):
            raise TimeoutError("search was cancelled")

    ai.nnue_evaluator = CancellingNNUE()
    target = ExactMutableGameState.from_immutable(state) if mutable else state
    call = ai._evaluate_mutable if mutable else ai.evaluate_position

    with observe_search() as evidence, pytest.raises(TimeoutError, match="search was cancelled"):
        call(target)

    assert ai.use_nnue is True
    assert evidence.failure is None


@pytest.mark.parametrize("mutable", [False, True])
def test_minimax_nnue_runtime_error_still_falls_back(opening, mutable):
    state, _, config = opening
    ai = MinimaxAI(1, config)
    ai.use_nnue = True

    class FailingNNUE:
        def evaluate_gamestate(self, _state):
            raise RuntimeError("broken weights")

        def evaluate_mutable(self, _state):
            raise RuntimeError("broken weights")

    ai.nnue_evaluator = FailingNNUE()
    target = ExactMutableGameState.from_immutable(state) if mutable else state
    call = ai._evaluate_mutable if mutable else ai.evaluate_position

    with observe_search() as evidence:
        score = call(target)

    assert isinstance(score, float)
    assert ai.use_nnue is False
    assert evidence.failure is not None


def test_minimax_policy_ordering_propagates_timeout(opening, monkeypatch):
    state, moves, config = opening
    ai = MinimaxAI(1, config)
    ai.use_policy_ordering = True
    ai.policy_model = object()
    mutable = ExactMutableGameState.from_immutable(state)

    def cancelled_policy(*args, **kwargs):
        raise TimeoutError("search was cancelled")

    monkeypatch.setattr(ai, "_order_by_policy", cancelled_policy)
    with pytest.raises(TimeoutError, match="search was cancelled"):
        ai._order_moves_with_killers(moves, depth=2, state=mutable)


@pytest.mark.parametrize("mutable", [False, True])
def test_minimax_quiescence_stops_on_disconnect(opening, monkeypatch, mutable):
    state, _, config = opening
    ai = MinimaxAI(1, config)
    ai.time_limit = 5.0
    ai.start_time = time.time()
    ai.quiescence_nodes = 0
    monkeypatch.setattr(ai, "evaluate_position", lambda _s: 0.0)
    monkeypatch.setattr(ai, "_evaluate_mutable", lambda _s: 0.0)
    target = ExactMutableGameState.from_immutable(state) if mutable else state
    call = ai._quiescence_search_mutable if mutable else ai._quiescence_search

    with cancellation_signal() as stop:
        stop.set()
        with pytest.raises(TimeoutError, match="search was cancelled"):
            call(target, float("-inf"), float("inf"), True, depth=2)
