"""Regression tests for client-disconnect propagation across live AI engines and MCTSAI nn_batcher cleanup."""

from __future__ import annotations

import sys
import types
from concurrent.futures import Future

import numpy as np
import pytest

from app.ai.descent_ai import DescentAI
from app.ai.gumbel_mcts_ai import GumbelAction, GumbelMCTSAI
from app.ai.mcts_ai import MCTSAI
from app.ai.policy_only_ai import PolicyOnlyAI
from app.ai.turn_budget import cancellation_signal, selection_deadline
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


def _opening():
    state = create_initial_state(BoardType.SQUARE8, 2)
    moves = GameEngine.get_valid_moves(state, 1)
    config = AIConfig(difficulty=6, think_time=2000, use_neural_net=False, randomness=0.0, rngSeed=1)
    return state, moves, config


@pytest.mark.parametrize("incremental", [False, True])
def test_mcts_aborts_on_disconnect_without_returning_partial_move(
    incremental: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the request cancellation signal fires, MCTSAI must raise TimeoutError instead of returning a move."""
    state, _, config = _opening()
    config = config.model_copy(update={"use_incremental_search": incremental})
    ai = MCTSAI(1, config)

    eval_calls = 0
    with cancellation_signal() as stop:
        def interrupt_eval(*args, **kwargs):
            nonlocal eval_calls
            eval_calls += 1
            stop.set()
            return 0.0

        target = "_evaluate_mutable" if incremental else "evaluate_position"
        monkeypatch.setattr(ai, target, interrupt_eval)
        with pytest.raises(TimeoutError, match="search was cancelled"):
            ai.select_move(state)

    assert eval_calls == 1


@pytest.mark.parametrize("incremental", [False, True])
def test_mcts_cancels_pending_async_future_on_disconnect(
    incremental: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If disconnect occurs while an async NN leaf future is pending, MCTSAI must cancel it and not block on result()."""
    state, _, config = _opening()
    config = config.model_copy(update={"use_incremental_search": incremental})
    ai = MCTSAI(1, config)
    ai.enable_async_nn_eval = True
    ai.neural_net = object()

    class _NeverResolvedFuture(Future):
        def __init__(self) -> None:
            super().__init__()
            self.cancel_called = False
            self.result_called = False

        def done(self) -> bool:
            return False

        def cancel(self) -> bool:
            self.cancel_called = True
            return True

        def result(self, timeout=None):
            self.result_called = True
            raise AssertionError("MCTSAI must not block on pending_future.result() after cancellation")

    pending = _NeverResolvedFuture()

    with cancellation_signal() as stop:
        def fake_prepare(*args, **kwargs):
            stop.set()
            return object(), pending

        prep_name = (
            "_prepare_leaf_evaluation_incremental"
            if incremental
            else "_prepare_leaf_evaluation_legacy"
        )
        monkeypatch.setattr(ai, prep_name, fake_prepare)
        with pytest.raises(TimeoutError, match="search was cancelled"):
            ai.select_move(state)

    assert pending.cancel_called is True
    assert pending.result_called is False


def test_mcts_rollout_mutable_unwinds_state_on_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    """A disconnect raised mid-rollout in _heuristic_rollout_mutable must restore MutableGameState cleanly."""
    state, _, config = _opening()
    config = config.model_copy(update={"use_incremental_search": True})
    ai = MCTSAI(1, config)
    mutable = MutableGameState.from_immutable(state)
    before_hash = mutable.zobrist_hash
    before_stacks = dict(mutable.stacks)

    with cancellation_signal() as stop:
        orig_eval = ai._evaluate_mutable

        def raise_cancel(ms):
            stop.set()
            raise TimeoutError("search was cancelled")

        monkeypatch.setattr(ai, "_evaluate_mutable", raise_cancel)
        with pytest.raises(TimeoutError, match="search was cancelled"):
            ai._heuristic_rollout_mutable(mutable)
        monkeypatch.setattr(ai, "_evaluate_mutable", orig_eval)

    assert mutable.zobrist_hash == before_hash
    assert dict(mutable.stacks) == before_stacks


def test_mcts_evaluate_mutable_reraises_timeout_error() -> None:
    """MCTSAI._evaluate_mutable must not swallow TimeoutError from GPU evaluation."""
    state, _, config = _opening()
    config = config.model_copy(update={"use_incremental_search": True})
    ai = MCTSAI(1, config)
    ai._gpu_available = True

    class _TimeoutGPU:
        def evaluate_batch(self, gpu_state, player_number):
            raise TimeoutError("search was cancelled")

    ai._gpu_evaluator = _TimeoutGPU()
    mutable = MutableGameState.from_immutable(state)

    # Inject a lightweight stub for hybrid_gpu.batch_game_states_to_gpu so this test runs CPU-only.
    stub_mod = types.ModuleType("app.ai.hybrid_gpu")
    stub_mod.batch_game_states_to_gpu = lambda states, device, board_size: object()
    prev = sys.modules.get("app.ai.hybrid_gpu")
    sys.modules["app.ai.hybrid_gpu"] = stub_mod
    try:
        with pytest.raises(TimeoutError, match="search was cancelled"):
            ai._evaluate_mutable(mutable)
    finally:
        if prev is None:
            sys.modules.pop("app.ai.hybrid_gpu", None)
        else:
            sys.modules["app.ai.hybrid_gpu"] = prev


@pytest.mark.parametrize("incremental", [False, True])
def test_mcts_nn_fallback_shuts_down_nn_batcher(
    incremental: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When MCTSAI falls back from a failing NN during leaf eval, it must shut down and clear self.nn_batcher."""
    state, _, config = _opening()
    config = config.model_copy(update={"use_incremental_search": incremental, "think_time": 100})
    ai = MCTSAI(1, config)
    ai.require_neural_net = False
    ai.enable_async_nn_eval = False
    monkeypatch.setattr(ai, "_maybe_seed_root_priors", lambda root, gs: None)

    class _FailingNN:
        def evaluate_batch(self, states, value_head=None):
            raise RuntimeError("boom")

    class _TrackingBatcher:
        def __init__(self) -> None:
            self.shutdown_calls = 0

        def evaluate(self, states, value_head=None):
            raise RuntimeError("boom")

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    batcher = _TrackingBatcher()
    ai.neural_net = _FailingNN()
    ai.nn_batcher = batcher

    move = ai.select_move(state)
    assert move is not None
    assert ai.neural_net is None
    assert ai.nn_batcher is None
    assert batcher.shutdown_calls == 1


def test_descent_propagates_timeout_in_priors_heuristic_fallback_and_safe_move(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DescentAI must re-raise TimeoutError in _move_probabilities, _heuristic_fallback_eval, and _select_safe_move."""
    state, moves, config = _opening()
    ai = DescentAI(1, config)
    ai.require_neural_net = False

    class _TimeoutNN:
        def evaluate_batch(self, states, value_head=None):
            raise TimeoutError("search was cancelled")

    ai.neural_net = _TimeoutNN()
    with pytest.raises(TimeoutError, match="search was cancelled"):
        ai._move_probabilities(state, moves)

    # Ordinary RuntimeError still falls back cleanly when require_neural_net=False.
    class _FailingNN:
        def evaluate_batch(self, states, value_head=None):
            raise RuntimeError("temporary nn error")

    ai.neural_net = _FailingNN()
    probs = ai._move_probabilities(state, moves)
    assert len(probs) == len(moves)

    class _TimeoutHeuristic:
        def evaluate(self, game_state):
            raise TimeoutError("search was cancelled")

    ai._heuristic_evaluator = _TimeoutHeuristic()
    with pytest.raises(TimeoutError, match="search was cancelled"):
        ai._heuristic_fallback_eval(state)

    with cancellation_signal() as stop:
        def cancel_on_verdict(after, player, until, judge=None):
            stop.set()
            return True

        monkeypatch.setattr("app.ai.turn_tactics.turn_end_verdict", cancel_on_verdict)
        with pytest.raises(TimeoutError, match="search was cancelled"):
            ai._turn_safe_move(state, moves[0], moves, deadline=1e18)


def test_gumbel_cuda_retry_propagates_timeout_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """GumbelMCTSAI CUDA-recovery retry must re-raise TimeoutError rather than swallowing it as a 0.0 fallback."""
    state, moves, config = _opening()
    monkeypatch.setattr("app.ai.gumbel_mcts_ai.NeuralNetAI", lambda *args, **kwargs: object())
    ai = GumbelMCTSAI(1, config)

    calls = 0

    class _CudaThenTimeoutNN:
        def evaluate_batch(self, states, value_head=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("CUDA out of memory")
            raise TimeoutError("search was cancelled")

    ai.neural_net = _CudaThenTimeoutNN()
    stub_gpu = types.ModuleType("app.ai.gpu_batch")
    stub_gpu.clear_gpu_memory = lambda: None
    stub_gpu.recover_cuda_device = lambda: True
    monkeypatch.setitem(sys.modules, "app.ai.gpu_batch", stub_gpu)

    actions = [GumbelAction(move=moves[0], policy_logit=0.0, gumbel_noise=0.0, perturbed_value=0.0)]
    with pytest.raises(TimeoutError, match="search was cancelled"):
        ai._simulate_actions_batched(state, actions, sims_per_action=1)
    assert calls == 2


def test_policy_only_propagates_timeout_and_respects_cancellation() -> None:
    """PolicyOnlyAI must abort on cancellation and not swallow TimeoutError as a uniform policy."""
    state, moves, config = _opening()
    config = config.model_copy(update={"allow_fresh_weights": True, "use_neural_net": False})
    ai = PolicyOnlyAI(1, config)

    class _TimeoutNN:
        history_length = 0
        game_history: dict = {}

        def _ensure_model_initialized(self, board_type, num_players=2):
            return None

        def _extract_features(self, game_state):
            return np.zeros((1, 8, 8), dtype=np.float32), np.zeros((1,), dtype=np.float32)

        def evaluate_batch(self, states):
            raise TimeoutError("search was cancelled")

    ai.neural_net = _TimeoutNN()
    with pytest.raises(TimeoutError, match="search was cancelled"):
        ai._get_policy_scores(state, moves)

    with cancellation_signal() as stop:
        stop.set()
        with pytest.raises(TimeoutError, match="search was cancelled"):
            ai.select_move(state)


@pytest.mark.parametrize("incremental", [False, True])
def test_mcts_soft_deadline_still_returns_move_without_cancellation(incremental: bool) -> None:
    """Negative control: an ordinary soft selection_deadline expiry must still return a legal move."""
    state, moves, config = _opening()
    config = config.model_copy(update={"use_incremental_search": incremental, "think_time": 500})
    ai = MCTSAI(1, config)

    with selection_deadline(1):
        move = ai.select_move(state)
    assert move is not None
    assert move in moves
