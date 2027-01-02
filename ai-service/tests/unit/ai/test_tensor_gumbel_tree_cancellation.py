"""Regression tests ensuring GPUGumbelMCTS / MultiTreeMCTS propagate search cancellation TimeoutError."""

from __future__ import annotations

import pytest

from app.ai.inference_evidence import observe_search
from app.ai.tensor_gumbel_tree import (
    GPUGumbelMCTS,
    GPUGumbelMCTSConfig,
    MultiTreeMCTS,
)
from app.ai.turn_budget import cancellation_signal, selection_deadline
from app.models import BoardType
from app.rules.default_engine import DefaultRulesEngine
from app.training.initial_state import create_initial_state


class _CancellingNet:
    """Fake neural network whose evaluate_batch raises TimeoutError (cancelled search)."""

    def evaluate_batch(self, states, value_head=None):
        raise TimeoutError("search was cancelled")


class _FailingRuntimeNet:
    """Negative control: ordinary RuntimeError still falls back cleanly."""

    def evaluate_batch(self, states, value_head=None):
        raise RuntimeError("transient backend failure")


def _make_tree(*, eval_mode: str = "nn", prior_mode: str = "policy", search_mode: str = "reply") -> GPUGumbelMCTS:
    cfg = GPUGumbelMCTSConfig(
        num_sampled_actions=4,
        simulation_budget=16,
        max_nodes=64,
        max_actions=64,
        eval_mode=eval_mode,
        device="cpu",
        prior_mode=prior_mode,
        search_mode=search_mode,
        use_root_noise=False,
    )
    return GPUGumbelMCTS(cfg)


def test_evaluate_position_propagates_timeout_without_recording_fallback() -> None:
    state = create_initial_state(BoardType.SQUARE8, 2)
    valid_moves = DefaultRulesEngine().get_valid_moves(state, 1)[:4]
    tree = _make_tree(eval_mode="nn")

    with observe_search() as evidence, pytest.raises(TimeoutError, match="search was cancelled"):
        tree._evaluate_position(state, _CancellingNet(), valid_moves)

    assert evidence.failure is None
    assert tree._prior_source != "neural_inference_failed"

    # Negative control: ordinary RuntimeError still degrades to uniform policy and records fallback.
    with observe_search() as err_evidence:
        logits, value = tree._evaluate_position(state, _FailingRuntimeNet(), valid_moves)
    assert err_evidence.failure is not None
    assert tree._prior_source == "neural_inference_failed"
    assert value == 0.0 and logits.shape == (len(valid_moves),)


def test_values_root_view_propagates_timeout_without_heuristic_fallback() -> None:
    state = create_initial_state(BoardType.SQUARE8, 2)
    tree = _make_tree(eval_mode="nn")
    heuristic_called = False

    def _forbid_heuristic(_state):
        nonlocal heuristic_called
        heuristic_called = True
        return 0.0

    tree.heuristic_fn = _forbid_heuristic

    with observe_search() as evidence, pytest.raises(TimeoutError, match="search was cancelled"):
        tree._values_root_view([state], _CancellingNet(), root_player=1, want_policy=True)

    assert evidence.failure is None
    assert heuristic_called is False


def test_heuristic_root_logits_propagates_cancellation_immediately() -> None:
    state = create_initial_state(BoardType.SQUARE8, 2)
    valid_moves = DefaultRulesEngine().get_valid_moves(state, 1)[:8]
    tree = _make_tree(eval_mode="hybrid", prior_mode="heuristic")

    calls = 0

    def _cancelling_heuristic(_state):
        nonlocal calls
        calls += 1
        raise TimeoutError("search was cancelled")

    tree.heuristic_fn = _cancelling_heuristic

    with pytest.raises(TimeoutError, match="search was cancelled"):
        tree._heuristic_root_logits(state, valid_moves)

    # Must stop on the very first cancelled evaluation instead of swallowing all 8 moves.
    assert calls == 1


def test_nn_rollout_propagates_timeout_from_gpu_native_and_batch_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = _make_tree(eval_mode="nn")

    class _DummyBatchState:
        batch_size = 2

        def to_game_state(self, idx: int):
            return create_initial_state(BoardType.SQUARE8, 2)

    # Case 1: TimeoutError inside _nn_rollout_gpu_native must propagate directly.
    def _raise_timeout(*_args, **_kwargs):
        raise TimeoutError("search was cancelled")

    monkeypatch.setattr(tree, "_nn_rollout_gpu_native", _raise_timeout)
    with observe_search() as ev1, pytest.raises(TimeoutError, match="search was cancelled"):
        tree._nn_rollout(_DummyBatchState(), _CancellingNet())  # type: ignore[arg-type]
    assert ev1.failure is None

    # Case 2: RuntimeError in gpu_native falls back to evaluate_batch, whose TimeoutError must propagate.
    def _raise_runtime(*_args, **_kwargs):
        raise RuntimeError("gpu native unavailable")

    monkeypatch.setattr(tree, "_nn_rollout_gpu_native", _raise_runtime)
    with observe_search() as ev2, pytest.raises(TimeoutError, match="search was cancelled"):
        tree._nn_rollout(_DummyBatchState(), _CancellingNet())  # type: ignore[arg-type]
    assert ev2.failure is None


def test_batch_priors_propagates_timeout() -> None:
    state = create_initial_state(BoardType.SQUARE8, 2)
    moves = DefaultRulesEngine().get_valid_moves(state, 1)[:4]

    with pytest.raises(TimeoutError, match="search was cancelled"):
        MultiTreeMCTS._batch_priors([state], [moves], _CancellingNet())

    # Negative control: RuntimeError still returns uniform prior with neural_inference_failed.
    priors = MultiTreeMCTS._batch_priors([state], [moves], _FailingRuntimeNet())
    assert len(priors) == 1
    assert priors[0].source == "neural_inference_failed"


def test_sequential_halving_gpu_raises_on_cancellation_but_returns_on_soft_deadline() -> None:
    state = create_initial_state(BoardType.SQUARE8, 2)
    valid_moves = DefaultRulesEngine().get_valid_moves(state, 1)[:4]
    tree = _make_tree(eval_mode="heuristic", search_mode="reply")
    tree.heuristic_fn = lambda _s: 0.1

    # Active cancellation must abort with TimeoutError instead of returning a move.
    with cancellation_signal() as stop:
        # Cancel inside _values_root_view right after the initial child scoring.
        orig_values = tree._values_root_view

        def _cancel_after_root(states, net, root_player, want_policy=False):
            result = orig_values(states, net, root_player, want_policy=want_policy)
            stop.set()
            return result

        tree._values_root_view = _cancel_after_root  # type: ignore[method-assign]
        with pytest.raises(TimeoutError, match="search was cancelled"):
            tree.search_with_stats(state, neural_net=None, valid_moves=valid_moves)

    # Negative control: expired soft deadline (NOT cancelled) still returns a valid move cleanly.
    tree2 = _make_tree(eval_mode="heuristic", search_mode="reply")
    tree2.heuristic_fn = lambda _s: 0.1
    with selection_deadline(0):
        best_move, _policy, _stats = tree2.search_with_stats(
            state, neural_net=None, valid_moves=valid_moves
        )
    assert best_move is not None
