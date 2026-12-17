"""Descent must reject a bad batch as a unit, before any player conversion."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from app.ai.descent_ai import DescentAI
from app.ai.inference_evidence import observe_search
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


@pytest.fixture
def state():
    return create_initial_state(BoardType.SQUARE8, 2)


def player(values, rows, path="direct"):
    ai = DescentAI(1, AIConfig(difficulty=6, use_neural_net=False, randomness=0.0))
    ai.require_neural_net = False
    ai._heuristic_fallback_eval = lambda _: -0.25
    ai.neural_net = SimpleNamespace(
        model=SimpleNamespace(policy_size=3),
        evaluate_batch=lambda *a, **kw: (values, rows),
        encode_move=lambda m, b: 0,
    )
    ai.nn_batcher = None
    ai.enable_async_nn_eval = path == "async"
    if path != "direct":
        def submit(*a, **k):
            future = Future()
            future.set_result((values, rows))
            return future

        ai.nn_batcher = SimpleNamespace(evaluate=ai.neural_net.evaluate_batch, submit=submit)
        ai._default_nn_batch_size = lambda: 2
    return ai


@pytest.mark.parametrize("path", ["direct", "batch", "async"])
@pytest.mark.parametrize("values", [[], [0.2], [0.2, 0.3, 0.4], [0.2, float("nan")], [float("inf"), 0.2]])
def test_discard_entire_bad_batch_before_using_any_row(state, path, values):
    ai = player(values, None, path)
    with observe_search() as evidence:
        scores = ai._batch_evaluate_positions([state, state])
    assert evidence.failure == "neural_inference_failed"
    assert ai.neural_net is None and ai.nn_batcher is None
    assert scores == [-0.25, -0.25]


@pytest.mark.parametrize("path", ["direct", "batch"])
@pytest.mark.parametrize("values", [[], [0.2, 0.3], [float("nan")], [float("-inf")]])
def test_single_bad_value_cannot_turn_into_a_score(state, path, values):
    ai = player(values, None, path)
    with observe_search() as evidence:
        result = ai.evaluate_position(state)
    assert evidence.failure == "neural_inference_failed"
    assert ai.neural_net is None
    assert result == -0.25


def test_strict_evaluation_raises_instead_of_using_a_truncated_batch(state):
    ai = player([0.1], None)
    ai.require_neural_net = True
    with pytest.raises(ValueError):
        ai._batch_evaluate_positions([state, state])


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("row,reason", [
    ([1.0], "policy_shape_mismatch"),
    ([1.0, 0.0, float("nan")], "neural_inference_failed"),
    ([1.0, -0.1, 0.1], "neural_inference_failed"),
    ([0.0, 0.0, 0.0], "neural_inference_failed"),
])
def test_malformed_policy_marks_search_and_never_sets_child_weights(state, incremental, row, reason):
    ai = player([0.2], [row])
    moves = GameEngine.get_valid_moves(state, 1)[:3]
    ai.rules_engine = SimpleNamespace(
        get_valid_moves=lambda *a: moves,
        apply_move=GameEngine.apply_move,
    )
    ai._batch_evaluate_positions = lambda states: [0.0] * len(states)
    ai._evaluate_mutable = lambda _: 0.0
    writes = []
    ai.transposition_table = SimpleNamespace(get=lambda k: None, put=lambda k, v: writes.append(v))
    with observe_search() as evidence:
        if incremental:
            ai._descent_iteration_mutable(MutableGameState.from_immutable(state))
        else:
            ai._descent_iteration(state)
    assert evidence.failure == reason
    assert len(writes) == 1
    assert [child[2] for child in writes[0][1].values()] == pytest.approx([1/3] * 3)


def test_low_mass_is_unranked_without_discarding_value_head(state):
    ai = player([0.1], [[0.0001, 0.0002, 0.9997]])
    moves = GameEngine.get_valid_moves(state, 1)[:3]
    ai.neural_net.encode_move = lambda m, b: int(m == moves[0])
    with observe_search() as evidence:
        prior = ai._move_probabilities(state, moves)
    assert evidence.failure is None
    assert list(prior.values()) == pytest.approx([1/3] * 3)
    assert ai.evaluate_position(state) == pytest.approx(0.1)


def test_shared_indexes_do_not_create_extra_mass(state):
    ai = player([0.1], [[0.4, 0.6, 0.0]])
    moves = GameEngine.get_valid_moves(state, 1)[:3]
    ai.neural_net.encode_move = lambda m, b: int(m == moves[0])
    with observe_search() as evidence:
        prior = ai._move_probabilities(state, moves)
    assert evidence.failure is None
    assert list(prior.values()) == pytest.approx([0.6, 0.2, 0.2])


def test_strict_policy_refuses_malformed_shape(state):
    ai = player([0.1], [[1.0]])
    ai.require_neural_net = True
    with pytest.raises(ValueError, match="policy_shape_mismatch"):
        ai._move_probabilities(state, GameEngine.get_valid_moves(state, 1)[:2])
