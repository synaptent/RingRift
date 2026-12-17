"""Rejected inference must not become cached evidence for a later opponent."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.ai.inference_evidence import observe_search
from app.ai.mcts_ai import MCTSAI
from app.ai.mcts_tree import MCTSNode, MCTSNodeLite
from app.ai.tt_key import tt_key
from app.models import AIConfig, BoardType
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


def evaluate(ai, state, backend, asynchronous):
    if backend == "legacy":
        leaf = MCTSNode(state)
        leaves = [(leaf, state, [])]
        if asynchronous:
            batch, future = ai._prepare_leaf_evaluation_legacy(leaves)
            ai._finish_leaf_evaluation_legacy(batch, future)
        else:
            ai._evaluate_leaves_legacy(leaves, leaf)
    else:
        leaf = MCTSNodeLite()
        leaves = [(leaf, [], [])]
        mutable = MutableGameState.from_immutable(state)
        if asynchronous:
            batch, future = ai._prepare_leaf_evaluation_incremental(leaves, mutable)
            ai._finish_leaf_evaluation_incremental(batch, future, mutable)
        else:
            ai._evaluate_leaves_incremental(leaves, mutable, leaf)
    return leaf


def agent(values, rows):
    ai = MCTSAI(1, AIConfig(difficulty=7, use_neural_net=False, randomness=0.))
    ai.require_neural_net = False
    ai.nn_batcher = None
    ai.neural_net = SimpleNamespace(
        model=SimpleNamespace(policy_size=2),
        evaluate_batch=lambda *a, **kw: (values, rows),
        encode_move=lambda m, b: 0,
    )
    ai._heuristic_rollout_legacy = ai._heuristic_rollout_mutable = lambda _: .25
    return ai


@pytest.mark.parametrize("backend", ["legacy", "incremental"])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("values,rows", [
    ([float("nan")], [[.4, .6]]), ([], [[.4, .6]]), ([.4, .3], [[.4, .6]]),
    ([.4], [None]), ([.4], []), ([.4], [[0., 0.]]), ([.4], [[1.]]),
    ([.4], [[.3, float("inf")]]),
])
def test_bad_batch_never_enters_the_table(backend, asynchronous, values, rows):
    state = create_initial_state(BoardType.SQUARE8, 2)
    ai = agent(values, rows)
    with observe_search() as evidence:
        leaf = evaluate(ai, state, backend, asynchronous)
    assert evidence.failure is not None
    assert leaf.visits == 1 and leaf.wins == pytest.approx(.25)
    assert ai.transposition_table.get(tt_key(state, state.zobrist_hash or 0)) is None
    assert ai.neural_net is None


@pytest.mark.parametrize("backend", ["legacy", "incremental"])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_valid_zero_is_a_cacheable_neural_score(backend, asynchronous):
    state = create_initial_state(BoardType.SQUARE8, 2)
    ai = agent(np.array([0.]), np.array([[.25, .75]]))
    with observe_search() as evidence:
        leaf = evaluate(ai, state, backend, asynchronous)
    assert evidence.failure is None
    assert leaf.visits == 1 and leaf.wins == 0.
    assert ai.neural_net is not None
    assert ai.transposition_table.get(tt_key(state, state.zobrist_hash or 0))[0] == 0.


def test_required_model_failure_cannot_continue_on_an_unobserved_evaluator():
    state = create_initial_state(BoardType.SQUARE8, 2)
    ai = agent([float("nan")], [[.5, .5]])
    ai.require_neural_net = True
    with observe_search() as evidence, pytest.raises(RuntimeError):
        evaluate(ai, state, "legacy", False)
    assert evidence.failure == "neural_inference_failed"


def test_bad_last_row_cannot_leave_a_partial_first_entry():
    first = create_initial_state(BoardType.SQUARE8, 2)
    second = first.model_copy(update={"id": "other"})
    ai = agent([.5, .1], [[.5, .5], None])
    nodes = [MCTSNode(first), MCTSNode(second)]
    with observe_search() as evidence:
        ai._evaluate_leaves_legacy([(nodes[0], first, []), (nodes[1], second, [])], nodes[0])
    assert evidence.failure == "policy_shape_mismatch"
    assert all(node.visits == 1 and node.wins == pytest.approx(.25) for node in nodes)
    assert ai.transposition_table.get(tt_key(first, first.zobrist_hash or 0)) is None
