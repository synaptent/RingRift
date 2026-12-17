"""Mover-perspective inference and root-perspective evaluation must not mix."""
import math
from types import SimpleNamespace

import pytest

from app.ai.gumbel_mcts_ai import GumbelMCTSAI, LeafEvalRequest, LeafEvaluationBuffer
from app.ai.inference_evidence import observe_search
from app.ai.multiplayer_value import mover_value_reference
from app.models import BoardType
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


def player(values, *, alpha=None, players=2, seat=2, heads=False):
    state = create_initial_state(BoardType.HEX8, players)
    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai.player_number = seat
    ai._mp_value_ref = -.2
    ai._heuristic_blend_alpha = alpha
    ai._heuristic_fallback_enabled = True
    heuristic = SimpleNamespace(evaluate_position=lambda _: 1000 * math.atanh(.8))
    ai._ensure_heuristic_evaluator = lambda: heuristic

    def evaluate_batch(states, value_head=None):
        assert value_head == (seat - 1 if heads and players > 2 else None)
        if isinstance(values, Exception):
            raise values
        return values, None

    ai.neural_net = SimpleNamespace(
        evaluate_batch=evaluate_batch, per_player_value_heads_trained=heads,
    ) if values is not None else None
    return ai, state


@pytest.mark.parametrize("values,alpha,expected", [
    (None, None, .8), ([.6], None, -.6), ([.6], .25, .45), ([0.], .25, .6),
])
def test_away_seat_only_inverts_the_network_before_blending(values, alpha, expected):
    ai, state = player(values, alpha=alpha)
    with observe_search() as evidence:
        assert ai._evaluate_leaf_hybrid(
            MutableGameState.from_immutable(state), True,
        ) == pytest.approx(expected)
        assert ai.evaluate_position(state) == pytest.approx(expected)
    assert evidence.failure is None


@pytest.mark.parametrize("players,seat,heads,expected", [
    # With a single multiplayer head, (.6 - (-.2)) / 2 scores ±.4 before
    # blending equally with the .8 heuristic. Trained seat heads are direct.
    (2, 1, False, .7), (3, 2, True, .7), (3, 2, False, .2), (4, 1, False, .6),
])
def test_own_turn_and_multiplayer_score_each_component_once(players, seat, heads, expected):
    ai, state = player([.6], alpha=.5, players=players, seat=seat, heads=heads)
    assert ai._evaluate_leaf_hybrid(
        MutableGameState.from_immutable(state), state.current_player != seat,
    ) == pytest.approx(expected)


BAD = [[], [float("nan")], [float("inf")], [.4, .3], RuntimeError("broken model")]


@pytest.mark.parametrize("values", BAD)
def test_failed_leaf_keeps_root_heuristic_and_marks_fallback(values):
    ai, state = player(values)
    with observe_search() as evidence:
        result = ai._evaluate_leaf_hybrid(MutableGameState.from_immutable(state), True)
    assert result == pytest.approx(.8)
    assert evidence.failure == "neural_inference_failed"


@pytest.mark.parametrize("values", BAD)
def test_malformed_batch_cannot_supply_a_partial_or_nonfinite_score(values):
    ai, state = player(values)
    leaves = LeafEvaluationBuffer(ai.neural_net)
    leaves.add(LeafEvalRequest(
        game_state=state, action_idx=3, simulation_idx=4, is_opponent_perspective=True,
    ))
    with observe_search() as evidence:
        assert leaves.flush(num_players=3, reference=-.5) == [(3, 4, 0.)]
    assert evidence.failure == "neural_inference_failed"
    assert len(leaves) == 0


@pytest.mark.parametrize("values", BAD)
def test_bad_reference_cannot_poison_every_leaf(values):
    ai, state = player(values, players=3)
    with observe_search() as evidence:
        assert mover_value_reference(ai.neural_net.evaluate_batch, state) == 0.
    assert evidence.failure == "neural_inference_failed"
