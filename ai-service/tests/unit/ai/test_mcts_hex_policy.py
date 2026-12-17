"""The two hex policy heads use different board geometry and output widths."""
import random

import numpy as np
import pytest

from app.ai.canonical_move_encoding import encode_move_for_board, get_encoder_for_board
from app.ai.inference_evidence import observe_search
from app.ai.mcts_ai import MCTSAI
from app.ai.mcts_tree import MCTSNode, MCTSNodeLite
from app.ai.neural_net.hex_encoding import ActionEncoderHex
from app.evaluation.search_pairs import legal
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, MoveType
from app.training.initial_state import create_initial_state


@pytest.fixture(params=["legacy", "lite"])
def update(request):
    ai = MCTSAI(1, AIConfig(difficulty=7, rngSeed=7, randomness=0, use_neural_net=False))
    ai.hex_encoder = ActionEncoderHex()  # historically always 25-wide
    ai.nnue_policy_model = None
    ai.min_legal_policy_mass = 0.1

    def apply(state, policy):
        if request.param == "legacy":
            node = MCTSNode(state)
            ai._update_node_policy_legacy(node, state, policy, True)
        else:
            node = MCTSNodeLite()
            ai._update_node_policy_lite(node, state, policy, True)
        assert sum(node.policy_map.values()) == pytest.approx(1)
        return node

    return apply


def positions():
    state = create_initial_state(BoardType.HEX8, 2)
    rng = random.Random(7)
    for _ in range(24):
        moves = legal(state)
        yield state, moves
        state = GameEngine.apply_move(state, rng.choice(moves))


@pytest.mark.parametrize("board", [BoardType.HEX8, BoardType.HEXAGONAL])
def test_policy_matches_training_indices_on_both_hex_boards(update, board):
    state = create_initial_state(board, 2)
    moves = legal(state)
    target = moves[-1]
    policy = np.zeros(get_encoder_for_board(board).policy_size)
    policy[encode_move_for_board(target, state.board)] = 1.0
    node = update(state, policy)
    assert node.policy_map[str(target)] == pytest.approx(1.0)
    assert str(node.untried_moves[0]) == str(target)


def test_movement_prior_uses_small_board_direction_and_distance(update):
    state, moves = next(
        (s, ms) for s, ms in positions() if len(ms) > 1 and ms[0].type == MoveType.MOVE_STACK
    )
    policy = np.zeros(get_encoder_for_board(BoardType.HEX8).policy_size)
    policy[encode_move_for_board(moves[-1], state.board)] = 1.0
    assert update(state, policy).policy_map[str(moves[-1])] == pytest.approx(1.0)


@pytest.mark.parametrize("skip_mass", [0.999999, 0.3])
def test_skip_alone_cannot_qualify_a_collapsed_policy(update, skip_mass):
    state, moves = next(
        (s, ms) for s, ms in positions() if any(m.type == MoveType.SKIP_PLACEMENT for m in ms)
    )
    enc = get_encoder_for_board(BoardType.HEX8)
    skip = next(m for m in moves if m.type == MoveType.SKIP_PLACEMENT)
    placement = next(m for m in moves if m.type == MoveType.PLACE_RING)
    policy = np.zeros(enc.policy_size)
    policy[enc.special_base] = skip_mass
    policy[enc.encode_move(placement, state.board)] = 1 - skip_mass
    node = update(state, policy)
    if skip_mass > 0.9:
        assert list(node.policy_map.values()) == pytest.approx([1 / len(moves)] * len(moves))
    else:
        assert node.policy_map[str(skip)] == pytest.approx(skip_mass)
        assert node.policy_map[str(placement)] == pytest.approx(1 - skip_mass)


def test_large_policy_vector_must_not_be_read_on_a_small_board(update):
    state = create_initial_state(BoardType.HEX8, 2)
    moves = legal(state)
    enc = ActionEncoderHex()
    policy = np.zeros(enc.policy_size)
    policy[encode_move_for_board(moves[0], state.board)] = 1.0
    with observe_search() as evidence:
        node = update(state, policy)
    assert evidence.failure == "policy_shape_mismatch"
    assert list(node.policy_map.values()) == pytest.approx([1 / len(moves)] * len(moves))


def test_nonfinite_legal_mass_is_reported(update):
    state = create_initial_state(BoardType.HEX8, 2)
    moves = legal(state)
    policy = np.zeros(get_encoder_for_board(BoardType.HEX8).policy_size)
    policy[encode_move_for_board(moves[0], state.board)] = np.nan
    with observe_search() as evidence:
        node = update(state, policy)
    assert evidence.failure == "neural_inference_failed"
    assert list(node.policy_map.values()) == pytest.approx([1 / len(moves)] * len(moves))
