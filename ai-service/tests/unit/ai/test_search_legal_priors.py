"""The same legal policy must reach the CPU, tensor and batched search paths."""
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.ai.canonical_move_encoding import encode_move_for_board, get_encoder_for_board
from app.ai.gumbel_mcts_ai import GumbelMCTSAI
from app.ai.inference_evidence import observe_search
from app.ai.mcts_ai import MCTSAI
from app.ai.tensor_gumbel_tree import (
    GPUGumbelMCTS, GPUGumbelMCTSConfig, MultiTreeMCTS, MultiTreeMCTSConfig,
)
from app.evaluation.search_pairs import legal
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, MoveType
from app.training.initial_state import create_initial_state


class Network:
    def __init__(self, *rows):
        self.rows = rows

    def evaluate_batch(self, states, value_head=None):
        return [0.25] * len(states), self.rows

    @staticmethod
    def encode_move(move, board):
        return encode_move_for_board(move, board)


def position(board):
    state = create_initial_state(board, 2)
    rng = random.Random(7)
    for _ in range(24):
        moves = legal(state)
        if any(m.type == MoveType.SKIP_PLACEMENT for m in moves):
            return state, moves
        state = GameEngine.apply_move(state, rng.choice(moves))
    raise AssertionError("No placement choice")


def policy(state, moves, skip):
    vector = np.zeros(get_encoder_for_board(state.board_type).policy_size, dtype=np.float32)
    for kind, prob in ((MoveType.PLACE_RING, 1 - skip), (MoveType.SKIP_PLACEMENT, skip)):
        index = next(i for i, move in enumerate(moves) if move.type == kind)
        vector[encode_move_for_board(moves[index], state.board)] = prob
    return vector


def tensor():
    return GPUGumbelMCTS(GPUGumbelMCTSConfig(eval_mode="nn", device="cpu", prior_mode="policy"))


def batch():
    return MultiTreeMCTS(MultiTreeMCTSConfig(device="cpu", gumbel_scale=0, use_root_noise=False))


def priors(method, state, moves, net):
    if method == "mcts":
        ai = MCTSAI(1, AIConfig(difficulty=7, use_neural_net=False, randomness=0, rngSeed=7))
        ai.nnue_policy_model = None
        ai.neural_net = net
        node = SimpleNamespace(children=[], policy_map={}, untried_moves=[])
        ai._update_node_policy(node, state, net.rows[0], False)
        return [node.policy_map[str(m)] for m in moves]
    if method == "cpu":
        ai = GumbelMCTSAI.__new__(GumbelMCTSAI)  # Without loading a network
        ai.neural_net, ai.board_type = net, state.board_type
        ai._get_value_head = lambda state: None
        ai._apply_dirichlet_noise = lambda logits, board: logits
        logits = torch.as_tensor(ai._get_policy_logits(state, moves))
    elif method == "batch":
        logits = batch()._evaluate_positions_batch([state], [moves], net, len(moves))[0]
    elif method == "root":
        logits, _ = tensor()._evaluate_position(state, net, moves)
    else:
        search = batch()
        _, rows = search._policy_only_search([state], net, GameEngine)
        return [rows[0][search._move_to_key(m)] for m in moves]
    return logits.double().softmax(0).tolist()


@pytest.mark.parametrize("board", [BoardType.HEX8, BoardType.SQUARE8])
@pytest.mark.parametrize("method", ["mcts", "root", "batch", "cpu", "policy_only"])
@pytest.mark.parametrize("skip", [0.999999, 0.3])
def test_only_ordinary_moves_can_qualify_a_skip_heavy_policy(board, method, skip):
    state, moves = position(board)
    net = Network(policy(state, moves, skip))
    with observe_search() as evidence:
        result = priors(method, state, moves, net)
    assert evidence.failure is None
    assert sum(result) == pytest.approx(1, abs=1e-5)
    if skip > 0.9:
        assert result == pytest.approx([1 / len(moves)] * len(moves))
    else:
        index = next(i for i, move in enumerate(moves) if move.type == MoveType.SKIP_PLACEMENT)
        assert result[index] == pytest.approx(skip, abs=1e-5)
        assert max(result) == pytest.approx(1 - skip, abs=1e-5)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -0.1, 1.1])
@pytest.mark.parametrize("method", ["mcts", "root", "batch", "cpu", "policy_only"])
def test_invalid_probability_signals_failure_instead_of_poisoning_search(invalid, method):
    state, moves = position(BoardType.SQUARE8)
    vector = policy(state, moves, 0.3)
    vector[encode_move_for_board(moves[0], state.board)] = invalid
    with observe_search() as evidence:
        result = priors(method, state, moves, Network(vector))
    assert evidence.failure
    assert result == pytest.approx([1 / len(moves)] * len(moves))


def test_bad_second_batch_row_never_duplicates_the_first_result():
    state, moves = position(BoardType.HEX8)
    net = Network(policy(state, moves, 0.3), None)
    search = batch()
    with observe_search() as evidence:
        result, rows = search._policy_only_search([state, state], net, GameEngine)
    assert len(rows) == len(result) == 2
    assert evidence.failure
    assert max(rows[0].values()) == pytest.approx(0.7)
    assert max(rows[1].values()) == pytest.approx(1 / len(moves))


@pytest.mark.parametrize("board", [BoardType.HEX8, BoardType.SQUARE8])
def test_raw_legal_mass_and_used_prior_are_distinct(board):
    state, moves = position(board)
    search = tensor()
    skip = next(m for m in moves if m.type == MoveType.SKIP_PLACEMENT)
    ordinary = next(m for m in moves if m.type == MoveType.PLACE_RING)
    logits, value = search._evaluate_position(state, Network(policy(state, moves, 0.999999)), moves)
    assert value == 0.25
    assert search._legal_policy_mass == pytest.approx(1)
    assert search._ordinary_policy_mass == pytest.approx(1e-6)
    assert search._prior_source == "low_mass"
    assert logits.max() == logits.min()
    # The same guard applies after a candidate, before selecting a reply.
    assert search._ordered_replies(
        state, policy(state, moves, 0.999999), Network(), [ordinary, skip]
    ) == [ordinary, skip]
    search._evaluate_position(state, Network(policy(state, moves, 0.3)), moves)
    assert search._prior_source == "network"
    assert search._ordinary_policy_mass == pytest.approx(0.7)


def test_one_network_output_is_shared_by_its_alternative_actions():
    from app.ai.legal_priors import project_policy

    state, moves = position(BoardType.HEX8)
    enc = get_encoder_for_board(state.board_type)
    special = next(m for m in moves if m.type == MoveType.SKIP_PLACEMENT)
    choice = special.model_copy(update={"type": MoveType.NO_LINE_ACTION})
    ordinary = next(m for m in moves if m.type == MoveType.PLACE_RING)
    assert enc.encode_move(special, state.board) == enc.encode_move(choice, state.board)
    mapped = project_policy(policy(state, moves, 0.3), [ordinary, special, choice], state.board, Network())
    assert mapped.legal_mass == pytest.approx(1)
    assert mapped.probabilities.tolist() == pytest.approx([0.7, 0.15, 0.15])


def test_unencodable_move_does_not_silently_dominate():
    from app.ai.legal_priors import project_policy

    prior = project_policy(
        torch.tensor([0.45, 0.15, 0.4]), [0, 1, -1], None,
        SimpleNamespace(encode_move=lambda move, board: move),
    )
    assert prior.probabilities.tolist() == pytest.approx([0.5, 1/6, 1/3])


@pytest.mark.parametrize("method", ["mcts", "root", "batch", "cpu", "policy_only"])
def test_empty_prediction_is_different_from_mass_on_illegal_moves(method):
    state, moves = position(BoardType.HEX8)
    vector = np.zeros(get_encoder_for_board(state.board_type).policy_size)
    with observe_search() as broken:
        result = priors(method, state, moves, Network(vector))
    assert broken.failure
    assert result == pytest.approx([1 / len(moves)] * len(moves))
    vector[-1] = 1.0
    with observe_search() as weak:
        result = priors(method, state, moves, Network(vector))
    assert weak.failure is None
    assert result == pytest.approx([1 / len(moves)] * len(moves))


@pytest.mark.parametrize("net", [None, object()])
def test_missing_required_network_cannot_report_a_prior(net):
    state, moves = position(BoardType.HEX8)
    search = tensor()
    with observe_search() as evidence:
        logits, value = search._evaluate_position(state, net, moves)
    assert evidence.failure == "neural_inference_failed"
    assert search._prior_source == evidence.failure
    assert search._legal_policy_mass is None
    assert logits.max() == logits.min()
    assert value == 0.0
