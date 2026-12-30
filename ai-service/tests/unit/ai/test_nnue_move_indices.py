"""NNUE training and search must address the same from and to logits."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.ai.mcts_ai import MCTSAI
from app.ai.minimax_ai import MinimaxAI
from app.ai.nnue_policy import (
    NNUEPolicyDataset,
    _encode_legal_moves_static,
    encode_moves_for_policy,
    pos_to_flat_index,
)
from app.ai.policy_only_ai import PolicyOnlyAI
from app.models import BoardType, Position
from app.training.initial_state import create_initial_state

BOARDS = [
    (BoardType.SQUARE8, 8, Position(x=1, y=3), 25),
    (BoardType.SQUARE19, 19, Position(x=2, y=17), 325),
    (BoardType.HEX8, 9, Position(x=-3, y=1, z=2), 46),
    (BoardType.HEXAGONAL, 25, Position(x=-10, y=3, z=7), 377),
]


@pytest.mark.parametrize(("board_type", "size", "target", "cell"), BOARDS)
def test_policy_only_destination_uses_the_same_cell_as_the_trained_head(board_type, size, target, cell):
    player = object.__new__(PolicyOnlyAI)
    player.board_type = board_type
    board = create_initial_state(board_type, num_players=2).board
    assert board.size == size
    move = SimpleNamespace(to=target)
    assert cell == pos_to_flat_index(target, size, board_type)
    assert player._encode_move_for_nnue(move, board) == cell
    assert player._encode_move_for_nnue(move, SimpleNamespace()) == cell
    assert player._encode_move_for_nnue(SimpleNamespace(to=None), board) is None


@pytest.mark.parametrize(("board_type", "size", "target", "cell"), BOARDS)
@pytest.mark.parametrize("limit", [0, 2, 4, 6])
def test_tensor_dataset_and_worker_use_identical_indices_and_padding(board_type, size, target, cell, limit):
    origin = Position(x=1, y=0)
    center = size // 2 * (size + 1)
    start = center + 1 if board_type in {BoardType.HEX8, BoardType.HEXAGONAL} else 1
    moves = [
        SimpleNamespace(type="place_ring", to=target),
        SimpleNamespace(type="move_stack", from_pos=origin, to=target),
        SimpleNamespace(type="pick", from_pos=target),
        SimpleNamespace(type="skip"),
    ]
    expected = [
        [center, start, cell, center, 0, 0][:limit],
        [cell, cell, cell, center, 0, 0][:limit],
        ([True] * 4 + [False] * 2)[:limit],
    ]
    dataset = object.__new__(NNUEPolicyDataset)
    dataset.board_size = size
    dataset.config = SimpleNamespace(board_type=board_type, max_moves_per_position=limit)
    worker = _encode_legal_moves_static(moves, size, limit, board_type)
    serial = dataset._encode_legal_moves(moves)
    tensors = encode_moves_for_policy(moves, size, board_type, max_moves=limit, device=torch.device("cpu"))
    for batch in (worker, serial, tensors):
        assert [row.tolist() for row in batch] == expected
    assert [row.dtype for row in tensors] == [torch.long, torch.long, torch.bool]
    for arrays in (worker, serial):
        assert [row.dtype for row in arrays] == [np.int64, np.int64, np.bool_]
    for index, move in enumerate(moves):
        assert dataset._find_move_index(move, moves) == index
    assert dataset._find_move_index(SimpleNamespace(type="missing"), moves) == -1


def test_dataset_matches_both_endpoints_for_moves_of_the_same_type():
    dataset = object.__new__(NNUEPolicyDataset)
    origin, target = Position(x=1, y=3), Position(x=2, y=2)
    moves = [
        SimpleNamespace(type="move_stack", from_pos=start, to=end)
        for start, end in [(None, target), (origin, None), (target, target), (origin, origin), (origin, target)]
    ]
    assert dataset._find_move_index(SimpleNamespace(type="move_stack", from_pos=origin, to=target), moves) == 4


@pytest.mark.parametrize(("board_type", "size", "target", "cell"), BOARDS)
@pytest.mark.parametrize("endpoint", ["from_pos", "to"])
def test_search_agents_evaluate_the_trained_cell(board_type, size, target, cell, endpoint):
    class FakePolicy(torch.nn.Module):
        def forward(self, features, return_policy):
            logits = torch.zeros(1, size * size)
            logits[0, cell] = 10
            if endpoint == "from_pos":
                return torch.zeros(1, 1), logits, torch.zeros_like(logits)
            return torch.zeros(1, 1), torch.zeros_like(logits), logits

    state = create_initial_state(board_type, num_players=2)
    origin = Position(x=0, y=0)
    other = SimpleNamespace(from_pos=origin, to=origin)
    best = SimpleNamespace(from_pos=origin, to=origin)
    setattr(best, endpoint, target)
    moves = [other, best]
    mcts = object.__new__(MCTSAI)
    mcts.nnue_policy_model = FakePolicy()
    mcts.policy_temperature = 0.0
    mcts.prior_uniform_mix = 0.0
    assert mcts._compute_nnue_policy(moves, state) == {str(best): 1.0, str(other): 0.0}
    minimax = object.__new__(MinimaxAI)
    minimax.policy_model = FakePolicy()
    assert minimax._order_by_policy(moves, SimpleNamespace(to_immutable=lambda: state)) == [best, other]
