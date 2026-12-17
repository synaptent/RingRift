"""Exercise device selection with synthetic availability, without a GPU allocation."""

from unittest.mock import Mock

import pytest
import torch

from app.ai import gpu_batch
from app.ai.mcts_ai import MCTSAI
from app.ai.tensor_gumbel_tree import TensorGumbelTree
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state


def _search(incremental):
    ai = MCTSAI(
        1, AIConfig(
            difficulty=7, think_time=10, randomness=0.0, rngSeed=42,
            use_neural_net=False, use_incremental_search=incremental,
        ),
    )
    ai._gpu_enabled = True
    ai._pending_nnue_policy_init = False
    return ai


def test_full_rules_mcts_does_not_allocate_unused_rollout_gpu(monkeypatch):
    ai = _search(False)
    initialize = Mock()
    monkeypatch.setattr(ai, "_ensure_gpu_initialized", initialize)
    monkeypatch.setattr(ai, "_search_legacy", lambda state, moves: (moves[0], None))
    assert ai.select_move(create_initial_state(BoardType.SQUARE8, 2)) is not None
    initialize.assert_not_called()


@pytest.mark.parametrize("board", [BoardType.HEX8, BoardType.HEXAGONAL])
def test_hex_rollouts_cannot_index_square_gpu_arrays(monkeypatch, board):
    ai = _search(True)
    evaluator = Mock()
    monkeypatch.setattr(gpu_batch, "get_device", lambda **kwargs: torch.device("cuda:0"))
    monkeypatch.setattr(gpu_batch, "GPUHeuristicEvaluator", evaluator)
    assert not ai._ensure_gpu_initialized(create_initial_state(board, 2))
    evaluator.assert_not_called()


def test_incremental_evaluator_does_not_outlive_the_board_shape(monkeypatch):
    ai = _search(True)
    evaluator = Mock()
    monkeypatch.setattr(gpu_batch, "get_device", lambda **kwargs: torch.device("cuda:0"))
    monkeypatch.setattr(gpu_batch, "GPUHeuristicEvaluator", evaluator)
    for board, count in [(BoardType.SQUARE8, 2), (BoardType.SQUARE8, 2), (BoardType.SQUARE19, 3)]:
        assert ai._ensure_gpu_initialized(create_initial_state(board, count))
    assert [call.kwargs["board_size"] for call in evaluator.call_args_list] == [8, 19]
    assert evaluator.call_args.kwargs["num_players"] == 3
    assert not ai._ensure_gpu_initialized(create_initial_state(BoardType.HEX8, 2))
    assert ai._gpu_evaluator is None


def test_force_cpu_keeps_batch_and_tensor_search_off_accelerators(monkeypatch):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert gpu_batch.get_device().type == "cpu"
    tree = TensorGumbelTree.create(batch_size=1, max_nodes=4, num_actions=3)
    assert tree.device.type == "cpu"


def test_gpu_still_selectable_for_inference(monkeypatch):
    monkeypatch.delenv("RINGRIFT_FORCE_CPU", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", Mock(side_effect=RuntimeError))
    assert str(gpu_batch.get_device(device_id=1)) == "cuda:1"
