"""A checkpoint records whether its value columns were trained one per seat.

Without that, search reads a per-seat network as "column 0 = side to move" and
scores every position with seat 1's value.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from app.ai.gumbel_mcts_ai import GumbelMCTSAI
from app.ai.neural_net import NeuralNetAI
from app.ai.neural_net.constants import get_policy_size_for_board
from app.ai.neural_net.hex_architectures import HexNeuralNet_v2
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state
from app.training.model_versioning import save_model_checkpoint


def _load(tmp_path: Path, trained_per_seat: bool | None, name: str = "net") -> NeuralNetAI:
    torch.manual_seed(0)
    model = HexNeuralNet_v2(
        in_channels=40, global_features=20, num_res_blocks=2, num_filters=32,
        board_size=9, hex_radius=4, policy_size=get_policy_size_for_board(BoardType.HEX8),
        num_players=4,
    )
    if trained_per_seat is not None:
        model.per_player_value_heads_trained = trained_per_seat
    path = tmp_path / f"{name}.pth"
    save_model_checkpoint(model, str(path), board_type=BoardType.HEX8, num_players=4)
    net = NeuralNetAI(3, AIConfig(difficulty=5, nn_model_id=str(path)), board_type=BoardType.HEX8)
    net._ensure_model_initialized(BoardType.HEX8, num_players=4)
    return net


def _value_column(net: NeuralNetAI) -> int | None:
    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai.player_number, ai.neural_net = 3, net
    return ai._get_value_head(create_initial_state(board_type=BoardType.HEX8, num_players=4))


@pytest.mark.parametrize(("marker", "column"), [(True, 2), (False, None), (None, None)])
def test_search_reads_the_columns_the_checkpoint_was_trained_with(tmp_path, marker, column) -> None:
    assert _value_column(_load(tmp_path, marker)) == column


def test_marker_survives_the_shared_model_cache(tmp_path) -> None:
    first = _load(tmp_path, True)
    again = NeuralNetAI(
        1, AIConfig(difficulty=5, nn_model_id=str(tmp_path / "net.pth")), board_type=BoardType.HEX8
    )
    again._ensure_model_initialized(BoardType.HEX8, num_players=4)
    assert again.model is first.model
    assert _value_column(again) == 2
