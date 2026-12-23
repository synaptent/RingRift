"""Regression tests for architecture_registry encoder lookup."""

from __future__ import annotations

from app.ai.neural_net.architecture_registry import get_encoder_for_model
from app.ai.neural_net.hex_architectures import HexNeuralNet_v4
from app.ai.neural_net.square_architectures import RingRiftCNN_v4
from app.ai.neural_net.v5_heavy import HexNeuralNet_v5_Heavy
from app.models import BoardType
from app.training.encoding import HexStateEncoderV3, SquareStateEncoder


def test_get_encoder_for_square_model_uses_square_encoder() -> None:
    model = RingRiftCNN_v4(board_size=8, num_players=2)

    encoder = get_encoder_for_model(model)

    assert isinstance(encoder, SquareStateEncoder)
    assert encoder.board_type == BoardType.SQUARE8
    assert encoder.board_size == 8
    assert encoder.feature_version == 2


def test_get_encoder_for_square19_model_preserves_board_size() -> None:
    model = RingRiftCNN_v4(board_size=19, num_players=2)

    encoder = get_encoder_for_model(model)

    assert isinstance(encoder, SquareStateEncoder)
    assert encoder.board_type == BoardType.SQUARE19
    assert encoder.board_size == 19
    assert encoder.feature_version == 2


def test_get_encoder_for_hex_heavy_model_uses_hex_v3_encoder() -> None:
    model = HexNeuralNet_v5_Heavy(board_size=9, num_players=2)

    encoder = get_encoder_for_model(model)

    assert isinstance(encoder, HexStateEncoderV3)
    assert encoder.board_size == 9
    assert encoder.feature_version == 2


def test_get_encoder_for_hex_v4_model_uses_hex_v3_encoder() -> None:
    model = HexNeuralNet_v4(board_size=9, num_players=2)

    encoder = get_encoder_for_model(model)

    assert isinstance(encoder, HexStateEncoderV3)
    assert encoder.board_size == 9
    assert encoder.feature_version == 2


def test_encoder_name_to_channels_preserves_canonical_hex_v2_40ch() -> None:
    from app.ai.neural_net.architecture_registry import ENCODER_NAME_TO_CHANNELS

    assert ENCODER_NAME_TO_CHANNELS["HexStateEncoder"] == 40
    assert ENCODER_NAME_TO_CHANNELS["HexStateEncoderV3"] == 64
    assert ENCODER_NAME_TO_CHANNELS["SquareStateEncoder"] == 56


def test_checkpoint_version_helpers_handle_none_metadata_and_initial_conv(tmp_path) -> None:
    import torch

    from app.ai.neural_net.architecture_registry import (
        get_encoder_version_from_checkpoint,
        get_model_version_from_checkpoint,
    )

    p1 = tmp_path / "none_meta.pth"
    torch.save(
        {
            "_versioning_metadata": None,
            "state_dict": {"conv1.weight": torch.zeros(32, 64, 3, 3)},
        },
        p1,
    )
    assert get_encoder_version_from_checkpoint(str(p1)) == "v3"
    assert get_model_version_from_checkpoint(str(p1)) == "v2"

    p2 = tmp_path / "none_arch_initial_conv.pth"
    torch.save(
        {
            "_versioning_metadata": {"architecture_version": None},
            "state_dict": {
                "initial_conv.weight": torch.zeros(32, 64, 3, 3),
                "value_fc1.weight": torch.zeros(16, 32),
                "value_fc2.weight": torch.zeros(1, 16),
            },
        },
        p2,
    )
    assert get_encoder_version_from_checkpoint(str(p2)) == "v3"
    assert get_model_version_from_checkpoint(str(p2)) == "v3"

    p3 = tmp_path / "fallback_model_state_dict.pth"
    torch.save(
        {
            "state_dict": None,
            "model_state_dict": {
                "conv1.weight": torch.zeros(32, 64, 3, 3),
                "value_fc1.weight": torch.zeros(16, 32),
                "value_fc2.weight": torch.zeros(1, 16),
            },
        },
        p3,
    )
    assert get_encoder_version_from_checkpoint(str(p3)) == "v3"
    assert get_model_version_from_checkpoint(str(p3)) == "v3"


def test_get_validated_encoder_applies_board_type_and_consistent_sizes() -> None:
    from app.ai.neural_net import POLICY_SIZE_HEX8
    from app.ai.neural_net.architecture_registry import get_validated_encoder

    sq_model = RingRiftCNN_v4(board_size=8, num_players=2)
    sq_enc = get_validated_encoder(sq_model, board_type="square19")
    assert sq_enc.board_type == BoardType.SQUARE19
    assert sq_enc.board_size == 19

    hex_model = HexNeuralNet_v4(board_size=25, num_players=2)
    hex_enc = get_validated_encoder(hex_model, board_size=9)
    assert hex_enc.board_size == 9
    assert hex_enc.policy_size == POLICY_SIZE_HEX8


def test_create_batched_gumbel_mcts_strips_board_type_and_forwards_device() -> None:
    from app.ai.batched_gumbel_mcts import create_batched_gumbel_mcts

    mcts = create_batched_gumbel_mcts("  HEX8  ", num_players=3, device="mps")
    assert mcts.board_type == BoardType.HEX8
    assert mcts.num_players == 3
    assert mcts.device == "mps"
