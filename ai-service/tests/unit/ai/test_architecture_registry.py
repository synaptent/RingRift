"""Regression tests for architecture_registry encoder lookup."""

from __future__ import annotations

import pytest

from app.ai.neural_net.architecture_registry import (
    get_encoder_class_for_channels,
    get_encoder_for_model,
    get_validated_encoder,
)
from app.ai.neural_net.constants import BOARD_POLICY_SIZES, BOARD_SPATIAL_SIZES
from app.ai.neural_net.hex_architectures import HexNeuralNet_v4
from app.ai.neural_net.model_factory import create_model_for_board
from app.ai.neural_net.square_architectures import RingRiftCNN_v4
from app.ai.neural_net.v5_heavy import HexNeuralNet_v5_Heavy, RingRiftCNN_v5_Heavy
from app.models import BoardType, Move, MoveType, Position
from app.training.encoding import HexStateEncoderV3, SquareStateEncoder
from app.training.initial_state import create_initial_state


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


@pytest.mark.parametrize(
    ("source", "overrides", "target", "cells"),
    [
        (25, {"board_size": 9}, BoardType.HEX8, 61),
        (25, {"board_type": " HEX8 "}, BoardType.HEX8, 61),
        (9, {"board_type": "hex"}, BoardType.HEXAGONAL, 469),
        (9, {"board_size": 25, "policy_size": 92000}, BoardType.HEXAGONAL, 469),
        (9, {"policy_size": 4600}, BoardType.HEX8, 61),
    ],
)
def test_hex_overrides_rebuild_mask_and_action_indices(source, overrides, target, cells):
    model = HexNeuralNet_v4(board_size=source, num_players=2)
    encoder = get_validated_encoder(model, **overrides)
    board = create_initial_state(target, num_players=2).board
    center = Position(x=0, y=0, z=0)
    move = Move(id="p", type=MoveType.PLACE_RING, player=1, to=center, placementCount=1)
    size = BOARD_SPATIAL_SIZES[target]
    radius = size // 2

    assert encoder.encode_position(center, board) == (radius, radius)
    assert encoder.get_valid_mask().shape == (size, size)
    assert encoder.get_valid_mask().sum() == cells
    assert encoder.encode_move(move, board) == (radius * size + radius) * 3
    assert encoder.policy_size == overrides.get("policy_size", BOARD_POLICY_SIZES[target])
    assert encoder.action_encoder.policy_size == encoder.policy_size


@pytest.mark.parametrize(
    "overrides",
    [
        {"board_type": "square8"},
        {"board_type": "hex8", "board_size": 25},
        {"board_size": 10},
        {"board_type": "typo"},
        {"policy_size": 0},
    ],
)
def test_reject_contradictory_or_unknown_boards(overrides):
    with pytest.raises(ValueError):
        get_validated_encoder(HexNeuralNet_v4(board_size=9), **overrides)


def _check_hex_forward(model, channels):
    import torch

    encoder = get_validated_encoder(model)
    state = create_initial_state(BoardType.HEX8, num_players=2)
    planes, globals_vec = encoder.encode(state)
    assert planes.shape == (channels, 9, 9)
    with torch.inference_mode():
        result = model.eval()(torch.from_numpy(planes[None]), torch.from_numpy(globals_vec[None]))
    assert result[1].shape == (1, encoder.policy_size)


@pytest.mark.parametrize(("tier", "channels"), [("low", 40), ("v3-low", 64)])
def test_factory_lite_encoders_follow_actual_model_inputs(tier, channels):
    model = create_model_for_board(
        BoardType.HEX8,
        in_channels=channels // 4,
        memory_tier=tier,
        num_players=2,
        num_filters=16,
        num_res_blocks=1,
    )
    state = create_initial_state(BoardType.HEX8, num_players=2)
    assert get_encoder_for_model(model).encode(state)[0].shape == (channels, 9, 9)
    _check_hex_forward(model, channels)


@pytest.mark.parametrize("channels", [40, 64])
@pytest.mark.parametrize("geometry", [False, True])
def test_heavy_encoders_supply_only_external_planes(channels, geometry):
    model = HexNeuralNet_v5_Heavy(
        board_size=9,
        in_channels=channels,
        num_filters=16,
        num_se_blocks=1,
        num_attention_blocks=1,
        use_geometry_encoding=geometry,
    )
    _check_hex_forward(model, channels)


@pytest.mark.parametrize("channels", [36, 44])
def test_unsupported_lite_widths_do_not_substitute_forty_planes(channels):
    model = create_model_for_board(
        BoardType.HEX8,
        in_channels=channels // 4,
        memory_tier="v3-low",
        num_players=2,
        num_filters=16,
        num_res_blocks=1,
    )
    assert get_encoder_class_for_channels(channels) is None
    assert get_encoder_for_model(model) is None
    with pytest.raises(ValueError, match=f"{channels}-channel"):
        get_validated_encoder(model)


def test_square_geometry_planes_are_also_internal():
    model = RingRiftCNN_v5_Heavy(
        board_size=8,
        in_channels=56,
        num_filters=16,
        num_se_blocks=1,
        num_attention_blocks=1,
        use_geometry_encoding=True,
    )
    encoder = get_validated_encoder(model, board_type=BoardType.SQUARE8)
    assert isinstance(encoder, SquareStateEncoder)
    assert encoder.encode(create_initial_state(BoardType.SQUARE8, num_players=2))[0].shape == (56, 8, 8)


def test_square_width_cannot_turn_a_hex_model_into_a_square_model():
    model = HexNeuralNet_v4(board_size=9, in_channels=56)
    assert get_encoder_for_model(model) is None
    with pytest.raises(ValueError, match="incompatible"):
        get_validated_encoder(model, board_type="square8")
