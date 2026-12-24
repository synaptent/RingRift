"""Unit tests for UniversalAI NNUE/CNN policy selection, evaluation, and seeding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from app.ai.neural_net.constants import get_policy_size_for_board
from app.ai.neural_net.hex_architectures import HexNeuralNet_v2
from app.ai.neural_net.square_encoding import ActionEncoderSquare8
from app.ai.unified_loader import InferredModelConfig, LoadedModel, ModelArchitecture
from app.ai.universal_ai import UniversalAI
from app.models import AIConfig, BoardType, Move, MoveType, Position
from app.training.initial_state import create_initial_state
from app.training.model_versioning import save_model_checkpoint


class _FakeNNUEPolicyModel(nn.Module):
    """Minimal NNUE-with-policy model, called as the real one is."""

    def __init__(self, board_cells: int, preferred_to_idx: int, value_scalar: float = 0.42):
        super().__init__()
        self.board_cells = board_cells
        self.preferred_to_idx = preferred_to_idx
        self.value_scalar = value_scalar
        self.calls = 0

    def forward(self, features: torch.Tensor, return_policy: bool = False):
        self.calls += 1
        batch = features.shape[0]
        value = torch.full((batch, 1), self.value_scalar, dtype=torch.float32)
        if not return_policy:
            return value
        from_logits = torch.zeros((batch, self.board_cells), dtype=torch.float32)
        to_logits = torch.full((batch, self.board_cells), -5.0, dtype=torch.float32)
        to_logits[:, self.preferred_to_idx] = 10.0
        return value, from_logits, to_logits


class _FakeCNNModel(nn.Module):
    """Minimal v2-style CNN model requiring both spatial x and globals g."""

    def __init__(self, policy_size: int, preferred_idx: int, values: list[float]):
        super().__init__()
        self.policy_size = policy_size
        self.preferred_idx = preferred_idx
        self.values = values
        self.calls = 0

    def forward(self, x: torch.Tensor, globals_vec: torch.Tensor):
        self.calls += 1
        batch = x.shape[0]
        val = torch.tensor(self.values, dtype=torch.float32).unsqueeze(0).expand(batch, -1)
        policy = torch.full((batch, self.policy_size), -5.0, dtype=torch.float32)
        policy[:, self.preferred_idx] = 12.0
        return val, policy


def _make_loaded(
    model: nn.Module,
    arch: ModelArchitecture,
    board_type: BoardType,
    *,
    num_players: int = 2,
    policy_size: int = 64,
) -> LoadedModel:
    return LoadedModel(
        model=model,
        architecture=arch,
        config=InferredModelConfig(
            architecture=arch,
            board_type=board_type,
            num_players=num_players,
            policy_size=policy_size,
        ),
        checkpoint_path=Path("fake.pth"),
        device=torch.device("cpu"),
        has_policy=arch != ModelArchitecture.NNUE_VALUE_ONLY,
        is_multiplayer_value=num_players > 1,
    )


def _evaluator(loaded: LoadedModel, seat: int, num_players: int) -> UniversalAI:
    return UniversalAI(
        player_number=seat,
        config=AIConfig(difficulty=5, rng_seed=1),
        loaded_model=loaded,
        board_type=BoardType.SQUARE8,
        num_players=num_players,
    )


def test_nnue_policy_selects_highest_scoring_move_without_fallback() -> None:
    """_select_move_nnue_policy must extract features with player_number and map Move.to (x,y)."""
    state = create_initial_state(BoardType.SQUARE8, num_players=2)
    # Target cell (3, 4) -> flat index 4 * 8 + 3 = 35
    target_idx = 4 * 8 + 3
    model = _FakeNNUEPolicyModel(board_cells=64, preferred_to_idx=target_idx)
    loaded = _make_loaded(model, ModelArchitecture.NNUE_WITH_POLICY, BoardType.SQUARE8)

    ai = UniversalAI(
        player_number=1,
        config=AIConfig(difficulty=5, rng_seed=7),
        loaded_model=loaded,
        board_type=BoardType.SQUARE8,
        policy_temperature=0.0,
    )
    move = ai.select_move(state)

    assert model.calls >= 1, "NNUE policy model was never invoked (silent fallback occurred)"
    assert move is not None
    assert move.to == Position(x=3, y=4)


def test_nnue_policy_maps_hex8_positions_correctly() -> None:
    """_get_move_positions / _pos_to_idx must map HEX8 cube coordinates via pos_to_flat_index."""
    state = create_initial_state(BoardType.HEX8, num_players=2)
    # Center (0, 0, 0) on hex8 (size=9, offset=4) -> row=4, col=4 -> flat index 4 * 9 + 4 = 40
    center_idx = 4 * 9 + 4
    model = _FakeNNUEPolicyModel(board_cells=81, preferred_to_idx=center_idx)
    loaded = _make_loaded(model, ModelArchitecture.NNUE_WITH_POLICY, BoardType.HEX8)

    ai = UniversalAI(
        player_number=1,
        config=AIConfig(difficulty=5, rng_seed=11),
        loaded_model=loaded,
        board_type=BoardType.HEX8,
        policy_temperature=0.0,
    )
    move = ai.select_move(state)

    assert model.calls >= 1
    assert move is not None
    assert move.to == Position(x=0, y=0, z=0)


def test_nnue_evaluate_position_passes_player_number_not_board_type() -> None:
    """evaluate_position NNUE branch must pass player_number (int), not board_type."""
    state = create_initial_state(BoardType.SQUARE8, num_players=2)
    model = _FakeNNUEPolicyModel(board_cells=64, preferred_to_idx=0, value_scalar=0.625)
    loaded = _make_loaded(model, ModelArchitecture.NNUE_WITH_POLICY, BoardType.SQUARE8)

    ai = UniversalAI(
        player_number=1,
        config=AIConfig(difficulty=5, rng_seed=3),
        loaded_model=loaded,
        board_type=BoardType.SQUARE8,
    )
    score = ai.evaluate_position(state)

    assert model.calls == 1, "evaluate_position silently fell back to heuristic instead of calling NNUE"
    assert score == pytest.approx(0.625)


def test_cnn_policy_passes_board_to_encode_move_and_picks_preferred_move() -> None:
    """_select_move_cnn_policy must pass game_state.board to encoder.encode_move."""
    state = create_initial_state(BoardType.SQUARE8, num_players=2)
    # Find canonical action index for placing 1 ring at (5, 2)
    dummy_ai = UniversalAI(
        player_number=1,
        config=AIConfig(difficulty=5, rng_seed=1),
        loaded_model=None,
        board_type=BoardType.SQUARE8,
    )
    action_encoder = ActionEncoderSquare8()
    valid_moves = dummy_ai.get_valid_moves(state)
    target_move = next(
        m for m in valid_moves if m.type == MoveType.PLACE_RING and m.to == Position(x=5, y=2) and (m.placement_count or 1) == 1
    )
    target_idx = action_encoder.encode_move(target_move, state.board)
    assert target_idx >= 0

    model = _FakeCNNModel(policy_size=max(target_idx + 10, 4096), preferred_idx=target_idx, values=[0.75, -0.75])
    loaded = _make_loaded(model, ModelArchitecture.CNN_V2, BoardType.SQUARE8, policy_size=max(target_idx + 10, 4096))

    ai = UniversalAI(
        player_number=1,
        config=AIConfig(difficulty=5, rng_seed=1),
        loaded_model=loaded,
        board_type=BoardType.SQUARE8,
        policy_temperature=0.0,
    )
    chosen = ai.select_move(state)

    assert model.calls == 1
    assert chosen is not None
    assert chosen.to == Position(x=5, y=2)
    assert (chosen.placement_count or 1) == 1


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_cnn_evaluate_position_reads_column_0_as_the_side_to_move(num_players: int) -> None:
    """Only column 0 is trained in an unmarked network: the value for the player to move."""
    state = create_initial_state(BoardType.SQUARE8, num_players=num_players)
    assert state.current_player == 1
    model = _FakeCNNModel(policy_size=4096, preferred_idx=0, values=[0.25, -0.85, 0.5, 0.75])
    loaded = _make_loaded(model, ModelArchitecture.CNN_V2, BoardType.SQUARE8, num_players=num_players)

    def value(seat: int) -> float:
        return _evaluator(loaded, seat, num_players).evaluate_position(state)

    assert value(1) == pytest.approx(0.25)
    for seat in range(2, num_players + 1):
        assert value(seat) == pytest.approx(-0.25)
    later = state.model_copy(update={"current_player": 2})
    assert _evaluator(loaded, 2, num_players).evaluate_position(later) == pytest.approx(0.25)
    assert model.calls == num_players + 1, "evaluate_position fell back to the heuristic"


@pytest.mark.parametrize("num_players", [3, 4])
def test_cnn_evaluate_position_reads_own_column_when_trained_per_seat(num_players: int) -> None:
    state = create_initial_state(BoardType.SQUARE8, num_players=num_players)
    values = [0.25, -0.85, 0.5, 0.75]
    model = _FakeCNNModel(policy_size=4096, preferred_idx=0, values=values)
    model.per_player_value_heads_trained = True
    loaded = _make_loaded(model, ModelArchitecture.CNN_V2, BoardType.SQUARE8, num_players=num_players)

    for seat in range(1, num_players + 1):
        assert _evaluator(loaded, seat, num_players).evaluate_position(state) == pytest.approx(values[seat - 1])


@pytest.mark.parametrize("trained_per_seat", [True, False, None])
def test_loaded_checkpoint_tells_evaluate_position_which_column_to_read(tmp_path, trained_per_seat) -> None:
    """The record made in training must survive UnifiedModelLoader."""
    torch.manual_seed(0)
    net = HexNeuralNet_v2(
        in_channels=40, global_features=20, num_res_blocks=2, num_filters=32,
        board_size=9, hex_radius=4, policy_size=get_policy_size_for_board(BoardType.HEX8),
        num_players=4,
    )
    if trained_per_seat is not None:
        net.per_player_value_heads_trained = trained_per_seat
    path = tmp_path / "net.pth"
    save_model_checkpoint(net, str(path), board_type=BoardType.HEX8, num_players=4)
    ai = UniversalAI.from_checkpoint(path, player_number=3, board_type=BoardType.HEX8, num_players=4)
    state = create_initial_state(BoardType.HEX8, num_players=4)

    outputs = []
    ai.loaded_model.model.register_forward_hook(lambda _m, _i, out: outputs.append(out[0][0].tolist()))
    score = ai.evaluate_position(state)

    assert len(outputs) == 1, "evaluate_position fell back to the heuristic"
    columns = outputs[0]
    assert len({abs(c) for c in columns}) == 4
    assert score == pytest.approx(columns[2] if trained_per_seat else -columns[0])


def test_sample_move_uses_seeded_self_rng_not_global_np_random() -> None:
    """_sample_move with temperature > 0 must be reproducible via AIConfig.rng_seed."""
    moves = [
        Move(id=f"m{i}", type=MoveType.PLACE_RING, player=1, to=Position(x=i, y=0))
        for i in range(6)
    ]
    scores = np.array([0.1, 0.2, 0.15, 0.25, 0.05, 0.2], dtype=np.float32)

    ai1 = UniversalAI(player_number=1, config=AIConfig(difficulty=5, rng_seed=42), policy_temperature=1.0)
    ai2 = UniversalAI(player_number=1, config=AIConfig(difficulty=5, rng_seed=42), policy_temperature=1.0)

    # Perturb global numpy RNG between runs to prove self.rng is used instead
    np.random.seed(999)
    seq1 = [ai1._sample_move(moves, scores.copy()).id for _ in range(15)]
    np.random.seed(12345)
    seq2 = [ai2._sample_move(moves, scores.copy()).id for _ in range(15)]

    assert seq1 == seq2
