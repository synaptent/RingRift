"""UniversalAI gives a network the input its training data was made with.

Training stacks the current position on the three before it, one per move by any
player. UniversalAI used to repeat the current position four times, and on
square boards used a different encoder, so tests that let a network play without
search (such as the "beats a random player" checks) rated it on input it had
never seen.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from app.ai.neural_net import NeuralNetAI
from app.ai.neural_net.constants import get_policy_size_for_board
from app.ai.random_ai import RandomAI
from app.ai.unified_loader import (
    InferredModelConfig,
    LoadedModel,
    ModelArchitecture,
    infer_config_from_checkpoint,
)
from app.ai.universal_ai import UniversalAI
from app.models import AIConfig, BoardType, GameStatus
from app.rules.default_engine import DefaultRulesEngine
from app.training.encoding import get_encoder_for_board_type
from app.training.export_core import encode_state_with_history
from app.training.game_gauntlet import play_single_game
from app.training.initial_state import create_initial_state


class _RecordingNetwork(nn.Module):
    """Keeps every input it is asked about; prefers no move."""

    def __init__(self, policy_size: int):
        super().__init__()
        self.policy_size = policy_size
        self.inputs: list[tuple[np.ndarray, np.ndarray]] = []

    def forward(self, x: torch.Tensor, globals_vec: torch.Tensor):
        self.inputs.append((x[0].numpy().copy(), globals_vec[0].numpy().copy()))
        return torch.zeros((1, 2)), torch.zeros((1, self.policy_size))


def _player(seat: int, board_type: BoardType, feature_version: int = 2) -> UniversalAI:
    hexagonal = board_type in (BoardType.HEX8, BoardType.HEXAGONAL)
    arch = ModelArchitecture.HEX_V2 if hexagonal else ModelArchitecture.CNN_V2
    loaded = LoadedModel(
        model=_RecordingNetwork(get_policy_size_for_board(board_type)),
        architecture=arch,
        config=InferredModelConfig(architecture=arch, board_type=board_type, feature_version=feature_version),
        checkpoint_path=Path("fake.pth"),
        device=torch.device("cpu"),
        has_policy=True,
    )
    return UniversalAI(seat, AIConfig(difficulty=5, rng_seed=seat), loaded_model=loaded, board_type=board_type)


def _export_encoder(board_type: BoardType) -> NeuralNetAI:
    """Built like export_replay_dataset.build_encoder, without a network."""
    encoder = NeuralNetAI(1, AIConfig(difficulty=5))
    if board_type in (BoardType.HEX8, BoardType.HEXAGONAL):
        encoder._hex_encoder = get_encoder_for_board_type(board_type, "v2", feature_version=2)
    return encoder


@pytest.mark.parametrize("num_players", [2, 3])
@pytest.mark.parametrize("board_type", [BoardType.SQUARE8, BoardType.SQUARE19, BoardType.HEX8])
def test_input_equals_the_training_export(board_type: BoardType, num_players: int) -> None:
    engine = DefaultRulesEngine()
    players = {seat: _player(seat, board_type) for seat in range(1, num_players + 1)}
    export, frames = _export_encoder(board_type), []
    rng = random.Random(3)
    state = create_initial_state(board_type, num_players)
    compared = 0

    for _ in range(40):
        if state.game_status != GameStatus.ACTIVE:
            break
        expected = encode_state_with_history(export, state, frames, 3)
        for player in players.values():
            player.observe_position(state)
        mover = players[state.current_player]
        inputs = mover.loaded_model.model.inputs
        asked = len(inputs)
        assert mover.select_move(state) is not None
        if len(inputs) > asked:
            np.testing.assert_array_equal(inputs[-1][0], expected[0])
            np.testing.assert_array_equal(inputs[-1][1], expected[1])
            compared += 1
        frames.append(expected[0][: expected[0].shape[0] // 4])
        state = engine.apply_move(state, rng.choice(mover.get_valid_moves(state)))

    assert compared >= 20


def test_match_loop_shows_every_position_to_every_network_player(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[int, list[int]] = {1: [], 2: []}
    monkeypatch.setattr(
        UniversalAI,
        "observe_position",
        lambda self, state: seen[self.player_number].append(len(state.move_history)),
    )
    play_single_game(
        _player(1, BoardType.SQUARE8), _player(2, BoardType.SQUARE8), BoardType.SQUARE8, max_moves=12
    )
    assert seen[1] == seen[2]
    assert len(seen[1]) >= 12
    assert seen[1] == sorted(seen[1])


def test_match_loop_still_accepts_players_without_the_hook() -> None:
    config = AIConfig(difficulty=1, rng_seed=1)
    result = play_single_game(RandomAI(1, config), RandomAI(2, config), BoardType.SQUARE8, max_moves=6)
    assert result.move_count >= 6


@pytest.mark.parametrize("how", ["reset", "new game shown"])
def test_positions_of_the_last_game_are_forgotten(how: str) -> None:
    ai = _player(1, BoardType.SQUARE8)
    engine = DefaultRulesEngine()
    state = create_initial_state(BoardType.SQUARE8, 2)
    for _ in range(3):
        ai.observe_position(state)
        state = engine.apply_move(state, ai.get_valid_moves(state)[0]) if state.current_player == 1 else state
    if how == "reset":
        ai.reset_for_new_game(rng_seed=1)

    fresh = create_initial_state(BoardType.SQUARE8, 2)
    ai.observe_position(fresh)
    ai.select_move(fresh)
    stacked, _ = ai.loaded_model.model.inputs[-1]
    assert stacked[12].any()
    assert not stacked[14:].any()


def test_without_the_match_loop_the_old_input_is_kept() -> None:
    ai = _player(1, BoardType.SQUARE8)
    state = create_initial_state(BoardType.SQUARE8, 2)
    ai.select_move(state)
    expected, _ = ai._get_encoder().encode(state)
    np.testing.assert_array_equal(ai.loaded_model.model.inputs[-1][0], expected)


@pytest.mark.parametrize("saved, used", [({"feature_version": 2}, 2), ({}, 1)])
def test_loader_reads_the_input_layout_from_the_checkpoint(saved: dict, used: int) -> None:
    config = infer_config_from_checkpoint({}, ModelArchitecture.HEX_V2, {"config": saved})
    assert config.feature_version == used


@pytest.mark.parametrize("width, wanted", [(21, "fast"), (49, "full")])
def test_heuristic_inputs_match_the_ones_trained_on(
    width: int, wanted: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.training.fast_heuristic_features as fhf

    monkeypatch.setattr(fhf, "extract_heuristic_features", lambda *a, **k: np.full(21, 1.0, dtype=np.float32))
    monkeypatch.setattr(fhf, "extract_full_heuristic_features", lambda *a, **k: np.full(49, 2.0, dtype=np.float32))
    given: list[torch.Tensor] = []

    class Network(nn.Module):
        num_heuristics = width

        def forward(self, x, globals, heuristics):
            given.append(heuristics)
            return torch.zeros((1, 2)), torch.zeros((1, 10))

    ai = _player(1, BoardType.SQUARE8)
    ai._call_cnn_model(
        Network(), torch.zeros((1, 56, 8, 8)), torch.zeros((1, 20)), create_initial_state(BoardType.SQUARE8, 2)
    )
    assert given[0].shape == (1, width)
    assert float(given[0][0, 0]) == {"fast": 1.0, "full": 2.0}[wanted]
