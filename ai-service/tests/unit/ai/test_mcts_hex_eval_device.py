"""MCTS hex evaluation must feed the model inputs on its device and dtype.

Production hex models run in half precision (hex8) or on MPS (hexagonal).
_evaluate_hex_batch built CPU float32 tensors, so every network call raised;
MCTS then dropped the network for the rest of the game (hex8 L7/L8) or the
request failed (hexagonal L8).
"""

import random

import numpy as np
import pytest
import torch

from app.ai.mcts_ai import MCTSAI
from app.ai.neural_net import NeuralNetAI
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameStatus
from app.rules.default_engine import DefaultRulesEngine
from app.training.encoding import get_encoder_for_board_type
from app.training.export_core import encode_state_with_history
from app.training.initial_state import create_initial_state


class _HalfModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1, dtype=torch.float16))
        self.seen = None

    def forward(self, x, g, hex_mask=None):
        self.seen = (x.dtype, x.device, g.dtype, g.device)
        if x.dtype != self.w.dtype:
            raise RuntimeError("Mismatched Tensor types")
        n = x.shape[0]
        return torch.zeros(n, 2, dtype=self.w.dtype), torch.zeros(n, 10, dtype=self.w.dtype)


class _FeatureStub:
    def _extract_features(self, state, with_frame_stacking=True):
        return np.zeros((40, 9, 9), dtype=np.float32), np.zeros(20, dtype=np.float32)


def test_hex_batch_inputs_match_model_dtype():
    ai = MCTSAI(1, AIConfig(difficulty=7, use_neural_net=False, board_type="hex8"))
    model = _HalfModel()
    ai.hex_model = model
    ai.neural_net = _FeatureStub()
    state = create_initial_state(board_type=BoardType.HEX8, num_players=2)
    values, policies = ai._evaluate_hex_batch([state])
    assert model.seen[0] == torch.float16 and model.seen[2] == torch.float16
    assert values == [0.0]
    assert len(policies) == 1 and policies[0].dtype.name == "float32"


class _RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, g, hex_mask=None):
        self.features, self.globals = x.numpy(), g.numpy()
        return torch.zeros(len(x), 4), torch.zeros(len(x), 10)


def _network(feature_version, history):
    """The input side of a hex8 network, without a network file."""
    nn = NeuralNetAI(1, AIConfig(difficulty=7, network_history=history))
    nn._hex_encoder = get_encoder_for_board_type(BoardType.HEX8, "v2", feature_version=feature_version)
    nn._ensure_model_initialized = lambda *a, **k: None
    return nn


@pytest.mark.parametrize("players", [2, 3, 4])
@pytest.mark.parametrize("history", [None, "real"])
def test_hex_batch_gives_the_model_its_own_networks_input(players, history):
    """Every position keeps the network's feature version and choice of earlier positions."""
    nn, rng, engine = _network(2, history), random.Random(players), DefaultRulesEngine()
    states, frames, extracted = [create_initial_state(BoardType.HEX8, players)], [], []
    for _ in range(20):
        frames.append(nn._extract_features(states[-1])[0])
        moves = engine.get_valid_moves(states[-1], states[-1].current_player)
        states.append(GameEngine.apply_move(states[-1], rng.choice(moves)))
        assert states[-1].game_status == GameStatus.ACTIVE
    frames.append(nn._extract_features(states[-1])[0])

    expected = []
    for i, state in enumerate(states):
        if history == "real":
            expected.append(encode_state_with_history(nn, state, frames[:i], 3)[0])
        else:
            expected.append(np.concatenate([frames[i]] * 4))
        extracted.append(nn._extract_features(state)[1])

    ai = MCTSAI(1, AIConfig(difficulty=7, use_neural_net=False, board_type="hex8"))
    ai.hex_model, ai.neural_net = _RecordingModel(), nn
    nn.begin_search(states[0])
    values, policies = ai._evaluate_hex_batch(states)

    assert np.array_equal(ai.hex_model.features, np.array(expected, dtype=np.float32))
    assert np.array_equal(ai.hex_model.globals, np.array(extracted, dtype=np.float32))
    assert len(values) == len(policies) == len(states)
    # Global 18 is game progress in version 1 and the chain-capture flag in version 2.
    assert not np.array_equal(_network(1, None)._extract_features(states[-1])[1], extracted[-1])
