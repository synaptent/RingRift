"""MCTS hex evaluation must feed the model inputs on its device and dtype.

Production hex models run in half precision (hex8) or on MPS (hexagonal).
_evaluate_hex_batch built CPU float32 tensors, so every network call raised;
MCTS then dropped the network for the rest of the game (hex8 L7/L8) or the
request failed (hexagonal L8).
"""

import numpy as np
import torch

from app.ai.mcts_ai import MCTSAI
from app.models import AIConfig, BoardType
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


def test_hex_batch_inputs_match_model_dtype(monkeypatch):
    ai = MCTSAI(1, AIConfig(difficulty=7, use_neural_net=False, board_type="hex8"))
    model = _HalfModel()
    ai.hex_model = model
    ai.neural_net = _FeatureStub()
    # Exercise the feature-extraction fallback path deterministically.
    monkeypatch.setattr(
        "app.ai.neural_net.architecture_registry.get_encoder_class_for_channels", lambda c: None
    )
    state = create_initial_state(board_type=BoardType.HEX8, num_players=2)
    values, policies = ai._evaluate_hex_batch([state])
    assert model.seen[0] == torch.float16 and model.seen[2] == torch.float16
    assert values == [0.0]
    assert len(policies) == 1 and policies[0].dtype.name == "float32"


def test_hex_batch_uses_actual_seats_and_never_returns_a_partial_batch(monkeypatch):
    ai = MCTSAI(1, AIConfig(difficulty=7, use_neural_net=False, board_type="hex8"))
    ai.hex_model = _HalfModel()
    ai.neural_net = _FeatureStub()
    seen = []

    class BrokenEncoder:
        def __init__(self, board_size, num_players):
            seen.append((board_size, num_players))
            self.calls = 0

        def encode(self, state):
            self.calls += 1
            if self.calls == 2:
                raise ValueError("unsupported encoder")
            return np.zeros((40, 9, 9)), np.zeros(20)

    monkeypatch.setattr(
        "app.ai.neural_net.architecture_registry.get_encoder_class_for_channels",
        lambda c: BrokenEncoder,
    )
    state = create_initial_state(board_type=BoardType.HEX8, num_players=2)
    values, policies = ai._evaluate_hex_batch([state, state])
    assert seen == [(9, 2)]
    assert len(values) == len(policies) == 2
