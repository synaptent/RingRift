"""The v5-heavy architecture is detected from the resolved checkpoint path.

Ladder ids such as ringrift_best_sq19_3p have no file of their own; the
loader resolves them to a real checkpoint later. Detection only looked at
the configured id, so a v5-heavy file reached the v2 loader and every
square19 3-player request at levels 3-6 failed.
"""

import os

import pytest
import torch

from app.ai.neural_net import NeuralNetAI
from app.models import AIConfig, BoardType


def _bare(config):
    nn = NeuralNetAI.__new__(NeuralNetAI)
    nn.config = config
    nn._base_dir = "/nonexistent"
    return nn


def test_infer_reads_metadata_from_an_explicit_path(tmp_path):
    path = tmp_path / "ckpt.pth"
    torch.save({"_versioning_metadata": {"model_class": "RingRiftCNN_v5_Heavy"}}, path)
    nn = _bare(AIConfig(difficulty=5, nn_model_id="ringrift_best_sq19_3p"))
    assert nn._infer_model_version_from_checkpoint() is None  # alias has no file
    assert nn._infer_model_version_from_checkpoint(str(path)) == "v5-heavy"


def test_square19_three_player_ladder_model_loads():
    from app.config.ladder_config import get_ladder_tier_config
    from app.training.initial_state import create_initial_state

    models = os.path.join(os.path.dirname(__file__), "..", "..", "..", "models")
    if not os.path.exists(os.path.join(models, "ringrift_best_square19_3p.pth")):
        pytest.skip("square19 3p model file not present")
    tier = get_ladder_tier_config(3, BoardType.SQUARE19, 3)
    nn = NeuralNetAI(1, AIConfig(difficulty=3, nn_model_id=tier.model_id, num_players=3), board_type=BoardType.SQUARE19)
    values, _ = nn.evaluate_batch([create_initial_state(board_type=BoardType.SQUARE19, num_players=3)])
    assert len(values) == 1
