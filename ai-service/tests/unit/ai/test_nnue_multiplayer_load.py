"""Level 4 (minimax + NNUE) must be able to load the 3- and 4-player NNUE files.

Those files are MultiPlayerNNUE checkpoints with one output per player.
load_nnue_model builds a single-output RingRiftNNUE, so loading used to fail
with a size mismatch and level 4 silently used the hand-written evaluation
in every 3- and 4-player game.
"""

import numpy as np
import pytest
import torch

from app.ai import nnue
from app.ai.nnue import MultiPlayerNNUE, NNUEEvaluator, load_nnue_model
from app.models import BoardType


@pytest.fixture(autouse=True)
def _clear_nnue_cache():
    nnue._NNUE_CACHE.clear()
    yield
    nnue._NNUE_CACHE.clear()


def _save_multiplayer_checkpoint(path, num_players=3):
    torch.manual_seed(0)
    model = MultiPlayerNNUE(num_players=num_players, board_type=BoardType.SQUARE8)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture_version": MultiPlayerNNUE.ARCHITECTURE_VERSION,
            "num_players": num_players,
        },
        path,
    )
    model.eval()
    return model


def test_collapse_leaves_single_output_checkpoints_alone():
    state = {"output.weight": torch.ones(1, 32), "output.bias": torch.zeros(1)}
    collapsed, outputs = nnue._collapse_multiplayer_output(state)
    assert outputs == 1
    assert collapsed is state


@pytest.mark.parametrize("num_players", [3, 4])
def test_multiplayer_checkpoint_loads_as_merged_single_score(tmp_path, monkeypatch, num_players):
    path = tmp_path / f"nnue_square8_{num_players}p.pt"
    mp_model = _save_multiplayer_checkpoint(path, num_players)
    monkeypatch.setattr(nnue, "get_nnue_model_path", lambda *a, **k: path)

    model = load_nnue_model(
        BoardType.SQUARE8, num_players=num_players, device="cpu", allow_fresh=False
    )

    assert model is not None
    assert model.used_fresh_weights is False
    features = np.random.default_rng(1).random(
        model.accumulator.in_features, dtype=np.float32
    )
    per_player = np.asarray(mp_model.forward_single(features), dtype=np.float64)
    expected = float(np.tanh(np.arctanh(per_player).mean()))
    assert model.forward_single(features) == pytest.approx(expected, abs=1e-5)


def test_real_three_player_file_is_usable_by_level_4():
    path = nnue.get_nnue_model_path(BoardType.SQUARE8, 3)
    if not path.exists():
        pytest.skip("square8 3-player NNUE file not present in this checkout")
    evaluator = NNUEEvaluator(
        board_type=BoardType.SQUARE8, player_number=1, num_players=3, allow_fresh=False
    )
    assert evaluator.available
    assert evaluator.model.used_fresh_weights is False
