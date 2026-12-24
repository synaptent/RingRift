"""3- and 4-player NNUE files load in scripts, and score as they do in the service."""

from __future__ import annotations

import pytest
import torch

from app.ai.nnue import MultiPlayerNNUE, _read_verified_nnue, get_feature_dim, nnue_checkpoint_metadata
from app.ai.serving_checkpoint import checkpoint_digest
from app.ai.unified_loader import UnifiedModelLoader
from app.models import BoardType

BOARD = BoardType.HEX8


def _save(path, num_players: int):
    torch.manual_seed(num_players)
    torch.save({
        "model_state_dict": MultiPlayerNNUE(num_players=num_players, board_type=BOARD).state_dict(),
        "architecture_version": MultiPlayerNNUE.ARCHITECTURE_VERSION,
        **nnue_checkpoint_metadata(BOARD, num_players),
    }, path)
    return path


@pytest.mark.parametrize("num_players", [3, 4])
def test_scores_are_the_same_as_in_the_service(tmp_path, num_players):
    path = _save(tmp_path / "net.pt", num_players)
    script = UnifiedModelLoader(device="cpu").load(
        path, board_type=BOARD, num_players=num_players, allow_fresh=False
    ).model.eval()
    service = _read_verified_nnue(path, BOARD, num_players, checkpoint_digest(path)).eval()
    features = torch.rand(16, get_feature_dim(BOARD))
    with torch.no_grad():
        assert torch.equal(script(features), service(features))


def test_a_network_for_another_player_count_is_still_refused(tmp_path):
    path = _save(tmp_path / "net.pt", 4)
    with pytest.raises(RuntimeError, match="size mismatch"):
        UnifiedModelLoader(device="cpu").load(path, board_type=BOARD, num_players=3, allow_fresh=False)
