"""auto_promote.py promotes only a model that is shown to fit the board and the player count."""

import pytest
import torch

import scripts.auto_promote as auto_promote
from app.models import BoardType
from app.training.model_config_contract import BOARD_POLICY_SIZES

RESULTS = {"estimated_elo": 1600}


@pytest.fixture
def would_promote(tmp_path):
    """Whether a model file with this content would be promoted to hex8 with two players. Copies nothing."""

    def run(content) -> bool:
        path = tmp_path / "model.pth"
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            torch.save(content, path)
        return auto_promote.promote_after_gauntlet(path, "hex8", 2, RESULTS, dry_run=True)

    return run


def _model(*, outputs=2, **config):
    config = {"board_type": "hex8", "policy_size": BOARD_POLICY_SIZES[BoardType.HEX8], **config}
    return {
        "model_state_dict": {"value_fc2.weight": torch.zeros(outputs, 8)},
        "_versioning_metadata": {"config": config},
    }


@pytest.mark.parametrize("config", [{"num_players": 2}, {}], ids=["recorded", "only in the weights"])
def test_a_model_that_fits_is_promoted(would_promote, config):
    assert would_promote(_model(**config))


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (_model(board_type="square8", num_players=2), "board_type: expected hex8, got square8"),
        (_model(num_players=4), "num_players: expected 2, got 4"),
        (_model(outputs=3), "num_players: expected 2, got 3"),
        ({"model_state_dict": {"value_fc2.weight": torch.zeros(2, 8)}}, "doesn't say which board"),
        ({"_versioning_metadata": {"config": {"board_type": "hex8"}}, "model_state_dict": {}}, "could not be checked"),
        (b"not a model", "could not be checked"),
    ],
    ids=["other board", "other player count", "other player count in the weights", "no metadata", "no player count", "broken file"],
)
def test_any_other_model_is_not_promoted(would_promote, capsys, content, reason):
    assert not would_promote(content)
    assert reason in capsys.readouterr().out
