"""Training stamps the network with the value mode it is about to train."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.models import BoardType
from app.training import train as train_module
from app.training.config import TrainConfig
from app.training.replay_filter import REPLAY_FILTER_VERSION


class _ReachedTraining(Exception):
    """Raised right after setup, so the test never trains."""


@pytest.mark.parametrize("multi_player", [True, False])
def test_training_records_the_value_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multi_player: bool
) -> None:
    rows = 120
    indices, values = np.empty(rows, dtype=object), np.empty(rows, dtype=object)
    for row in range(rows):
        indices[row] = np.asarray([row], dtype=np.int32)
        values[row] = np.asarray([1.0], dtype=np.float32)
    data = tmp_path / "marker.npz"
    np.savez(
        data,
        features=np.zeros((rows, 40, 9, 9), dtype=np.float32),
        globals=np.zeros((rows, 20), dtype=np.float32),
        values=np.ones(rows, dtype=np.float32),
        values_mp=np.tile(np.asarray([1.0, 1 / 3, -1 / 3, -1.0], dtype=np.float32), (rows, 1)),
        num_players=np.full(rows, 4, dtype=np.int32),
        policy_indices=indices,
        policy_values=values,
        policy_encoding=np.asarray("board_aware"),
        board_type=np.asarray("hex8"),
        board_size=np.asarray(9),
        history_length=np.asarray(3),
        feature_version=np.asarray(2),
        encoder_version=np.asarray("v2"),
        in_channels=np.asarray(40),
        replay_filter_version=np.asarray(REPLAY_FILTER_VERSION),
    )

    seen = []
    prepare = train_module.prepare_training_model_artifacts

    def capture(*args, **kwargs):
        artifacts = prepare(*args, **kwargs)
        seen.append(artifacts.model)
        return artifacts

    def stop(*args, **kwargs):
        raise _ReachedTraining

    monkeypatch.setattr(train_module, "prepare_training_model_artifacts", capture)
    monkeypatch.setattr(train_module, "initialize_checkpoint_services", stop)

    with pytest.raises(_ReachedTraining):
        train_module.train_model(
            config=TrainConfig(
                board_type=BoardType.HEX8, num_players=4, batch_size=16, epochs_per_iter=1
            ),
            data_path=str(data),
            save_path=str(tmp_path / "net.pth"),
            checkpoint_dir=str(tmp_path / "ckpt"),
            multi_player=multi_player,
            num_players=4,
            model_version="v2",
            num_res_blocks=2,
            num_filters=32,
            auto_tune_batch_size=False,
            skip_freshness_check=True,  # made-up rows, no games behind them
        )

    assert seen[0].per_player_value_heads_trained is multi_player
