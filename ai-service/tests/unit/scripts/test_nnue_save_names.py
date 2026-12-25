"""The averaged, quantized and pruned networks are saved beside the main one, under their own names."""

from __future__ import annotations

import os

import pytest
import torch

import scripts.train_nnue as trainer_script
from app.models import BoardType


@pytest.mark.parametrize(
    ("save_path", "expected"),
    [
        ("models/net.pt", "models/net_ema.pt"),
        ("models/net.pth", "models/net_ema.pth"),
        ("runs.pt/old.pth/net.pt", "runs.pt/old.pth/net_ema.pt"),
        ("net.pt.v2.pth", "net.pt.v2_ema.pth"),
        ("models/net", "models/net_ema.pt"),
        ("models.pt/net", "models.pt/net_ema.pt"),
        ("net.ckpt", "net.ckpt_ema.pt"),
    ],
)
def test_only_the_ending_of_the_file_name_counts(save_path, expected):
    assert trainer_script.companion_path(save_path, "_ema") == expected


@pytest.mark.parametrize(
    ("save_path", "averaged", "pruned"),
    [
        ("net.pth", "net_ema.pth", "net_pruned.pth"),
        ("net", "net_ema.pt", "net_pruned.pt"),
        ("runs.pt/net.pt", "runs.pt/net_ema.pt", "runs.pt/net_pruned.pt"),
    ],
)
def test_every_network_gets_its_own_file(tmp_path, monkeypatch, save_path, averaged, pruned):
    """A short run on made-up positions, with bare file names as well."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trainer_script, "report_training_metrics", lambda **_: None)
    report = trainer_script.train_nnue(
        db_paths=[], board_type=BoardType.HEX8, num_players=2, epochs=1, batch_size=64,
        learning_rate=1e-3, weight_decay=1e-5, val_split=0.1, early_stopping_patience=99,
        hidden_dim=8, num_hidden_layers=2, sample_every_n=1, min_game_length=0, max_samples=None,
        save_path=save_path, device=torch.device("cpu"), seed=1, demo=True, ema=True, pruning=True,
    )
    saved = {os.path.relpath(os.path.join(folder, name)) for folder, _, names in os.walk(".") for name in names}
    assert {name for name in saved if "net" in name} == {save_path, averaged, pruned}
    assert report["pruned_model_path"] == pruned
    main = torch.load(save_path, weights_only=False)
    assert "ema_state_dict" in main and "is_ema" not in main
    assert torch.load(averaged, weights_only=False)["is_ema"] is True


def test_the_script_accepts_a_bare_file_name(tmp_path, monkeypatch):
    class Started(Exception):
        pass

    def train_nnue(*, save_path, **_):
        assert save_path == "net.pt"
        raise Started

    monkeypatch.chdir(tmp_path)
    for name, value in (("HAS_RESOURCE_GUARD", False), ("HAS_TRAINING_COORDINATOR", False), ("train_nnue", train_nnue)):
        monkeypatch.setattr(trainer_script, name, value)
    with pytest.raises(Started):
        trainer_script.main(["--demo", "--save-path", "net.pt", "--run-dir", str(tmp_path / "run")])
