"""The learning rate each epoch trains with, for every option that sets it. Nothing is trained."""

from __future__ import annotations

import math

import pytest
import torch

import scripts.train_nnue as trainer_script
from app.models import BoardType

PEAK, START = 1e-3, 1e-7
EPOCHS = 20

# On the 900 made-up training positions, --adaptive-warmup picks the warm-up by batch size.
PICKS_1_EPOCH, PICKS_5_EPOCHS, PICKS_10_EPOCHS = {"batch_size": 2}, {"batch_size": 8}, {"batch_size": 32}


@pytest.fixture
def rates(tmp_path, monkeypatch):
    """The rate of each epoch of a run whose training and validation are left out."""
    features, values = trainer_script.create_demo_dataset(BoardType.HEX8, num_samples=1000)
    positions = torch.utils.data.TensorDataset(torch.from_numpy(features), torch.from_numpy(values[:, None]))
    positions.get_game_ids = lambda: [f"game {i // 10}" for i in range(1000)]  # 900 positions are left for training
    seen: list[float] = []

    def train_epoch(trainer, _loader):
        (rate,) = {group["lr"] for group in trainer.optimizer.param_groups}
        seen.append(rate)
        return 0.5

    monkeypatch.setattr(trainer_script, "report_training_metrics", lambda **_: None)
    monkeypatch.setattr(trainer_script, "NNUESQLiteDataset", lambda **_: positions)
    monkeypatch.setattr(trainer_script.NNUETrainer, "train_epoch", train_epoch)
    monkeypatch.setattr(trainer_script.NNUETrainer, "validate", lambda *_, **__: (0.5, 0.5))  # never improves

    def run(**options) -> list[float]:
        seen.clear()
        trainer_script.train_nnue(**{
            "db_paths": ["made-up.db"], "board_type": BoardType.HEX8, "num_players": 2, "epochs": EPOCHS,
            "batch_size": 512, "learning_rate": PEAK, "weight_decay": 1e-5, "val_split": 0.1,
            "early_stopping_patience": 99, "hidden_dim": 8, "num_hidden_layers": 2, "sample_every_n": 1,
            "min_game_length": 0, "max_samples": None, "save_path": str(tmp_path / "net.pt"),
            "device": torch.device("cpu"), "seed": 1, **options,
        })
        return list(seen)

    return run


def cosine(progress: float, peak: float = PEAK) -> float:
    """From the peak down to 1% of it."""
    return peak * (0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2)


def warmup_cosine(warmup: int, peak: float = PEAK) -> list[float]:
    return [
        START + (peak - START) * epoch / warmup if epoch < warmup
        else cosine((epoch - warmup) / (EPOCHS - warmup), peak)
        for epoch in range(EPOCHS)
    ]


COSINE = [cosine(epoch / EPOCHS) for epoch in range(EPOCHS)]
PLATEAU = [PEAK] * 7 + [PEAK / 2] * 6 + [PEAK / 4] * 6 + [PEAK / 8]  # halved after 6 epochs without improvement

warmup_0_fault = pytest.mark.xfail(strict=True, reason="the rate starts at 1e-7 and never gets past 1% of the peak")
adaptive_fault = pytest.mark.xfail(strict=True, reason="the cosine keeps the length it had for --warmup-epochs")

SCHEDULES = [
    pytest.param({}, warmup_cosine(5), 5, id="default"),
    pytest.param({"warmup_epochs": 2}, warmup_cosine(2), 2, id="warmup-2"),
    pytest.param({"warmup_epochs": 3}, warmup_cosine(3), 3, id="warmup-3"),
    pytest.param({"warmup_epochs": 0}, COSINE, 0, id="warmup-0", marks=warmup_0_fault),
    pytest.param({"lr_schedule": "cosine"}, COSINE, 5, id="cosine"),
    pytest.param({"lr_schedule": "plateau"}, PLATEAU, 5, id="plateau"),
    pytest.param({"lr_batch_scale": True, "batch_size": 128}, warmup_cosine(5, PEAK / 2), 5, id="batch-scale"),
    pytest.param({"lookahead": True}, warmup_cosine(5), 5, id="lookahead"),
    pytest.param({"lars": True}, warmup_cosine(5), 5, id="lars"),
    pytest.param({"adaptive_warmup": True, **PICKS_5_EPOCHS}, warmup_cosine(5), 5, id="adaptive-as-asked"),
    pytest.param(
        {"adaptive_warmup": True, **PICKS_1_EPOCH}, warmup_cosine(1), 1, id="adaptive-shorter", marks=adaptive_fault,
    ),
    pytest.param(
        {"adaptive_warmup": True, **PICKS_10_EPOCHS}, warmup_cosine(10), 10, id="adaptive-longer", marks=adaptive_fault,
    ),
]


@pytest.mark.parametrize(("options", "described", "_warmup"), SCHEDULES)
def test_the_rate_is_what_the_schedule_describes(rates, options, described, _warmup):
    assert rates(**options) == pytest.approx(described)


# The waves are checked against the same run without them, so the two known faults above don't matter here.
# The last three are what training_control.py, unified_config.py and run_improvement_loop.py ask for.
@pytest.mark.parametrize("period", [5, 4])
@pytest.mark.parametrize(("options", "warmup"), [
    pytest.param(case.values[0], case.values[2], id=case.id) for case in SCHEDULES
] + [
    pytest.param({"warmup_epochs": 3, "adaptive_warmup": True, "lookahead": True, **PICKS_10_EPOCHS}, 10, id="cluster"),
    pytest.param({"warmup_epochs": 5, "adaptive_warmup": True, "lookahead": True, **PICKS_1_EPOCH}, 1, id="unified-loop"),
    pytest.param({"warmup_epochs": 2, "adaptive_warmup": True, "lookahead": True, **PICKS_5_EPOCHS}, 5, id="improvement-loop"),
])
def test_cyclic_waves_multiply_the_scheduled_rate(rates, options, warmup, period):
    scheduled = rates(**options)
    waves = {5: [1, 0.8, 0.6, 0.6, 0.8], 4: [1, 0.75, 0.5, 0.75]}[period]
    expected = [
        rate if epoch < warmup else rate * waves[(epoch - warmup) % period] for epoch, rate in enumerate(scheduled)
    ]
    assert rates(**options, cyclic_lr=True, cyclic_lr_period=period) == pytest.approx(expected)
