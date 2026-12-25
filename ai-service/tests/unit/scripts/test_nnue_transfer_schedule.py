"""--transfer-from keeps to the learning-rate schedule once its frozen layers are released."""

from __future__ import annotations

import pytest
import torch
from torch import nn

import scripts.train_nnue as trainer_script
from app.models import BoardType


@pytest.fixture
def train(tmp_path, monkeypatch):
    """A training of a tiny network on made-up positions. Returns its learning rate for each epoch."""
    monkeypatch.setattr(trainer_script, "report_training_metrics", lambda **_: None)

    def run(name: str, epochs: int = 10, **options) -> list[float]:
        report = trainer_script.train_nnue(
            db_paths=[], board_type=BoardType.HEX8, num_players=2, epochs=epochs, batch_size=64,
            learning_rate=1e-3, weight_decay=1e-5, val_split=0.1, early_stopping_patience=99,
            hidden_dim=8, num_hidden_layers=2, sample_every_n=1, min_game_length=0, max_samples=None,
            save_path=str(tmp_path / name), device=torch.device("cpu"), seed=1, demo=True, **options,
        )
        return report["history"]["learning_rate"]

    return run


@pytest.mark.parametrize("lr_schedule", ["warmup_cosine", "cosine"])
@pytest.mark.parametrize("frozen_epochs", [0, 2, 5])  # the warm-up takes 5 epochs
def test_the_rate_follows_the_schedule_after_the_release(train, tmp_path, lr_schedule, frozen_epochs):
    planned = train("source.pt", lr_schedule=lr_schedule)
    rates = train(
        "new.pt", lr_schedule=lr_schedule,
        transfer_from=str(tmp_path / "source.pt"), transfer_freeze_epochs=frozen_epochs,
    )
    assert rates == pytest.approx(planned)


@pytest.mark.parametrize("option", ["plain", "lars", "lookahead"])
def test_transferred_layers_stay_put_while_frozen_and_learn_after(train, tmp_path, monkeypatch, option):
    train("source.pt", epochs=1)
    seen = []  # the optimizer and the last layer's weights at the start of every epoch
    train_epoch = trainer_script.NNUETrainer.train_epoch

    def watched(trainer, loader):
        seen.append((trainer.optimizer, trainer.model.output.weight.detach().clone()))
        return train_epoch(trainer, loader)

    monkeypatch.setattr(trainer_script.NNUETrainer, "train_epoch", watched)
    train(
        "new.pt", epochs=5, lr_schedule="cosine", transfer_from=str(tmp_path / "source.pt"),
        transfer_freeze_epochs=2, **({} if option == "plain" else {option: True}),
    )
    optimizers, weights = zip(*seen, strict=True)
    assert torch.equal(weights[0], weights[1])
    assert torch.equal(weights[0], weights[2])
    assert not torch.equal(weights[2], weights[3])
    assert all(optimizer is optimizers[0] for optimizer in optimizers)


def test_lookahead_pairs_every_layer_with_its_own_slow_weights():
    first, second = (nn.Parameter(torch.full((2,), value)) for value in (1.0, 5.0))
    lookahead = trainer_script.Lookahead(torch.optim.SGD([first, second], lr=1.0), k=1, alpha=0.5)
    first.requires_grad = False  # frozen after the optimizer was made, as --transfer-from does
    second.grad = torch.ones(2)
    lookahead.step()
    assert first.tolist() == [1.0, 1.0]
    assert second.tolist() == [4.5, 4.5]  # halfway from 5 to 4

    first.requires_grad = True
    first.grad, second.grad = torch.ones(2), torch.zeros(2)
    lookahead.step()
    assert first.tolist() == [0.5, 0.5]
    assert second.tolist() == [4.5, 4.5]


def test_help_prints(capsys):
    with pytest.raises(SystemExit) as stopped:
        trainer_script.parse_args(["--help"])
    assert stopped.value.code == 0
    shown = " ".join(capsys.readouterr().out.split())
    assert "--transfer-freeze-epochs" in shown
    assert "25% early, 35% mid, 40% late game" in shown
