"""--ema averages the weights after every optimizer step that was really taken."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from scripts.train_nnue import ModelEMA, NNUETrainer


class _Counting(ModelEMA):
    """Keeps the weights it was given at every update."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.given = []

    def update(self, model):
        self.given.append(model.weight.detach().clone())
        super().update(model)


def _trainer(averaging: bool = True, accumulation: int = 1):
    torch.manual_seed(1)
    trainer = NNUETrainer(
        nn.Linear(3, 1), torch.device("cpu"), learning_rate=0.05, lr_schedule="cosine",
        gradient_accumulation=accumulation,
    )
    if averaging:
        trainer.model_ema = _Counting(trainer.model)
    return trainer


def _batches(count: int):
    generator = torch.Generator().manual_seed(2)
    return [(torch.rand(4, 3, generator=generator), torch.rand(4, 1, generator=generator)) for _ in range(count)]


@pytest.mark.parametrize(("accumulation", "steps"), [(1, 7), (2, 4), (3, 3)])  # the last step may be a partial one
def test_one_update_for_each_optimizer_step(accumulation, steps):
    trainer = _trainer(accumulation=accumulation)
    taken = []
    step = trainer.optimizer.step
    trainer.optimizer.step = lambda: (step(), taken.append(trainer.model.weight.detach().clone()))
    trainer.train_epoch(_batches(7))
    assert len(taken) == steps
    assert len(trainer.model_ema.given) == steps
    assert all(torch.equal(a, b) for a, b in zip(trainer.model_ema.given, taken, strict=True))


def test_a_skipped_mixed_precision_step_is_not_counted():
    trainer = _trainer()
    trainer.scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
    trainer.scaler.scale(torch.zeros(1))  # sets the scale up, as the first mixed-precision loss does
    batches = _batches(4)
    batches[1] = (batches[1][0], torch.full((4, 1), float("inf")))
    trainer.train_epoch(batches)
    assert len(trainer.model_ema.given) == 3
    assert torch.isfinite(trainer.model_ema.shadow["weight"]).all()


def test_averaging_does_not_change_the_trained_network():
    with_average, without = _trainer(), _trainer(averaging=False)
    assert with_average.train_epoch(_batches(6)) == without.train_epoch(_batches(6))
    assert torch.equal(with_average.model.weight, without.model.weight)


@pytest.mark.parametrize("steps", [50, 200, 1000])
def test_a_short_training_leaves_the_starting_weights_behind(steps):
    model = nn.Linear(1, 1, bias=False)
    nn.init.ones_(model.weight)
    ema = ModelEMA(model, decay=0.999)
    nn.init.zeros_(model.weight)
    for _ in range(steps):
        ema.update(model)
    # What is left of the 1 is the share of the starting weights.
    assert ema.shadow["weight"].item() < 1e-6


def test_the_decay_grows_to_the_requested_value():
    model = nn.Linear(1, 1, bias=False)
    ema = ModelEMA(model, decay=0.9)
    ema.updates = 1000
    nn.init.zeros_(model.weight)
    before = ema.shadow["weight"].clone()
    ema.update(model)
    assert ema.shadow["weight"].item() == pytest.approx(0.9 * before.item())
