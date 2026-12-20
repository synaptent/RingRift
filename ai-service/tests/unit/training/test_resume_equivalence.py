"""Kill-and-resume equivalence: N epochs straight == k epochs, checkpoint, resume N-k.

Uses a tiny CPU model with dropout, a shuffling DataLoader, and numpy/random
augmentation so any unrestored RNG state shows up as a weight difference.
"""

from __future__ import annotations

import logging
import random
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from app.training.checkpointing import load_checkpoint, save_checkpoint

TOTAL_EPOCHS = 4
SPLIT_AT = 2


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(6, 8)
        self.drop = nn.Dropout(0.5)
        self.fc2 = nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(torch.relu(self.fc1(x))))


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def _build():
    model = _TinyNet()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
    gen = torch.Generator().manual_seed(1234)
    data = torch.randn(32, 6, generator=gen)
    target = torch.randn(32, 1, generator=gen)
    ds = torch.utils.data.TensorDataset(data, target)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
    return model, opt, sched, loader


def _run_epochs(model, opt, sched, loader, start: int, end: int) -> float:
    loss_val = 0.0
    model.train()
    for _ in range(start, end):
        for x, y in loader:
            # numpy / python-random augmentation
            noise = float(np.random.rand()) + random.random()
            loss = nn.functional.mse_loss(model(x + noise * 0.01), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_val = float(loss.detach())
        sched.step()
    return loss_val


def _max_weight_diff(a: nn.Module, b: nn.Module) -> float:
    sb = b.state_dict()
    return max(float((v - sb[k]).abs().max()) for k, v in a.state_dict().items())


def _opt_equal(a: torch.optim.Optimizer, b: torch.optim.Optimizer) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    if sa["param_groups"] != sb["param_groups"]:
        return False
    for k, st in sa["state"].items():
        for name, v in st.items():
            o = sb["state"][k][name]
            if not torch.equal(torch.as_tensor(v), torch.as_tensor(o)):
                return False
    return True


def test_resume_matches_uninterrupted_run(tmp_path):
    # Straight run
    _seed_all(7)
    m_a, o_a, s_a, l_a = _build()
    _seed_all(7)
    loss_a = _run_epochs(m_a, o_a, s_a, l_a, 0, TOTAL_EPOCHS)

    # Interrupted run: k epochs, checkpoint
    _seed_all(7)
    m_b, o_b, s_b, l_b = _build()
    _seed_all(7)
    _run_epochs(m_b, o_b, s_b, l_b, 0, SPLIT_AT)
    path = str(tmp_path / "ckpt.pth")
    save_checkpoint(m_b, o_b, SPLIT_AT - 1, 0.5, path, scheduler=s_b)

    # "New process": different seeds, fresh objects, then resume
    _seed_all(999)
    m_c, o_c, s_c, l_c = _build()
    _seed_all(999)
    epoch, _ = load_checkpoint(path, m_c, o_c, scheduler=s_c)
    assert epoch + 1 == SPLIT_AT
    loss_c = _run_epochs(m_c, o_c, s_c, l_c, epoch + 1, TOTAL_EPOCHS)

    diff = _max_weight_diff(m_a, m_c)
    print(f"max weight diff after resume: {diff}")
    assert diff == 0.0, f"max weight diff {diff}"
    assert all(torch.equal(v, m_c.state_dict()[k]) for k, v in m_a.state_dict().items())
    assert _opt_equal(o_a, o_c)
    assert s_a.state_dict() == s_c.state_dict()
    assert loss_a == loss_c


@pytest.mark.parametrize("use_versioning", [True, False])
def test_checkpoint_without_rng_key_still_loads(tmp_path, use_versioning):
    """Old checkpoints carry no RNG state: they must load and leave RNG alone."""
    model, opt, sched, _ = _build()
    path = str(tmp_path / "old.pth")
    if use_versioning:
        # Exactly what pre-change save_checkpoint wrote: manager output, no RNG info.
        from app.training.model_versioning import ModelVersionManager

        manager = ModelVersionManager()
        meta = manager.create_metadata(model, training_info={"epoch": 3, "loss": 0.25})
        manager.save_checkpoint(model, meta, path, optimizer=opt, scheduler=sched, epoch=3, loss=0.25)
    else:
        torch.save(
            {
                "epoch": 3,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(),
                "loss": 0.25,
            },
            path,
        )

    m2, o2, s2, _ = _build()
    torch.manual_seed(5)
    before = torch.get_rng_state()
    epoch, loss = load_checkpoint(path, m2, o2, scheduler=s2)
    assert epoch == 3
    assert loss == pytest.approx(0.25)
    assert _max_weight_diff(model, m2) == 0.0
    assert torch.equal(before, torch.get_rng_state())


def test_missing_resume_path_warns(tmp_path, caplog):
    from app.training import model_factory

    caplog.set_level(logging.WARNING, logger=model_factory.logger.name)
    # The resume branch is reached only after model creation; exercise the
    # helper that decides whether to resume.
    model_factory.warn_if_resume_path_missing(str(tmp_path / "nope.pth"))
    assert any("nope.pth" in r.message and r.levelno == logging.WARNING for r in caplog.records)
