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
    from app.training.checkpointing import (
        RNG_STATE_KEY,
        load_checkpoint,
        resolve_resume_rng_state,
        restore_rng_state,
        save_checkpoint,
    )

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
    rng_holder: dict = {}
    epoch, _ = load_checkpoint(path, m_c, o_c, scheduler=s_c, rng_state_out=rng_holder)
    assert epoch + 1 == SPLIT_AT
    # load_checkpoint no longer applies the RNG; the loop applies it at resume.
    restore_rng_state(resolve_resume_rng_state(rng_holder.get(RNG_STATE_KEY)))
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


def _split_indices(n: int = 32, n_val: int = 8) -> tuple[list[int], list[int]]:
    """Global-stream train/val split, like data_pipeline's random_split path."""
    train, val = torch.utils.data.random_split(range(n), [n - n_val, n_val])
    return list(train.indices), list(val.indices)


def _split_loader(train_idx: list[int]):
    gen = torch.Generator().manual_seed(1234)
    data = torch.randn(32, 6, generator=gen)
    target = torch.randn(32, 1, generator=gen)
    ds = torch.utils.data.TensorDataset(data, target)
    sub = torch.utils.data.Subset(ds, train_idx)
    return torch.utils.data.DataLoader(sub, batch_size=8, shuffle=True)


def test_resume_keeps_validation_split_and_trajectory(tmp_path):
    """train.py order: seed, build model, load checkpoint, split, loaders, then
    the saved RNG is applied. The held-out games must equal the uninterrupted
    run's, and training must still match exactly."""
    # Uninterrupted: seed, model, split, loader, N epochs
    _seed_all(7)
    m_a, o_a, s_a, _ = _build()
    tr_a, val_a = _split_indices()
    _run_epochs(m_a, o_a, s_a, _split_loader(tr_a), 0, TOTAL_EPOCHS)

    # Interrupted after SPLIT_AT epochs
    _seed_all(7)
    m_b, o_b, s_b, _ = _build()
    tr_b, val_b = _split_indices()
    assert (tr_b, val_b) == (tr_a, val_a)
    _run_epochs(m_b, o_b, s_b, _split_loader(tr_b), 0, SPLIT_AT)
    path = str(tmp_path / "ckpt.pth")
    save_checkpoint(m_b, o_b, SPLIT_AT - 1, 0.5, path, scheduler=s_b)

    # Resume in a new process: same seed, load BEFORE the split
    _seed_all(7)
    m_c, o_c, s_c, _ = _build()
    rng_holder: dict = {}
    epoch, _ = load_checkpoint(path, m_c, o_c, scheduler=s_c, rng_state_out=rng_holder)
    tr_c, val_c = _split_indices()
    assert val_c == val_a, "validation games changed on resume"
    assert tr_c == tr_a
    loader_c = _split_loader(tr_c)
    restore_rng_state(resolve_resume_rng_state(rng_holder.get(RNG_STATE_KEY)))
    _run_epochs(m_c, o_c, s_c, loader_c, epoch + 1, TOTAL_EPOCHS)
    assert _max_weight_diff(m_a, m_c) == 0.0


def test_load_checkpoint_does_not_touch_rng(tmp_path):
    model, opt, sched, loader = _build()
    _seed_all(3)
    _run_epochs(model, opt, sched, loader, 0, 1)
    path = str(tmp_path / "c.pth")
    save_checkpoint(model, opt, 0, 0.5, path, scheduler=sched)
    m2, o2, s2, _ = _build()
    torch.manual_seed(5)
    before = torch.get_rng_state()
    holder: dict = {}
    load_checkpoint(path, m2, o2, scheduler=s2, rng_state_out=holder)
    assert torch.equal(before, torch.get_rng_state())
    assert RNG_STATE_KEY in holder


def test_distributed_resume_skips_rng_restore_and_warns(tmp_path, caplog, monkeypatch):
    from app.training import checkpointing, distributed

    monkeypatch.setattr(distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(distributed, "get_rank", lambda: 1)
    caplog.set_level(logging.WARNING, logger=checkpointing.logger.name)

    saved = checkpointing.capture_rng_state()
    assert resolve_resume_rng_state(saved) is None
    warnings_seen = [r for r in caplog.records if "distributed" in r.message and r.levelno == logging.WARNING]
    assert len(warnings_seen) == 1

    # Single process: state passes through; no state: nothing to do, no warning.
    monkeypatch.setattr(distributed, "get_world_size", lambda: 1)
    caplog.clear()
    assert resolve_resume_rng_state(saved) is saved
    assert resolve_resume_rng_state(None) is None
    assert not caplog.records


class _StopAtRestore(BaseException):
    """Raised by the spy / first loop step so train_model never trains."""


def _run_train_model_to_restore(monkeypatch, tmp_path, world_size: int, saved):
    """Drive train_model with all heavy setup mocked; record call order."""
    from unittest.mock import MagicMock

    from app.training import distributed, train
    from app.training.config import TrainConfig

    order: list[str] = []
    monkeypatch.setattr(distributed, "get_world_size", lambda: world_size)

    for name in (
        "run_pre_training_validation",
        "initialize_checkpoint_services",
        "validate_training_data",
        "prepare_dataset_metadata_context",
        "maybe_run_lr_finder",
        "_validate_training_compatibility",
        "seed_all",
    ):
        monkeypatch.setattr(train, name, MagicMock())

    run_support = MagicMock()
    run_support.training_breaker.can_execute.side_effect = _StopAtRestore  # first loop step
    monkeypatch.setattr(train, "initialize_training_run_support", MagicMock(return_value=run_support))

    artifacts = MagicMock()
    artifacts.start_epoch = 2
    artifacts.resume_rng_state = saved
    monkeypatch.setattr(train, "prepare_training_model_artifacts", MagicMock(return_value=artifacts))

    def _pipeline(**_kw):
        order.append("pipeline")
        return MagicMock()

    monkeypatch.setattr(train, "prepare_training_data_pipeline", _pipeline)

    calls: list = []

    def _spy(state):
        order.append("restore")
        calls.append(state)
        raise _StopAtRestore

    monkeypatch.setattr(train, "restore_rng_state", _spy)

    data = tmp_path / "d.npz"
    data.write_bytes(b"")
    cfg = TrainConfig()
    cfg.epochs_per_iter = 5
    with pytest.raises(_StopAtRestore):
        train.train_model(
            cfg, str(data), str(tmp_path / "m.pth"), checkpoint_dir=str(tmp_path / "ck"), allow_unchecked_games=True
        )
    return order, calls


def test_train_model_restores_rng_once_after_pipeline(monkeypatch, tmp_path):
    saved = {"torch": [1]}
    order, calls = _run_train_model_to_restore(monkeypatch, tmp_path, 1, saved)
    assert order == ["pipeline", "restore"]
    assert calls == [saved]


def test_train_model_skips_rng_restore_when_distributed(monkeypatch, tmp_path):
    order, calls = _run_train_model_to_restore(monkeypatch, tmp_path, 2, {"torch": [1]})
    assert order == ["pipeline"]
    assert calls == []
