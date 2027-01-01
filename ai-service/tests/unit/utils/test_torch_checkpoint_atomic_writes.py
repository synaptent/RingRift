"""Regression tests for atomic torch.save checkpoint writes."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from app.training.advanced_training import ElasticTrainingManager, SmartCheckpointManager
from app.training.fault_tolerance import (
    CheckpointType,
    TrainingProgress,
    _LegacyCheckpointManager,
)
from app.utils import torch_utils


def _failing_torch_save(_obj: Any, f: Any, *_args: Any, **_kwargs: Any) -> None:
    """Simulate a mid-write disk error that truncates the target stream/path."""
    if isinstance(f, (str, os.PathLike)):
        with open(f, "wb") as handle:
            handle.write(b"CORRUPT_PARTIAL")
            handle.flush()
    else:
        f.write(b"CORRUPT_PARTIAL")
        f.flush()
    raise OSError("simulated disk full")


def _leftover_staging_entries(directory: Path) -> list[str]:
    return [p.name for p in directory.iterdir() if p.name.startswith(".atomic-")]


@pytest.mark.parametrize("use_new_format", [True, False])
def test_save_checkpoint_safe_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_new_format: bool
) -> None:
    ckpt_path = tmp_path / "model.pt"
    original = {"epoch": 1, "weights": torch.tensor([1.0, 2.0])}
    torch.save(original, ckpt_path)

    monkeypatch.setattr(torch_utils.torch, "save", _failing_torch_save)
    with pytest.raises(OSError, match="simulated disk full"):
        torch_utils.save_checkpoint_safe(
            {"epoch": 2}, ckpt_path, use_new_format=use_new_format
        )

    reloaded = torch_utils.safe_load_checkpoint(ckpt_path)
    assert reloaded["epoch"] == 1
    assert torch.equal(reloaded["weights"], original["weights"])
    assert _leftover_staging_entries(tmp_path) == []

    monkeypatch.undo()
    updated = {"epoch": 2, "weights": torch.tensor([3.0, 4.0])}
    torch_utils.save_checkpoint_safe(updated, ckpt_path, use_new_format=use_new_format)
    reloaded_after = torch_utils.safe_load_checkpoint(ckpt_path)
    assert reloaded_after["epoch"] == 2
    assert torch.equal(reloaded_after["weights"], updated["weights"])
    assert _leftover_staging_entries(tmp_path) == []


def test_fault_tolerance_legacy_checkpoint_manager_save_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_dir = tmp_path / "ft_ckpts"
    manager = _LegacyCheckpointManager(ckpt_dir)
    progress = TrainingProgress(epoch=3, global_step=42)
    fixed_id = "ckpt_e0003_s00000042_regular_20260101_000000"
    monkeypatch.setattr(manager, "_generate_checkpoint_id", lambda *_a, **_k: fixed_id)

    ckpt_path = ckpt_dir / f"{fixed_id}.pt"
    original = {"marker": "previous-good"}
    torch.save(original, ckpt_path)

    monkeypatch.setattr(torch, "save", _failing_torch_save)
    with pytest.raises(OSError, match="simulated disk full"):
        manager.save_checkpoint(
            model_state={"w": torch.tensor([1.0])},
            progress=progress,
            checkpoint_type=CheckpointType.REGULAR,
        )

    assert torch_utils.safe_load_checkpoint(ckpt_path) == original
    assert _leftover_staging_entries(ckpt_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(manager, "_generate_checkpoint_id", lambda *_a, **_k: fixed_id)
    meta = manager.save_checkpoint(
        model_state={"w": torch.tensor([5.0])},
        progress=progress,
        checkpoint_type=CheckpointType.REGULAR,
    )
    assert Path(meta.file_path) == ckpt_path
    loaded = torch_utils.safe_load_checkpoint(ckpt_path)
    assert torch.equal(loaded["model_state_dict"]["w"], torch.tensor([5.0]))
    assert _leftover_staging_entries(ckpt_dir) == []


def test_smart_checkpoint_manager_save_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_dir = tmp_path / "smart_ckpts"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        manager = SmartCheckpointManager(save_dir=save_dir, top_k=2)

    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    target_path = save_dir / "checkpoint_epoch0001_loss0.5000.pt"
    original = {"epoch": 0, "sentinel": "keep-me"}
    torch.save(original, target_path)

    monkeypatch.setattr(torch_utils.torch, "save", _failing_torch_save)
    monkeypatch.setattr(torch, "save", _failing_torch_save)
    with pytest.raises(OSError, match="simulated disk full"):
        manager.save(model, optimizer, epoch=1, loss=0.5)

    assert torch_utils.safe_load_checkpoint(target_path) == original
    assert _leftover_staging_entries(save_dir) == []

    monkeypatch.undo()
    saved_path = manager.save(model, optimizer, epoch=1, loss=0.5)
    assert saved_path == target_path
    loaded = torch_utils.safe_load_checkpoint(saved_path)
    assert loaded["epoch"] == 1
    assert _leftover_staging_entries(save_dir) == []


def test_elastic_training_manager_save_checkpoint_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_dir = tmp_path / "elastic_ckpts"
    manager = ElasticTrainingManager(checkpoint_dir=ckpt_dir)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    target_path = ckpt_dir / "elastic_step_10.pt"
    original = {"step": 10, "sentinel": "keep-me"}
    torch.save(original, target_path)

    monkeypatch.setattr(torch_utils.torch, "save", _failing_torch_save)
    monkeypatch.setattr(torch, "save", _failing_torch_save)
    with pytest.raises(OSError, match="simulated disk full"):
        manager.save_elastic_checkpoint(model, optimizer, step=10)

    assert torch_utils.safe_load_checkpoint(target_path) == original
    assert _leftover_staging_entries(ckpt_dir) == []

    monkeypatch.undo()
    saved_path = manager.save_elastic_checkpoint(model, optimizer, step=10)
    assert saved_path == target_path
    loaded = torch_utils.safe_load_checkpoint(saved_path)
    assert loaded["step"] == 10
    assert _leftover_staging_entries(ckpt_dir) == []
