"""Tests for atomic torch.save checkpoint writes across training modules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from app.training import train_cnn_policy, train_gnn_policy, train_hybrid
from app.training.enhancements.checkpoint_averaging import CheckpointAverager
from app.training.enhancements.ewc_regularization import EWCRegularizer


def _failing_torch_save(_obj, file_or_path, *_args, **_kwargs) -> None:
    if hasattr(file_or_path, "write"):
        file_or_path.write(b"TRUNCATED_PT")
        file_or_path.flush()
    else:
        Path(file_or_path).write_bytes(b"TRUNCATED_PT")
    raise OSError("simulated disk full")


def _write_minimal_npz(path: Path) -> Path:
    n = 4
    np.savez(
        path,
        features=np.zeros((n, 4, 8, 8), dtype=np.float32),
        globals=np.zeros((n, 20), dtype=np.float32),
        values=np.zeros((n,), dtype=np.float32),
        policy_indices=np.array([np.array([0], dtype=np.int64) for _ in range(n)], dtype=object),
        policy_values=np.array([np.array([1.0], dtype=np.float32) for _ in range(n)], dtype=object),
        board_size=np.asarray(8),
    )
    return path


def test_checkpoint_averager_preserves_existing_pt_on_save_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CheckpointAverager.add_checkpoint must preserve existing checkpoint file on torch.save error."""
    ckpt_path = tmp_path / "avg_ckpt_1.pt"
    sentinel = b"EXISTING_AVG_CKPT"
    ckpt_path.write_bytes(sentinel)

    averager = CheckpointAverager(num_checkpoints=3, checkpoint_dir=tmp_path, keep_on_disk=True)
    monkeypatch.setattr("app.training.enhancements.checkpoint_averaging.torch.save", _failing_torch_save)

    with pytest.raises(OSError, match="simulated disk full"):
        averager.add_checkpoint({"w": torch.zeros(2)}, epoch=1)

    assert ckpt_path.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["avg_ckpt_1.pt"]


def test_ewc_regularizer_save_state_preserves_existing_pt_on_save_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EWCRegularizer.save_state must preserve existing EWC state file on torch.save error."""
    ewc_path = tmp_path / "ewc_state.pt"
    sentinel = b"EXISTING_EWC_STATE"
    ewc_path.write_bytes(sentinel)

    ewc = EWCRegularizer(nn.Linear(2, 1))
    monkeypatch.setattr("app.training.enhancements.ewc_regularization.torch.save", _failing_torch_save)

    with pytest.raises(OSError, match="simulated disk full"):
        ewc.save_state(ewc_path)

    assert ewc_path.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["ewc_state.pt"]


def test_train_cnn_policy_preserves_existing_best_pt_on_save_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """train_cnn_policy.main must preserve existing cnn_policy_best.pt on torch.save error."""
    npz_path = _write_minimal_npz(tmp_path / "cnn.npz")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    best_pt = out_dir / "cnn_policy_best.pt"
    sentinel = b"EXISTING_CNN_BEST"
    best_pt.write_bytes(sentinel)

    class _DummyModel(nn.Module):
        def __init__(self, **_kw):
            super().__init__()
            self.w = nn.Linear(1, 1)

    monkeypatch.setattr(train_cnn_policy, "CNNPolicyNet", _DummyModel)
    monkeypatch.setattr(
        train_cnn_policy, "train_epoch", lambda *_a, **_kw: {"accuracy": 0.5, "policy_loss": 0.1}
    )
    monkeypatch.setattr(train_cnn_policy, "validate", lambda *_a, **_kw: 0.9)
    monkeypatch.setattr(train_cnn_policy.torch, "save", _failing_torch_save)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_cnn_policy.py",
            "--data-path",
            str(npz_path),
            "--output-dir",
            str(out_dir),
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--allow-unchecked-games",
        ],
    )

    with pytest.raises(OSError, match="simulated disk full"):
        train_cnn_policy.main()

    assert best_pt.read_bytes() == sentinel
    assert [p.name for p in out_dir.iterdir()] == ["cnn_policy_best.pt"]


def test_train_gnn_policy_preserves_existing_best_pt_on_save_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """train_gnn_policy.main must preserve existing gnn_policy_best.pt on torch.save error."""
    npz_path = _write_minimal_npz(tmp_path / "gnn.npz")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    best_pt = out_dir / "gnn_policy_best.pt"
    sentinel = b"EXISTING_GNN_BEST"
    best_pt.write_bytes(sentinel)

    class _DummyModel(nn.Module):
        def __init__(self, **_kw):
            super().__init__()
            self.w = nn.Linear(1, 1)

    monkeypatch.setattr(train_gnn_policy, "HAS_PYG", True)
    monkeypatch.setattr(train_gnn_policy, "PyGDataLoader", lambda ds, **_kw: ds, raising=False)
    monkeypatch.setattr(train_gnn_policy, "GNNPolicyNet", _DummyModel)
    monkeypatch.setattr(
        train_gnn_policy, "train_epoch", lambda *_a, **_kw: {"accuracy": 0.5, "policy_loss": 0.1}
    )
    monkeypatch.setattr(train_gnn_policy, "validate", lambda *_a, **_kw: 0.9)
    monkeypatch.setattr(train_gnn_policy.torch, "save", _failing_torch_save)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_gnn_policy.py",
            "--data-path",
            str(npz_path),
            "--output-dir",
            str(out_dir),
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--allow-unchecked-games",
        ],
    )

    with pytest.raises(OSError, match="simulated disk full"):
        train_gnn_policy.main()

    assert best_pt.read_bytes() == sentinel
    assert [p.name for p in out_dir.iterdir()] == ["gnn_policy_best.pt"]


def test_train_hybrid_preserves_existing_best_pt_on_save_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """train_hybrid.main must preserve existing hybrid_policy_best.pt on torch.save error."""
    npz_path = _write_minimal_npz(tmp_path / "hybrid.npz")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    best_pt = out_dir / "hybrid_policy_best.pt"
    sentinel = b"EXISTING_HYBRID_BEST"
    best_pt.write_bytes(sentinel)

    class _DummyModel(nn.Module):
        def __init__(self, **_kw):
            super().__init__()
            self.w = nn.Linear(1, 1)

    monkeypatch.setattr(train_hybrid, "HybridPolicyNet", _DummyModel)
    monkeypatch.setattr(
        train_hybrid, "train_epoch", lambda *_a, **_kw: {"accuracy": 0.5, "policy_loss": 0.1}
    )
    monkeypatch.setattr(train_hybrid, "validate", lambda *_a, **_kw: 0.9)
    monkeypatch.setattr(train_hybrid.torch, "save", _failing_torch_save)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_hybrid.py",
            "--data-path",
            str(npz_path),
            "--output-dir",
            str(out_dir),
            "--epochs",
            "1",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--allow-unchecked-games",
        ],
    )

    with pytest.raises(OSError, match="simulated disk full"):
        train_hybrid.main()

    assert best_pt.read_bytes() == sentinel
    assert [p.name for p in out_dir.iterdir()] == ["hybrid_policy_best.pt"]
