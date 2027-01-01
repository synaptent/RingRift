"""Tests that safe_load_npz handles are closed via context managers in validators and datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def _write_minimal_npz(path: Path) -> None:
    np.savez_compressed(
        path,
        features=np.zeros((2, 4, 8, 8), dtype=np.float32),
        globals=np.zeros((2, 20), dtype=np.float32),
        values=np.array([1.0, -1.0], dtype=np.float32),
        policy_indices=np.array(
            [np.array([0], dtype=np.int32), np.array([1], dtype=np.int32)],
            dtype=object,
        ),
        policy_values=np.array(
            [np.array([1.0], dtype=np.float32), np.array([1.0], dtype=np.float32)],
            dtype=object,
        ),
        board_size=np.asarray(8),
    )


class _TrackedNpz:
    """Wrapper around a real NpzFile that records __exit__/close calls."""

    def __init__(self, inner):
        self._inner = inner
        self.closed = False

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, *exc):
        self.closed = True
        return self._inner.__exit__(*exc)

    def close(self) -> None:
        self.closed = True
        self._inner.close()

    def __getitem__(self, key):
        return self._inner[key]

    def __contains__(self, key) -> bool:
        return key in self._inner

    def get(self, key, default=None):
        return self._inner.get(key, default)

    @property
    def files(self):
        return self._inner.files

    def keys(self):
        return self._inner.keys()


def test_policy_dataset_closes_safe_load_npz_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """train_cnn_policy.PolicyDataset closes its NpzFile handle after loading tensors."""
    import app.training.train_cnn_policy as mod

    npz_path = tmp_path / "cnn.npz"
    _write_minimal_npz(npz_path)

    real_load = mod.safe_load_npz
    opened: list[_TrackedNpz] = []

    def _tracking_load(p, *a, **kw):
        wrapped = _TrackedNpz(real_load(p, *a, **kw))
        opened.append(wrapped)
        return wrapped

    monkeypatch.setattr(mod, "safe_load_npz", _tracking_load)

    ds = mod.PolicyDataset(str(npz_path), action_space_size=16)
    assert len(ds) == 2
    assert len(opened) == 1
    assert opened[0].closed is True


def test_graph_policy_dataset_closes_safe_load_npz_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """train_gnn_policy.GraphPolicyDataset closes its NpzFile handle after loading arrays."""
    import app.training.train_gnn_policy as mod

    npz_path = tmp_path / "gnn.npz"
    _write_minimal_npz(npz_path)

    real_load = mod.safe_load_npz
    opened: list[_TrackedNpz] = []

    def _tracking_load(p, *a, **kw):
        wrapped = _TrackedNpz(real_load(p, *a, **kw))
        opened.append(wrapped)
        return wrapped

    monkeypatch.setattr(mod, "safe_load_npz", _tracking_load)

    ds = mod.GraphPolicyDataset(str(npz_path), board_type="square8", action_space_size=16)
    assert len(ds) == 2
    assert len(opened) == 1
    assert opened[0].closed is True


def test_hybrid_policy_dataset_closes_safe_load_npz_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """train_hybrid.HybridPolicyDataset closes its NpzFile handle after loading arrays."""
    import app.training.train_hybrid as mod

    npz_path = tmp_path / "hybrid.npz"
    _write_minimal_npz(npz_path)

    real_load = mod.safe_load_npz
    opened: list[_TrackedNpz] = []

    def _tracking_load(p, *a, **kw):
        wrapped = _TrackedNpz(real_load(p, *a, **kw))
        opened.append(wrapped)
        return wrapped

    monkeypatch.setattr(mod, "safe_load_npz", _tracking_load)

    ds = mod.HybridPolicyDataset(str(npz_path), board_type="square8", action_space_size=16)
    assert len(ds) == 2
    assert len(opened) == 1
    assert opened[0].closed is True


def test_train_gnn_policy_main_reads_globals_before_closing_npz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """train_gnn_policy.main must run past GNNPolicyNet construction after closing the NPZ."""
    import sys

    import torch.nn as nn

    import app.training.train_gnn_policy as mod

    npz_path = tmp_path / "gnn_main.npz"
    _write_minimal_npz(npz_path)

    real_load = mod.safe_load_npz
    opened: list[_TrackedNpz] = []

    def _tracking_load(p, *a, **kw):
        wrapped = _TrackedNpz(real_load(p, *a, **kw))
        opened.append(wrapped)
        return wrapped

    captured: dict[str, int] = {}

    class _DummyModel(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            captured["global_feature_dim"] = kwargs["global_feature_dim"]
            self.w = nn.Linear(1, 1)

    monkeypatch.setattr(mod, "HAS_PYG", True)
    monkeypatch.setattr(mod, "PyGDataLoader", lambda ds, **_kw: ds, raising=False)
    monkeypatch.setattr(mod, "safe_load_npz", _tracking_load)
    monkeypatch.setattr(mod, "GNNPolicyNet", _DummyModel)
    monkeypatch.setattr(mod, "train_epoch", lambda *_a, **_kw: {"accuracy": 0.0, "policy_loss": 0.0})
    monkeypatch.setattr(mod, "validate", lambda *_a, **_kw: 0.0)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_gnn_policy.py",
            "--data-path",
            str(npz_path),
            "--output-dir",
            str(tmp_path / "out_gnn"),
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--allow-unchecked-games",
        ],
    )

    mod.main()

    assert captured["global_feature_dim"] == 20
    assert len(opened) == 2
    assert all(handle.closed for handle in opened)


def test_train_hybrid_main_reads_globals_before_closing_npz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """train_hybrid.main must run past HybridPolicyNet construction after closing the NPZ."""
    import sys

    import torch.nn as nn

    import app.training.train_hybrid as mod

    npz_path = tmp_path / "hybrid_main.npz"
    _write_minimal_npz(npz_path)

    real_load = mod.safe_load_npz
    opened: list[_TrackedNpz] = []

    def _tracking_load(p, *a, **kw):
        wrapped = _TrackedNpz(real_load(p, *a, **kw))
        opened.append(wrapped)
        return wrapped

    captured: dict[str, int] = {}

    class _DummyModel(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            captured["global_features"] = kwargs["global_features"]
            self.w = nn.Linear(1, 1)

    monkeypatch.setattr(mod, "safe_load_npz", _tracking_load)
    monkeypatch.setattr(mod, "HybridPolicyNet", _DummyModel)
    monkeypatch.setattr(mod, "train_epoch", lambda *_a, **_kw: {"accuracy": 0.0, "policy_loss": 0.0})
    monkeypatch.setattr(mod, "validate", lambda *_a, **_kw: 0.0)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_hybrid.py",
            "--data-path",
            str(npz_path),
            "--output-dir",
            str(tmp_path / "out_hybrid"),
            "--epochs",
            "1",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--allow-unchecked-games",
        ],
    )

    mod.main()

    assert captured["global_features"] == 20
    assert len(opened) == 2
    assert all(handle.closed for handle in opened)
