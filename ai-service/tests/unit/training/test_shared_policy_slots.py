"""Several searched moves can share one policy slot; their probabilities add up.

Keeping only the last one left targets that summed to less than 1, and below 0.5
the dataset refused the sample and stopped training.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

from app.models import BoardType
from app.training.data_loader import StreamingDataLoader
from app.training.datasets import RingRiftDataset, StreamingRingRiftDataset
from app.training.export_core import merge_policy_targets

SLOTS = [7, 7, 9, 7]
PROBS = [0.3, 0.3, 0.1, 0.3]
ROWS = 100  # the smallest dataset training accepts


@pytest.fixture
def npz_path(tmp_path: Path) -> Path:
    indices, values = np.empty(ROWS, dtype=object), np.empty(ROWS, dtype=object)
    for row in range(ROWS):
        indices[row] = np.asarray(SLOTS, dtype=np.int32)
        values[row] = np.asarray(PROBS, dtype=np.float32)
    path = tmp_path / "experimental_slots.npz"
    np.savez(
        path,
        features=np.zeros((ROWS, 40, 9, 9), dtype=np.float32),
        globals=np.zeros((ROWS, 20), dtype=np.float32),
        values=np.ones(ROWS, dtype=np.float32),
        policy_indices=indices,
        policy_values=values,
        policy_encoding=np.asarray("board_aware"),
        board_type=np.asarray("hex8"),
        board_size=np.asarray(9),
        history_length=np.asarray(3),
        feature_version=np.asarray(2),
    )
    return path


def _assert_target(policy) -> None:
    policy = np.asarray(policy)
    assert policy[7] == pytest.approx(0.9)
    assert policy[9] == pytest.approx(0.1)
    assert policy.sum() == pytest.approx(1.0)


def test_npz_dataset_adds_shared_slots(npz_path: Path) -> None:
    _assert_target(RingRiftDataset(str(npz_path), board_type=BoardType.HEX8)[0][3])


def test_hdf5_dataset_adds_shared_slots() -> None:
    """Rows come from plain arrays, so this also runs where h5py is not installed."""
    dataset = StreamingRingRiftDataset.__new__(StreamingRingRiftDataset)
    dataset.__dict__.update(
        _h5_file=object(),
        length=1,
        valid_indices=None,
        has_policy=True,
        policy_size=4500,
        augment_hex=False,
        hex_transform=None,
        use_multi_player_values=False,
        has_multi_player_values=False,
        return_num_players=False,
        _num_players=None,
        _features=np.zeros((1, 40, 9, 9), dtype=np.float32),
        _globals=np.zeros((1, 20), dtype=np.float32),
        _values=np.ones((1, 1), dtype=np.float32),
        _policy_indices=[SLOTS],
        _policy_values=[PROBS],
    )
    _assert_target(dataset[0][3])
    dataset._h5_file = None  # nothing to close


def test_streaming_loader_adds_shared_slots(npz_path: Path) -> None:
    loader = StreamingDataLoader([str(npz_path)], batch_size=2, shuffle=False, policy_size=4500)
    slots, probs = np.asarray(SLOTS), np.asarray(PROBS, dtype=np.float32)
    _assert_target(loader._sparse_to_dense_policy(slots, probs))
    for row in loader._batch_sparse_to_dense_policies([slots, slots], [probs, probs], 2):
        _assert_target(row)


@pytest.mark.parametrize(
    ("module", "dataset"),
    [
        ("train_cnn_policy", "PolicyDataset"),
        ("train_gnn_policy", "GraphPolicyDataset"),
        ("train_hybrid", "HybridPolicyDataset"),
    ],
)
def test_standalone_trainers_add_shared_slots(npz_path: Path, module: str, dataset: str) -> None:
    if module != "train_cnn_policy":
        pytest.importorskip("torch_geometric")
    trainer = importlib.import_module(f"app.training.{module}")
    _assert_target(getattr(trainer, dataset)(str(npz_path)).policy_targets[0])


def test_exporter_writes_each_slot_once() -> None:
    indices, values = merge_policy_targets(SLOTS, PROBS)
    assert indices.tolist() == [7, 9]
    np.testing.assert_allclose(values, [0.9, 0.1], atol=1e-6)
    assert (indices.dtype, values.dtype) == (np.int32, np.float32)
