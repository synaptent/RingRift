"""Regression tests for context-managed np.load() closing across training/analysis scripts."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import (
    analyze_surprise_from_npz,
    fix_autonomous_training,
    merge_balanced_values,
    regression_test_pipeline,
    soft_target_transfer_pipeline,
)


def _install_npz_tracker(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[np.lib.npyio.NpzFile], set[int]]:
    opened: list[np.lib.npyio.NpzFile] = []
    closed_ids: set[int] = set()
    real_load = np.load
    real_close = np.lib.npyio.NpzFile.close

    def _tracking_load(*args: Any, **kwargs: Any) -> Any:
        loaded = real_load(*args, **kwargs)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            opened.append(loaded)
        return loaded

    def _tracking_close(self: np.lib.npyio.NpzFile) -> None:
        closed_ids.add(id(self))
        real_close(self)

    monkeypatch.setattr(np, "load", _tracking_load)
    monkeypatch.setattr(np.lib.npyio.NpzFile, "close", _tracking_close)
    return opened, closed_ids


def test_analyze_surprise_from_npz_closes_handle_and_computes_stats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dense_npz = tmp_path / "dense.npz"
    policies = np.array([[0.7, 0.3], [0.5, 0.5], [0.9, 0.1]], dtype=np.float32)
    np.savez(dense_npz, policies=policies)

    sparse_npz = tmp_path / "sparse.npz"
    np.savez(sparse_npz, policy_indices=np.array([[1, 2], [2, 3]], dtype=np.int32))

    missing_npz = tmp_path / "missing.npz"
    np.savez(missing_npz, features=np.ones((2, 2), dtype=np.float32))

    opened, closed_ids = _install_npz_tracker(monkeypatch)
    dense_res = analyze_surprise_from_npz.analyze_npz(str(dense_npz), sample_size=10)
    assert dense_res["policy_format"] == "dense"
    assert dense_res["total_samples"] == 3
    assert dense_res["samples_analyzed"] == 3

    sparse_res = analyze_surprise_from_npz.analyze_npz(str(sparse_npz), sample_size=10)
    assert sparse_res["policy_format"] == "sparse"
    assert sparse_res["total_samples"] == 2

    missing_res = analyze_surprise_from_npz.analyze_npz(str(missing_npz), sample_size=10)
    assert "error" in missing_res

    assert len(opened) == 3
    assert all(id(f) in closed_ids for f in opened)


def test_fix_autonomous_training_closes_handles_and_picks_largest_npz(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    training_dir = tmp_path / "data" / "training"
    training_dir.mkdir(parents=True)

    small_npz = training_dir / "hex8_2p.npz"
    big_npz = training_dir / "hex8_2p_combined.npz"
    corrupt_npz = training_dir / "canonical_hex8_2p.npz"

    np.savez(small_npz, features=np.ones((3, 2), dtype=np.float32))
    np.savez(big_npz, features=np.ones((7, 2), dtype=np.float32))
    with zipfile.ZipFile(corrupt_npz, "w") as zf:
        zf.writestr("features.npy", b"\x93NUMPY\x01\x00\x05\x00bad")

    monkeypatch.chdir(tmp_path)
    opened, closed_ids = _install_npz_tracker(monkeypatch)
    best_path, best_samples = fix_autonomous_training.get_best_npz_for_config("hex8", 2)

    assert best_path == Path("data/training/hex8_2p_combined.npz")
    assert best_samples == 7
    assert len(opened) == 3
    assert all(id(f) in closed_ids for f in opened)


def test_merge_balanced_values_closes_input_handle_and_writes_balanced_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.training.checked_games import file_problem
    from app.training.replay_filter import filter_marks

    in_npz = tmp_path / "input.npz"
    out_npz = tmp_path / "balanced.npz"
    features = np.arange(12, dtype=np.float32).reshape(6, 2)
    globals_arr = np.linspace(0.0, 1.0, 12, dtype=np.float32).reshape(6, 2)
    values = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0], dtype=np.float32)
    policy_indices = np.arange(12, dtype=np.int32).reshape(6, 2)
    policy_values = np.full((6, 2), 0.5, dtype=np.float32)
    marks = filter_marks({"illegal_move": 2}, {"same_id": 1})
    metadata = {
        "board_type": np.asarray("hex8"),
        "board_size": np.asarray(9),
        "history_length": np.asarray(4),
        "feature_version": np.asarray(3),
        "policy_encoding": np.asarray("dense"),
    }
    np.savez(
        in_npz,
        features=features,
        globals=globals_arr,
        values=values,
        policy_indices=policy_indices,
        policy_values=policy_values,
        **metadata,
        **marks,
    )

    np.random.seed(42)
    expected_balanced = merge_balanced_values.balance_values(
        features, globals_arr, values, policy_indices, policy_values, target_ratio=1.0
    )

    opened, closed_ids = _install_npz_tracker(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        ["merge_balanced_values.py", "--input", str(in_npz), "--output", str(out_npz)],
    )
    np.random.seed(42)
    merge_balanced_values.main()

    assert out_npz.exists()
    assert len(opened) == 1
    assert id(opened[0]) in closed_ids
    assert file_problem(out_npz) == file_problem(in_npz) is None
    with np.load(out_npz, allow_pickle=True) as out_data:
        expected_keys = {
            "features",
            "globals",
            "values",
            "policy_indices",
            "policy_values",
            *metadata.keys(),
            *marks.keys(),
        }
        assert set(out_data.keys()) == expected_keys
        for idx, key in enumerate(
            ("features", "globals", "values", "policy_indices", "policy_values")
        ):
            assert out_data[key].dtype == expected_balanced[idx].dtype
            assert np.array_equal(out_data[key], expected_balanced[idx])
        for key, expected_val in {**metadata, **marks}.items():
            assert out_data[key].dtype == expected_val.dtype
            assert np.array_equal(out_data[key], expected_val)


def test_regression_test_pipeline_npz_quality_closes_handle_on_valid_and_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_npz = tmp_path / "valid.npz"
    np.savez(
        valid_npz,
        features=np.ones((4, 2, 2), dtype=np.float32),
        values=np.array([1.0, -1.0, 0.0, 0.5], dtype=np.float32),
        policy_indices=np.array([[0, 1]] * 4, dtype=np.int32),
        policy_values=np.array([[0.6, 0.4]] * 4, dtype=np.float32),
    )
    nan_npz = tmp_path / "nan.npz"
    feats = np.ones((4, 2, 2), dtype=np.float32)
    feats[0, 0, 0] = np.nan
    np.savez(nan_npz, features=feats, values=np.zeros(4, dtype=np.float32))

    opened, closed_ids = _install_npz_tracker(monkeypatch)
    res_ok = regression_test_pipeline.test_npz_quality(valid_npz)
    assert res_ok.passed is True
    assert res_ok.details["num_samples"] == 4
    assert res_ok.details["value_range"] == (-1.0, 1.0)

    res_bad = regression_test_pipeline.test_npz_quality(nan_npz)
    assert res_bad.passed is False
    assert len(opened) == 2
    assert all(id(f) in closed_ids for f in opened)


def test_soft_target_transfer_validate_output_closes_npz_handle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.utils.torch_utils as torch_utils

    model_path = tmp_path / "model.pth"
    model_path.write_bytes(b"placeholder")
    valid_npz = tmp_path / "train.npz"
    np.savez(valid_npz, features=np.ones((5, 2), dtype=np.float32))
    corrupt_npz = tmp_path / "corrupt.npz"
    with zipfile.ZipFile(corrupt_npz, "w") as zf:
        zf.writestr("features.npy", b"\x93NUMPY\x01\x00\x05\x00bad")

    class _FakeParam:
        def numel(self) -> int:
            return 10

    monkeypatch.setattr(
        torch_utils,
        "safe_load_checkpoint",
        lambda *args, **kwargs: {"model_state_dict": {"w": _FakeParam()}},
    )

    opened, closed_ids = _install_npz_tracker(monkeypatch)
    assert soft_target_transfer_pipeline.validate_output(str(model_path), str(valid_npz)) is True
    assert soft_target_transfer_pipeline.validate_output(str(model_path), str(corrupt_npz)) is False
    assert len(opened) == 2
    assert all(id(f) in closed_ids for f in opened)
