"""Regression tests for non-NPZ (.npy) and directory rejection in app/utils/numpy_utils.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.utils.numpy_utils import safe_load_npz


def test_safe_load_npz_rejects_numeric_npy_file_with_value_error(tmp_path: Path) -> None:
    """A plain numeric .npy file (even with .npz suffix) must raise ValueError, not AttributeError."""
    npy_path = tmp_path / "plain_array.npy"
    np.save(npy_path, np.zeros((2, 3), dtype=np.float32))

    with pytest.raises(ValueError, match="Expected an NPZ archive"):
        safe_load_npz(npy_path, allow_unsafe=False)


def test_safe_load_npz_rejects_pickled_npy_file_on_fallback(tmp_path: Path) -> None:
    """A pickled object .npy file must raise ValueError on fallback rather than returning a raw ndarray."""
    npy_path = tmp_path / "pickled_array.npy"
    arr = np.empty(1, dtype=object)
    arr[0] = {"k": 1}
    np.save(npy_path, arr)

    with pytest.raises(ValueError, match="Expected an NPZ archive"):
        safe_load_npz(npy_path, allow_unsafe=True, warn_on_unsafe=False)


def test_safe_load_npz_rejects_directory_with_value_error(tmp_path: Path) -> None:
    """Passing a directory path to safe_load_npz must raise ValueError rather than IsADirectoryError."""
    folder = tmp_path / "not_a_file.npz"
    folder.mkdir()

    with pytest.raises(ValueError, match="not a file"):
        safe_load_npz(folder)


def test_safe_load_npz_still_raises_file_not_found_for_missing_path(tmp_path: Path) -> None:
    """Negative control: missing files continue to raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="NPZ file not found"):
        safe_load_npz(tmp_path / "missing.npz")
