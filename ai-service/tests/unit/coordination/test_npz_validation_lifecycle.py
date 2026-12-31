"""Regression tests for NpzFile lifecycle and non-archive handling in npz_validation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.coordination.npz_validation import (
    quick_npz_check,
    validate_npz_for_training,
    validate_npz_structure,
)


class _FailingNpzHandle:
    """Minimal NpzFile-like stand-in that tracks close() when array access fails."""

    def __init__(self, *, fail_on_files: bool = False, fail_on_getitem: bool = False) -> None:
        self._fail_on_files = fail_on_files
        self._fail_on_getitem = fail_on_getitem
        self.closed = False

    @property
    def files(self) -> list[str]:
        if self._fail_on_files:
            raise OSError("corrupt zip directory")
        return ["features", "values", "policy_indices"]

    def __getitem__(self, key: str):
        if self._fail_on_getitem:
            raise ValueError(f"corrupt member: {key}")
        return np.zeros((4, 64), dtype=np.float32)

    def close(self) -> None:
        self.closed = True


def test_npy_file_returns_invalid_instead_of_crashing(tmp_path: Path) -> None:
    """A plain .npy file (not an .npz archive) must return invalid without AttributeError."""
    npy_path = tmp_path / "single_array.npy"
    np.save(npy_path, np.zeros((4, 4), dtype=np.float32))
    disguised_npz = tmp_path / "disguised.npz"
    npy_path.rename(disguised_npz)

    res = validate_npz_structure(disguised_npz)
    assert not res.valid
    assert any("NPZ" in err or "archive" in err.lower() for err in res.errors)

    train_res = validate_npz_for_training(disguised_npz, board_type="square8", num_players=2)
    assert not train_res.valid

    ok, msg = quick_npz_check(disguised_npz)
    assert not ok
    assert "not an npz" in msg.lower() or "archive" in msg.lower()


def test_validate_npz_for_training_closes_handle_on_array_error(tmp_path: Path) -> None:
    """validate_npz_for_training must close the NPZ handle even if reading arrays raises."""
    npz_path = tmp_path / "train.npz"
    np.savez(
        npz_path,
        features=np.zeros((4, 64, 10), dtype=np.float32),
        values=np.zeros((4,), dtype=np.float32),
        policy_indices=np.zeros((4, 1), dtype=np.int32),
    )

    real_load = np.load
    failing_handle = _FailingNpzHandle(fail_on_getitem=True)
    calls = 0

    def _load_side_effect(*args, **kwargs):
        nonlocal calls
        calls += 1
        # Call 1 is inside validate_npz_structure(); call 2 is inside validate_npz_for_training().
        if calls == 1:
            return real_load(*args, **kwargs)
        return failing_handle

    with patch("numpy.load", side_effect=_load_side_effect):
        res = validate_npz_for_training(npz_path, board_type="square8", num_players=2)

    assert calls == 2
    assert failing_handle.closed
    assert any("Could not perform training-specific validation" in w for w in res.warnings)


def test_quick_npz_check_closes_handle_on_files_error(tmp_path: Path) -> None:
    """quick_npz_check must close the NPZ handle even if inspecting files raises."""
    npz_path = tmp_path / "broken.npz"
    npz_path.write_bytes(b"placeholder-non-empty")

    failing_handle = _FailingNpzHandle(fail_on_files=True)
    with patch("numpy.load", return_value=failing_handle):
        ok, err = quick_npz_check(npz_path)

    assert not ok
    assert "corrupt zip directory" in err
    assert failing_handle.closed


def test_valid_npz_passes_all_validators_and_closes_handle(tmp_path: Path) -> None:
    """Valid training NPZ files pass all validators and close their NpzFile handles."""
    npz_path = tmp_path / "valid.npz"
    np.savez(
        npz_path,
        features=np.zeros((4, 64, 10), dtype=np.float32),
        values=np.zeros((4,), dtype=np.float32),
        policy_indices=np.zeros((4, 1), dtype=np.int32),
    )

    opened: list[object] = []
    real_load = np.load

    def _recording_load(*args, **kwargs):
        handle = real_load(*args, **kwargs)
        opened.append(handle)
        return handle

    with patch("numpy.load", side_effect=_recording_load):
        assert validate_npz_structure(npz_path).valid
        assert validate_npz_for_training(npz_path, board_type="square8", num_players=2).valid
        assert quick_npz_check(npz_path) == (True, "")

    assert len(opened) == 4
    for handle in opened:
        assert getattr(handle, "zip", None) is None
