"""Regressions verifying safe_load_npz closes NpzFile handles on fallback and errors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.utils import numpy_utils


def _save_object_npz(path: Path) -> None:
    obj = np.empty(1, dtype=object)
    obj[0] = np.array([1, 2], dtype=np.int32)
    np.savez(path, features=np.zeros((1, 2), dtype=np.float32), policy_indices=obj)


def test_safe_load_npz_closes_first_handle_on_pickle_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fallback to allow_pickle=True must close the initial allow_pickle=False NpzFile."""
    npz_path = tmp_path / "object_data.npz"
    _save_object_npz(npz_path)

    opened: list[np.lib.npyio.NpzFile] = []
    real_load = numpy_utils.np.load

    def tracked_load(*args, **kwargs):
        result = real_load(*args, **kwargs)
        opened.append(result)
        return result

    monkeypatch.setattr(numpy_utils.np, "load", tracked_load)

    with numpy_utils.safe_load_npz(npz_path, allow_unsafe=True, warn_on_unsafe=False) as data:
        assert len(opened) == 2
        assert opened[0].fid is None
        assert data["features"].shape == (1, 2)
        assert data["policy_indices"][0].tolist() == [1, 2]

    assert opened[1].fid is None


def test_safe_load_npz_closes_handle_when_allow_unsafe_is_false(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rejecting an object-array NPZ under allow_unsafe=False must close its open handle."""
    npz_path = tmp_path / "object_data.npz"
    _save_object_npz(npz_path)

    opened: list[np.lib.npyio.NpzFile] = []
    real_load = numpy_utils.np.load

    def tracked_load(*args, **kwargs):
        result = real_load(*args, **kwargs)
        opened.append(result)
        return result

    monkeypatch.setattr(numpy_utils.np, "load", tracked_load)

    with pytest.raises(RuntimeError, match="requires pickle"):
        numpy_utils.safe_load_npz(npz_path, allow_unsafe=False)

    assert len(opened) == 1
    assert opened[0].fid is None


def test_safe_load_npz_closes_fallback_handle_if_key_validation_raises(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Errors during post-load validation must close the fallback NpzFile handle."""
    npz_path = tmp_path / "object_data.npz"
    _save_object_npz(npz_path)

    opened: list[np.lib.npyio.NpzFile] = []
    real_load = numpy_utils.np.load

    def tracked_load(*args, **kwargs):
        result = real_load(*args, **kwargs)
        opened.append(result)
        return result

    def fail_validate(*_args, **_kwargs) -> None:
        raise ValueError("unexpected schema")

    monkeypatch.setattr(numpy_utils.np, "load", tracked_load)
    monkeypatch.setattr(numpy_utils, "_validate_npz_keys", fail_validate)

    with pytest.raises(ValueError, match="unexpected schema"):
        numpy_utils.safe_load_npz(
            npz_path,
            allow_unsafe=True,
            warn_on_unsafe=False,
            expected_keys=frozenset({"features"}),
        )

    assert len(opened) == 2
    assert all(handle.fid is None for handle in opened)


def test_safe_load_npz_numeric_only_opens_single_handle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Positive control: numeric-only NPZ loads cleanly in one pass without pickle."""
    npz_path = tmp_path / "numeric.npz"
    np.savez(npz_path, features=np.ones((2, 3), dtype=np.float32))

    opened: list[np.lib.npyio.NpzFile] = []
    real_load = numpy_utils.np.load

    def tracked_load(*args, **kwargs):
        result = real_load(*args, **kwargs)
        opened.append(result)
        return result

    monkeypatch.setattr(numpy_utils.np, "load", tracked_load)

    with numpy_utils.safe_load_npz(npz_path, allow_unsafe=False) as data:
        assert len(opened) == 1
        assert data["features"].shape == (2, 3)

    assert opened[0].fid is None
