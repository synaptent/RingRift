"""Regression tests ensuring training modules write NPZ files atomically."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def _failing_savez(target, **_kwargs):
    if hasattr(target, "write"):
        target.write(b"corrupt-partial")
    else:
        Path(target).write_bytes(b"corrupt-partial")
    raise OSError("ENOSPC")


def _write_sample_npz(path: Path) -> None:
    np.savez_compressed(
        path,
        features=np.zeros((2, 4, 8, 8), dtype=np.float32),
        globals=np.zeros((2, 20), dtype=np.float32),
        values=np.array([1.0, -1.0], dtype=np.float32),
        policy_indices=np.array([np.array([0], dtype=np.int32), np.array([1], dtype=np.int32)], dtype=object),
        policy_values=np.array([np.array([1.0], dtype=np.float32), np.array([1.0], dtype=np.float32)], dtype=object),
        board_type=np.asarray("square8"),
        num_players=np.asarray(2),
    )


def test_source_weighting_add_engine_modes_closes_input_and_preserves_output_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """add_engine_modes_to_npz must close the loaded NpzFile and not corrupt output on error."""
    import app.training.source_weighting as mod

    src = tmp_path / "src.npz"
    out = tmp_path / "out.npz"
    _write_sample_npz(src)
    _write_sample_npz(out)
    original = out.read_bytes()

    closed = {"called": False}
    real_load = mod.safe_load_npz

    class _TrackedNpz:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            closed["called"] = True
            return self._inner.__exit__(*exc)

        @property
        def files(self):
            return self._inner.files

        def __getitem__(self, key):
            return self._inner[key]

        def keys(self):
            return self._inner.keys()

        def close(self):
            closed["called"] = True
            self._inner.close()

    monkeypatch.setattr(mod, "safe_load_npz", lambda p: _TrackedNpz(real_load(p)))
    monkeypatch.setattr(np, "savez_compressed", _failing_savez)

    with pytest.raises(OSError, match="ENOSPC"):
        mod.add_engine_mode_to_npz(str(src), str(out), default_mode="gumbel_mcts")

    assert closed["called"] is True
    assert out.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.npz", "src.npz"]


def test_nnue_dataset_save_to_cache_preserves_existing_cache_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NNUESQLiteDataset._save_to_cache must not corrupt an existing cache file if save fails."""
    import app.training.nnue_dataset as mod
    from app.models import BoardType

    cache_path = tmp_path / "nnue_cache.npz"
    np.savez_compressed(cache_path, values=np.array([0.5], dtype=np.float32))
    original = cache_path.read_bytes()

    ds = mod.NNUESQLiteDataset.__new__(mod.NNUESQLiteDataset)
    ds.samples = []
    ds.config = mod.NNUEDatasetConfig(board_type=BoardType.SQUARE8, num_players=2)

    monkeypatch.setattr(mod.np, "savez_compressed", _failing_savez)

    with pytest.raises(OSError, match="ENOSPC"):
        ds._save_to_cache(str(cache_path))

    assert cache_path.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir()] == [cache_path.name]


def test_data_loader_merge_data_files_preserves_existing_output_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """merge_data_files must not corrupt an existing NPZ file if savez_compressed fails."""
    import app.training.data_loader as mod

    src = tmp_path / "canonical_square8_2p.npz"
    out = tmp_path / "merged_square8_2p.npz"
    _write_sample_npz(src)
    _write_sample_npz(out)
    original = out.read_bytes()

    monkeypatch.setattr(mod, "check_memory", lambda **_kw: True)
    monkeypatch.setattr(mod, "check_training_input", lambda _p: None)
    monkeypatch.setattr(mod.np, "savez_compressed", _failing_savez)

    with pytest.raises(OSError, match="ENOSPC"):
        mod.merge_data_files([str(src)], str(out), use_hdf5=False)

    assert out.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([out.name, src.name])
