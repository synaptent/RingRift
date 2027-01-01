"""Tests that data_loader.get_sample_count and source_weighting close safe_load_npz handles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.training import data_loader, source_weighting


class _TrackedNpz:
    """Proxy around NpzFile that records whether close() / __exit__() was called."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.closed = False

    def __enter__(self) -> _TrackedNpz:
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True
        self._inner.close()

    def __contains__(self, key: object) -> bool:
        return key in self._inner

    def __getitem__(self, key: str):
        return self._inner[key]

    def keys(self):
        return self._inner.keys()

    @property
    def files(self):
        return self._inner.files


def _write_npz(path: Path, **arrays) -> Path:
    np.savez(path, **arrays)
    return path


@pytest.mark.parametrize(
    ("arrays", "expected"),
    [
        ({"values": np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float32)}, 4),
        ({"features": np.zeros((3, 2, 2, 2), dtype=np.float32)}, 3),
        ({"other": np.array([1, 2], dtype=np.int32)}, 0),
    ],
)
def test_get_sample_count_closes_npz_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arrays: dict, expected: int
) -> None:
    """data_loader.get_sample_count must close the NpzFile handle on every return path."""
    npz_path = _write_npz(tmp_path / "count.npz", **arrays)

    real_load = data_loader.safe_load_npz
    opened: list[_TrackedNpz] = []

    def _tracking_load(p, *args, **kwargs):
        wrapped = _TrackedNpz(real_load(p, *args, **kwargs))
        opened.append(wrapped)
        return wrapped

    monkeypatch.setattr(data_loader, "safe_load_npz", _tracking_load)

    count = data_loader.get_sample_count(str(npz_path))

    assert count == expected
    assert len(opened) == 1
    assert opened[0].closed


@pytest.mark.parametrize("with_modes", [True, False])
def test_create_weighted_sampler_for_npz_closes_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_modes: bool
) -> None:
    """create_weighted_sampler_for_npz must close the NpzFile on both code paths."""
    arrays = {"features": np.zeros((3, 2, 2, 2), dtype=np.float32)}
    if with_modes:
        arrays["engine_modes"] = np.array(["heuristic", "mcts", "heuristic"])
    npz_path = _write_npz(tmp_path / f"weighted_{with_modes}.npz", **arrays)

    real_load = source_weighting.safe_load_npz
    opened: list[_TrackedNpz] = []

    def _tracking_load(p, *args, **kwargs):
        wrapped = _TrackedNpz(real_load(p, *args, **kwargs))
        opened.append(wrapped)
        return wrapped

    monkeypatch.setattr(source_weighting, "safe_load_npz", _tracking_load)

    sampler, n_samples = source_weighting.create_weighted_sampler_for_npz(str(npz_path))

    assert n_samples == 3
    assert sampler is not None
    assert len(opened) == 1
    assert opened[0].closed
