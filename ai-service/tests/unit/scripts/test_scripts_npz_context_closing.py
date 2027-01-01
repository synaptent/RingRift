"""Regression tests for context-managed np.load() closing across scripts."""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import generate_blended_selfplay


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


def test_export_db_to_npz_closes_handle_and_preserves_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, "", ""),
    )

    # Positive control: valid NPZ returns exact feature count and closes handle
    valid_npz = tmp_path / "exported.npz"
    np.savez(
        valid_npz,
        features=np.ones((4, 3), dtype=np.float32),
        values=np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float32),
    )
    opened, closed_ids = _install_npz_tracker(monkeypatch)
    count = generate_blended_selfplay.export_db_to_npz("unused.db", str(valid_npz), "hex8", 2)
    assert count == 4
    assert len(opened) == 1
    assert id(opened[0]) in closed_ids, "Leaked NpzFile handle in export_db_to_npz"

    # Positive control: NPZ without 'features' key returns 0 and closes handle
    no_feat_npz = tmp_path / "no_features.npz"
    np.savez(no_feat_npz, values=np.array([1.0], dtype=np.float32))
    opened.clear()
    assert generate_blended_selfplay.export_db_to_npz("unused.db", str(no_feat_npz), "hex8", 2) == 0
    assert len(opened) == 1 and id(opened[0]) in closed_ids

    # Negative control: corrupt archive member still returns 0 and closes handle
    corrupt_npz = tmp_path / "corrupt.npz"
    with zipfile.ZipFile(corrupt_npz, "w") as zf:
        zf.writestr("features.npy", b"\x93NUMPY\x01\x00\x05\x00bad")
    opened.clear()
    assert generate_blended_selfplay.export_db_to_npz("unused.db", str(corrupt_npz), "hex8", 2) == 0
    assert len(opened) == 1 and id(opened[0]) in closed_ids


def test_merge_npz_files_closes_all_input_handles_and_preserves_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    npz_a = tmp_path / "a.npz"
    npz_b = tmp_path / "b.npz"
    corrupt_npz = tmp_path / "corrupt.npz"
    out_npz = tmp_path / "merged.npz"

    feats_a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    vals_a = np.array([1.0, -1.0], dtype=np.float32)
    feats_b = np.array([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]], dtype=np.float32)
    vals_b = np.array([0.0, 1.0, -1.0], dtype=np.float32)
    np.savez(npz_a, features=feats_a, values=vals_a)
    np.savez(npz_b, features=feats_b, values=vals_b)
    with zipfile.ZipFile(corrupt_npz, "w") as zf:
        zf.writestr("features.npy", b"\x93NUMPY\x01\x00\x05\x00bad")

    opened, closed_ids = _install_npz_tracker(monkeypatch)
    total = generate_blended_selfplay.merge_npz_files(
        [str(npz_a), str(corrupt_npz), str(npz_b)],
        str(out_npz),
    )

    assert total == 5
    assert out_npz.exists()
    with np.load(out_npz) as merged:
        assert np.array_equal(merged["features"], np.concatenate([feats_a, feats_b], axis=0))
        assert np.array_equal(merged["values"], np.concatenate([vals_a, vals_b], axis=0))

    assert len(opened) >= 3
    leaked = [p for p in opened if id(p) not in closed_ids]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} NpzFile handles in merge_npz_files"
