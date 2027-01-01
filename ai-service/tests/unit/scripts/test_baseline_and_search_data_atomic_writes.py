"""Tests for atomic JSON and NPZ writes in run_nn_training_baseline and generate_search_labeled_data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from app.models import BoardType
from scripts import generate_search_labeled_data, run_nn_training_baseline


def _failing_json_dump(_obj, fp, *_args, **_kwargs) -> None:
    fp.write('{"partial": ')
    fp.flush()
    raise OSError("simulated disk full")


def _failing_savez(file_or_path, **_kwargs) -> None:
    if hasattr(file_or_path, "write"):
        file_or_path.write(b"TRUNCATED")
        file_or_path.flush()
    else:
        Path(file_or_path).write_bytes(b"TRUNCATED")
    raise OSError("simulated disk full")


def test_run_nn_training_baseline_write_report_preserves_existing_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_write_report must preserve an existing report JSON and leave no temp files on failure."""
    report_path = tmp_path / "nn_training_report.json"
    sentinel = '{"previous": "report"}\n'
    report_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(run_nn_training_baseline.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        run_nn_training_baseline._write_report(str(report_path), {"ok": True})

    assert report_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["nn_training_report.json"]


def test_run_nn_training_baseline_write_demo_dataset_preserves_existing_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_write_demo_dataset must preserve an existing NPZ and clean temp files on write failure."""
    npz_path = tmp_path / "demo.npz"
    sentinel = b"EXISTING_DEMO_NPZ"
    npz_path.write_bytes(sentinel)

    monkeypatch.setattr(run_nn_training_baseline.np, "savez_compressed", _failing_savez)

    with pytest.raises(OSError, match="simulated disk full"):
        run_nn_training_baseline._write_demo_dataset(str(npz_path), BoardType.SQUARE8)

    assert npz_path.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["demo.npz"]


def test_generate_search_labeled_data_preserves_existing_npz_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """generate_search_labeled_data.main must preserve an existing NPZ on write failure."""
    out_path = tmp_path / "labeled.npz"
    sentinel = b"EXISTING_LABELED_NPZ"
    out_path.write_bytes(sentinel)

    monkeypatch.setattr(
        generate_search_labeled_data,
        "generate_labeled_samples_heuristic",
        lambda **_kw: (
            np.zeros((2, 1), dtype=np.float32),
            np.zeros((2, 1), dtype=np.float32),
            np.zeros((2, 1), dtype=np.float32),
            np.array([1, 0], dtype=np.int8),
            np.array([1.0, -1.0], dtype=np.float32),
        ),
    )
    monkeypatch.setattr(generate_search_labeled_data.np, "savez", _failing_savez)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_search_labeled_data.py",
            "--mode",
            "heuristic",
            "--num-games",
            "1",
            "--output",
            str(out_path),
        ],
    )

    with pytest.raises(OSError, match="simulated disk full"):
        generate_search_labeled_data.main()

    assert out_path.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["labeled.npz"]
