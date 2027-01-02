"""Regression tests for data-integrity validation in scripts/merge_training_datasets.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.merge_training_datasets import merge_datasets


def _save_shard(path: Path, n_samples: int, **extra: np.ndarray) -> Path:
    arrays: dict[str, np.ndarray] = {
        "features": np.zeros((n_samples, 4, 8, 8), dtype=np.float32),
        "globals": np.zeros((n_samples, 20), dtype=np.float32),
        "values": np.ones((n_samples,), dtype=np.float32),
        "board_type": np.asarray("square8"),
        "history_length": np.asarray(3),
    }
    arrays.update(extra)
    np.savez_compressed(path, **arrays)
    return path


def test_refuses_incomplete_per_sample_column_without_corrupting_output(tmp_path: Path) -> None:
    """Missing optional per-sample column in one input must fail instead of misaligning rows."""
    shard_a = _save_shard(
        tmp_path / "a.npz",
        4,
        heuristics=np.ones((4, 49), dtype=np.float32),
    )
    shard_b = _save_shard(tmp_path / "b.npz", 4)
    out = tmp_path / "merged.npz"

    with pytest.raises(ValueError, match="heuristics"):
        merge_datasets([shard_a, shard_b], out, verbose=False)

    assert not out.exists()


def test_refuses_misaligned_known_per_sample_column(tmp_path: Path) -> None:
    """A corrupted per-sample column with wrong row count must fail instead of turning into metadata."""
    shard_a = _save_shard(tmp_path / "a.npz", 4)
    shard_b = _save_shard(
        tmp_path / "b.npz",
        4,
        values=np.ones((3,), dtype=np.float32),
    )
    out = tmp_path / "merged.npz"

    with pytest.raises(ValueError, match="values"):
        merge_datasets([shard_a, shard_b], out, verbose=False)

    assert not out.exists()


@pytest.mark.parametrize("reverse_order", [False, True])
def test_1d_metadata_array_matching_one_shard_length_preserves_shape(
    tmp_path: Path,
    reverse_order: bool,
) -> None:
    """A 1D metadata array whose length equals one shard's sample count must not crash or nest."""
    meta_dims = np.array([8, 8], dtype=np.int32)
    shard_small = _save_shard(tmp_path / "small.npz", 2, board_dims=meta_dims)
    shard_large = _save_shard(tmp_path / "large.npz", 4, board_dims=meta_dims)
    inputs = [shard_large, shard_small] if reverse_order else [shard_small, shard_large]
    out = tmp_path / "merged.npz"

    n_merged = merge_datasets(inputs, out, verbose=False)

    assert n_merged == 6
    with np.load(out, allow_pickle=True) as data:
        assert len(data["features"]) == 6
        assert len(data["values"]) == 6
        assert data["board_dims"].shape == (2,)
        assert np.array_equal(data["board_dims"], meta_dims)


def test_refuses_incompatible_board_metadata(tmp_path: Path) -> None:
    """Merging shards with conflicting board_type/encoding metadata must fail before writing."""
    shard_sq = _save_shard(tmp_path / "sq.npz", 3, board_type=np.asarray("square8"))
    shard_hex = _save_shard(tmp_path / "hex.npz", 3, board_type=np.asarray("hex8"))
    out = tmp_path / "merged.npz"

    with pytest.raises(ValueError, match="board_type"):
        merge_datasets([shard_sq, shard_hex], out, verbose=False)

    assert not out.exists()


def test_zero_samples_does_not_overwrite_existing_output(tmp_path: Path) -> None:
    """If zero samples survive merging, existing output must be preserved untouched."""
    empty_a = _save_shard(tmp_path / "empty_a.npz", 0)
    empty_b = _save_shard(tmp_path / "empty_b.npz", 0)
    out = tmp_path / "existing.npz"
    sentinel = b"EXISTING-GOOD-DATASET"
    out.write_bytes(sentinel)

    n_merged = merge_datasets([empty_a, empty_b], out, verbose=False)

    assert n_merged == 0
    assert out.read_bytes() == sentinel
