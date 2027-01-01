"""Regression tests for data-integrity invariants in app/training/npz_combiner.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.training.npz_combiner import NPZCombinerConfig, combine_npz_files


def _write_shard(
    path: Path,
    *,
    n: int,
    fill: float = 1.0,
    globals_dim: int = 8,
    heuristics: np.ndarray | None = None,
    quality_scores: list[float] | None = None,
    game_ids: list[str] | None = None,
    values_override: np.ndarray | None = None,
) -> Path:
    payload: dict[str, np.ndarray] = {
        "features": np.full((n, 4, 3, 3), fill, dtype=np.float32),
        "globals": np.full((n, globals_dim), fill, dtype=np.float32),
        "values": (
            values_override
            if values_override is not None
            else np.full((n,), fill, dtype=np.float32)
        ),
        "policy_indices": np.array([np.array([0], dtype=np.int32) for _ in range(n)], dtype=object),
        "policy_values": np.array([np.array([1.0], dtype=np.float32) for _ in range(n)], dtype=object),
        "board_type": np.asarray("hex8"),
        "num_players": np.asarray(2),
        "encoder_version": np.asarray("v2"),
        "feature_version": np.asarray(2),
    }
    if heuristics is not None:
        payload["heuristics"] = heuristics
    if quality_scores is not None:
        payload["quality_score"] = np.asarray(quality_scores, dtype=np.float32)
    if game_ids is not None:
        payload["game_id"] = np.asarray(game_ids, dtype=object)
    np.savez_compressed(path, **payload)
    return path


def test_combine_drops_incomplete_optional_per_sample_column_instead_of_misaligning(
    tmp_path: Path,
) -> None:
    s1 = _write_shard(
        tmp_path / "hex8_2p_1.npz",
        n=3,
        fill=1.0,
        heuristics=np.ones((3, 5), dtype=np.float32),
    )
    s2 = _write_shard(
        tmp_path / "hex8_2p_2.npz",
        n=2,
        fill=2.0,
    )
    s3 = _write_shard(
        tmp_path / "hex8_2p_3.npz",
        n=3,
        fill=3.0,
        heuristics=np.full((3, 5), 3.0, dtype=np.float32),
    )
    out = tmp_path / "combined.npz"

    res = combine_npz_files([s1, s2, s3], out, config=NPZCombinerConfig(deduplicate=False))
    assert res.success is True
    assert res.total_samples == 8
    with np.load(out, allow_pickle=True) as data:
        assert len(data["features"]) == 8
        assert len(data["values"]) == 8
        assert "heuristics" not in data.files


def test_combine_rejects_shape_mismatch_instead_of_silently_truncating(tmp_path: Path) -> None:
    s1 = _write_shard(tmp_path / "hex8_2p_1.npz", n=3, fill=1.0, globals_dim=8)
    s2 = _write_shard(tmp_path / "hex8_2p_2.npz", n=2, fill=2.0, globals_dim=12)
    out = tmp_path / "combined.npz"
    out.write_bytes(b"existing-good-dataset")

    res = combine_npz_files([s1, s2], out, config=NPZCombinerConfig(deduplicate=False))
    assert res.success is False
    assert res.error is not None
    assert "globals" in res.error
    assert out.read_bytes() == b"existing-good-dataset"


def test_combine_rejects_misaligned_core_array_within_shard(tmp_path: Path) -> None:
    corrupt = _write_shard(
        tmp_path / "hex8_2p_corrupt.npz",
        n=4,
        fill=1.0,
        values_override=np.ones((3,), dtype=np.float32),
    )
    out = tmp_path / "combined.npz"
    out.write_bytes(b"existing-good-dataset")

    res = combine_npz_files([corrupt], out, config=NPZCombinerConfig(deduplicate=False))
    assert res.success is False
    assert res.error is not None
    assert "values" in res.error
    assert out.read_bytes() == b"existing-good-dataset"


def test_combine_zero_surviving_samples_preserves_existing_output(tmp_path: Path) -> None:
    s1 = _write_shard(
        tmp_path / "hex8_2p_lowq.npz",
        n=3,
        fill=1.0,
        quality_scores=[0.1, 0.2, 0.3],
    )
    out = tmp_path / "combined.npz"
    out.write_bytes(b"existing-good-dataset")

    res = combine_npz_files(
        [s1],
        out,
        config=NPZCombinerConfig(min_quality_score=0.9, deduplicate=False),
    )
    assert res.success is False
    assert res.total_samples == 0
    assert out.read_bytes() == b"existing-good-dataset"


def test_combine_excluded_low_quality_game_does_not_block_valid_copy_in_later_shard(
    tmp_path: Path,
) -> None:
    s1 = _write_shard(
        tmp_path / "hex8_2p_1.npz",
        n=2,
        fill=1.0,
        quality_scores=[0.9, 0.1],
        game_ids=["g0", "g1"],
    )
    s2 = _write_shard(
        tmp_path / "hex8_2p_2.npz",
        n=1,
        fill=5.0,
        quality_scores=[0.95],
        game_ids=["g1"],
    )
    out = tmp_path / "combined.npz"

    res = combine_npz_files(
        [s1, s2],
        out,
        config=NPZCombinerConfig(
            min_quality_score=0.5,
            deduplicate=True,
            prefer_fresh_duplicates=False,
        ),
    )
    assert res.success is True
    assert res.total_samples == 2
    with np.load(out, allow_pickle=True) as data:
        gids = [str(g) for g in data["game_id"]]
        vals = data["values"]
        assert set(gids) == {"g0", "g1"}
        assert float(vals[gids.index("g1")]) == pytest.approx(5.0)
