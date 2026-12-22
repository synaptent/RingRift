"""Regression tests for datasets.py and hot_data_buffer.py (Wave 39)."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from app.models import BoardType
from app.training.datasets import (
    RingRiftDataset,
    WeightedRingRiftDataset,
    convert_npz_to_hdf5,
)
from app.training.hot_data_buffer import GameRecord, HotDataBuffer


def _make_valid_npz(path: Path, n: int = 120, extra: dict | None = None) -> str:
    """Write a minimal valid NPZ dataset with >= MIN_SAMPLES_FOR_TRAINING samples."""
    rng = np.random.default_rng(42)
    policy_indices = np.empty(n, dtype=object)
    policy_values = np.empty(n, dtype=object)
    for i in range(n):
        policy_indices[i] = np.array([0, 1, 2], dtype=np.int32)
        policy_values[i] = np.array([0.5, 0.3, 0.2], dtype=np.float32)

    payload = {
        "features": rng.standard_normal((n, 10, 8, 8)).astype(np.float32),
        "globals": rng.standard_normal((n, 20)).astype(np.float32),
        "values": rng.choice([-1.0, 0.0, 1.0], size=n).astype(np.float32),
        "policy_indices": policy_indices,
        "policy_values": policy_values,
        "board_type": np.array([BoardType.SQUARE8.value]),
        "board_size": np.array([8]),
    }
    if extra:
        payload.update(extra)
    np.savez(path, **payload)
    return str(path)


def _make_hot_game(
    game_id: str,
    num_moves: int = 4,
    priority: float = 1.0,
    avg_elo: float = 1500.0,
    manifest_quality: float = 0.5,
) -> GameRecord:
    moves = [
        {
            "state_features": [float(i)] * 8,
            "global_features": [0.5] * 4,
            "policy_target": [0.25, 0.25, 0.25, 0.25],
            "value_target": 0.5,
        }
        for i in range(num_moves)
    ]
    return GameRecord(
        game_id=game_id,
        board_type="square8",
        num_players=2,
        moves=moves,
        outcome={"1": 1.0, "2": 0.0},
        timestamp=time.time(),
        avg_elo=avg_elo,
        priority=priority,
        manifest_quality=manifest_quality,
    )


# =============================================================================
# datasets.py regression tests
# =============================================================================


class TestDatasetsRegressions:
    """Regression tests for bugs in app.training.datasets."""

    def test_training_keys_loads_weighting_and_auxiliary_arrays(self, tmp_path: Path):
        """NPZ keys phases, engine_modes, move_types, sample_weights, and aux targets must not be dropped."""
        n = 120
        phases = np.array(
            ["ring_placement"] * (n // 2) + ["territory_processing"] * (n // 2),
            dtype=object,
        )
        engine_modes = np.array(
            ["heuristic_only"] * (n // 2) + ["gumbel_mcts"] * (n // 2),
            dtype=object,
        )
        move_types = np.array(
            ["continue_capture_segment"] * (n // 2) + ["overtaking_capture"] * (n // 2),
            dtype=object,
        )
        sample_weights = np.concatenate(
            [np.ones(n // 2, dtype=np.float32), np.full(n // 2, 4.0, dtype=np.float32)]
        )
        game_lengths = np.full(n, 42.0, dtype=np.float32)
        piece_counts = np.full(n, 10.0, dtype=np.float32)
        outcomes = np.full(n, 2, dtype=np.int64)

        npz_path = _make_valid_npz(
            tmp_path / "full_meta.npz",
            n=n,
            extra={
                "phases": phases,
                "engine_modes": engine_modes,
                "move_types": move_types,
                "sample_weights": sample_weights,
                "game_lengths": game_lengths,
                "piece_counts": piece_counts,
                "outcomes": outcomes,
            },
        )

        # Auxiliary targets must be loaded from NPZ, not silently dropped
        aux_ds = RingRiftDataset(npz_path, return_auxiliary_targets=True)
        assert aux_ds.has_auxiliary_targets is True
        _, _, _, _, aux_dict = aux_ds[0]
        assert "game_length" in aux_dict
        assert "piece_count" in aux_dict
        assert aux_dict["game_length"].item() == pytest.approx(0.42)

        # Weighted strategies must actually use the loaded arrays (not uniform fallback!)
        phase_ds = WeightedRingRiftDataset(npz_path, weighting="phase_emphasis")
        assert phase_ds.sample_weights[-1] > phase_ds.sample_weights[0]

        source_ds = WeightedRingRiftDataset(npz_path, weighting="source")
        assert source_ds.sample_weights[-1] > source_ds.sample_weights[0]

        chain_ds = WeightedRingRiftDataset(npz_path, weighting="chain_emphasis")
        assert chain_ds.sample_weights[-1] > chain_ds.sample_weights[0]

        pre_ds = WeightedRingRiftDataset(npz_path, weighting="precomputed")
        assert pre_ds.sample_weights[-1] > pre_ds.sample_weights[0]

    def test_dummy_fallback_dataset_generates_normalized_policies(self, tmp_path: Path):
        """Dummy fallback data for missing files must have normalized policies that pass __getitem__."""
        ds = RingRiftDataset(str(tmp_path / "does_not_exist.npz"), board_type=BoardType.SQUARE8)
        assert len(ds) == 100
        for i in range(len(ds)):
            _, _, _, policy = ds[i]
            assert policy.sum().item() == pytest.approx(1.0, abs=1e-4)

    def test_weighted_dataset_sanitizes_nan_and_negative_weights(self, tmp_path: Path):
        """NaN/Inf/negative quality or precomputed weights must not poison sample_weights or crash sampler."""
        n = 120
        bad_quality = np.full(n, 0.5, dtype=np.float32)
        bad_quality[0] = float("nan")
        bad_quality[1] = float("inf")
        bad_quality[2] = -2.0

        bad_pre = np.full(n, 1.0, dtype=np.float32)
        bad_pre[0] = float("nan")
        bad_pre[1] = -5.0

        npz_path = _make_valid_npz(
            tmp_path / "nan_weights.npz",
            n=n,
            extra={"quality_score": bad_quality, "sample_weights": bad_pre},
        )

        for strategy in ("quality", "precomputed"):
            ds = WeightedRingRiftDataset(npz_path, weighting=strategy)
            assert ds.sample_weights is not None
            assert np.all(np.isfinite(ds.sample_weights))
            assert np.all(ds.sample_weights >= 0.0)
            sampler = ds.get_sampler()
            assert len(list(sampler)) == n

    def test_convert_npz_to_hdf5_handles_empty_npz(self, tmp_path: Path):
        """convert_npz_to_hdf5 must handle 0-sample NPZ files without invalid chunks=(0, ...)."""
        pytest.importorskip("h5py")
        npz_path = tmp_path / "empty.npz"
        h5_path = tmp_path / "empty.h5"
        np.savez(
            npz_path,
            features=np.empty((0, 10, 8, 8), dtype=np.float32),
            globals=np.empty((0, 20), dtype=np.float32),
            values=np.empty((0,), dtype=np.float32),
        )
        ok = convert_npz_to_hdf5(str(npz_path), str(h5_path))
        assert ok is True
        assert h5_path.exists()


# =============================================================================
# hot_data_buffer.py regression tests
# =============================================================================


class TestHotDataBufferRegressions:
    """Regression tests for bugs in app.training.hot_data_buffer."""

    def test_get_priority_training_batch_returns_5_tuple_when_empty(self):
        """Empty buffer must return the same 5-tuple arity as non-empty get_priority_training_batch."""
        buf = HotDataBuffer(enable_events=False)
        empty_batch = buf.get_priority_training_batch(batch_size=16)
        assert len(empty_batch) == 5
        bf, gf, p, v, w = empty_batch
        assert len(bf) == len(gf) == len(p) == len(v) == len(w) == 0

    def test_get_sample_iterator_does_not_hold_lock_across_yield(self):
        """Other threads must be able to add games while a consumer holds a live sample iterator."""
        buf = HotDataBuffer(enable_events=False)
        buf.add_game(_make_hot_game("g1", num_moves=6))

        it = buf.get_sample_iterator(batch_size=2, epochs=1)
        first_batch = next(it)
        assert len(first_batch[0]) == 2

        completed = threading.Event()

        def concurrent_add() -> None:
            buf.add_game(_make_hot_game("g2", num_moves=2))
            completed.set()

        t = threading.Thread(target=concurrent_add, daemon=True)
        t.start()
        assert completed.wait(timeout=1.5), "get_sample_iterator deadlocked concurrent add_game by holding lock across yield!"
        t.join(timeout=1.0)
        it.close()

    def test_flushed_game_ids_cleaned_on_eviction_removal_and_readd(self, tmp_path: Path):
        """Evicted/removed game_ids must not leak in _flushed_game_ids; re-added games must flush again."""
        buf = HotDataBuffer(max_size=2, enable_events=False)
        buf.add_game(_make_hot_game("g1"))
        buf.add_game(_make_hot_game("g2"))

        out_path = tmp_path / "flush.jsonl"
        assert buf.flush_to_jsonl(out_path) == 2

        # Re-adding g1 with new data must mark it unflushed again
        buf.add_game(_make_hot_game("g1", manifest_quality=0.9))
        assert any(g.game_id == "g1" for g in buf.get_unflushed_games())

        # Adding g3 evicts g2 -> g2 must be pruned from _flushed_game_ids
        buf.add_game(_make_hot_game("g3"))
        assert "g2" not in buf._flushed_game_ids

        # Removing g1 prunes it if flushed
        buf.mark_flushed(["g1"])
        assert buf.remove_game("g1") is True
        assert "g1" not in buf._flushed_game_ids

    def test_compute_game_priority_guards_zero_scales_huge_elo_nan_and_negative_quality(self):
        """compute_game_priority must never ZeroDivisionError, OverflowError, return NaN, or go negative."""
        buf = HotDataBuffer(enable_events=False)

        extreme = _make_hot_game("extreme", avg_elo=1e6, manifest_quality=0.0)
        p_ext = buf.compute_game_priority(extreme, elo_scale=0.0, recency_half_life_hours=0.0, quality_weight=2.0)
        assert math.isfinite(p_ext) and p_ext > 0.0

        nan_game = _make_hot_game("nan", avg_elo=float("nan"), manifest_quality=float("nan"))
        p_nan = buf.compute_game_priority(nan_game)
        assert math.isfinite(p_nan) and p_nan > 0.0

    def test_update_game_priority_preserves_td_error_boost_and_rejects_nan(self):
        """Combining td_error with from_promoted must not wipe td_error; NaN must not poison priority."""
        buf = HotDataBuffer(enable_events=False)
        buf.add_game(_make_hot_game("g1", avg_elo=1500.0))

        # Reference priority for promoted only (no TD error)
        buf.add_game(_make_hot_game("g_ref", avg_elo=1500.0))
        buf.update_game_priority("g_ref", from_promoted=True)
        ref_prio = buf.get_game("g_ref").priority

        # Combined td_error + from_promoted must strictly exceed promoted-only priority
        buf.update_game_priority("g1", td_error=5.0, from_promoted=True)
        combined_prio = buf.get_game("g1").priority
        assert combined_prio > ref_prio

        # NaN td_error / avg_elo must not poison priority
        buf.update_game_priority("g1", td_error=float("nan"), avg_elo=float("nan"))
        assert math.isfinite(buf.get_game("g1").priority)
        assert math.isfinite(buf.get_game("g1").avg_elo)

    def test_get_priority_training_batch_handles_zero_nan_priorities_and_non_positive_batch(self):
        """Priority batch sampling must not crash on zero/NaN priorities with replace=False or batch_size<=0."""
        buf = HotDataBuffer(enable_events=False)
        buf.add_game(_make_hot_game("g_pos", num_moves=3, priority=2.0))
        buf.add_game(_make_hot_game("g_zero", num_moves=3, priority=0.0))
        buf.add_game(_make_hot_game("g_nan", num_moves=3, priority=float("nan")))

        # Full-size batch with replace=False previously crashed ("Fewer non-zero entries" or NaN)
        bf, _gf, _p, _v, w = buf.get_priority_training_batch(batch_size=9)
        assert len(bf) == 9
        assert np.all(np.isfinite(w))
        assert np.all(w > 0.0)

        # batch_size <= 0 must return empty 5-tuple cleanly
        empty = buf.get_priority_training_batch(batch_size=0)
        assert len(empty) == 5 and len(empty[0]) == 0

    def test_calibrate_quality_thresholds_bounds_and_flush_preserves_manifest_quality(
        self,
        tmp_path: Path,
    ):
        """calibrate_quality_thresholds must not IndexError on ratio=1.0; flush_to_jsonl preserves manifest_quality."""
        buf = HotDataBuffer(max_size=200, enable_events=False)
        for i in range(100):
            buf.add_game(_make_hot_game(f"g-{i}", num_moves=1, manifest_quality=i / 100.0))

        cal = buf.calibrate_quality_thresholds(target_high_ratio=1.2, target_low_ratio=1.0)
        assert cal["calibrated"] is True
        assert math.isfinite(cal["high_threshold"])
        assert math.isfinite(cal["low_threshold"])

        out_path = tmp_path / "quality_flush.jsonl"
        buf.flush_to_jsonl(out_path)
        first_record = json.loads(out_path.read_text(encoding="utf-8").splitlines()[0])
        assert "manifest_quality" in first_record
