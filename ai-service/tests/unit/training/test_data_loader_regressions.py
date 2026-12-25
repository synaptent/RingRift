"""Regression & performance tests for app/training/data_loader.py."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from app.training.data_loader import (
    FileHandle,
    StreamingDataLoader,
    WeightedStreamingDataLoader,
)


def _write_npz(
    path,
    n_samples: int = 20,
    with_mp: bool = False,
    with_victory_types: bool = False,
    empty_all_policies: bool = False,
):
    rng = np.random.default_rng(42)
    features = rng.standard_normal((n_samples, 4, 8, 8)).astype(np.float32)
    globals_ = rng.standard_normal((n_samples, 20)).astype(np.float32)
    values = rng.uniform(-1.0, 1.0, size=(n_samples,)).astype(np.float32)
    if empty_all_policies:
        pol_idx = np.empty(n_samples, dtype=object)
        pol_val = np.empty(n_samples, dtype=object)
        for i in range(n_samples):
            pol_idx[i] = np.array([], dtype=np.int32)
            pol_val[i] = np.array([], dtype=np.float32)
    else:
        pol_idx = np.empty(n_samples, dtype=object)
        pol_val = np.empty(n_samples, dtype=object)
        for i in range(n_samples):
            pol_idx[i] = np.array([i % 10, (i + 1) % 10], dtype=np.int32)
            pol_val[i] = np.array([0.7, 0.3], dtype=np.float32)

    payload = {
        "features": features,
        "globals": globals_,
        "values": values,
        "policy_indices": pol_idx,
        "policy_values": pol_val,
    }
    if with_mp:
        payload["values_mp"] = rng.uniform(-1.0, 1.0, size=(n_samples, 4)).astype(np.float32)
        payload["num_players"] = np.full((n_samples,), 2, dtype=np.int32)
    if with_victory_types:
        payload["victory_types"] = np.array(
            ["elimination" if i % 3 else "territory" for i in range(n_samples)]
        )
    np.savez_compressed(path, **payload)
    return payload


class TestDataLoaderRegressions:
    def test_file_handle_close_closes_npz_zip_descriptor(self, tmp_path):
        """FileHandle.close() must close NpzFile zip handles, not only HDF5 handles."""
        npz_path = tmp_path / "sample.npz"
        _write_npz(npz_path, n_samples=8)

        handle = FileHandle(str(npz_path))
        npz_obj = handle._data
        assert npz_obj is not None
        assert getattr(npz_obj, "fid", None) is not None or getattr(npz_obj, "zip", None) is not None

        handle.close()
        assert handle._data is None
        assert getattr(npz_obj, "zip", None) is None

    def test_file_handle_open_error_closes_underlying_archive(self, tmp_path):
        """If _open() fails validation (missing 'values'), the opened NpzFile must be closed."""
        bad_path = tmp_path / "bad.npz"
        np.savez_compressed(bad_path, features=np.zeros((2, 4, 8, 8), dtype=np.float32))
        with pytest.raises((KeyError, ValueError)):
            FileHandle(str(bad_path))

    def test_streaming_dataloader_len_matches_actual_yielded_batches_for_every_rank(self, tmp_path):
        """__len__() must match exact shard_size for non-zero ranks, not rank-0 ceil."""
        npz_path = tmp_path / "shard.npz"
        _write_npz(npz_path, n_samples=5)

        # total=5, world_size=2, batch_size=2:
        # rank 0 gets 3 samples -> 2 batches; rank 1 gets 2 samples -> 1 batch!
        for rank in (0, 1):
            with StreamingDataLoader(
                str(npz_path),
                batch_size=2,
                shuffle=False,
                drop_last=False,
                policy_size=64,
                rank=rank,
                world_size=2,
            ) as loader:
                yielded = list(loader)
                assert len(loader) == len(yielded)

    def test_victory_type_weights_on_zero_valid_samples_has_no_nan_or_divzero(self, tmp_path):
        """When all samples are filtered out, get_victory_type_weights must return empty float32 cleanly."""
        npz_path = tmp_path / "empty_valid.npz"
        _write_npz(npz_path, n_samples=4, with_victory_types=True, empty_all_policies=True)

        with FileHandle(str(npz_path), filter_empty_policies=True) as handle:
            assert handle.num_samples == 0
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                weights = handle.get_victory_type_weights()
            assert weights is not None
            assert weights.shape == (0,)
            assert not any("invalid value" in str(w.message) for w in caught)

    def test_get_batch_reads_each_npz_array_once_per_batch_not_per_sample(self, tmp_path):
        """FileHandle.get_batch / get_batch_with_mp must not re-decompress NPZ arrays B times."""
        npz_path = tmp_path / "batch_perf.npz"
        payload = _write_npz(npz_path, n_samples=32, with_mp=True)

        with FileHandle(str(npz_path)) as handle:
            original_data = handle._data
            access_counts: dict[str, int] = {}

            class _CountingNpz:
                def __getitem__(self, key):
                    access_counts[key] = access_counts.get(key, 0) + 1
                    return original_data[key]

                def __contains__(self, key):
                    return key in original_data

                def close(self):
                    original_data.close()

            handle._data = _CountingNpz()
            indices = np.array([5, 1, 9, 1, 12, 0, 31, 15], dtype=np.int64)
            feats, globs, vals, pidx, pval, vmp, npl = handle.get_batch_with_mp(indices)

            # Bit-exact parity with source arrays (including duplicate index 1)
            assert np.array_equal(feats, payload["features"][indices])
            assert np.array_equal(globs, payload["globals"][indices])
            assert np.array_equal(vals, payload["values"][indices])
            assert np.array_equal(vmp, payload["values_mp"][indices])
            assert np.array_equal(npl, payload["num_players"][indices])
            assert len(pidx) == len(indices) and len(pval) == len(indices)

            # Each key must be accessed ONCE per batch, not len(indices) = 8 times!
            for key, count in access_counts.items():
                assert count == 1, f"NPZ key {key!r} decompressed {count} times for 1 batch"

    def test_streaming_dataloader_validates_batch_size_rank_and_world_size(self, tmp_path):
        npz_path = tmp_path / "valid.npz"
        _write_npz(npz_path, n_samples=4)

        with pytest.raises(ValueError, match="batch_size"):
            StreamingDataLoader(str(npz_path), batch_size=0)
        with pytest.raises(ValueError, match="world_size"):
            StreamingDataLoader(str(npz_path), batch_size=2, world_size=0)
        with pytest.raises(ValueError, match="rank"):
            StreamingDataLoader(str(npz_path), batch_size=2, rank=2, world_size=2)

    def test_get_batch_handles_empty_indices_cleanly(self, tmp_path):
        """Empty index arrays must return empty arrays with preserved shapes rather than crashing."""
        npz_path = tmp_path / "empty_batch.npz"
        _write_npz(npz_path, n_samples=8, with_mp=True)

        with FileHandle(str(npz_path)) as handle:
            feats, globs, vals, pidx, pval, vmp, npl = handle.get_batch_with_mp(
                np.array([], dtype=np.int64)
            )
            assert feats.shape == (0, 4, 8, 8)
            assert globs.shape == (0, 20)
            assert vals.shape == (0,)
            assert pidx == [] and pval == []
            assert vmp is not None and vmp.shape == (0, 4)
            assert npl is not None and npl.shape == (0,)

    def test_weighted_loader_preserves_file_weights_with_sample_weighting(self, tmp_path):
        """file_weights must not be overwritten when combined with victory_type/quality sampling."""
        p1 = tmp_path / "file1.npz"
        p2 = tmp_path / "file2.npz"
        _write_npz(p1, n_samples=6, with_victory_types=True)
        _write_npz(p2, n_samples=6, with_victory_types=True)

        with WeightedStreamingDataLoader(
            data_paths=[str(p1), str(p2)],
            batch_size=4,
            sampling_weights="victory_type",
            file_weights=[3.0, 1.0],
            policy_size=64,
        ) as loader:
            weights = loader._compute_sample_weights()
            assert len(weights) == 12
            # Both files have identical victory_type distributions, so file1 samples must
            # have exactly 3x the mean weight of file2 samples.
            assert np.isclose(weights[:6].mean() / weights[6:].mean(), 3.0, rtol=1e-5)

    def test_weighted_loader_preserves_file_weights_when_phase_metadata_missing(self, tmp_path):
        """When phase metadata is missing under late_game weighting, file_weights must still hold."""
        p1 = tmp_path / "f1.npz"
        p2 = tmp_path / "f2.npz"
        _write_npz(p1, n_samples=4)
        _write_npz(p2, n_samples=4)

        with WeightedStreamingDataLoader(
            data_paths=[str(p1), str(p2)],
            batch_size=4,
            sampling_weights="late_game",
            file_weights=[4.0, 1.0],
            policy_size=64,
        ) as loader:
            weights = loader._compute_sample_weights()
            assert np.isclose(weights[:4].mean() / weights[4:].mean(), 4.0, rtol=1e-5)

    def test_get_victory_type_weights_reads_npz_key_once(self, tmp_path):
        """get_victory_type_weights must read victory_types once, not once per sample."""
        npz_path = tmp_path / "vt_once.npz"
        _write_npz(npz_path, n_samples=12, with_victory_types=True)

        with FileHandle(str(npz_path)) as handle:
            original_data = handle._data
            calls = 0

            class _CountingVt:
                def __getitem__(self, key):
                    nonlocal calls
                    if key == "victory_types":
                        calls += 1
                    return original_data[key]

                def __contains__(self, key):
                    return key in original_data

                def close(self):
                    original_data.close()

            handle._data = _CountingVt()
            w = handle.get_victory_type_weights()
            assert w is not None and len(w) == 12
            assert calls == 1
