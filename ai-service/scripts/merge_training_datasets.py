#!/usr/bin/env python
"""Merge multiple NPZ training datasets preserving all data including policy.

This script properly handles object arrays (ragged policy data) that require
special treatment during concatenation.

Usage:
    python scripts/merge_training_datasets.py \
        --inputs data/training/hex8_2p_v3_policy.npz \
                 data/training/hex8_2p_v3_gpu.npz \
                 data/training/hex8_2p_v3_fresh.npz \
        --output data/training/hex8_2p_v3_merged_full.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ai.feature_versions import refuse_mixed_files
from app.training.checked_games import MARKS, JoinedGames
from app.training.data_quality import embed_checksums_in_save_kwargs, take_checksums
from app.utils.file_utils import atomic_write

_PER_SAMPLE_KEYS = frozenset({
    "features",
    "globals",
    "values",
    "policy_indices",
    "policy_values",
    "heuristics",
    "sample_weights",
    "quality_scores",
    "quality_score",
    "game_ids",
    "values_mp",
    "move_numbers",
    "player_numbers",
    "total_game_moves",
    "phases",
    "move_types",
    "engine_modes",
    "victory_types",
    "opponent_elo",
    "generator_elo",
    "opponent_types",
    "timestamps",
})

_COMPATIBILITY_METADATA_KEYS = frozenset({
    "board_type",
    "board_size",
    "spatial_size",
    "history_length",
    "feature_version",
    "policy_encoding",
    "policy_size",
    "encoder_type",
    "encoder_version",
    "in_channels",
    "base_channels",
    "data_schema_version",
    "num_heuristic_features",
    "heuristic_mode",
})


def _metadata_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape == () and b.shape == ():
        va, vb = a.item(), b.item()
        if isinstance(va, bytes):
            va = va.decode("utf-8", errors="replace")
        if isinstance(vb, bytes):
            vb = vb.decode("utf-8", errors="replace")
        return bool(va == vb)
    return a.shape == b.shape and bool(np.array_equal(a, b))


def merge_datasets(input_paths: list[Path], output_path: Path, verbose: bool = True) -> int:
    """Merge multiple NPZ datasets preserving all arrays including object arrays.

    Returns number of samples in merged dataset.
    """
    if not input_paths:
        raise ValueError("No input datasets provided")

    refuse_mixed_files(input_paths)
    if verbose:
        print(f"Merging {len(input_paths)} datasets...")

    loaded_files: list[tuple[Path, dict[str, np.ndarray], int, np.ndarray]] = []
    has_checksums = False
    total_samples = 0
    joined = JoinedGames()

    for path in input_paths:
        if verbose:
            print(f"\nLoading {path.name}...")

        with np.load(path, allow_pickle=True) as loaded:
            data = {key: loaded[key] for key in loaded.files}
        has_checksums |= take_checksums(data, path)
        if "features" not in data or data["features"].ndim < 1:
            raise ValueError(f"{path.name}: missing 1D+ 'features' array")
        n_samples = len(data["features"])
        use = joined.add(path.name, data, n_samples)
        total_samples += int(use.sum())
        loaded_files.append((path, data, n_samples, use))

        if verbose:
            print(f"  {n_samples} samples, keys: {list(data.keys())}")

    all_keys: list[str] = []
    seen_keys: set[str] = set()
    for _, data, _, _ in loaded_files:
        for key in data:
            if key not in MARKS and key not in seen_keys:
                seen_keys.add(key)
                all_keys.append(key)

    per_sample_keys: list[str] = []
    metadata_keys: list[str] = []
    for key in all_keys:
        present = [(path, data[key], n_samples) for path, data, n_samples, _ in loaded_files if key in data]
        if key in _PER_SAMPLE_KEYS:
            per_sample_keys.append(key)
        elif key == "num_players":
            if any(arr.ndim > 0 for _, arr, _ in present):
                per_sample_keys.append(key)
            else:
                metadata_keys.append(key)
        elif key in _COMPATIBILITY_METADATA_KEYS:
            metadata_keys.append(key)
        elif all(arr.ndim > 0 and len(arr) == n_samples for _, arr, n_samples in present):
            per_sample_keys.append(key)
        else:
            metadata_keys.append(key)

    for key in per_sample_keys:
        expected_tail_shape: tuple[int, ...] | None = None
        for path, data, n_samples, _ in loaded_files:
            if key not in data:
                raise ValueError(f"Incomplete per-sample column: {key} (missing from {path.name})")
            arr = data[key]
            if arr.ndim < 1 or len(arr) != n_samples:
                raise ValueError(
                    f"Misaligned per-sample column: {key} in {path.name} "
                    f"(expected {n_samples} rows, got shape {arr.shape})"
                )
            if arr.dtype != object:
                if expected_tail_shape is None:
                    expected_tail_shape = arr.shape[1:]
                elif arr.shape[1:] != expected_tail_shape:
                    raise ValueError(
                        f"Shape mismatch for column {key} in {path.name}: "
                        f"expected trailing shape {expected_tail_shape}, got {arr.shape[1:]}"
                    )

    for key in metadata_keys:
        if key not in _COMPATIBILITY_METADATA_KEYS and key != "num_players":
            continue
        first_path: Path | None = None
        first_arr: np.ndarray | None = None
        for path, data, _, _ in loaded_files:
            if key not in data:
                continue
            arr = data[key]
            if first_arr is None:
                first_path = path
                first_arr = arr
            elif not _metadata_equal(first_arr, arr):
                raise ValueError(
                    f"Incompatible metadata '{key}': {first_path.name} has {first_arr!r}, "
                    f"{path.name} has {arr!r}"
                )

    if total_samples == 0:
        if verbose:
            print("\nNo samples to merge; output file not written.")
        return 0

    if verbose:
        print("\nMerging arrays...")
        print(f"  Metadata keys (kept from first file): {set(metadata_keys)}")

    merged: dict[str, np.ndarray] = {}
    for key in metadata_keys:
        for _, data, _, _ in loaded_files:
            if key in data:
                merged[key] = data[key]
                break

    for key in per_sample_keys:
        parts = [data[key][use] for _, data, _, use in loaded_files]
        merged[key] = np.concatenate(parts, axis=0)
        if len(merged[key]) != total_samples:
            raise ValueError(
                f"Merged column '{key}' has {len(merged[key])} rows, expected {total_samples}"
            )
        if verbose:
            if merged[key].dtype == object:
                print(f"  {key}: object array, shape {merged[key].shape}")
            else:
                print(f"  {key}: shape {merged[key].shape}")

    for name in MARKS:  # So far those of the first file that has any
        merged.pop(name, None)
    merged.update(joined.marks())

    # Verify sample counts match
    n_merged = len(merged["features"])
    if n_merged != total_samples:
        raise ValueError(f"Sample count mismatch: {n_merged} vs {total_samples}")

    # Save merged dataset
    if verbose:
        print(f"\nSaving to {output_path}...")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if has_checksums:
        merged = embed_checksums_in_save_kwargs(merged)
    with atomic_write(output_path, mode="wb") as handle:
        np.savez_compressed(handle, **merged)

    file_size = output_path.stat().st_size / (1024 * 1024)
    if verbose:
        print(f"  File size: {file_size:.2f} MB")
        print(f"\n✓ Merged {total_samples} samples from {len(input_paths)} datasets")

    return n_merged


def main():
    parser = argparse.ArgumentParser(description="Merge NPZ training datasets")
    parser.add_argument(
        "--inputs", "-i",
        nargs="+",
        required=True,
        help="Input NPZ files to merge"
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output merged NPZ file"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress verbose output"
    )

    args = parser.parse_args()

    input_paths = [Path(p) for p in args.inputs]
    output_path = Path(args.output)

    # Validate inputs exist
    for path in input_paths:
        if not path.exists():
            print(f"ERROR: Input file not found: {path}")
            return 1

    n_samples = merge_datasets(input_paths, output_path, verbose=not args.quiet)

    return 0 if n_samples > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
