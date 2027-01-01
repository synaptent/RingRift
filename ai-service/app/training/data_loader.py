"""
Streaming DataLoader for RingRift Training Infrastructure

This module provides disk-backed streaming data loading that doesn't load
the entire dataset into RAM, enabling scalable neural network training
beyond the previous 50K sample cap.

Key Features:
- Memory-mapped file reading for .npz files
- Optional HDF5 support for larger datasets
- Batch loading with configurable batch size
- Index shuffling per epoch (shuffles indices, not data)
- Multi-file support for distributed data
- Lazy sample counting without loading full data
- Background prefetching for improved GPU utilization (~10-20% speedup)
"""
from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from torch.utils.data import IterableDataset

from app.ai.feature_versions import refuse_if_version_gets_lost, refuse_mixed_files
from app.training.training_exclusions import TrainingExclusion, check_training_input
from app.utils.file_utils import atomic_write
from app.utils.numpy_utils import safe_load_npz
from app.utils.resource_guard import LIMITS, check_memory, get_memory_usage

logger = logging.getLogger(__name__)


def _load_h5py() -> Any:
    """Only HDF5 files need h5py; the AI service imports this module without any."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("h5py is required for HDF5 files. Install with: pip install h5py") from exc
    return h5py


class FileHandle:
    """
    Wrapper for memory-mapped data file access.

    Supports .npz (numpy compressed) and .hdf5 formats with lazy loading
    and memory-efficient access patterns.

    Automatically detects v2 datasets with multi-player value vectors
    (values_mp, num_players) and exposes them alongside scalar values.
    """

    def __init__(self, path: str, filter_empty_policies: bool = True):
        """
        Initialize a file handle for the given data file.

        Args:
            path: Path to data file (.npz or .hdf5)
            filter_empty_policies: If True, filters out samples with empty
                policy arrays (terminal states) to prevent NaN losses
        """
        self.path = path
        self.filter_empty_policies = filter_empty_policies
        self._data: Any = None
        self._format: str | None = None
        self._total_samples = 0
        self._valid_indices: np.ndarray = np.array([], dtype=np.int64)
        self._has_multi_player_values: bool = False
        self._max_players: int = 4  # Default

        self._open()

    def _open(self) -> None:
        """Open file and determine format."""
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Data file not found: {self.path}")

        check_training_input(self.path)
        ext = os.path.splitext(self.path)[1].lower()

        try:
            if ext in ('.npz', '.npy'):
                self._format = 'npz'
                # Use mmap_mode='r' for memory-efficient access.
                # Note: For NPZ archives, arrays are still loaded lazily; mmap_mode
                # mainly applies to NPY.
                self._data = safe_load_npz(
                    self.path,
                    mmap_mode='r',
                )

                if 'features' not in self._data:
                    raise ValueError(
                        f"Invalid data format in {self.path}: "
                        "missing 'features' key"
                    )

                self._total_samples = len(self._data['values'])

                # Build valid indices (filtering empty policies if requested).
                # Some legacy datasets store sparse policies as object arrays, which
                # require allow_pickle=True at access time. safe_load_npz can only
                # fall back when np.load raises immediately, but NpzFile is lazy and
                # may not raise until the object array is accessed.
                if self.filter_empty_policies and 'policy_indices' in self._data:
                    try:
                        policy_indices_arr = self._data['policy_indices']
                    except ValueError as e:
                        msg = str(e)
                        if "allow_pickle=False" in msg or "pickle" in msg.lower():
                            logger.warning(
                                "[StreamingDataLoader] Reloading NPZ with allow_pickle=True "
                                "to access object policy arrays: %s",
                                self.path,
                            )
                            try:
                                self._data.close()
                            except (OSError, ValueError) as close_err:
                                # Cleanup failure is acceptable during reload
                                logger.debug(f"[StreamingDataLoader] Close during reload: {close_err}")
                            self._data = np.load(self.path, mmap_mode=None, allow_pickle=True)
                            policy_indices_arr = self._data['policy_indices']
                        else:
                            raise

                    self._valid_indices = np.array([
                        i for i in range(self._total_samples)
                        if len(policy_indices_arr[i]) > 0
                    ], dtype=np.int64)

                    filtered = self._total_samples - len(self._valid_indices)
                    if filtered > 0:
                        logger.debug(
                            f"Filtered {filtered} terminal states from "
                            f"{self.path}"
                        )
                else:
                    self._valid_indices = np.arange(
                        self._total_samples, dtype=np.int64
                    )

            elif ext in ('.h5', '.hdf5'):
                h5py = _load_h5py()
                self._format = 'hdf5'
                self._data = h5py.File(self.path, 'r')

                if 'features' not in self._data:
                    raise ValueError(
                        f"Invalid data format in {self.path}: "
                        "missing 'features' key"
                    )

                self._total_samples = len(self._data['values'])

                # For HDF5, we need different handling of sparse policies
                # They might be stored differently - handle gracefully
                if self.filter_empty_policies and 'policy_indices' in self._data:
                    # HDF5 may store sparse policies as variable-length arrays
                    # or as separate datasets. Check and handle appropriately.
                    try:
                        policy_indices_ds = self._data['policy_indices']
                        self._valid_indices = np.array([
                            i for i in range(self._total_samples)
                            if len(policy_indices_ds[i]) > 0
                        ], dtype=np.int64)
                        filtered_count = self._total_samples - len(self._valid_indices)
                        if filtered_count > 0:
                            logger.info(f"HDF5 policy filtering: {filtered_count} empty policies filtered from {self.path}")
                    except (KeyError, TypeError, IndexError) as e:
                        # If we can't filter, use all indices but log the issue
                        logger.warning(
                            f"HDF5 policy filtering failed for {self.path}: {e}. "
                            f"Using all {self._total_samples} samples (may include empty policies)"
                        )
                        self._valid_indices = np.arange(
                            self._total_samples, dtype=np.int64
                        )
                else:
                    self._valid_indices = np.arange(
                        self._total_samples, dtype=np.int64
                    )
            else:
                raise ValueError(f"Unsupported file format: {ext}")

            # Detect v2 multi-player value vectors
            if 'values_mp' in self._data and 'num_players' in self._data:
                self._has_multi_player_values = True
                # Infer max_players from shape of values_mp
                values_mp_shape = self._data['values_mp'].shape
                if len(values_mp_shape) == 2:
                    self._max_players = values_mp_shape[1]
                logger.debug(
                    f"Detected v2 multi-player format (max_players={self._max_players})"
                )

            # Detect if policy data is available (value-only datasets won't have it)
            self._has_policy = 'policy_indices' in self._data and 'policy_values' in self._data
            if not self._has_policy:
                logger.info(
                    f"No policy data in {self.path} - value-only training mode"
                )
        except Exception:
            self.close()
            raise

        logger.debug(
            f"Opened {self.path}: {len(self._valid_indices)} valid samples "
            f"out of {self._total_samples} total"
        )

    @property
    def num_samples(self) -> int:
        """Number of valid samples in this file."""
        return len(self._valid_indices)

    def _read_game_ids(self) -> np.ndarray | None:
        """Per-row game ids of this file (all rows), or None if not stored."""
        if self._format == 'npz':
            from app.training.game_split import load_game_ids
            return load_game_ids(self.path)
        if self._data is not None and 'game_ids' in self._data:
            return np.asarray(self._data['game_ids'][()]).astype(str)
        return None

    def apply_game_holdout(self, side: str, val_fraction: float, seed: int = 0) -> bool:
        """Keep only the train or val side of a split that never divides a game.

        Dec 2026 (value-head survey F): streaming validation used to read the
        same rows as training, so value memorisation was invisible. Rows are
        assigned by a hash of their game id; files without game ids fall back
        to a contiguous tail split (exported games are stored contiguously).

        Returns True if the split used game ids.
        """
        if side not in ('train', 'val'):
            raise ValueError(f"side must be 'train' or 'val', got {side!r}")
        from app.training.game_split import holdout_mask_by_game
        rows = self._valid_indices
        gids = self._read_game_ids()
        if gids is not None and len(gids) == self._total_samples:
            is_val = holdout_mask_by_game(gids[rows], val_fraction, seed)
            by_game = True
        else:
            logger.warning(
                "[StreamingDataLoader] %s has no game_ids; holding out the last %.0f%% "
                "of rows as validation instead (games are stored contiguously)",
                self.path, val_fraction * 100,
            )
            cut = round(len(rows) * (1.0 - val_fraction))
            is_val = np.arange(len(rows)) >= cut
            by_game = False
        self._valid_indices = rows[is_val] if side == 'val' else rows[~is_val]
        self._game_ids_for_valid = gids[self._valid_indices] if by_game else None
        return by_game

    def compute_value_weights(self) -> None:
        """Per-sample value-loss weights (equal total weight per game, mean 1)."""
        from app.training.game_split import per_game_value_weights
        gids = getattr(self, '_game_ids_for_valid', None)
        if gids is None:
            all_ids = self._read_game_ids()
            if all_ids is not None and len(all_ids) == self._total_samples:
                gids = all_ids[self._valid_indices]
        if gids is None:
            self._value_weights = np.ones(len(self._valid_indices), dtype=np.float32)
        else:
            self._value_weights = per_game_value_weights(gids)

    def value_weights_for(self, local_indices: np.ndarray) -> np.ndarray:
        """Value-loss weights for local (valid-index) positions; ones if not computed."""
        vw = getattr(self, '_value_weights', None)
        if vw is None:
            return np.ones(len(local_indices), dtype=np.float32)
        return vw[np.asarray(local_indices, dtype=np.int64)]

    @property
    def has_multi_player_values(self) -> bool:
        """Whether this file contains v2 multi-player value vectors."""
        return self._has_multi_player_values

    @property
    def max_players(self) -> int:
        """Maximum players in multi-player value vectors (default: 4)."""
        return self._max_players

    @property
    def has_policy(self) -> bool:
        """Whether this file contains policy data (policy_indices/policy_values)."""
        return self._has_policy

    def get_victory_type_weights(self) -> np.ndarray | None:
        """
        Compute sample weights for victory-type-balanced sampling.

        Returns weights inversely proportional to victory type frequency,
        so that underrepresented victory types are sampled more often.

        Returns:
            Array of sample weights, or None if victory_types not available
        """
        if self._data is None or 'victory_types' not in self._data:
            return None

        if len(self._valid_indices) == 0:
            return np.array([], dtype=np.float32)

        # Read victory_types once per call rather than re-decompressing per sample
        if self._format == 'npz':
            victory_types = np.asarray(self._data['victory_types'])[self._valid_indices]
        else:
            vt_ds = self._data['victory_types']
            victory_types = np.array([vt_ds[int(idx)] for idx in self._valid_indices])

        # Count victory types
        unique, counts = np.unique(victory_types, return_counts=True)
        type_counts = dict(zip(unique, counts, strict=False))

        # Compute inverse frequency weights (normalized to sum to len)
        weights = np.zeros(len(self._valid_indices), dtype=np.float32)
        for i, vt in enumerate(victory_types):
            weights[i] = 1.0 / type_counts[vt]

        # Normalize so weights sum to number of samples
        weight_sum = float(weights.sum())
        if weight_sum > 0.0:
            weights = weights * len(weights) / weight_sum

        logger.info(
            f"Victory type distribution in {self.path}: "
            f"{dict(zip(unique, counts, strict=False))}"
        )

        return weights

    def get_sample(self, idx: int) -> tuple[
        np.ndarray, np.ndarray, float, np.ndarray, np.ndarray
    ]:
        """
        Get a single sample by index.

        Args:
            idx: Index into valid_indices array

        Returns:
            Tuple of (features, globals, value, policy_indices, policy_values)
        """
        if self._data is None:
            raise RuntimeError("File handle is closed")

        # Map to actual data index through valid_indices
        actual_idx = int(self._valid_indices[idx])

        if self._format == 'npz':
            # Memory-mapped access - copies the specific slice
            features = np.array(self._data['features'][actual_idx])
            globals_vec = np.array(self._data['globals'][actual_idx])
            value = float(self._data['values'][actual_idx])
            # Handle missing policy data (value-only training)
            if self._has_policy:
                policy_indices = np.asarray(
                    self._data['policy_indices'][actual_idx]
                )
                policy_values = np.asarray(
                    self._data['policy_values'][actual_idx]
                )
            else:
                policy_indices = np.array([], dtype=np.int32)
                policy_values = np.array([], dtype=np.float32)
        else:
            # HDF5 access
            features = np.array(self._data['features'][actual_idx])
            globals_vec = np.array(self._data['globals'][actual_idx])
            value = float(self._data['values'][actual_idx])
            # Handle missing policy data (value-only training)
            if self._has_policy:
                policy_indices = np.asarray(
                    self._data['policy_indices'][actual_idx]
                )
                policy_values = np.asarray(
                    self._data['policy_values'][actual_idx]
                )
            else:
                policy_indices = np.array([], dtype=np.int32)
                policy_values = np.array([], dtype=np.float32)

        return features, globals_vec, value, policy_indices, policy_values

    def get_batch(
        self, indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list, list]:
        """
        Get a batch of samples by indices.

        Args:
            indices: Array of indices into valid_indices

        Returns:
            Tuple of (features_batch, globals_batch, values_batch,
                     policy_indices_list, policy_values_list)
        """
        if self._data is None:
            raise RuntimeError("File handle is closed")

        # Map to actual data indices
        actual_indices = self._valid_indices[indices]

        if len(actual_indices) == 0:
            features_ds = self._data['features']
            globals_ds = self._data['globals']
            return (
                np.empty((0, *features_ds.shape[1:]), dtype=features_ds.dtype),
                np.empty((0, *globals_ds.shape[1:]), dtype=globals_ds.dtype),
                np.empty((0,), dtype=np.float32),
                [],
                [],
            )

        if self._format == 'npz':
            # Read each NPZ entry ONCE per batch instead of re-decompressing
            # the zip member B times inside a per-sample loop.
            features_batch = np.array(self._data['features'][actual_indices])
            globals_batch = np.array(self._data['globals'][actual_indices])
            values_batch = np.asarray(
                self._data['values'][actual_indices], dtype=np.float32
            )

            # Handle missing policy data (value-only training)
            if self._has_policy:
                pol_indices_arr = self._data['policy_indices']
                pol_values_arr = self._data['policy_values']
                policy_indices_list = [
                    np.asarray(pol_indices_arr[int(i)]) for i in actual_indices
                ]
                policy_values_list = [
                    np.asarray(pol_values_arr[int(i)]) for i in actual_indices
                ]
            else:
                policy_indices_list = [
                    np.array([], dtype=np.int32) for _ in actual_indices
                ]
                policy_values_list = [
                    np.array([], dtype=np.float32) for _ in actual_indices
                ]

        else:
            # HDF5 fancy indexing requires strictly increasing unique indices
            unique_sorted, inverse = np.unique(
                actual_indices, return_inverse=True
            )
            unique_list = unique_sorted.tolist()

            features_batch = np.array(
                self._data['features'][unique_list]
            )[inverse]
            globals_batch = np.array(
                self._data['globals'][unique_list]
            )[inverse]
            values_batch = np.array(
                self._data['values'][unique_list],
                dtype=np.float32
            )[inverse]

            # Handle missing policy data (value-only training)
            if self._has_policy:
                pol_indices_ds = self._data['policy_indices']
                pol_values_ds = self._data['policy_values']
                policy_indices_list = [
                    np.asarray(pol_indices_ds[int(i)])
                    for i in actual_indices
                ]
                policy_values_list = [
                    np.asarray(pol_values_ds[int(i)])
                    for i in actual_indices
                ]
            else:
                policy_indices_list = [np.array([], dtype=np.int32) for _ in actual_indices]
                policy_values_list = [np.array([], dtype=np.float32) for _ in actual_indices]

        return (
            features_batch,
            globals_batch,
            values_batch,
            policy_indices_list,
            policy_values_list,
        )

    def get_sample_with_mp(
        self, idx: int
    ) -> tuple[
        np.ndarray, np.ndarray, float, np.ndarray, np.ndarray,
        np.ndarray | None, int | None
    ]:
        """
        Get a single sample by index, including multi-player values if available.

        Args:
            idx: Index into valid_indices array

        Returns:
            Tuple of (features, globals, value, policy_indices, policy_values,
                     values_mp, num_players)
            - values_mp: Shape (max_players,) vector or None
            - num_players: Actual player count for this sample or None
        """
        base = self.get_sample(idx)
        features, globals_vec, value, policy_indices, policy_values = base

        values_mp: np.ndarray | None = None
        num_players: int | None = None

        if self._has_multi_player_values:
            actual_idx = int(self._valid_indices[idx])
            values_mp = np.array(self._data['values_mp'][actual_idx])
            num_players = int(self._data['num_players'][actual_idx])

        return (
            features, globals_vec, value, policy_indices, policy_values,
            values_mp, num_players
        )

    def get_batch_with_mp(
        self, indices: np.ndarray
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, list, list,
        np.ndarray | None, np.ndarray | None
    ]:
        """
        Get a batch of samples including multi-player values if available.

        Args:
            indices: Array of indices into valid_indices

        Returns:
            Tuple of (features_batch, globals_batch, values_batch,
                     policy_indices_list, policy_values_list,
                     values_mp_batch, num_players_batch)
            - values_mp_batch: Shape (batch, max_players) or None
            - num_players_batch: Shape (batch,) int array or None
        """
        base = self.get_batch(indices)
        (features_batch, globals_batch, values_batch,
         policy_indices_list, policy_values_list) = base

        values_mp_batch: np.ndarray | None = None
        num_players_batch: np.ndarray | None = None

        if self._has_multi_player_values:
            actual_indices = self._valid_indices[indices]

            if len(actual_indices) == 0:
                values_mp_ds = self._data['values_mp']
                values_mp_batch = np.empty(
                    (0, *values_mp_ds.shape[1:]), dtype=values_mp_ds.dtype
                )
                num_players_batch = np.empty((0,), dtype=np.int32)
            elif self._format == 'npz':
                values_mp_batch = np.array(
                    self._data['values_mp'][actual_indices]
                )
                num_players_batch = np.asarray(
                    self._data['num_players'][actual_indices], dtype=np.int32
                )
            else:
                # HDF5 fancy indexing requires strictly increasing unique indices
                unique_sorted, inverse = np.unique(
                    actual_indices, return_inverse=True
                )
                unique_list = unique_sorted.tolist()
                values_mp_batch = np.array(
                    self._data['values_mp'][unique_list]
                )[inverse]
                num_players_batch = np.array(
                    self._data['num_players'][unique_list],
                    dtype=np.int32
                )[inverse]

        return (
            features_batch, globals_batch, values_batch,
            policy_indices_list, policy_values_list,
            values_mp_batch, num_players_batch
        )

    def close(self) -> None:
        """Close file handle and release resources."""
        if self._data is not None:
            if hasattr(self._data, 'close'):
                self._data.close()
            self._data = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> FileHandle:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - ensures cleanup."""
        self.close()


class StreamingDataLoader:
    """
    Streaming DataLoader for large-scale training data.

    Implements disk-backed streaming that doesn't load entire dataset into RAM.
    Supports multiple data files, batch loading, and index shuffling per epoch.

    Supported formats:
        - .npz (NumPy compressed archives) - memory-mapped for efficiency
        - .h5/.hdf5 (HDF5 files) - native fancy indexing for 15-25% faster
          batch loading. Use scripts/convert_npz_to_hdf5.py to convert existing
          NPZ datasets to HDF5 format.

    Example usage:
        >>> loader = StreamingDataLoader(
        ...     data_paths=['data1.npz', 'data2.h5'],  # Can mix formats
        ...     batch_size=32,
        ...     shuffle=True
        ... )
        >>> for states_batch, labels_batch in loader:
        ...     # states_batch is (features, globals)
        ...     # labels_batch is (values, policies)
        ...     train_step(states_batch, labels_batch)
    """

    def __init__(
        self,
        data_paths: str | list[str],
        batch_size: int = 32,
        shuffle: bool = True,
        filter_empty_policies: bool = True,
        seed: int | None = None,
        drop_last: bool = False,
        policy_size: int = 55000,
        rank: int = 0,
        world_size: int = 1,
        holdout: str | None = None,
        val_fraction: float = 0.2,
        split_seed: int = 0,
        return_value_weights: bool = False,
    ):
        """
        Initialize the streaming data loader.

        Args:
            data_paths: Path(s) to data files (.npz or .hdf5)
            batch_size: Number of samples per batch
            shuffle: Whether to shuffle at the start of each epoch
            filter_empty_policies: Filter terminal states with empty policies
            seed: Random seed for reproducible shuffling
            drop_last: Whether to drop the last incomplete batch
            policy_size: Size of dense policy vector (default 55000)
            rank: Process rank for distributed training (0-indexed)
            world_size: Total number of processes for distributed training
            holdout: None (all rows), 'train' or 'val': keep one side of a
                split that holds out whole games (see FileHandle.apply_game_holdout)
            val_fraction: Fraction of games held out when holdout is set
            split_seed: Seed of the game split (must match between train/val loaders)
            return_value_weights: Append per-sample value-loss weights (equal
                total weight per game) as the last element of every batch
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size}")
        if rank < 0 or rank >= world_size:
            raise ValueError(
                f"rank must be in [0, {world_size}), got {rank}"
            )

        if isinstance(data_paths, str):
            data_paths = [data_paths]
        self.holdout = holdout
        self.val_fraction = val_fraction
        self.split_seed = split_seed
        self.return_value_weights = return_value_weights
        self.holdout_by_game = True

        self.data_paths = data_paths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.filter_empty_policies = filter_empty_policies
        self.seed = seed
        self.drop_last = drop_last
        self.policy_size = policy_size
        self.rank = rank
        self.world_size = world_size

        self._rng = np.random.default_rng(seed)
        self._file_handles: list[FileHandle] = []
        self._file_offsets: list[int] = []  # Cumulative sample counts
        self._total_samples = 0

        self._initialize_files()

    def _initialize_files(self) -> None:
        """Open all data files and compute sample counts."""
        self._file_handles = []
        self._file_offsets = [0]
        self._total_samples = 0
        refuse_mixed_files(self.data_paths)

        for path in self.data_paths:
            if not os.path.exists(path):
                logger.warning(f"Data file not found, skipping: {path}")
                continue

            try:
                handle = FileHandle(
                    path,
                    filter_empty_policies=self.filter_empty_policies
                )
                if self.holdout is not None and not handle.apply_game_holdout(
                    self.holdout, self.val_fraction, self.split_seed
                ):
                    self.holdout_by_game = False
                if self.return_value_weights:
                    handle.compute_value_weights()
                self._file_handles.append(handle)
                self._total_samples += handle.num_samples
                self._file_offsets.append(self._total_samples)

                logger.info(
                    f"Loaded file: {path} ({handle.num_samples} samples)"
                )
            except TrainingExclusion:
                self.close()
                raise
            except Exception as e:  # noqa: BLE001 - one unreadable file must not stop the run
                logger.warning(f"Failed to open {path}: {e}")

        if not self._file_handles:
            logger.warning("No valid data files found")
        else:
            logger.info(
                f"StreamingDataLoader initialized: {self._total_samples} "
                f"total samples across {len(self._file_handles)} files"
            )

    @property
    def has_multi_player_values(self) -> bool:
        """
        Whether any loaded file contains v2 multi-player value vectors.

        Returns True only if ALL files have multi-player values (consistent format).
        """
        if not self._file_handles:
            return False
        return all(fh.has_multi_player_values for fh in self._file_handles)

    @property
    def has_policy(self) -> bool:
        """
        Whether any loaded file contains policy data.

        Returns True only if ALL files have policy data (for value-only training detection).
        """
        if not self._file_handles:
            return True  # Assume policy by default
        return all(fh.has_policy for fh in self._file_handles)

    @property
    def max_players(self) -> int:
        """
        Maximum player count across all loaded files.

        Returns the max_players from the first file with multi-player values,
        or 4 as default if no files have multi-player values.
        """
        for fh in self._file_handles:
            if fh.has_multi_player_values:
                return fh.max_players
        return 4  # Default

    def _global_to_file_index(self, global_idx: int) -> tuple[int, int]:
        """
        Convert global sample index to (file_index, local_index).

        Uses binary search for efficient lookup.
        """
        file_idx = int(np.searchsorted(
            self._file_offsets[1:], global_idx, side='right'
        ))
        local_idx = global_idx - self._file_offsets[file_idx]
        return file_idx, local_idx

    def _sparse_to_dense_policy(
        self,
        indices: np.ndarray,
        values: np.ndarray
    ) -> np.ndarray:
        """Convert sparse policy representation to dense vector."""
        policy = np.zeros(self.policy_size, dtype=np.float32)
        if len(indices) > 0:
            indices_arr = np.asarray(indices, dtype=np.int64)
            values_arr = np.asarray(values, dtype=np.float32)
            np.add.at(policy, indices_arr, values_arr)  # moves can share a slot
        return policy

    def _batch_sparse_to_dense_policies(
        self,
        pol_indices_list: list[np.ndarray],
        pol_values_list: list[np.ndarray],
        batch_size: int,
    ) -> np.ndarray:
        """
        Convert batch of sparse policies to dense using fully vectorized operations.

        This is significantly faster than per-sample conversion because it:
        1. Pre-allocates the full batch array once
        2. Concatenates all indices/values with batch offsets
        3. Uses a single vectorized numpy add

        For a batch of 64 with ~100 policy entries each, this is ~5-8% faster
        than per-sample loops due to reduced Python overhead.
        """
        policies = np.zeros((batch_size, self.policy_size), dtype=np.float32)

        # Fast path: collect non-empty samples for vectorized assignment
        # Build batch indices, policy indices, and values in single pass
        batch_idx_parts = []
        policy_idx_parts = []
        value_parts = []

        for i, (indices, values) in enumerate(zip(pol_indices_list, pol_values_list, strict=False)):
            if len(indices) > 0:
                n = len(indices)
                batch_idx_parts.append(np.full(n, i, dtype=np.int64))
                policy_idx_parts.append(np.asarray(indices, dtype=np.int64))
                value_parts.append(np.asarray(values, dtype=np.float32))

        # Single vectorized add if we have any non-empty policies
        if batch_idx_parts:
            all_batch_idx = np.concatenate(batch_idx_parts)
            all_policy_idx = np.concatenate(policy_idx_parts)
            all_values = np.concatenate(value_parts)
            # Moves can share a slot, so add instead of assign
            np.add.at(policies, (all_batch_idx, all_policy_idx), all_values)

        return policies

    def _batch_value_weights(self, batch_indices: np.ndarray) -> torch.Tensor:
        """Per-sample value-loss weights for a batch of global indices."""
        out = np.ones(len(batch_indices), dtype=np.float32)
        for pos, global_idx in enumerate(batch_indices):
            f_idx, l_idx = self._global_to_file_index(int(global_idx))
            out[pos] = self._file_handles[f_idx].value_weights_for(np.array([l_idx]))[0]
        return torch.from_numpy(out)

    def __iter__(self) -> Iterator[tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor]
    ]]:
        """
        Iterate over batches of data.

        In distributed mode, each process gets a unique subset of the data
        based on its rank. The data is sharded so that process with rank `r`
        gets samples at indices r, r + world_size, r + 2*world_size, etc.

        Yields:
            Tuple of ((features, globals), (values, policies)):
            - features: torch.Tensor of shape (batch_size, C, H, W)
            - globals: torch.Tensor of shape (batch_size, G)
            - values: torch.Tensor of shape (batch_size, 1)
            - policies: torch.Tensor of shape (batch_size, policy_size)
        """
        if self._total_samples == 0:
            return

        # Create index array for this epoch
        indices = np.arange(self._total_samples)

        if self.shuffle:
            self._rng.shuffle(indices)

        # In distributed mode, shard the indices
        # Each rank gets every world_size-th sample starting at rank
        if self.world_size > 1:
            indices = indices[self.rank::self.world_size]

        # Determine number of complete batches for this shard
        shard_size = len(indices)
        if self.drop_last:
            num_batches = shard_size // self.batch_size
        else:
            num_batches = (shard_size + self.batch_size - 1) // self.batch_size

        if num_batches == 0:
            return

        for batch_idx in range(num_batches):
            start_idx = batch_idx * self.batch_size
            end_idx = min(start_idx + self.batch_size, shard_size)
            batch_indices = indices[start_idx:end_idx]

            # Skip incomplete batch if drop_last is True
            if self.drop_last and len(batch_indices) < self.batch_size:
                continue

            # Group indices by file for efficient batch loading
            # Dictionary: file_idx -> list of (batch_position, local_idx)
            file_groups: dict = {}
            for batch_pos, global_idx in enumerate(batch_indices):
                f_idx, l_idx = self._global_to_file_index(int(global_idx))
                if f_idx not in file_groups:
                    file_groups[f_idx] = []
                file_groups[f_idx].append((batch_pos, l_idx))

            # Pre-allocate batch arrays (policies handled by batch conversion)
            batch_size_actual = len(batch_indices)
            features_batch = np.zeros((batch_size_actual, 1), dtype=np.float32)
            globals_batch = np.zeros((batch_size_actual, 1), dtype=np.float32)
            values_batch = np.zeros(batch_size_actual, dtype=np.float32)
            initialized = False

            # Collect all policy data for batch conversion
            all_pol_indices: list[np.ndarray] = [None] * batch_size_actual
            all_pol_values: list[np.ndarray] = [None] * batch_size_actual

            # Load from each file
            for file_idx, positions in file_groups.items():
                handle = self._file_handles[file_idx]
                local_indices = np.array([p[1] for p in positions])

                # Load batch from this file
                features, globals_vec, values, pol_indices, pol_values = \
                    handle.get_batch(local_indices)

                # Initialize arrays on first file with correct shape
                if not initialized:
                    features_batch = np.zeros(
                        (batch_size_actual, *features.shape[1:]),
                        dtype=np.float32
                    )
                    globals_batch = np.zeros(
                        (batch_size_actual, *globals_vec.shape[1:]),
                        dtype=np.float32
                    )
                    initialized = True

                # Place samples in correct batch positions (excluding policies)
                for i, (batch_pos, _) in enumerate(positions):
                    features_batch[batch_pos] = features[i]
                    globals_batch[batch_pos] = globals_vec[i]
                    values_batch[batch_pos] = values[i]
                    # Collect policy data for batch conversion
                    all_pol_indices[batch_pos] = pol_indices[i]
                    all_pol_values[batch_pos] = pol_values[i]

            # Batch convert all sparse policies to dense (optimized)
            policies_batch = self._batch_sparse_to_dense_policies(
                all_pol_indices, all_pol_values, batch_size_actual
            )

            # Convert to torch tensors with pinned memory for faster GPU transfer
            features_tensor = torch.from_numpy(features_batch)
            globals_tensor = torch.from_numpy(globals_batch)
            values_tensor = torch.from_numpy(values_batch).unsqueeze(1)
            policies_tensor = torch.from_numpy(policies_batch)

            # Pin memory if CUDA is available (enables async CPU->GPU transfer)
            if torch.cuda.is_available():
                features_tensor = features_tensor.pin_memory()
                globals_tensor = globals_tensor.pin_memory()
                values_tensor = values_tensor.pin_memory()
                policies_tensor = policies_tensor.pin_memory()

            if self.return_value_weights:
                yield (
                    (features_tensor, globals_tensor),
                    (values_tensor, policies_tensor),
                    self._batch_value_weights(batch_indices),
                )
                continue
            yield (
                (features_tensor, globals_tensor),
                (values_tensor, policies_tensor)
            )

    def __len__(self) -> int:
        """Total number of batches per epoch for this rank's shard."""
        if self._total_samples == 0:
            return 0

        shard_size = self.shard_size

        if self.drop_last:
            return shard_size // self.batch_size
        return (shard_size + self.batch_size - 1) // self.batch_size

    @property
    def shard_size(self) -> int:
        """Number of samples in this rank's shard."""
        if self.world_size > 1:
            # Calculate exact shard size for this rank
            base_size = self._total_samples // self.world_size
            remainder = self._total_samples % self.world_size
            # Earlier ranks get one extra sample if there's a remainder
            if self.rank < remainder:
                return base_size + 1
            return base_size
        return self._total_samples

    @property
    def total_samples(self) -> int:
        """Total samples across all files without loading them."""
        return self._total_samples

    def set_epoch(self, epoch: int) -> None:
        """
        Set the epoch for shuffling.

        Call this at the start of each epoch to ensure different shuffling
        when using a fixed seed.

        Args:
            epoch: Current epoch number
        """
        if self.seed is not None:
            self._rng = np.random.default_rng(self.seed + epoch)

    def iter_with_mp(self) -> Iterator[tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor | None,
        torch.Tensor | None,
    ]]:
        """
        Iterate over batches including multi-player value vectors.

        Similar to __iter__ but also yields values_mp and num_players tensors
        when the dataset contains v2 multi-player format data.

        Yields:
            Tuple of ((features, globals), (values, policies), values_mp, num_players):
            - features: torch.Tensor of shape (batch_size, C, H, W)
            - globals: torch.Tensor of shape (batch_size, G)
            - values: torch.Tensor of shape (batch_size, 1)
            - policies: torch.Tensor of shape (batch_size, policy_size)
            - values_mp: torch.Tensor of shape (batch, max_players) or None
            - num_players: torch.Tensor of shape (batch,) int or None
        """
        if self._total_samples == 0:
            return

        # Create index array for this epoch
        indices = np.arange(self._total_samples)

        if self.shuffle:
            self._rng.shuffle(indices)

        # In distributed mode, shard the indices
        if self.world_size > 1:
            indices = indices[self.rank::self.world_size]

        # Determine number of complete batches for this shard
        shard_size = len(indices)
        if self.drop_last:
            num_batches = shard_size // self.batch_size
        else:
            num_batches = (shard_size + self.batch_size - 1) // self.batch_size

        if num_batches == 0:
            return

        use_mp = self.has_multi_player_values

        for batch_idx in range(num_batches):
            start_idx = batch_idx * self.batch_size
            end_idx = min(start_idx + self.batch_size, shard_size)
            batch_indices = indices[start_idx:end_idx]

            if self.drop_last and len(batch_indices) < self.batch_size:
                continue

            # Group indices by file
            file_groups: dict = {}
            for batch_pos, global_idx in enumerate(batch_indices):
                f_idx, l_idx = self._global_to_file_index(int(global_idx))
                if f_idx not in file_groups:
                    file_groups[f_idx] = []
                file_groups[f_idx].append((batch_pos, l_idx))

            # Pre-allocate batch arrays
            batch_size_actual = len(batch_indices)
            features_batch = np.zeros((batch_size_actual, 1), dtype=np.float32)
            globals_batch = np.zeros((batch_size_actual, 1), dtype=np.float32)
            values_batch = np.zeros(batch_size_actual, dtype=np.float32)
            # Collect sparse policies for batch conversion (optimized)
            all_pol_indices: list[np.ndarray] = [np.array([], dtype=np.int64)] * batch_size_actual
            all_pol_values: list[np.ndarray] = [np.array([], dtype=np.float32)] * batch_size_actual
            values_mp_batch: np.ndarray | None = None
            num_players_batch: np.ndarray | None = None
            if use_mp:
                values_mp_batch = np.zeros(
                    (batch_size_actual, self.max_players), dtype=np.float32
                )
                num_players_batch = np.zeros(batch_size_actual, dtype=np.int32)
            initialized = False

            # Load from each file
            for file_idx, positions in file_groups.items():
                handle = self._file_handles[file_idx]
                local_indices = np.array([p[1] for p in positions])

                # Load batch including multi-player values
                result = handle.get_batch_with_mp(local_indices)
                (features, globals_vec, values, pol_indices, pol_values,
                 file_values_mp, file_num_players) = result

                # Initialize arrays on first file with correct shape
                if not initialized:
                    features_batch = np.zeros(
                        (batch_size_actual, *features.shape[1:]),
                        dtype=np.float32
                    )
                    globals_batch = np.zeros(
                        (batch_size_actual, *globals_vec.shape[1:]),
                        dtype=np.float32
                    )
                    initialized = True

                # Place samples in correct batch positions
                for i, (batch_pos, _) in enumerate(positions):
                    features_batch[batch_pos] = features[i]
                    globals_batch[batch_pos] = globals_vec[i]
                    values_batch[batch_pos] = values[i]
                    all_pol_indices[batch_pos] = pol_indices[i]
                    all_pol_values[batch_pos] = pol_values[i]
                    if use_mp and file_values_mp is not None:
                        values_mp_batch[batch_pos] = file_values_mp[i]
                        num_players_batch[batch_pos] = file_num_players[i]

            # Batch convert all sparse policies to dense (optimized)
            policies_batch = self._batch_sparse_to_dense_policies(
                all_pol_indices, all_pol_values, batch_size_actual
            )

            # Convert to torch tensors
            features_tensor = torch.from_numpy(features_batch)
            globals_tensor = torch.from_numpy(globals_batch)
            values_tensor = torch.from_numpy(values_batch).unsqueeze(1)
            policies_tensor = torch.from_numpy(policies_batch)

            values_mp_tensor: torch.Tensor | None = None
            num_players_tensor: torch.Tensor | None = None
            if use_mp and values_mp_batch is not None:
                values_mp_tensor = torch.from_numpy(values_mp_batch)
                num_players_tensor = torch.from_numpy(num_players_batch)

            if self.return_value_weights:
                yield (
                    (features_tensor, globals_tensor),
                    (values_tensor, policies_tensor),
                    values_mp_tensor,
                    num_players_tensor,
                    self._batch_value_weights(batch_indices),
                )
                continue
            yield (
                (features_tensor, globals_tensor),
                (values_tensor, policies_tensor),
                values_mp_tensor,
                num_players_tensor,
            )

    def close(self) -> None:
        """Close all file handles and release resources."""
        for handle in getattr(self, "_file_handles", ()):
            handle.close()
        self._file_handles = []

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> StreamingDataLoader:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - ensures cleanup."""
        self.close()


class StreamingDataset(IterableDataset):  # type: ignore[type-arg]
    """
    PyTorch IterableDataset wrapper for StreamingDataLoader.

    This allows integration with PyTorch DataLoader for features like
    multi-worker loading and automatic batching.

    Example usage:
        >>> dataset = StreamingDataset(['data.npz'], shuffle=True)
        >>> loader = DataLoader(dataset, batch_size=None)
        >>> for batch in loader:
        ...     train_step(batch)
    """

    def __init__(
        self,
        data_paths: str | list[str],
        batch_size: int = 32,
        shuffle: bool = True,
        filter_empty_policies: bool = True,
        seed: int | None = None,
        drop_last: bool = False,
        policy_size: int = 55000,
        rank: int = 0,
        world_size: int = 1,
    ):
        """
        Initialize the streaming dataset.

        Args:
            data_paths: Path(s) to data files (.npz or .hdf5)
            batch_size: Number of samples per batch
            shuffle: Whether to shuffle at the start of each epoch
            filter_empty_policies: Filter terminal states with empty policies
            seed: Random seed for reproducible shuffling
            drop_last: Whether to drop the last incomplete batch
            policy_size: Size of dense policy vector
            rank: Process rank for distributed training (0-indexed)
            world_size: Total number of processes for distributed training
        """
        self.loader = StreamingDataLoader(
            data_paths=data_paths,
            batch_size=batch_size,
            shuffle=shuffle,
            filter_empty_policies=filter_empty_policies,
            seed=seed,
            drop_last=drop_last,
            policy_size=policy_size,
            rank=rank,
            world_size=world_size,
        )
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for shuffling."""
        self._epoch = epoch
        self.loader.set_epoch(epoch)

    def __iter__(self) -> Iterator[tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor]
    ]]:
        """Iterate over batches."""
        self.loader.set_epoch(self._epoch)
        return iter(self.loader)

    def __len__(self) -> int:
        """Total number of batches."""
        return len(self.loader)

    @property
    def total_samples(self) -> int:
        """Total samples in the dataset."""
        return self.loader.total_samples


class WeightedStreamingDataLoader(StreamingDataLoader):
    """
    Streaming DataLoader with weighted sampling support.

    Extends StreamingDataLoader to support:
    - File-level weighting (newer/higher-quality files weighted more)
    - Late-game bias
    - Phase-aware sampling
    - Engine-based weighting

    Uses metadata from the dataset (move_numbers, total_game_moves, phases, engines)
    when available. Falls back to uniform sampling when metadata is unavailable.
    """

    def __init__(
        self,
        data_paths: str | list[str],
        batch_size: int = 32,
        shuffle: bool = True,
        filter_empty_policies: bool = True,
        seed: int | None = None,
        drop_last: bool = False,
        policy_size: int = 55000,
        rank: int = 0,
        world_size: int = 1,
        # Weighting parameters
        sampling_weights: str = 'uniform',
        late_game_exponent: float = 2.0,
        phase_weights: dict | None = None,
        engine_weights: dict | None = None,
        file_weights: list[float] | dict | None = None,
        file_weight_mode: str = 'recency',
        holdout: str | None = None,
        val_fraction: float = 0.2,
        split_seed: int = 0,
        return_value_weights: bool = False,
    ):
        """
        Initialize the weighted streaming data loader.

        Args:
            data_paths: Path(s) to data files (.npz or .hdf5)
            batch_size: Number of samples per batch
            shuffle: Whether to shuffle at the start of each epoch
            filter_empty_policies: Filter terminal states with empty policies
            seed: Random seed for reproducible shuffling
            drop_last: Whether to drop the last incomplete batch
            policy_size: Size of dense policy vector
            rank: Process rank for distributed training
            world_size: Total number of processes
            sampling_weights: Weighting strategy:
                - 'uniform': No weighting (default)
                - 'late_game': Bias toward late-game positions
                - 'phase_emphasis': Weight by game phase
                - 'combined': Combine late_game and phase_emphasis
                - 'victory_type': Balance sampling across victory types
                - 'quality': Weight by game quality score (higher quality = more weight)
            late_game_exponent: Exponent for late-game weighting (default: 2.0)
            phase_weights: Dict mapping phase names to weights
            engine_weights: Dict mapping engine names to weights
            file_weights: Per-file weighting. Can be:
                - None: Auto-compute based on file_weight_mode
                - List[float]: Explicit weights for each file (same order as data_paths)
                - Dict[str, float]: Map filename to weight
            file_weight_mode: How to auto-compute file weights when file_weights is None:
                - 'uniform': All files weighted equally (default if file_weights=None)
                - 'recency': Newer files (by modification time) weighted higher
                - 'size_balanced': Weight inversely to file size (balance small/large files)
        """
        super().__init__(
            data_paths=data_paths,
            batch_size=batch_size,
            shuffle=shuffle,
            filter_empty_policies=filter_empty_policies,
            seed=seed,
            drop_last=drop_last,
            policy_size=policy_size,
            rank=rank,
            world_size=world_size,
            holdout=holdout,
            val_fraction=val_fraction,
            split_seed=split_seed,
            return_value_weights=return_value_weights,
        )

        self.sampling_weights = sampling_weights
        self.late_game_exponent = late_game_exponent
        self.phase_weights = phase_weights or {
            'PLACEMENT': 0.5,
            'MOVEMENT': 1.0,
            'LINE_DECISION': 1.5,
            'TERRITORY_DECISION': 2.0,
            'GAME_OVER': 0.1,
        }
        self.engine_weights = engine_weights or {
            'descent': 1.0,
            'mcts': 1.0,
        }
        self.file_weights_input = file_weights
        self.file_weight_mode = file_weight_mode

        # Compute sample weights lazily
        self._sample_weights: np.ndarray | None = None
        self._metadata_available = False
        self._file_weights: np.ndarray | None = None

        # Compute per-file weights
        self._compute_file_weights()

    def _compute_file_weights(self) -> None:
        """
        Compute per-file weights based on configuration.

        Sets self._file_weights as an array of shape (num_files,)
        where each weight applies to all samples from that file.
        """
        num_files = len(self._file_handles)
        if num_files == 0:
            self._file_weights = np.array([], dtype=np.float32)
            return

        if self.file_weights_input is not None:
            # User-provided explicit weights
            if isinstance(self.file_weights_input, dict):
                # Dict mapping filename to weight
                weights = []
                for handle in self._file_handles:
                    filename = os.path.basename(handle.path)
                    weight = self.file_weights_input.get(filename, 1.0)
                    weights.append(weight)
                self._file_weights = np.array(weights, dtype=np.float32)
            elif isinstance(self.file_weights_input, (list, tuple)):
                # List in same order as data_paths
                if len(self.file_weights_input) != num_files:
                    logger.warning(
                        f"file_weights length ({len(self.file_weights_input)}) "
                        f"doesn't match number of files ({num_files}); "
                        f"using uniform weights"
                    )
                    self._file_weights = np.ones(num_files, dtype=np.float32)
                else:
                    self._file_weights = np.array(
                        self.file_weights_input, dtype=np.float32
                    )
            else:
                logger.warning(
                    f"Invalid file_weights type: {type(self.file_weights_input)}; "
                    f"using uniform weights"
                )
                self._file_weights = np.ones(num_files, dtype=np.float32)
        else:
            # Auto-compute based on file_weight_mode
            if self.file_weight_mode == 'uniform':
                self._file_weights = np.ones(num_files, dtype=np.float32)

            elif self.file_weight_mode == 'recency':
                # Weight newer files higher (by modification time)
                mtimes = []
                for handle in self._file_handles:
                    try:
                        mtime = os.path.getmtime(handle.path)
                        mtimes.append(mtime)
                    except OSError:
                        mtimes.append(0.0)

                mtimes = np.array(mtimes, dtype=np.float64)
                if mtimes.max() > mtimes.min():
                    # Normalize to [0, 1] range
                    normalized = (mtimes - mtimes.min()) / (mtimes.max() - mtimes.min())
                    # Apply exponential weighting: newest file gets 2x weight of oldest
                    self._file_weights = (1.0 + normalized).astype(np.float32)
                else:
                    self._file_weights = np.ones(num_files, dtype=np.float32)

            elif self.file_weight_mode == 'size_balanced':
                # Weight inversely to sample count (balance small/large files)
                sample_counts = np.array([
                    handle.num_samples for handle in self._file_handles
                ], dtype=np.float32)
                if sample_counts.sum() > 0:
                    # Inverse weighting: smaller files get higher weight
                    self._file_weights = 1.0 / np.maximum(sample_counts, 1.0)
                    # Normalize so total contribution is balanced
                    self._file_weights = (
                        self._file_weights * sample_counts.mean()
                    )
                else:
                    self._file_weights = np.ones(num_files, dtype=np.float32)
            else:
                logger.warning(
                    f"Unknown file_weight_mode: {self.file_weight_mode}; "
                    f"using uniform weights"
                )
                self._file_weights = np.ones(num_files, dtype=np.float32)

        # Normalize file weights to sum to num_files (mean = 1)
        if self._file_weights.sum() > 0:
            self._file_weights = (
                self._file_weights / self._file_weights.mean()
            )

        logger.info(
            f"File weights ({self.file_weight_mode}): "
            f"min={self._file_weights.min():.3f}, "
            f"max={self._file_weights.max():.3f}, "
            f"mean={self._file_weights.mean():.3f}"
        )

    def _compute_sample_weights(self) -> np.ndarray:
        """
        Compute per-sample weights based on metadata and file weights.

        File weights are always applied if specified/computed.
        Sample-level weights (late_game, phase_emphasis) require metadata.
        Returns uniform weights if no weighting is configured.
        """
        weights = np.ones(self._total_samples, dtype=np.float32)
        has_sample_weighting = self.sampling_weights != 'uniform'
        has_file_weighting = (
            self._file_weights is not None
            and len(self._file_weights) > 0
            and not np.allclose(self._file_weights, 1.0)
        )

        # If no weighting at all, return uniform
        if not has_sample_weighting and not has_file_weighting:
            return weights

        # Apply file-level weighting first (doesn't require metadata)
        if has_file_weighting:
            file_weights_expanded = []
            for file_idx, handle in enumerate(self._file_handles):
                file_weight = self._file_weights[file_idx]
                num_samples = handle.num_samples
                file_weights_expanded.append(
                    np.full(num_samples, file_weight, dtype=np.float32)
                )
            if file_weights_expanded:
                weights = np.concatenate(file_weights_expanded)
            logger.info("Applied file-level weighting")

        # If only file weighting, return early
        if not has_sample_weighting:
            weight_sum = float(np.sum(weights))
            if len(weights) > 0 and weight_sum > 0.0:
                weights = weights / weight_sum * len(weights)
            return weights

        # Collect metadata from all files
        all_move_numbers: list[np.ndarray] = []
        all_total_moves: list[np.ndarray] = []
        all_phases: list[np.ndarray] = []
        all_engines: list[np.ndarray] = []

        metadata_found = True

        for handle in self._file_handles:
            if handle._data is None:
                continue

            # Check if metadata exists in this file
            has_meta = (
                'move_numbers' in handle._data
                and 'total_game_moves' in handle._data
                and 'phases' in handle._data
            )

            if not has_meta:
                metadata_found = False
                break

            # Extract metadata for valid indices only
            valid_idx = handle._valid_indices
            all_move_numbers.append(
                np.array(handle._data['move_numbers'])[valid_idx]
            )
            all_total_moves.append(
                np.array(handle._data['total_game_moves'])[valid_idx]
            )
            all_phases.append(
                np.array(handle._data['phases'])[valid_idx]
            )

            # Engines may not exist in all files
            if 'engines' in handle._data:
                all_engines.append(
                    np.array(handle._data['engines'])[valid_idx]
                )
            else:
                all_engines.append(
                    np.full(len(valid_idx), 'descent', dtype=object)
                )

        # For victory_type sampling, we don't need the phase/move metadata
        needs_phase_metadata = self.sampling_weights in (
            'late_game', 'phase_emphasis', 'combined'
        )

        if needs_phase_metadata and (not metadata_found or not all_move_numbers):
            logger.info(
                "Metadata not available in all files; preserving file weights only"
                if has_file_weighting
                else "Metadata not available in all files; using uniform weights"
            )
            weight_sum = float(np.sum(weights))
            if len(weights) > 0 and weight_sum > 0.0:
                return weights / weight_sum * len(weights)
            return weights

        # Phase/move metadata available - concatenate if needed
        # Preserve file-level weights computed above when multiplying sample weights.
        if metadata_found and all_move_numbers:
            self._metadata_available = True
            move_numbers = np.concatenate(all_move_numbers)
            total_moves = np.concatenate(all_total_moves)
            phases = np.concatenate(all_phases)
            engines = np.concatenate(all_engines)
        else:
            move_numbers = np.array([])
            total_moves = np.array([])
            phases = np.array([])
            engines = np.array([])

        if self.sampling_weights in ('late_game', 'combined') and len(move_numbers) > 0:
            # Late-game bias: weight = (move_num / total_moves) ^ exponent
            # Later positions get higher weight
            progress = np.clip(move_numbers / np.maximum(total_moves, 1), 0, 1)
            late_game_weights = np.power(progress, self.late_game_exponent)
            # Normalize to mean 1.0
            late_game_weights = (
                late_game_weights / np.mean(late_game_weights)
                if np.mean(late_game_weights) > 0
                else late_game_weights
            )
            weights *= late_game_weights

        if self.sampling_weights in ('phase_emphasis', 'combined') and len(phases) > 0:
            # Phase-based weighting
            phase_weights_arr = np.array([
                self.phase_weights.get(str(p), 1.0) for p in phases
            ], dtype=np.float32)
            # Normalize to mean 1.0
            phase_weights_arr = (
                phase_weights_arr / np.mean(phase_weights_arr)
                if np.mean(phase_weights_arr) > 0
                else phase_weights_arr
            )
            weights *= phase_weights_arr

        if self.sampling_weights == 'victory_type':
            # Victory-type balanced sampling: weight inversely to frequency
            all_victory_types: list[np.ndarray] = []
            victory_type_found = True

            for handle in self._file_handles:
                if handle._data is None:
                    continue

                if 'victory_types' not in handle._data:
                    victory_type_found = False
                    break

                valid_idx = handle._valid_indices
                all_victory_types.append(
                    np.array(handle._data['victory_types'])[valid_idx]
                )

            if victory_type_found and all_victory_types:
                victory_types = np.concatenate(all_victory_types)
                # Count each victory type
                unique, counts = np.unique(victory_types, return_counts=True)
                type_counts = dict(zip(unique, counts, strict=False))

                # Inverse frequency weighting
                victory_weights = np.array([
                    1.0 / type_counts[vt] for vt in victory_types
                ], dtype=np.float32)

                # Normalize to mean 1.0
                victory_weights = (
                    victory_weights / np.mean(victory_weights)
                    if np.mean(victory_weights) > 0
                    else victory_weights
                )
                weights *= victory_weights

                logger.info(
                    "Victory-type weighting: %s",
                    {str(k): v for k, v in type_counts.items()}
                )
            else:
                logger.warning(
                    "victory_types not available; falling back to uniform"
                )

        if self.sampling_weights == 'quality':
            # Quality-based weighting: higher quality games get more weight
            # December 2025: Strengthens self-improvement loop by emphasizing
            # training data from higher-quality games
            all_quality_scores: list[np.ndarray] = []
            quality_found = True

            for handle in self._file_handles:
                if handle._data is None:
                    continue

                if 'quality_score' not in handle._data:
                    quality_found = False
                    break

                valid_idx = handle._valid_indices
                all_quality_scores.append(
                    np.array(handle._data['quality_score'])[valid_idx]
                )

            if quality_found and all_quality_scores:
                quality_scores = np.concatenate(all_quality_scores)

                # Use quality scores directly as weights (they're in [0, 1])
                # Apply a floor to avoid zeroing out low-quality samples entirely
                quality_weights = np.maximum(quality_scores, 0.1)

                # Normalize to mean 1.0
                quality_weights = (
                    quality_weights / np.mean(quality_weights)
                    if np.mean(quality_weights) > 0
                    else quality_weights
                )
                weights *= quality_weights

                logger.info(
                    "Quality weighting: min=%.3f, max=%.3f, mean=%.3f (raw scores)",
                    quality_scores.min(), quality_scores.max(), quality_scores.mean()
                )
            else:
                logger.warning(
                    "quality_score not available; falling back to uniform. "
                    "Regenerate data with export_replay_dataset.py to include quality scores."
                )

        # Engine weighting (optional multiplier)
        if self.engine_weights and len(engines) > 0:
            engine_weights_arr = np.array([
                self.engine_weights.get(str(e), 1.0) for e in engines
            ], dtype=np.float32)
            weights *= engine_weights_arr

        # Note: File-level weighting was already applied at the start
        # of this function before sample-level weighting

        # Final normalization
        if len(weights) == 0:
            return weights
        weight_sum = float(np.sum(weights))
        if weight_sum > 0.0:
            weights = weights / weight_sum * len(weights)

        logger.info(
            "Computed sample weights: min=%.3f, max=%.3f, mean=%.3f",
            weights.min(), weights.max(), weights.mean()
        )

        return weights

    def __iter__(self) -> Iterator[tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor]
    ]]:
        """
        Iterate over batches with weighted sampling.

        For weighted sampling, samples are drawn according to their weights
        rather than uniformly shuffled.
        """
        if self._total_samples == 0:
            return

        # Compute weights if not already done
        if self._sample_weights is None:
            self._sample_weights = self._compute_sample_weights()

        # If uniform or weights are uniform (no metadata/victory_types), use parent
        weights_are_uniform = np.allclose(self._sample_weights, 1.0)
        if self.sampling_weights == 'uniform' or weights_are_uniform:
            yield from super().__iter__()
            return

        # Weighted sampling implementation
        indices = np.arange(self._total_samples)

        # Normalize weights to probabilities
        probs = self._sample_weights / np.sum(self._sample_weights)

        # Sample with replacement according to weights
        # Note: This is different from shuffle - we draw samples weighted
        # by their importance. For very large datasets this approximates
        # the weighted distribution.
        sampled_indices = self._rng.choice(
            indices,
            size=self._total_samples,
            replace=True,
            p=probs,
        )

        # In distributed mode, shard the sampled indices
        if self.world_size > 1:
            sampled_indices = sampled_indices[self.rank::self.world_size]

        shard_size = len(sampled_indices)
        if self.drop_last:
            num_batches = shard_size // self.batch_size
        else:
            num_batches = (shard_size + self.batch_size - 1) // self.batch_size

        if num_batches == 0:
            return

        for batch_idx in range(num_batches):
            start_idx = batch_idx * self.batch_size
            end_idx = min(start_idx + self.batch_size, shard_size)
            batch_indices = sampled_indices[start_idx:end_idx]

            if self.drop_last and len(batch_indices) < self.batch_size:
                continue

            # Group indices by file for efficient batch loading
            file_groups: dict = {}
            for batch_pos, global_idx in enumerate(batch_indices):
                f_idx, l_idx = self._global_to_file_index(int(global_idx))
                if f_idx not in file_groups:
                    file_groups[f_idx] = []
                file_groups[f_idx].append((batch_pos, l_idx))

            # Pre-allocate batch arrays
            batch_size_actual = len(batch_indices)
            features_batch = np.zeros((batch_size_actual, 1), dtype=np.float32)
            globals_batch = np.zeros((batch_size_actual, 1), dtype=np.float32)
            values_batch = np.zeros(batch_size_actual, dtype=np.float32)
            # Collect sparse policies for batch conversion (optimized)
            all_pol_indices: list[np.ndarray] = [np.array([], dtype=np.int64)] * batch_size_actual
            all_pol_values: list[np.ndarray] = [np.array([], dtype=np.float32)] * batch_size_actual
            initialized = False

            for file_idx, positions in file_groups.items():
                handle = self._file_handles[file_idx]
                local_indices = np.array([p[1] for p in positions])

                features, globals_vec, values, pol_indices, pol_values = \
                    handle.get_batch(local_indices)

                if not initialized:
                    features_batch = np.zeros(
                        (batch_size_actual, *features.shape[1:]),
                        dtype=np.float32
                    )
                    globals_batch = np.zeros(
                        (batch_size_actual, *globals_vec.shape[1:]),
                        dtype=np.float32
                    )
                    initialized = True

                for i, (batch_pos, _) in enumerate(positions):
                    features_batch[batch_pos] = features[i]
                    globals_batch[batch_pos] = globals_vec[i]
                    values_batch[batch_pos] = values[i]
                    all_pol_indices[batch_pos] = pol_indices[i]
                    all_pol_values[batch_pos] = pol_values[i]

            # Batch convert all sparse policies to dense (optimized)
            policies_batch = self._batch_sparse_to_dense_policies(
                all_pol_indices, all_pol_values, batch_size_actual
            )

            features_tensor = torch.from_numpy(features_batch)
            globals_tensor = torch.from_numpy(globals_batch)
            values_tensor = torch.from_numpy(values_batch).unsqueeze(1)
            policies_tensor = torch.from_numpy(policies_batch)

            if self.return_value_weights:
                yield (
                    (features_tensor, globals_tensor),
                    (values_tensor, policies_tensor),
                    self._batch_value_weights(batch_indices),
                )
                continue
            yield (
                (features_tensor, globals_tensor),
                (values_tensor, policies_tensor)
            )


def get_sample_count(data_path: str) -> int:
    """
    Get the number of samples in a data file without loading the full data.

    This is useful for dataset statistics and memory planning.

    Args:
        data_path: Path to .npz or .hdf5 data file

    Returns:
        Number of samples in the file
    """
    ext = os.path.splitext(data_path)[1].lower()

    if ext in ('.npz', '.npy'):
        # Load with mmap and check only the values array shape
        # safe_load_npz tries without pickle first for security
        data = safe_load_npz(data_path, mmap_mode='r')
        try:
            if 'values' in data:
                return len(data['values'])
            elif 'features' in data:
                return len(data['features'])
            return 0
        finally:
            close = getattr(data, 'close', None)
            if callable(close):
                close()

    elif ext in ('.h5', '.hdf5'):
        h5py = _load_h5py()
        with h5py.File(data_path, 'r') as f:
            if 'values' in f:
                return len(f['values'])  # type: ignore[arg-type]
            elif 'features' in f:
                return len(f['features'])  # type: ignore[arg-type]
        return 0

    raise ValueError(f"Unsupported file format: {ext}")


def get_game_count(data_paths: list[str]) -> int | None:
    """
    Get the number of different games in data files.

    Games are told apart by their names, as in the train/validation split: a game that is in
    several files counts once, and so do two games with the same name. This is only for
    reports, so a file that can't be counted never stops a training.

    Args:
        data_paths: Paths to .npz or .hdf5 data files

    Returns:
        Number of games, or None if a file doesn't say which game each sample is from
    """
    games: set[str] = set()
    for path in data_paths:
        try:
            names = _game_names(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logger.warning("The number of games is unknown: can't count those in %s: %s", path, exc)
            return None
        if names is None:
            logger.info("The number of games is unknown: %s doesn't name the game of each sample", path)
            return None
        games |= names
    return len(games)


def _game_names(path: str) -> set[str] | None:
    from app.training.game_split import load_game_ids

    if os.path.splitext(path)[1].lower() in ('.h5', '.hdf5'):
        with _load_h5py().File(path, 'r') as f:
            ids = f['game_ids'].asstr()[()] if 'game_ids' in f else None
    else:
        ids = load_game_ids(path)
    return None if ids is None else different_games(ids, get_sample_count(path))


def different_games(ids: np.ndarray, samples: int) -> set[str] | None:
    """The different names in a file's game_ids, or None if they don't name the game of each sample."""
    if len(ids) != samples:
        return None
    # np.unique can't sort objects if one of them is None
    rows = ids if ids.dtype == object else np.unique(ids)
    names = {'' if game_id is None else str(game_id) for game_id in rows}
    return None if '' in names else names


def merge_data_files(
    input_paths: list[str],
    output_path: str,
    max_samples: int | None = None,
    use_hdf5: bool = False,
    memory_check_interval: int = 10000,
) -> int:
    """
    Merge multiple data files into a single file.

    Useful for consolidating distributed training data or converting
    between formats. Includes memory monitoring to prevent OOM conditions.

    Args:
        input_paths: List of input file paths
        output_path: Path for merged output file
        max_samples: Optional maximum number of samples to include
        use_hdf5: If True, output as HDF5; otherwise NPZ
        memory_check_interval: Check memory every N samples (default: 10000)

    Returns:
        Number of samples in merged file

    Raises:
        MemoryError: If memory usage exceeds 80% during merge
    """
    # Check memory before starting
    if not check_memory(required_gb=2.0, log_warning=True):
        mem_pct, _, _ = get_memory_usage()
        raise MemoryError(
            f"Insufficient memory to start merge (usage: {mem_pct:.1f}%, "
            f"limit: {LIMITS.MEMORY_MAX_PERCENT}%)"
        )

    from app.training.training_exclusions import check_export_path

    check_export_path(output_path, noncanonical=False)
    all_ids: list[str] = []
    multiplayer: bool | None = None
    seats: list[int] = []
    targets: list[np.ndarray] = []
    tagged: bool | None = None
    # Collect all data
    all_features: list[np.ndarray] = []
    all_globals: list[np.ndarray] = []
    all_values: list[float] = []
    all_policy_indices: list[np.ndarray] = []
    all_policy_values: list[np.ndarray] = []

    total_count = 0

    for path in input_paths:
        if not os.path.exists(path):
            logger.warning(f"File not found, skipping: {path}")
            continue

        refuse_if_version_gets_lost(path)
        handle = FileHandle(path, filter_empty_policies=True)
        ids = handle._read_game_ids()
        if multiplayer is None:
            multiplayer = handle.has_multi_player_values
        if multiplayer != handle.has_multi_player_values:
            handle.close()
            raise ValueError("Incomplete multiplayer targets in data merge")
        if tagged is None:
            tagged = ids is not None
        if tagged != (ids is not None) or (ids is not None and len(ids) != handle._total_samples):
            handle.close()
            raise ValueError("Incomplete game IDs in data merge")

        for i in range(handle.num_samples):
            if max_samples is not None and total_count >= max_samples:
                break

            # Periodic memory check to prevent OOM
            if (total_count > 0 and total_count % memory_check_interval == 0
                    and not check_memory(required_gb=1.0, log_warning=False)):
                mem_pct, _, _ = get_memory_usage()
                logger.warning(
                    f"Memory pressure at {mem_pct:.1f}% during merge "
                    f"(stopping at {total_count} samples)"
                )
                handle.close()
                # Return with samples collected so far rather than crashing
                break

            feat, glob, val, pol_idx, pol_val, values_mp, players = handle.get_sample_with_mp(i)
            if multiplayer:
                if players is None or values_mp is None:
                    handle.close()
                    raise ValueError("Missing multiplayer targets in data merge")
                targets.append(values_mp)
                seats.append(players)
            if ids is not None:
                all_ids.append(str(ids[handle._valid_indices[i]]))
            all_features.append(feat)
            all_globals.append(glob)
            all_values.append(val)
            all_policy_indices.append(pol_idx)
            all_policy_values.append(pol_val)
            total_count += 1

        handle.close()

        if max_samples is not None and total_count >= max_samples:
            break

    if total_count == 0:
        logger.warning("No samples found in input files")
        return 0

    # Convert to arrays
    features_arr = np.array(all_features, dtype=np.float32)
    globals_arr = np.array(all_globals, dtype=np.float32)
    values_arr = np.array(all_values, dtype=np.float32)
    policy_indices_arr = np.array(all_policy_indices, dtype=object)
    policy_values_arr = np.array(all_policy_values, dtype=object)

    # Ensure output directory exists
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if use_hdf5:
        h5py = _load_h5py()

        with h5py.File(output_path, 'w') as f:
            if multiplayer:
                f.create_dataset("values_mp", data=np.stack(targets))
                f.create_dataset("num_players", data=np.asarray(seats))
            if tagged:
                f.create_dataset("game_ids", data=all_ids, dtype=h5py.string_dtype(encoding="utf-8"))
            f.create_dataset(
                'features', data=features_arr, compression='gzip'
            )
            f.create_dataset(
                'globals', data=globals_arr, compression='gzip'
            )
            f.create_dataset(
                'values', data=values_arr, compression='gzip'
            )
            # HDF5 variable-length arrays for sparse policies
            dt = h5py.vlen_dtype(np.dtype('int32'))
            f.create_dataset(
                'policy_indices', (total_count,), dtype=dt,
                data=[
                    np.asarray(x, dtype=np.int32)
                    for x in policy_indices_arr
                ]
            )
            dt_f = h5py.vlen_dtype(np.dtype('float32'))
            f.create_dataset(
                'policy_values', (total_count,), dtype=dt_f,
                data=[
                    np.asarray(x, dtype=np.float32)
                    for x in policy_values_arr
                ]
            )
    else:
        with atomic_write(output_path, mode="wb") as handle:
            np.savez_compressed(
                handle,
                **({"game_ids": np.asarray(all_ids)} if tagged else {}),
                **({"values_mp": np.stack(targets), "num_players": np.asarray(seats)} if multiplayer else {}),
                features=features_arr,
                globals=globals_arr,
                values=values_arr,
                policy_indices=policy_indices_arr,
                policy_values=policy_values_arr,
            )

    logger.info(f"Merged {total_count} samples to {output_path}")
    return total_count


class PrefetchIterator:
    """
    Background prefetch wrapper for data iterators.

    Loads batches in a background thread while the GPU is processing the
    current batch, reducing data loading latency by ~10-20%.

    Supports optional memory pinning for faster CPU->GPU transfers.

    Example usage:
        >>> loader = StreamingDataLoader(...)
        >>> for batch in PrefetchIterator(loader, prefetch_count=2, pin_memory=True):
        ...     batch = tuple(t.cuda(non_blocking=True) for t in batch)
        ...     train_step(batch)
    """

    def __init__(
        self,
        data_iter: Iterator,
        prefetch_count: int = 2,
        pin_memory: bool = False,
        device: str | None = None,
        transfer_to_device: torch.device | None = None,
        non_blocking: bool = True,
    ):
        """
        Initialize the prefetch iterator.

        Args:
            data_iter: Source data iterator (e.g., StreamingDataLoader)
            prefetch_count: Number of batches to prefetch (default: 2)
            pin_memory: If True, pin prefetched tensors for faster GPU transfer
            device: Target device for pin_memory (default: auto-detect CUDA)
            transfer_to_device: If set, transfer tensors to this device in background.
                Combined with pin_memory=True and non_blocking=True, this enables
                overlapped CPU-GPU data transfer during GPU computation.
            non_blocking: If True, use non-blocking transfers (default: True).
                Requires pin_memory=True for optimal performance.
        """
        import queue
        import threading

        self._source_iter = data_iter
        self._prefetch_count = prefetch_count
        self._pin_memory = pin_memory
        self._device = device
        self._transfer_to_device = transfer_to_device
        self._non_blocking = non_blocking

        # Queue to hold prefetched batches
        self._queue: queue.Queue = queue.Queue(maxsize=prefetch_count)

        # Sentinel to signal end of iteration
        self._sentinel = object()

        # Exception holder for propagating errors from worker thread
        self._exception: Exception | None = None

        # Start the prefetch thread
        self._worker = threading.Thread(target=self._prefetch_worker, daemon=True)
        self._worker.start()

    def _pin_tensors(self, batch):
        """Pin memory for tensors in a nested batch structure."""
        if isinstance(batch, torch.Tensor):
            return batch.pin_memory() if self._pin_memory and batch.is_cpu else batch
        elif isinstance(batch, tuple):
            return tuple(self._pin_tensors(x) for x in batch)
        elif isinstance(batch, list):
            return [self._pin_tensors(x) for x in batch]
        elif isinstance(batch, dict):
            return {k: self._pin_tensors(v) for k, v in batch.items()}
        else:
            return batch

    def _transfer_tensors(self, batch):
        """Transfer tensors to target device with non-blocking option."""
        if self._transfer_to_device is None:
            return batch
        if isinstance(batch, torch.Tensor):
            return batch.to(self._transfer_to_device, non_blocking=self._non_blocking)
        elif isinstance(batch, tuple):
            return tuple(self._transfer_tensors(x) for x in batch)
        elif isinstance(batch, list):
            return [self._transfer_tensors(x) for x in batch]
        elif isinstance(batch, dict):
            return {k: self._transfer_tensors(v) for k, v in batch.items()}
        else:
            return batch

    def _prefetch_worker(self):
        """Background worker that prefetches batches into the queue."""
        try:
            for batch in self._source_iter:
                # Pin memory if requested (for faster GPU transfers)
                if self._pin_memory:
                    batch = self._pin_tensors(batch)
                # Transfer to device if requested (overlapped with GPU computation)
                if self._transfer_to_device is not None:
                    batch = self._transfer_tensors(batch)
                self._queue.put(batch)
        except Exception as e:  # noqa: BLE001
            self._exception = e
        finally:
            # Signal end of iteration
            self._queue.put(self._sentinel)

    def __iter__(self):
        return self

    def __next__(self):
        # Check for exception from worker thread
        if self._exception is not None:
            raise self._exception

        item = self._queue.get()

        if item is self._sentinel:
            # Re-check for exception in case it was set during final iteration
            if self._exception is not None:
                raise self._exception
            raise StopIteration

        return item

    def __del__(self):
        """Cleanup: ensure worker thread terminates."""
        # Worker is daemon thread, so it will terminate with the main process


def prefetch_loader(
    loader: StreamingDataLoader | WeightedStreamingDataLoader,
    prefetch_count: int = 2,
    pin_memory: bool = False,
    use_mp: bool = False,
    transfer_to_device: torch.device | None = None,
    non_blocking: bool = True,
) -> PrefetchIterator:
    """
    Create a prefetching iterator from a streaming data loader.

    This is a convenience function that wraps the loader's iterator with
    background prefetching for improved GPU utilization.

    Args:
        loader: StreamingDataLoader or WeightedStreamingDataLoader instance
        prefetch_count: Number of batches to prefetch (default: 2)
        pin_memory: If True, pin memory for faster GPU transfers
        use_mp: If True, use iter_with_mp() for multi-player values
        transfer_to_device: If set, transfer batches to this device in background.
            Combined with pin_memory=True and non_blocking=True, enables overlapped
            CPU-GPU transfers during GPU computation (10-20% speedup).
        non_blocking: If True, use non-blocking transfers (default: True)

    Returns:
        PrefetchIterator wrapping the loader's iterator

    Example:
        >>> loader = StreamingDataLoader(...)
        >>> device = torch.device('cuda')
        >>> for batch in prefetch_loader(loader, pin_memory=True, transfer_to_device=device):
        ...     # Batch is already on GPU, no .to(device) needed
        ...     train_step(batch)
    """
    if use_mp and hasattr(loader, 'iter_with_mp'):
        source_iter = loader.iter_with_mp()
    else:
        source_iter = iter(loader)

    return PrefetchIterator(
        source_iter,
        prefetch_count=prefetch_count,
        pin_memory=pin_memory,
        transfer_to_device=transfer_to_device,
        non_blocking=non_blocking,
    )
