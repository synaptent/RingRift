"""NPZ Combiner - Intelligent combination of multiple NPZ training files.

This module provides utilities for combining historical and fresh training
data with quality-aware weighting and config validation.

Features:
- Combines multiple NPZ files with freshness-based weighting
- Validates config compatibility (board type, player count, feature version)
- Preserves quality scores and metadata
- Supports sample deduplication by game_id

Usage:
    from app.training.npz_combiner import (
        combine_npz_files,
        NPZCombinerConfig,
        validate_npz_compatibility,
    )

    # Combine with freshness weighting
    result = combine_npz_files(
        input_paths=['historical.npz', 'fresh.npz'],
        output_path='combined.npz',
        config=NPZCombinerConfig(
            freshness_weight=2.0,  # Fresh data sampled 2x more
            min_quality_score=0.3,
            deduplicate=True,
        ),
    )
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.training.checked_games import MARKS, JoinedGames, file_problem
from app.training.data_quality import embed_checksums_in_save_kwargs, take_checksums

# Session 17.24: Default parallelism for NPZ loading
NPZ_LOAD_PARALLELISM = 4

from app.ai.feature_versions import (
    UnusableFeatureVersion,
    file_feature_version,
    refuse_feature_version_mix,
)

logger = logging.getLogger(__name__)


@dataclass
class NPZMetadata:
    """Extracted metadata from an NPZ file."""

    path: Path
    sample_count: int
    board_type: str | None = None
    num_players: int | None = None
    encoder_version: str | None = None
    feature_version: int | None = None
    in_channels: int | None = None
    spatial_size: int | None = None
    policy_size: int | None = None
    export_time: datetime | None = None
    newest_game_time: datetime | None = None
    heuristic_mode: str | None = None  # "full" or "fast"

    @property
    def config_key(self) -> str | None:
        """Return config key like 'hex8_2p'."""
        if self.board_type and self.num_players:
            return f"{self.board_type}_{self.num_players}p"
        return None

    @property
    def age_hours(self) -> float | None:
        """Age in hours since newest game."""
        if not self.newest_game_time:
            return None
        ts = self.newest_game_time
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        delta = datetime.now(tz=timezone.utc) - ts
        return delta.total_seconds() / 3600


@dataclass
class NPZCombinerConfig:
    """Configuration for NPZ combination."""

    # Freshness weighting: samples from fresher files are weighted higher
    freshness_weight: float = 1.0  # 1.0 = no weighting, 2.0 = fresh 2x more likely
    freshness_half_life_hours: float = 24.0  # Half-life for freshness decay

    # Quality filtering
    min_quality_score: float = 0.0  # 0-1, samples below this are excluded
    quality_weight: float = 1.0  # Weight samples by quality score

    # Deduplication
    deduplicate: bool = False  # Deduplicate by game_id if available
    prefer_fresh_duplicates: bool = True  # When deduplicating, keep fresher sample

    # Validation
    require_matching_config: bool = True  # All files must have same config_key
    require_matching_encoder: bool = True  # All files must have same encoder_version

    # Output limits
    max_samples: int | None = None  # Maximum samples in output
    target_fresh_ratio: float | None = None  # Target ratio of fresh samples (0-1)


@dataclass
class CombineResult:
    """Result of NPZ combination."""

    success: bool
    output_path: Path | None = None
    total_samples: int = 0
    samples_by_source: dict[str, int] = field(default_factory=dict)
    samples_excluded: int = 0  # Low quality or duplicates
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedNPZData:
    """Session 17.24: Holds data loaded from a single NPZ file for parallel loading."""

    path: Path
    arrays: dict[str, np.ndarray]
    quality_scores: np.ndarray | None
    game_ids: np.ndarray | None
    n_samples: int
    weight: float
    error: str | None = None
    has_checksums: bool = False


def _load_single_npz(
    path: Path,
    weight: float,
    need_game_ids: bool,
) -> LoadedNPZData:
    """Session 17.24: Load a single NPZ file for parallel processing.

    This function is designed to be called from a ThreadPoolExecutor
    to enable parallel I/O-bound NPZ loading.

    Args:
        path: Path to the NPZ file
        weight: Freshness weight for this file
        need_game_ids: Whether to extract game_ids for deduplication

    Returns:
        LoadedNPZData with all arrays and metadata
    """
    try:
        with np.load(path, allow_pickle=True) as data:
            # Extract all arrays into memory
            arrays = {key: data[key].copy() for key in data.files}
            has_checksums = take_checksums(arrays, path)

            # Get quality scores if available
            quality_scores = arrays.get("quality_score")

            # Get game IDs for deduplication if requested
            # (exporters write "game_ids"; older files use "game_id")
            game_ids = arrays.get("game_ids", arrays.get("game_id")) if need_game_ids else None

            # Get sample count from features or values
            if "features" in arrays:
                n_samples = len(arrays["features"])
            elif "values" in arrays:
                n_samples = len(arrays["values"])
            else:
                n_samples = 0

            return LoadedNPZData(
                path=path,
                arrays=arrays,
                quality_scores=quality_scores,
                game_ids=game_ids,
                n_samples=n_samples,
                weight=weight,
                has_checksums=has_checksums,
            )
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        logger.warning(f"Failed to load {path}: {e}")
        return LoadedNPZData(
            path=path,
            arrays={},
            quality_scores=None,
            game_ids=None,
            n_samples=0,
            weight=weight,
            error=str(e),
        )


def _parse_utc_timestamp(raw: Any) -> datetime | None:
    """Parse an ISO timestamp string or datetime into a UTC-aware datetime."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    if isinstance(raw, str):
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    return None


def extract_npz_metadata(npz_path: Path) -> NPZMetadata:
    """Extract metadata from an NPZ file.

    Args:
        npz_path: Path to NPZ file

    Returns:
        NPZMetadata with extracted information
    """
    path = Path(npz_path)

    embedded_board_type: str | None = None
    embedded_num_players: int | None = None

    with np.load(path, allow_pickle=True) as data:
        # Get sample count
        if "features" in data.files:
            sample_count = len(data["features"])
        elif "values" in data.files:
            sample_count = len(data["values"])
        else:
            sample_count = 0

        # Extract encoder info
        encoder_version = None
        if "encoder_version" in data.files:
            encoder_version = str(data["encoder_version"].item())
        elif "encoder_type" in data.files:
            encoder_version = str(data["encoder_type"].item())

        feature_version = file_feature_version(path)

        # Extract dimensions
        in_channels = None
        if "in_channels" in data.files:
            in_channels = int(data["in_channels"].item())
        elif "features" in data.files and data["features"].ndim >= 2:
            in_channels = int(data["features"].shape[1])

        spatial_size = None
        if "spatial_size" in data.files:
            spatial_size = int(data["spatial_size"].item())

        policy_size = None
        if "policy_size" in data.files:
            policy_size = int(data["policy_size"].item())

        # Extract heuristic mode
        heuristic_mode = None
        if "heuristic_mode" in data.files:
            heuristic_mode = str(data["heuristic_mode"].item())

        if "board_type" in data.files:
            embedded_board_type = str(data["board_type"].item()).lower()
        if "num_players" in data.files:
            try:
                embedded_num_players = int(data["num_players"].item())
            except (TypeError, ValueError):
                embedded_num_players = None

        # Extract timestamps from metadata dict
        export_time = None
        newest_game_time = None
        if "metadata" in data.files:
            try:
                metadata = data["metadata"].item()
                if isinstance(metadata, dict):
                    export_time = _parse_utc_timestamp(metadata.get("export_time"))
                    newest_game_time = _parse_utc_timestamp(metadata.get("newest_game_time"))
                    if embedded_board_type is None and metadata.get("board_type"):
                        embedded_board_type = str(metadata["board_type"]).lower()
                    if embedded_num_players is None and metadata.get("num_players") is not None:
                        embedded_num_players = int(metadata["num_players"])
            except (TypeError, ValueError, KeyError, AttributeError):
                pass

    # Extract config from filename, falling back to embedded metadata
    board_type = None
    num_players = None
    name = path.stem.lower()
    for bt in ["hex8", "hexagonal", "square8", "square19"]:
        if bt in name:
            board_type = bt
            break
    for np_ in [2, 3, 4]:
        if f"{np_}p" in name:
            num_players = np_
            break
    if board_type is None:
        board_type = embedded_board_type
    if num_players is None:
        num_players = embedded_num_players

    return NPZMetadata(
        path=path,
        sample_count=sample_count,
        board_type=board_type,
        num_players=num_players,
        encoder_version=encoder_version,
        feature_version=feature_version,
        in_channels=in_channels,
        spatial_size=spatial_size,
        policy_size=policy_size,
        export_time=export_time,
        newest_game_time=newest_game_time,
        heuristic_mode=heuristic_mode,
    )


def validate_npz_compatibility(
    metadata_list: list[NPZMetadata],
    config: NPZCombinerConfig,
) -> tuple[bool, str | None]:
    """Validate that NPZ files are compatible for combination.

    Args:
        metadata_list: List of NPZMetadata to validate
        config: Combiner configuration

    Returns:
        (is_valid, error_message)
    """
    if len(metadata_list) < 2:
        return True, None

    first = metadata_list[0]

    for meta in metadata_list[1:]:
        # Check config compatibility
        if config.require_matching_config and first.config_key != meta.config_key:
            return False, (
                f"Config mismatch: {first.path.name} is {first.config_key}, "
                f"{meta.path.name} is {meta.config_key}"
            )

        try:
            refuse_feature_version_mix(
                first.feature_version, meta.feature_version, f"{first.path.name} and {meta.path.name}")
        except ValueError as exc:
            return False, str(exc)

        # Check encoder compatibility
        if config.require_matching_encoder and first.encoder_version != meta.encoder_version:
            return False, (
                f"Encoder mismatch: {first.path.name} uses {first.encoder_version}, "
                f"{meta.path.name} uses {meta.encoder_version}"
            )

        # Check dimension compatibility
        if first.in_channels and meta.in_channels and first.in_channels != meta.in_channels:
            return False, (
                f"Channel mismatch: {first.path.name} has {first.in_channels} channels, "
                f"{meta.path.name} has {meta.in_channels} channels"
            )

        if first.spatial_size and meta.spatial_size and first.spatial_size != meta.spatial_size:
            return False, (
                f"Spatial size mismatch: {first.path.name} has {first.spatial_size}, "
                f"{meta.path.name} has {meta.spatial_size}"
            )

        if first.policy_size and meta.policy_size and first.policy_size != meta.policy_size:
            return False, (
                f"Policy size mismatch: {first.path.name} has {first.policy_size}, "
                f"{meta.path.name} has {meta.policy_size}"
            )

    return True, None


def _calculate_freshness_weight(
    age_hours: float | None,
    config: NPZCombinerConfig,
) -> float:
    """Calculate sampling weight based on freshness.

    Uses exponential decay with configurable half-life.

    Args:
        age_hours: Age of data in hours (None = unknown)
        config: Combiner configuration

    Returns:
        Weight multiplier (1.0 = normal, higher = more likely to sample)
    """
    if age_hours is None or not math.isfinite(age_hours):
        return 1.0  # Unknown or non-finite age = neutral weight

    if not math.isfinite(config.freshness_weight) or config.freshness_weight <= 1.0:
        return 1.0  # No freshness weighting

    half_life = config.freshness_half_life_hours
    if not math.isfinite(half_life) or half_life <= 0.0:
        return 1.0

    # Clamp negative ages (future clock skew) to 0 so exponent never overflows
    clamped_age = max(0.0, age_hours)
    # Exponential decay: fresh data (age=0) gets full freshness_weight,
    # data at half_life age gets weight = 1.0
    decay = clamped_age / half_life
    exponent = max(-100.0, 1.0 - decay)
    weight = config.freshness_weight ** exponent

    return max(1.0, weight)  # Never weight below 1.0


def combine_npz_files(
    input_paths: list[str | Path],
    output_path: str | Path,
    config: NPZCombinerConfig | None = None,
) -> CombineResult:
    """Combine multiple NPZ files with quality-aware weighting.

    Args:
        input_paths: List of input NPZ file paths
        output_path: Path for combined output file
        config: Combination configuration

    Returns:
        CombineResult with combination details
    """
    config = config or NPZCombinerConfig()
    output_path = Path(output_path)

    # Extract metadata from all files
    metadata_list = []
    left_out: dict[str, str] = {}  # Path of each source that can't be used, and why
    for path in input_paths:
        try:
            meta = extract_npz_metadata(Path(path))
            metadata_list.append(meta)
            logger.info(
                f"Found {meta.sample_count} samples in {meta.path.name} "
                f"(age: {meta.age_hours:.1f}h)" if meta.age_hours else
                f"Found {meta.sample_count} samples in {meta.path.name}"
            )
        except UnusableFeatureVersion as e:
            return CombineResult(success=False, error=str(e))
        except (OSError, ValueError, zipfile.BadZipFile) as e:
            logger.warning(f"Failed to read {path}: {e}")
            left_out[str(path)] = str(e)

    if not metadata_list:
        return CombineResult(
            success=False,
            error="No valid NPZ files found",
            metadata={"sources_left_out": left_out},
        )

    # Validate compatibility
    is_valid, error = validate_npz_compatibility(metadata_list, config)
    if not is_valid:
        return CombineResult(
            success=False,
            error=error,
        )

    # Calculate per-file sampling weights
    file_weights = {}
    for meta in metadata_list:
        weight = _calculate_freshness_weight(meta.age_hours, config)
        file_weights[str(meta.path)] = weight
        if weight > 1.0:
            logger.info(f"{meta.path.name}: freshness weight = {weight:.2f}x")

    # Session 17.24: Parallel NPZ loading for improved throughput
    # Load all files in parallel, then process sequentially for deduplication
    core_per_sample_keys = frozenset(
        {"features", "globals", "values", "policy_indices", "policy_values"}
    )
    per_sample_arrays: dict[str, list[np.ndarray]] = {}
    metadata_arrays: dict[str, np.ndarray] = {}
    samples_by_source: dict[str, int] = {}
    samples_excluded = 0
    contributing_shards = 0
    expected_total_samples = 0
    seen_game_ids: set[str] = set()
    joined = JoinedGames()

    # Prepare loading tasks
    load_tasks = [
        (meta.path, file_weights[str(meta.path)], config.deduplicate)
        for meta in metadata_list
    ]

    # Load NPZ files in parallel (I/O-bound operation)
    loaded_data: list[LoadedNPZData] = []
    num_files = len(load_tasks)
    parallelism = min(NPZ_LOAD_PARALLELISM, num_files)

    if num_files > 1 and parallelism > 1:
        logger.info(f"Loading {num_files} NPZ files with parallelism={parallelism}")
        with ThreadPoolExecutor(max_workers=parallelism) as executor:
            futures = {
                executor.submit(_load_single_npz, path, weight, need_ids): path
                for path, weight, need_ids in load_tasks
            }
            for future in as_completed(futures):
                result = future.result()
                if result.error is None:
                    loaded_data.append(result)
                else:
                    left_out[str(result.path)] = result.error
    else:
        # Single file or no parallelism - load directly
        for path, weight, need_ids in load_tasks:
            result = _load_single_npz(path, weight, need_ids)
            if result.error is None:
                loaded_data.append(result)
            else:
                left_out[str(result.path)] = result.error

    if not loaded_data:
        return CombineResult(
            success=False,
            error="Failed to load any NPZ files: " + "; ".join(left_out.values()),
            metadata={"sources_left_out": left_out},
        )
    metadata_list = [meta for meta in metadata_list if str(meta.path) not in left_out]

    # Sort loaded files for deterministic deduplication.
    # When prefer_fresh_duplicates is enabled, process fresher files first so their
    # samples win duplicate game_id collisions (e.g. ['historical.npz', 'fresh.npz']).
    path_order = {meta.path: i for i, meta in enumerate(metadata_list)}
    meta_by_path = {meta.path: meta for meta in metadata_list}
    if config.deduplicate and config.prefer_fresh_duplicates:
        def _freshness_sort_key(item: LoadedNPZData) -> tuple[int, float, int]:
            meta = meta_by_path.get(item.path)
            ts = meta.newest_game_time if meta is not None else None
            if ts is not None:
                ts_utc = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
                return (0, -ts_utc.timestamp(), path_order.get(item.path, len(metadata_list)))
            return (1, -item.weight, path_order.get(item.path, len(metadata_list)))

        loaded_data.sort(key=_freshness_sort_key)
    else:
        loaded_data.sort(key=lambda x: path_order.get(x.path, len(metadata_list)))

    # Process loaded data sequentially (deduplication requires order)
    for npz_data in loaded_data:
        path = npz_data.path
        weight = npz_data.weight
        arrays = npz_data.arrays
        quality_scores = npz_data.quality_scores
        game_ids = npz_data.game_ids
        n_samples = npz_data.n_samples

        # Reject internally misaligned core arrays before slicing or merging
        for core_key in core_per_sample_keys:
            if core_key in arrays:
                arr = arrays[core_key]
                if arr.ndim < 1 or arr.shape[0] != n_samples:
                    return CombineResult(
                        success=False,
                        error=(
                            f"Misaligned core array '{core_key}' in {path.name}: "
                            f"shape={arr.shape}, expected leading dimension {n_samples}"
                        ),
                        samples_by_source=samples_by_source,
                        samples_excluded=samples_excluded,
                        metadata={"sources_left_out": left_out},
                    )
        if quality_scores is not None and (quality_scores.ndim < 1 or quality_scores.shape[0] != n_samples):
            return CombineResult(
                success=False,
                error=(
                    f"Misaligned quality_score array in {path.name}: "
                    f"shape={quality_scores.shape}, expected leading dimension {n_samples}"
                ),
                samples_by_source=samples_by_source,
                samples_excluded=samples_excluded,
                metadata={"sources_left_out": left_out},
            )
        if game_ids is not None and (game_ids.ndim < 1 or game_ids.shape[0] != n_samples):
            return CombineResult(
                success=False,
                error=(
                    f"Misaligned game_id array in {path.name}: "
                    f"shape={game_ids.shape}, expected leading dimension {n_samples}"
                ),
                samples_by_source=samples_by_source,
                samples_excluded=samples_excluded,
                metadata={"sources_left_out": left_out},
            )

        # Build mask for samples to include
        include_mask = joined.add(path.name, arrays, n_samples)

        # Filter by quality
        if quality_scores is not None and config.min_quality_score > 0:
            include_mask &= (quality_scores >= config.min_quality_score)

        # Deduplicate (must be sequential to track seen_game_ids)
        # A game has one row per sampled move: drop it only if an earlier file
        # already supplied it, never against its own rows or excluded rows.
        if game_ids is not None:
            row_ids = [str(gid) for gid in game_ids]
            include_mask &= np.array([gid not in seen_game_ids for gid in row_ids], dtype=bool)
            seen_game_ids.update(
                gid for gid, keep in zip(row_ids, include_mask, strict=True) if keep
            )

        # Count exclusions
        n_excluded = n_samples - int(np.sum(include_mask))
        samples_excluded += n_excluded

        # Apply freshness weighting via oversampling
        include_indices = np.where(include_mask)[0]
        if weight > 1.0 and len(include_indices) > 0:
            # Duplicate included indices by weight
            n_to_sample = int(len(include_indices) * weight)
            rng = np.random.default_rng()
            sampled_indices = rng.choice(
                include_indices,
                size=min(n_to_sample, len(include_indices) * 3),  # Cap at 3x
                replace=True,
            )
        else:
            sampled_indices = include_indices

        samples_by_source[path.name] = len(sampled_indices)

        # Collect metadata from non-per-sample arrays (first file wins)
        for key, arr in arrays.items():
            if key in MARKS or key == "metadata":
                continue
            is_per_sample = arr.ndim >= 1 and arr.shape[0] == n_samples
            if not is_per_sample:
                metadata_arrays.setdefault(key, arr)

        if len(sampled_indices) == 0:
            continue

        contributing_shards += 1
        expected_total_samples += len(sampled_indices)

        # Collect per-sample slices from contributing shards
        for key, arr in arrays.items():
            if key in MARKS or key == "metadata":
                continue
            if arr.ndim >= 1 and arr.shape[0] == n_samples:
                per_sample_arrays.setdefault(key, []).append(arr[sampled_indices])

    if contributing_shards == 0 or expected_total_samples == 0:
        return CombineResult(
            success=False,
            error="No samples survived filtering/deduplication",
            samples_by_source=samples_by_source,
            samples_excluded=samples_excluded,
            metadata={"sources_left_out": left_out},
        )

    # Concatenate per-sample arrays while enforcing cross-shard alignment and shape compatibility
    save_kwargs: dict[str, Any] = dict(metadata_arrays)
    combined_per_sample_keys: set[str] = set()

    for key, chunks in per_sample_arrays.items():
        if len(chunks) != contributing_shards:
            if key in core_per_sample_keys:
                return CombineResult(
                    success=False,
                    error=(
                        f"Required column '{key}' missing from some contributing shards "
                        f"({len(chunks)}/{contributing_shards})"
                    ),
                    samples_by_source=samples_by_source,
                    samples_excluded=samples_excluded,
                    metadata={"sources_left_out": left_out},
                )
            logger.warning(
                "Dropping optional per-sample column '%s' present in only %d/%d "
                "contributing shards to prevent row misalignment",
                key,
                len(chunks),
                contributing_shards,
            )
            continue

        if len(chunks) > 1:
            try:
                combined = np.concatenate(chunks, axis=0)
            except ValueError as exc:
                return CombineResult(
                    success=False,
                    error=f"Incompatible shapes while concatenating column '{key}': {exc}",
                    samples_by_source=samples_by_source,
                    samples_excluded=samples_excluded,
                    metadata={"sources_left_out": left_out},
                )
        else:
            combined = chunks[0]

        save_kwargs[key] = combined
        combined_per_sample_keys.add(key)

    total_samples = expected_total_samples

    # Apply max_samples limit strictly to aligned per-sample columns
    if config.max_samples is not None and config.max_samples > 0 and total_samples > config.max_samples:
        rng = np.random.default_rng()
        keep_indices = rng.choice(
            total_samples,
            size=config.max_samples,
            replace=False,
        )
        keep_indices.sort()

        for key in combined_per_sample_keys:
            save_kwargs[key] = save_kwargs[key][keep_indices]

        samples_excluded += total_samples - config.max_samples
        total_samples = config.max_samples

    for name in MARKS:  # So far those of the first file
        save_kwargs.pop(name, None)
    save_kwargs.update(joined.marks())

    # Update metadata (serialize newest_game_time as ISO-8601 UTC string for clean round-trips)
    first_meta = metadata_list[0]
    newest_times = [
        (m.newest_game_time if m.newest_game_time.tzinfo is not None else m.newest_game_time.replace(tzinfo=timezone.utc))
        for m in metadata_list
        if m.newest_game_time is not None
    ]
    newest_game_time_iso = max(newest_times).isoformat() if newest_times else None
    save_kwargs["metadata"] = np.asarray({
        "export_time": datetime.now(tz=timezone.utc).isoformat(),
        "newest_game_time": newest_game_time_iso,
        "game_count": None,  # Unknown after combination
        "sample_count": total_samples,
        "source_files": [str(m.path) for m in metadata_list],
        "sources_left_out": left_out,
        "combination_config": {
            "freshness_weight": config.freshness_weight,
            "min_quality_score": config.min_quality_score,
        },
    })

    if any(item.has_checksums for item in loaded_data):
        save_kwargs = embed_checksums_in_save_kwargs(save_kwargs)

    # Ensure output directory exists and write atomically via sibling temp .npz file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=".tmp.npz",
        dir=str(output_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(tmp_path, **save_kwargs)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    logger.info(
        f"Combined {total_samples} samples from {len(metadata_list)} files → {output_path}"
        + (f" ({len(left_out)} left out)" if left_out else "")
    )

    return CombineResult(
        success=True,
        output_path=output_path,
        total_samples=total_samples,
        samples_by_source=samples_by_source,
        samples_excluded=samples_excluded,
        metadata={
            "config_key": first_meta.config_key,
            "encoder_version": first_meta.encoder_version,
            "source_count": len(metadata_list),
            "sources_left_out": left_out,
        },
    )


def discover_and_combine_for_config(
    config_key: str,
    output_path: str | Path,
    data_dirs: list[str | Path] | None = None,
    combiner_config: NPZCombinerConfig | None = None,
) -> CombineResult:
    """Discover all NPZ files for a config and combine them.

    Args:
        config_key: Config key (e.g., 'hex8_2p')
        output_path: Path for combined output file
        data_dirs: Directories to search (default: data/training, data/exports)
        combiner_config: Combination configuration

    Returns:
        CombineResult with combination details
    """
    from pathlib import Path

    if data_dirs is None:
        ai_service_root = Path(__file__).resolve().parents[2]
        data_dirs = [
            ai_service_root / "data" / "training",
            ai_service_root / "data" / "exports",
        ]

    # Discover matching NPZ files (excluding output_path to prevent self-ingestion)
    resolved_output = Path(output_path).resolve()
    input_paths = []
    for data_dir in data_dirs:
        data_dir = Path(data_dir)
        if not data_dir.exists():
            continue

        for npz_path in data_dir.glob("**/*.npz"):
            if npz_path.resolve() == resolved_output:
                continue
            name = npz_path.stem.lower()
            if config_key.lower() in name:
                input_paths.append(npz_path)

    if not input_paths:
        return CombineResult(
            success=False,
            error=f"No NPZ files found for config {config_key}",
        )

    # One file without the mark would make training refuse the whole
    problems = {path: problem for path in input_paths if (problem := file_problem(path))}
    if problems:
        path, problem = next(iter(problems.items()))
        logger.warning(f"Left out {len(problems)} of {len(input_paths)} files for {config_key}, such as {path}: {problem}")
        input_paths = [path for path in input_paths if path not in problems]
        if not input_paths:
            return CombineResult(
                success=False,
                error=f"None of the {len(problems)} NPZ files for config {config_key} can be used for training, "
                f"such as {path}: {problem}",
            )

    # Sort by modification time (newest first)
    input_paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    logger.info(f"Found {len(input_paths)} NPZ files for {config_key}")

    return combine_npz_files(
        input_paths=input_paths,
        output_path=output_path,
        config=combiner_config,
    )
