"""Training data validation utilities.

Extracted from train.py to reduce complexity and improve testability.
These functions handle pre-training validation of data quality and freshness.

Usage:
    from app.training.train_validation import (
        validate_training_data_freshness,
        validate_training_data_files,
        validate_data_checksums,
    )

    # Check data freshness
    validate_training_data_freshness(
        board_type="square8",
        num_players=2,
        max_age_hours=1.0,
    )

    # Validate data files
    validate_training_data_files(
        data_paths=["data/training/sq8_2p.npz"],
        fail_on_invalid=True,
    )
"""

from __future__ import annotations

import importlib.util
import logging
import math
import os
from dataclasses import dataclass

from app.training.data_quality import verify_npz_checksums
from app.utils.parallel_defaults import maybe_parallel_map

logger = logging.getLogger(__name__)

# Lazy import flags
_HAS_FRESHNESS_CHECK = None
_HAS_DATA_VALIDATION = None
_HAS_STRUCTURE_VALIDATION = None


def _check_freshness_available() -> bool:
    """Check if freshness check module is available."""
    global _HAS_FRESHNESS_CHECK
    if _HAS_FRESHNESS_CHECK is None:
        _HAS_FRESHNESS_CHECK = (
            importlib.util.find_spec("app.coordination.training_freshness") is not None
        )
    return _HAS_FRESHNESS_CHECK


def _check_validation_available() -> bool:
    """Check if data validation module is available."""
    global _HAS_DATA_VALIDATION
    if _HAS_DATA_VALIDATION is None:
        _HAS_DATA_VALIDATION = (
            importlib.util.find_spec("app.training.data_validation") is not None
        )
    return _HAS_DATA_VALIDATION


def _check_structure_available() -> bool:
    """Check if NPZ structure validation module is available."""
    global _HAS_STRUCTURE_VALIDATION
    if _HAS_STRUCTURE_VALIDATION is None:
        _HAS_STRUCTURE_VALIDATION = (
            importlib.util.find_spec("app.training.npz_structure_validation") is not None
        )
    return _HAS_STRUCTURE_VALIDATION


@dataclass
class FreshnessResult:
    """Result of data freshness check."""

    is_fresh: bool
    data_age_hours: float
    games_available: int
    message: str


@dataclass
class ValidationResult:
    """Result of data validation."""

    valid: bool
    total_samples: int
    samples_with_issues: int
    issues: list[str]


@dataclass
class StructureValidationResult:
    """Result of NPZ structure validation."""

    valid: bool
    sample_count: int
    array_shapes: dict[str, tuple]
    errors: list[str]


@dataclass
class DataValidationResult:
    """Combined result of all training data validation checks.

    This aggregates results from freshness, structure, content, and checksum
    validation into a single result object.
    """

    all_valid: bool
    freshness: FreshnessResult | None = None
    structure_results: dict[str, StructureValidationResult] | None = None
    file_validations: list[ValidationResult] | None = None
    checksum_results: dict[str, tuple[bool, list[str]]] | None = None
    errors: list[str] | None = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


def validate_training_data_freshness(
    board_type: str,
    num_players: int,
    max_age_hours: float = 1.0,
    allow_stale: bool = False,
    emit_events: bool = True,
) -> FreshnessResult:
    """Validate that training data is fresh enough for training.

    Args:
        board_type: Board type (e.g., "square8")
        num_players: Number of players
        max_age_hours: Maximum acceptable data age in hours
        allow_stale: If True, warn but don't fail on stale data
        emit_events: If True, emit TRAINING_BLOCKED_BY_QUALITY on stale data

    Returns:
        FreshnessResult with freshness status

    Raises:
        ValueError: If data is stale and allow_stale is False
    """
    if (
        not isinstance(max_age_hours, (int, float))
        or isinstance(max_age_hours, bool)
        or not math.isfinite(max_age_hours)
        or max_age_hours <= 0.0
    ):
        raise ValueError(f"max_age_hours must be positive and finite, got {max_age_hours!r}")

    if not _check_freshness_available():
        logger.warning("Data freshness check module not available - skipping")
        return FreshnessResult(
            is_fresh=True,
            data_age_hours=0.0,
            games_available=0,
            message="Freshness check skipped (module unavailable)",
        )

    from app.coordination.training_freshness import check_freshness_sync

    logger.info(f"Checking training data freshness (max_age={max_age_hours}h)...")

    try:
        freshness_result = check_freshness_sync(
            board_type=board_type,
            num_players=num_players,
            max_age_hours=max_age_hours,
        )

        if freshness_result.is_fresh:
            msg = (
                f"Training data is fresh: {freshness_result.games_available} games, "
                f"age={freshness_result.data_age_hours:.1f}h"
            )
            logger.info(msg)
            return FreshnessResult(
                is_fresh=True,
                data_age_hours=freshness_result.data_age_hours,
                games_available=freshness_result.games_available,
                message=msg,
            )

        # Data is stale
        msg = (
            f"Training data is stale: age={freshness_result.data_age_hours:.1f}h "
            f"(threshold={max_age_hours}h), games={freshness_result.games_available}"
        )

        if allow_stale:
            logger.warning(msg)
            logger.warning(
                "Proceeding with stale data (--allow-stale-data specified). "
                "Consider running data sync: python scripts/run_training_loop.py --sync-only"
            )
            return FreshnessResult(
                is_fresh=False,
                data_age_hours=freshness_result.data_age_hours,
                games_available=freshness_result.games_available,
                message=f"{msg} (allowed)",
            )

        # Emit event if requested
        if emit_events:
            _emit_training_blocked_event(
                board_type=board_type,
                num_players=num_players,
                data_age_hours=freshness_result.data_age_hours,
                threshold_hours=max_age_hours,
                games_available=freshness_result.games_available,
            )

        # Fail on stale data
        raise ValueError(
            f"{msg}. Use --allow-stale-data to proceed anyway, or "
            "run data sync: python scripts/run_training_loop.py --sync-only"
        )

    except ValueError:
        raise
    except (ImportError, OSError, RuntimeError, TypeError, KeyError, AttributeError) as e:
        logger.warning(f"Data freshness check failed: {e}")
        return FreshnessResult(
            is_fresh=True,  # Assume fresh on error
            data_age_hours=0.0,
            games_available=0,
            message=f"Freshness check failed: {e}",
        )


def _emit_training_blocked_event(
    board_type: str,
    num_players: int,
    data_age_hours: float,
    threshold_hours: float,
    games_available: int,
) -> None:
    """Emit TRAINING_BLOCKED_BY_QUALITY event."""
    try:
        from app.coordination.event_router import DataEventType, get_event_bus

        config_key = f"{board_type}_{num_players}p"
        bus = get_event_bus()
        if bus:
            bus.emit(DataEventType.TRAINING_BLOCKED_BY_QUALITY, {
                "config_key": config_key,
                "reason": "stale_data",
                "data_age_hours": data_age_hours,
                "threshold_hours": threshold_hours,
                "games_available": games_available,
            })
            logger.info(
                f"Emitted TRAINING_BLOCKED_BY_QUALITY for {config_key} "
                f"(age={data_age_hours:.1f}h)"
            )
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as e:
        logger.debug(f"Failed to emit training blocked event: {e}")


def _validate_single_file(path: str) -> tuple[str, ValidationResult]:
    """Validate a single NPZ file (helper for parallel execution).

    Jan 12, 2026: Extracted for parallel validation in validate_training_data_files().

    Args:
        path: Path to NPZ file

    Returns:
        Tuple of (path, ValidationResult)
    """
    from app.training.data_validation import validate_npz_file

    try:
        result = validate_npz_file(path)
        raw_issues = list(result.issues) if hasattr(result, 'issues') else []
        return (path, ValidationResult(
            valid=result.valid,
            total_samples=result.total_samples,
            samples_with_issues=result.samples_with_issues,
            issues=[str(issue) for issue in raw_issues],
        ))
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as e:
        return (path, ValidationResult(
            valid=False,
            total_samples=0,
            samples_with_issues=0,
            issues=[f"Validation error: {e}"],
        ))


def validate_training_data_files(
    data_paths: list[str],
    fail_on_invalid: bool = False,
) -> list[ValidationResult]:
    """Validate training data files for corruption or issues.

    Jan 12, 2026: Now uses parallel execution for file validation.
    Use RINGRIFT_FORCE_SEQUENTIAL=true to disable for debugging.

    Args:
        data_paths: List of paths to .npz files
        fail_on_invalid: If True, raise on validation failure

    Returns:
        List of ValidationResult for each file

    Raises:
        ValueError: If fail_on_invalid is True and any file fails validation
    """
    if not _check_validation_available():
        logger.warning("Data validation module not available")
        return []

    non_empty_paths = [os.fspath(p) for p in data_paths if p]
    if not non_empty_paths:
        return []

    valid_paths = [p for p in non_empty_paths if os.path.exists(p)]
    missing_paths = [p for p in non_empty_paths if not os.path.exists(p)]

    results: list[ValidationResult] = []
    any_failed = False

    for missing_path in missing_paths:
        logger.warning(f"  ✗ {missing_path}: file not found")
        results.append(ValidationResult(
            valid=False,
            total_samples=0,
            samples_with_issues=0,
            issues=[f"File not found: {missing_path}"],
        ))
        any_failed = True

    if valid_paths:
        logger.info(f"Validating {len(valid_paths)} training data file(s) (parallel)...")

        # Validate files in parallel (I/O-bound)
        # maybe_parallel_map falls back to sequential if < 4 files or RINGRIFT_FORCE_SEQUENTIAL
        path_results = maybe_parallel_map(
            _validate_single_file,
            valid_paths,
            parallel_threshold=4,
            use_processes=False,  # Threads for I/O-bound NPZ loading
        )

        # Collect results and log
        for path, vr in path_results:
            results.append(vr)

            if vr.valid:
                logger.info(f"  ✓ {path}: {vr.total_samples} samples OK")
            else:
                logger.warning(
                    f"  ✗ {path}: {len(vr.issues)} issues in "
                    f"{vr.samples_with_issues}/{vr.total_samples} samples"
                )
                for issue in vr.issues[:5]:
                    logger.warning(f"    - {issue}")
                if len(vr.issues) > 5:
                    logger.warning(f"    ... and {len(vr.issues) - 5} more issues")
                any_failed = True

    if any_failed and fail_on_invalid:
        raise ValueError(
            "Training data validation failed. Set fail_on_invalid=False "
            "to proceed despite validation issues (not recommended)."
        )

    return results


def validate_data_checksums(
    data_paths: list[str],
    fail_on_mismatch: bool = True,
) -> dict[str, tuple[bool, list[str]]]:
    """Compare the training data with the checksums that its export stored. The only check of this kind.

    Files without checksums, or of another type than .npz, can't be checked. Each is named in a warning.

    Args:
        data_paths: Paths of all files that training will read
        fail_on_mismatch: If False, only warn (a person asked for it, see --allow-checksum-mismatch)

    Returns:
        Dict mapping path to (valid, errors) tuple, for .npz files

    Raises:
        ValueError: If fail_on_mismatch is True and a file is missing or doesn't fit its checksums
    """
    paths = [os.fspath(path) for path in data_paths if path]
    results: dict[str, tuple[bool, list[str]]] = {}
    to_check = []
    for path in dict.fromkeys(paths):
        if not os.path.exists(path):
            results[path] = (False, ["File not found"])
        elif path.endswith(".npz"):
            to_check.append(path)
        else:
            logger.warning(f"{path} was not checked for damage: only .npz files have checksums")

    if to_check:
        size_mb = sum(map(os.path.getsize, to_check)) / (1024 * 1024)
        logger.info(f"Checking {len(to_check)} training file(s) for damage ({size_mb:.0f} MB)...")
    checked = maybe_parallel_map(
        verify_npz_checksums,
        to_check,
        parallel_threshold=4,
        use_processes=False,  # Threads, as reading and hashing let others run
    ) if to_check else []
    for path, (valid, computed, errors) in zip(to_check, checked, strict=True):
        results[path] = (valid, errors)
        if valid and computed:
            logger.info(f"  {path}: all {len(computed)} columns fit their checksums")
        elif valid:
            logger.warning(f"{path} was not checked for damage: it has no checksums")

    problems = [f"{path}: {'; '.join(errors)}" for path, (valid, errors) in results.items() if not valid]
    if problems:
        message = "Training data checksum verification failed.\n  " + "\n  ".join(problems)
        if fail_on_mismatch:
            raise ValueError(
                f"{message}\nThe data may be damaged, so it needs a new export or a new copy. "
                "To train on it all the same, start with --allow-checksum-mismatch."
            )
        logger.warning(f"{message}\nTraining goes on, as --allow-checksum-mismatch was given.")
    return results


def _validate_single_structure(args: tuple[str, bool]) -> tuple[str, StructureValidationResult]:
    """Validate structure of a single NPZ file (helper for parallel execution).

    Jan 12, 2026: Extracted for parallel validation in validate_npz_structure_files().

    Args:
        args: Tuple of (path, require_policy)

    Returns:
        Tuple of (path, StructureValidationResult)
    """
    from pathlib import Path

    from app.training.npz_structure_validation import validate_npz_structure

    path, require_policy = args

    try:
        struct_result = validate_npz_structure(Path(path), require_policy=require_policy)
        return (path, StructureValidationResult(
            valid=struct_result.valid,
            sample_count=getattr(struct_result, 'sample_count', 0),
            array_shapes=dict(getattr(struct_result, 'array_shapes', {})),
            errors=list(getattr(struct_result, 'errors', [])),
        ))
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as e:
        return (path, StructureValidationResult(
            valid=False,
            sample_count=0,
            array_shapes={},
            errors=[f"Structure validation error: {e}"],
        ))


def validate_npz_structure_files(
    data_paths: list[str],
    require_policy: bool = True,
    fail_on_invalid: bool = False,
) -> dict[str, StructureValidationResult]:
    """Validate NPZ file structure for corruption or dimension issues.

    This validation catches issues like rsync --partial creating files with
    unreasonable dimensions (e.g., 22 billion elements instead of 6.3 million).

    Jan 12, 2026: Now uses parallel execution for structure validation.
    Use RINGRIFT_FORCE_SEQUENTIAL=true to disable for debugging.

    Args:
        data_paths: List of paths to .npz files
        require_policy: If True, require policy arrays to be present
        fail_on_invalid: If True, raise on validation failure

    Returns:
        Dict mapping path to StructureValidationResult

    Raises:
        ValueError: If fail_on_invalid is True and any file fails validation
    """
    if not _check_structure_available():
        logger.debug("NPZ structure validation module not available")
        return {}

    non_empty_paths = [os.fspath(p) for p in data_paths if p]
    if not non_empty_paths:
        return {}

    valid_paths = [p for p in non_empty_paths if os.path.exists(p)]
    missing_paths = [p for p in non_empty_paths if not os.path.exists(p)]

    results: dict[str, StructureValidationResult] = {}
    any_failed = False

    for missing_path in missing_paths:
        logger.error(f"  ✗ {missing_path}: file not found")
        results[missing_path] = StructureValidationResult(
            valid=False,
            sample_count=0,
            array_shapes={},
            errors=[f"File not found: {missing_path}"],
        )
        any_failed = True

    if valid_paths:
        logger.info(f"Validating NPZ structure for {len(valid_paths)} file(s) (parallel)...")

        # Validate structure in parallel (I/O-bound)
        # Pass require_policy with each path as a tuple
        path_args = [(p, require_policy) for p in valid_paths]
        path_results = maybe_parallel_map(
            _validate_single_structure,
            path_args,
            parallel_threshold=4,
            use_processes=False,  # Threads for I/O-bound NPZ loading
        )

        # Collect results and log
        for path, result in path_results:
            results[path] = result

            if result.valid:
                logger.info(
                    f"  ✓ {path}: {result.sample_count} samples, "
                    f"{len(result.array_shapes)} arrays"
                )
            else:
                logger.error(f"  ✗ {path}: CORRUPTED")
                for error in result.errors:
                    logger.error(f"    - {error}")
                any_failed = True

    if any_failed and fail_on_invalid:
        raise ValueError(
            "NPZ structure validation FAILED - files may be corrupted. "
            "Do NOT proceed with training. Check rsync/transfer logs for issues."
        )

    return results


def validate_training_data(
    data_paths: list[str],
    board_type: str | None = None,
    num_players: int | None = None,
    check_freshness: bool = True,
    check_structure: bool = True,
    check_content: bool = True,
    check_checksums: bool = True,
    max_data_age_hours: float = 1.0,
    allow_stale_data: bool = False,
    fail_on_invalid: bool = False,
) -> DataValidationResult:
    """Unified validation of all training data quality checks.

    This function orchestrates freshness, structure, content, and checksum
    validation into a single call, returning a combined result.

    Args:
        data_paths: List of paths to .npz training data files.
        board_type: Board type for freshness check (e.g., "square8").
            Required if check_freshness is True.
        num_players: Number of players for freshness check.
            Required if check_freshness is True.
        check_freshness: If True, validate data freshness.
        check_structure: If True, validate NPZ file structure.
        check_content: If True, validate data content (policy sums, values).
        check_checksums: If True, verify embedded checksums.
        max_data_age_hours: Maximum acceptable data age in hours.
        allow_stale_data: If True, warn but don't fail on stale data.
        fail_on_invalid: If True, raise on any validation failure.

    Returns:
        DataValidationResult with aggregated results from all checks.

    Raises:
        ValueError: If fail_on_invalid is True and any validation fails.

    Example:
        >>> from app.training.train_validation import validate_training_data
        >>> result = validate_training_data(
        ...     data_paths=["data/training/sq8_2p.npz"],
        ...     board_type="square8",
        ...     num_players=2,
        ...     fail_on_invalid=True,
        ... )
        >>> if result.all_valid:
        ...     print("All validations passed!")
    """
    errors: list[str] = []
    all_valid = True

    # Freshness check
    freshness_result = None
    if check_freshness:
        if board_type is None or num_players is None:
            logger.warning(
                "Freshness check skipped: board_type and num_players required"
            )
        else:
            try:
                freshness_result = validate_training_data_freshness(
                    board_type=board_type,
                    num_players=num_players,
                    max_age_hours=max_data_age_hours,
                    allow_stale=allow_stale_data,
                    emit_events=True,
                )
                if not freshness_result.is_fresh and not allow_stale_data:
                    all_valid = False
                    errors.append(f"Data is stale: {freshness_result.message}")
            except ValueError as e:
                all_valid = False
                errors.append(str(e))
                if fail_on_invalid:
                    raise

    # Partition existing vs missing paths for file-based checks
    non_empty_paths = [os.fspath(p) for p in data_paths if p]
    valid_paths = [p for p in non_empty_paths if os.path.exists(p)]
    missing_paths = [p for p in non_empty_paths if not os.path.exists(p)]
    if missing_paths and (check_structure or check_content or check_checksums):
        all_valid = False
        for missing_path in missing_paths:
            logger.warning(f"Training data file not found: {missing_path}")
            errors.append(f"Missing training data file: {missing_path}")
    elif not valid_paths and (check_structure or check_content or check_checksums):
        logger.warning("No valid data paths found for file validation")

    # Structure validation
    structure_results = None
    if check_structure and valid_paths:
        structure_results = validate_npz_structure_files(
            data_paths=valid_paths,
            require_policy=True,
            fail_on_invalid=False,  # We'll handle failure below
        )
        for path, result in structure_results.items():
            if not result.valid:
                all_valid = False
                errors.append(f"Structure validation failed: {path}")

    # Content validation
    file_validations = None
    if check_content and valid_paths:
        file_validations = validate_training_data_files(
            data_paths=valid_paths,
            fail_on_invalid=False,  # We'll handle failure below
        )
        for result in file_validations:
            if not result.valid:
                all_valid = False
                errors.append(
                    f"Content validation failed: {result.samples_with_issues} issues"
                )

    checksum_results = None
    if check_checksums and valid_paths:
        checksum_results = validate_data_checksums(
            data_paths=valid_paths,
            fail_on_mismatch=False,  # We'll handle failure below
        )
        for path, (valid, _errs) in checksum_results.items():
            if not valid:
                all_valid = False
                errors.append(f"Checksum verification failed: {path}")

    # Create combined result
    result = DataValidationResult(
        all_valid=all_valid,
        freshness=freshness_result,
        structure_results=structure_results,
        file_validations=file_validations,
        checksum_results=checksum_results,
        errors=errors,
    )

    # Raise if requested and validation failed
    if fail_on_invalid and not all_valid:
        error_summary = "; ".join(errors[:3])
        if len(errors) > 3:
            error_summary += f" (and {len(errors) - 3} more errors)"
        raise ValueError(f"Training data validation failed: {error_summary}")

    return result


__all__ = [
    "DataValidationResult",
    "FreshnessResult",
    "StructureValidationResult",
    "ValidationResult",
    "validate_data_checksums",
    "validate_npz_structure_files",
    "validate_training_data",
    "validate_training_data_files",
    "validate_training_data_freshness",
]
