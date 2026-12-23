"""UnifiedDataValidator - Consolidated facade for all data validation (December 2025).

This module provides a single entry point for all data validation needs,
consolidating multiple validators into a unified interface:

- Training data validation (NPZ/HDF5)
- NNUE dataset validation
- Territory dataset validation
- Database integrity validation

Benefits:
- Consistent result types across all validation types
- Unified metrics and event emission
- Single import for all validation needs
- Graceful fallback when specific validators unavailable

Usage:
    from app.training.unified_data_validator import (
        UnifiedDataValidator,
        validate_training_data,
        validate_database,
        get_validator,
    )

    # Get singleton validator
    validator = get_validator()

    # Validate training data
    result = validator.validate_training_file("data/training.npz")
    if not result.is_valid:
        print(f"Validation failed: {result.summary()}")

    # Validate database
    result = validator.validate_database("data/games.db")

    # Use convenience functions
    result = validate_training_data("data/training.npz")
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ValidationType(Enum):
    """Types of validation supported."""
    TRAINING_DATA = "training_data"  # NPZ/HDF5 training data
    NNUE_DATASET = "nnue_dataset"  # NNUE-specific dataset
    TERRITORY_DATASET = "territory_dataset"  # Territory JSONL
    DATABASE = "database"  # SQLite game database
    CONFIG = "config"  # Configuration validation
    GAME_PARITY = "game_parity"  # TS/Python parity validation


class ValidationSeverity(Enum):
    """Severity of validation issues."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class UnifiedValidationIssue:
    """A validation issue with unified format."""
    issue_type: str
    message: str
    severity: ValidationSeverity = ValidationSeverity.ERROR
    sample_index: int | None = None
    file_path: str | None = None
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "issue_type": self.issue_type,
            "message": self.message,
            "severity": self.severity.value,
            "sample_index": self.sample_index,
            "file_path": self.file_path,
            "details": self.details,
        }


@dataclass
class UnifiedValidationResult:
    """Unified result from any validation operation."""
    is_valid: bool
    validation_type: ValidationType
    source_path: str
    total_items: int = 0
    items_with_issues: int = 0
    issues: list[UnifiedValidationIssue] = field(default_factory=list)
    duration_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_issue(
        self,
        issue_type: str,
        message: str,
        severity: ValidationSeverity = ValidationSeverity.ERROR,
        **kwargs,
    ) -> None:
        """Add a validation issue."""
        self.issues.append(UnifiedValidationIssue(
            issue_type=issue_type,
            message=message,
            severity=severity,
            **kwargs,
        ))
        if severity in (ValidationSeverity.ERROR, ValidationSeverity.CRITICAL):
            self.is_valid = False

    def summary(self) -> str:
        """Get a human-readable summary."""
        if self.is_valid:
            return (
                f"✓ Valid [{self.validation_type.value}]: "
                f"{self.total_items} items, {len(self.issues)} warnings"
            )

        # Count by severity
        errors = sum(1 for i in self.issues if i.severity == ValidationSeverity.ERROR)
        critical = sum(1 for i in self.issues if i.severity == ValidationSeverity.CRITICAL)
        warnings = sum(1 for i in self.issues if i.severity == ValidationSeverity.WARNING)

        return (
            f"✗ Invalid [{self.validation_type.value}]: "
            f"{critical} critical, {errors} errors, {warnings} warnings "
            f"in {self.items_with_issues}/{self.total_items} items"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "validation_type": self.validation_type.value,
            "source_path": self.source_path,
            "total_items": self.total_items,
            "items_with_issues": self.items_with_issues,
            "issues": [i.to_dict() for i in self.issues],
            "duration_seconds": self.duration_seconds,
            "metadata": self.metadata,
        }


class UnifiedDataValidator:
    """Unified facade for all data validation needs.

    Provides a single entry point that delegates to appropriate validators
    based on data type, with consistent result handling.
    """

    _instance: UnifiedDataValidator | None = None

    def __init__(self):
        """Initialize the unified validator."""
        self._training_validator = None
        self._nnue_validator = None
        self._db_validator = None
        self._config_validator = None

        # Statistics
        self._validations_run = 0
        self._validations_passed = 0
        self._validations_failed = 0

    @classmethod
    def get_instance(cls) -> UnifiedDataValidator:
        """Get the singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _get_training_validator(self):
        """Lazy-load training data validator."""
        if self._training_validator is None:
            try:
                from app.training.data_validation import DataValidator
                self._training_validator = DataValidator()
            except ImportError:
                logger.debug("Training data validator not available")
        return self._training_validator

    def validate_training_file(
        self,
        path: str | Path,
        **kwargs,
    ) -> UnifiedValidationResult:
        """Validate a training data file (NPZ/HDF5).

        Args:
            path: Path to the training data file

        Returns:
            UnifiedValidationResult with validation results
        """
        start = time.time()
        path = Path(path)

        result = UnifiedValidationResult(
            is_valid=True,
            validation_type=ValidationType.TRAINING_DATA,
            source_path=str(path),
        )

        config = kwargs.get("config")
        if config is not None:
            try:
                from app.training.data_validation import DataValidator
                validator = DataValidator(config)
            except ImportError:
                validator = None
        else:
            validator = self._get_training_validator()
        if validator is None:
            result.add_issue(
                "validator_unavailable",
                "Training data validator not available",
                severity=ValidationSeverity.WARNING,
            )
            result.duration_seconds = time.time() - start
            self._record_validation(result)
            return result

        try:
            # Use the underlying validator
            raw_result = validator.validate_npz(path)

            result.total_items = raw_result.total_samples
            result.items_with_issues = raw_result.samples_with_issues
            result.is_valid = raw_result.valid

            # Convert issues to unified format
            for issue in raw_result.issues:
                result.add_issue(
                    issue_type=issue.issue_type.value,
                    message=issue.message,
                    severity=ValidationSeverity.ERROR,
                    sample_index=issue.sample_index,
                    file_path=str(path),
                    details=issue.details,
                )

            # Preserve statistics
            if raw_result.policy_sum_stats:
                result.metadata["policy_sum_stats"] = raw_result.policy_sum_stats
            if raw_result.value_stats:
                result.metadata["value_stats"] = raw_result.value_stats

        except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError) as e:
            result.add_issue(
                "validation_error",
                f"Validation failed with error: {e}",
                severity=ValidationSeverity.CRITICAL,
            )

        result.duration_seconds = time.time() - start
        self._record_validation(result)
        return result

    def validate_database(
        self,
        path: str | Path,
        sample_size: int = 100,
        **kwargs,
    ) -> UnifiedValidationResult:
        """Validate a SQLite game database.

        Args:
            path: Path to the database file
            sample_size: Number of games to sample for validation

        Returns:
            UnifiedValidationResult with validation results
        """
        start = time.time()
        path = Path(path)

        result = UnifiedValidationResult(
            is_valid=True,
            validation_type=ValidationType.DATABASE,
            source_path=str(path),
        )

        try:
            from app.training.nnue_dataset import validate_database_integrity

            is_valid, stats = validate_database_integrity(str(path))

            result.is_valid = is_valid
            result.total_items = stats.get("total_games", 0)
            result.metadata = stats

            if not is_valid:
                raw_errors = stats.get("errors")
                if isinstance(raw_errors, list) and raw_errors:
                    for err_msg in raw_errors:
                        result.add_issue(
                            "integrity_check_failed",
                            str(err_msg),
                            severity=ValidationSeverity.ERROR,
                        )
                    result.items_with_issues = max(len(raw_errors), 1)
                else:
                    result.add_issue(
                        "integrity_check_failed",
                        stats.get("error", "Database integrity check failed"),
                        severity=ValidationSeverity.ERROR,
                    )
                    result.items_with_issues = max(result.items_with_issues, 1)

        except ImportError:
            # Try alternate validation
            try:
                from app.db.validation import validate_database_summary

                summary = validate_database_summary(str(path), sample_size)
                result.total_items = summary.get("total_games", 0)
                result.metadata = summary

                if summary.get("invalid_games", 0) > 0:
                    result.is_valid = False
                    result.items_with_issues = summary["invalid_games"]
                    result.add_issue(
                        "invalid_games",
                        f"{summary['invalid_games']} games failed validation",
                        severity=ValidationSeverity.ERROR,
                    )

            except ImportError:
                result.add_issue(
                    "validator_unavailable",
                    "Database validator not available",
                    severity=ValidationSeverity.WARNING,
                )

        except Exception as e:  # noqa: BLE001
            result.add_issue(
                "validation_error",
                f"Database validation failed: {e}",
                severity=ValidationSeverity.CRITICAL,
            )

        result.duration_seconds = time.time() - start
        self._record_validation(result)
        return result

    def validate_nnue_dataset(
        self,
        samples: list[Any],
        feature_dim: int,
        **kwargs,
    ) -> UnifiedValidationResult:
        """Validate an NNUE dataset.

        Args:
            samples: List of NNUE samples
            feature_dim: Expected feature dimension

        Returns:
            UnifiedValidationResult with validation results
        """
        start = time.time()

        sample_list = samples if isinstance(samples, (list, tuple)) else list(samples)
        result = UnifiedValidationResult(
            is_valid=True,
            validation_type=ValidationType.NNUE_DATASET,
            source_path="<in-memory>",
            total_items=len(sample_list),
        )

        try:
            from app.training.nnue_dataset import validate_nnue_dataset

            raw_result = validate_nnue_dataset(sample_list, feature_dim, **kwargs)

            result.is_valid = raw_result.is_valid
            result.total_items = raw_result.total_samples
            result.items_with_issues = raw_result.invalid_samples

            raw_errors = getattr(raw_result, "errors", None) or []
            feature_dim_errors = getattr(raw_result, "feature_dim_errors", None)
            if feature_dim_errors is None:
                feature_dim_errors = sum(
                    1 for err in raw_errors if "feature dim mismatch" in str(err).lower()
                )

            value_range_errors = getattr(raw_result, "value_range_errors", None)
            if value_range_errors is None:
                value_range_errors = int(getattr(raw_result, "value_out_of_range", 0) or 0)

            nan_inf_errors = getattr(raw_result, "nan_inf_errors", None)
            if nan_inf_errors is None:
                nan_inf_errors = (
                    int(getattr(raw_result, "nan_count", 0) or 0)
                    + int(getattr(raw_result, "inf_count", 0) or 0)
                )

            zero_feature_count = int(getattr(raw_result, "zero_feature_count", 0) or 0)

            err_severity = (
                ValidationSeverity.ERROR
                if not raw_result.is_valid
                else ValidationSeverity.WARNING
            )
            crit_severity = (
                ValidationSeverity.CRITICAL
                if not raw_result.is_valid
                else ValidationSeverity.WARNING
            )

            if feature_dim_errors > 0:
                result.add_issue(
                    "feature_dim_mismatch",
                    f"{feature_dim_errors} samples have wrong feature dimensions",
                    severity=err_severity,
                )

            if value_range_errors > 0:
                result.add_issue(
                    "value_out_of_range",
                    f"{value_range_errors} samples have value out of range",
                    severity=err_severity,
                )

            if nan_inf_errors > 0:
                result.add_issue(
                    "nan_inf_values",
                    f"{nan_inf_errors} samples have NaN/Inf values",
                    severity=crit_severity,
                )

            if zero_feature_count > 0:
                result.add_issue(
                    "zero_features",
                    f"{zero_feature_count} samples have all-zero features",
                    severity=err_severity,
                )

            feature_stats = getattr(raw_result, "feature_stats", None)
            if feature_stats:
                result.metadata["feature_stats"] = feature_stats
            class_balance = getattr(raw_result, "class_balance", None)
            if class_balance:
                result.metadata["class_balance"] = class_balance

        except ImportError:
            result.add_issue(
                "validator_unavailable",
                "NNUE validator not available",
                severity=ValidationSeverity.WARNING,
            )
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError) as e:
            result.add_issue(
                "validation_error",
                f"NNUE validation failed: {e}",
                severity=ValidationSeverity.CRITICAL,
            )

        result.duration_seconds = time.time() - start
        self._record_validation(result)
        return result

    def validate_territory_dataset(
        self,
        path: str | Path,
        max_errors: int = 50,
        **kwargs,
    ) -> UnifiedValidationResult:
        """Validate a territory dataset JSONL file.

        Args:
            path: Path to the JSONL file
            max_errors: Maximum errors to collect

        Returns:
            UnifiedValidationResult with validation results
        """
        start = time.time()
        path = Path(path)

        result = UnifiedValidationResult(
            is_valid=True,
            validation_type=ValidationType.TERRITORY_DATASET,
            source_path=str(path),
        )

        try:
            from app.training.territory_dataset_validation import validate_territory_dataset_file

            errors = validate_territory_dataset_file(str(path), max_errors=max_errors)

            with open(path, encoding="utf-8") as f:
                result.total_items = sum(1 for line in f if line.strip())

            result.is_valid = len(errors) == 0

            errored_lines: set[int] = set()
            for line_num, error_msg in errors:
                errored_lines.add(line_num)
                result.add_issue(
                    "schema_error",
                    error_msg,
                    severity=ValidationSeverity.ERROR,
                    sample_index=line_num,
                    file_path=str(path),
                )

            result.items_with_issues = len(errored_lines)

        except ImportError:
            result.add_issue(
                "validator_unavailable",
                "Territory validator not available",
                severity=ValidationSeverity.WARNING,
            )
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError) as e:
            result.add_issue(
                "validation_error",
                f"Territory validation failed: {e}",
                severity=ValidationSeverity.CRITICAL,
            )

        result.duration_seconds = time.time() - start
        self._record_validation(result)
        return result

    def validate_game_parity(
        self,
        db_path: str | Path,
        game_id: str,
        mode: str | None = None,
        **kwargs,
    ) -> UnifiedValidationResult:
        """Validate game recording against TS canonical engine.

        This validates that Python and TypeScript game engines produce
        identical results when replaying recorded moves.

        Args:
            db_path: Path to the game replay database
            game_id: ID of the game to validate
            mode: Parity mode ("off", "warn", "strict")

        Returns:
            UnifiedValidationResult with parity validation results
        """
        start = time.time()
        db_path = Path(db_path)

        result = UnifiedValidationResult(
            is_valid=True,
            validation_type=ValidationType.GAME_PARITY,
            source_path=str(db_path),
            total_items=1,
        )

        try:
            from app.db.parity_validator import (
                ParityValidationError,
                validate_game_parity as _validate_parity,
            )

            try:
                divergence = _validate_parity(str(db_path), game_id, mode=mode)
            except ParityValidationError as e:
                result.is_valid = False
                result.items_with_issues = 1
                result.add_issue(
                    "parity_error",
                    str(e),
                    severity=ValidationSeverity.CRITICAL,
                )
            else:
                if divergence is not None:
                    result.is_valid = False
                    result.items_with_issues = 1
                    result.add_issue(
                        "parity_divergence",
                        f"Divergence at step {divergence.diverged_at}: {divergence.mismatch_kinds}",
                        severity=ValidationSeverity.CRITICAL,
                        details={
                            "game_id": game_id,
                            "diverged_at": divergence.diverged_at,
                            "mismatch_kinds": divergence.mismatch_kinds,
                            "mismatch_context": divergence.mismatch_context,
                        },
                    )
                    result.metadata["divergence"] = divergence.to_dict()

        except ImportError:
            result.add_issue(
                "validator_unavailable",
                "Parity validator not available",
                severity=ValidationSeverity.WARNING,
            )
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError) as e:
            result.add_issue(
                "validation_error",
                f"Parity validation failed: {e}",
                severity=ValidationSeverity.CRITICAL,
            )

        result.duration_seconds = time.time() - start
        self._record_validation(result)
        return result

    def validate(
        self,
        path: str | Path,
        validation_type: ValidationType | None = None,
        **kwargs,
    ) -> UnifiedValidationResult:
        """Validate any supported data type (auto-detects type from extension).

        Args:
            path: Path to the data file
            validation_type: Explicit validation type (auto-detected if None)

        Returns:
            UnifiedValidationResult with validation results
        """
        start = time.time()
        path = Path(path)

        # Auto-detect type from extension if not specified
        if validation_type is None:
            suffix = path.suffix.lower()
            if suffix in (".npz", ".hdf5", ".h5"):
                validation_type = ValidationType.TRAINING_DATA
            elif suffix in (".db", ".sqlite", ".sqlite3"):
                validation_type = ValidationType.DATABASE
            elif suffix in (".jsonl", ".json"):
                validation_type = ValidationType.TERRITORY_DATASET
            else:
                result = UnifiedValidationResult(
                    is_valid=False,
                    validation_type=ValidationType.TRAINING_DATA,
                    source_path=str(path),
                    issues=[UnifiedValidationIssue(
                        issue_type="unknown_type",
                        message=f"Cannot auto-detect validation type for extension: {suffix}",
                        severity=ValidationSeverity.ERROR,
                    )],
                    duration_seconds=time.time() - start,
                )
                self._record_validation(result)
                return result

        # Dispatch to appropriate validator
        if validation_type == ValidationType.TRAINING_DATA:
            return self.validate_training_file(path, **kwargs)
        elif validation_type == ValidationType.DATABASE:
            return self.validate_database(path, **kwargs)
        elif validation_type == ValidationType.TERRITORY_DATASET:
            return self.validate_territory_dataset(path, **kwargs)
        elif validation_type == ValidationType.GAME_PARITY:
            game_id = kwargs.pop("game_id", None)
            if not game_id:
                result = UnifiedValidationResult(
                    is_valid=False,
                    validation_type=ValidationType.GAME_PARITY,
                    source_path=str(path),
                    issues=[UnifiedValidationIssue(
                        issue_type="missing_argument",
                        message="game_id is required for GAME_PARITY validation",
                        severity=ValidationSeverity.ERROR,
                    )],
                    duration_seconds=time.time() - start,
                )
                self._record_validation(result)
                return result
            return self.validate_game_parity(path, game_id=game_id, **kwargs)
        else:
            result = UnifiedValidationResult(
                is_valid=False,
                validation_type=validation_type,
                source_path=str(path),
                issues=[UnifiedValidationIssue(
                    issue_type="unsupported_type",
                    message=f"Validation type not supported: {validation_type}",
                    severity=ValidationSeverity.ERROR,
                )],
                duration_seconds=time.time() - start,
            )
            self._record_validation(result)
            return result

    def _record_validation(self, result: UnifiedValidationResult) -> None:
        """Record validation result for statistics and events."""
        self._validations_run += 1
        if result.is_valid:
            self._validations_passed += 1
        else:
            self._validations_failed += 1

        # Emit event for monitoring
        self._emit_validation_event(result)

    def _emit_validation_event(self, result: UnifiedValidationResult) -> None:
        """Emit validation event for monitoring."""
        try:
            from app.coordination.event_router import (
                DataEvent,
                DataEventType,
                get_event_bus,
            )

            event_type = (
                DataEventType.DATA_QUALITY_ALERT
                if not result.is_valid
                else DataEventType.QUALITY_SCORE_UPDATED
            )
            event = DataEvent(
                event_type=event_type,
                payload={
                    "validation_type": result.validation_type.value,
                    "source_path": result.source_path,
                    "is_valid": result.is_valid,
                    "total_items": result.total_items,
                    "items_with_issues": result.items_with_issues,
                    "issue_count": len(result.issues),
                    "quality_score": 1.0 - min(1.0, result.items_with_issues / max(result.total_items, 1)),
                    "duration_seconds": result.duration_seconds,
                },
                source="unified_data_validator",
            )

            bus = get_event_bus()
            bus.publish_sync(event)

        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as e:
            logger.debug(f"Failed to emit validation event: {e}")

    def get_stats(self) -> dict[str, Any]:
        """Get validation statistics."""
        return {
            "validations_run": self._validations_run,
            "validations_passed": self._validations_passed,
            "validations_failed": self._validations_failed,
            "pass_rate": (
                self._validations_passed / self._validations_run
                if self._validations_run > 0 else 1.0
            ),
        }


# Singleton access
_validator: UnifiedDataValidator | None = None


def get_validator() -> UnifiedDataValidator:
    """Get the global UnifiedDataValidator singleton."""
    global _validator
    if _validator is None:
        _validator = UnifiedDataValidator.get_instance()
    return _validator


# Convenience functions

def validate_training_data(path: str | Path, **kwargs) -> UnifiedValidationResult:
    """Validate training data file."""
    return get_validator().validate_training_file(path, **kwargs)


def validate_database(path: str | Path, **kwargs) -> UnifiedValidationResult:
    """Validate game database."""
    return get_validator().validate_database(path, **kwargs)


def validate_any(path: str | Path, **kwargs) -> UnifiedValidationResult:
    """Validate any supported data type (auto-detects)."""
    return get_validator().validate(path, **kwargs)


# Backward-compatible re-exports from data_validation
# Allows importing legacy classes from unified module
try:
    from app.training.data_validation import (
        DataValidator,
        DataValidatorConfig,
        GameDeduplicator,
        ValidationIssue,
        ValidationIssueType,
        ValidationResult,
        record_deduplication_metrics,
        record_validation_metrics,
        validate_npz_file,
    )
    _legacy_exports_available = True
except ImportError:
    _legacy_exports_available = False

# Re-exports from territory_dataset_validation (December 2025)
try:
    from app.training.territory_dataset_validation import (
        iter_territory_dataset_errors,
        validate_territory_dataset_file,
        validate_territory_example,
    )
    _territory_exports_available = True
except ImportError:
    _territory_exports_available = False

# Re-exports from parity_validator (December 2025)
try:
    from app.db.parity_validator import (
        ParityDivergence,
        ParityMode,
        ParityValidationError,
        is_parity_validation_enabled,
        validate_after_recording,
        validate_game_parity as validate_parity,
    )
    _parity_exports_available = True
except ImportError:
    _parity_exports_available = False


__all__ = [
    # Legacy re-exports from data_validation
    "DataValidator",
    "DataValidatorConfig",
    "GameDeduplicator",
    "ParityDivergence",
    "ParityMode",
    "ParityValidationError",
    # Unified API (preferred)
    "UnifiedDataValidator",
    "UnifiedValidationIssue",
    "UnifiedValidationResult",
    "ValidationIssue",
    "ValidationIssueType",
    "ValidationResult",
    "ValidationSeverity",
    "ValidationType",
    "get_validator",
    "is_parity_validation_enabled",
    "iter_territory_dataset_errors",
    "record_deduplication_metrics",
    "record_validation_metrics",
    "validate_after_recording",
    "validate_any",
    "validate_database",
    "validate_npz_file",
    # Parity validation re-exports
    "validate_parity",
    "validate_territory_dataset_file",
    # Territory validation re-exports
    "validate_territory_example",
    "validate_training_data",
]
