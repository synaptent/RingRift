"""
Training Enhancements for RingRift AI.

This module provides advanced training optimizations:
1. Checkpoint averaging for improved final model
2. Gradient accumulation for larger effective batch sizes
3. Data quality scoring for sample prioritization (with freshness weighting)
4. Adaptive learning rate based on Elo progress
5. Early stopping with patience
6. EWC (Elastic Weight Consolidation) for continual learning
7. Model ensemble support for self-play
8. Value head calibration automation
9. Training anomaly detection (NaN/Inf, loss spikes, gradient explosions)
10. Configurable validation intervals (step/epoch-based, adaptive)

Usage:
    from app.training.training_enhancements import (
        TrainingConfig,
        CheckpointAverager,
        GradientAccumulator,
        DataQualityScorer,
        HardExampleMiner,
        AdaptiveLRScheduler,
        WarmRestartsScheduler,
        AdaptiveGradientClipper,
        EWCRegularizer,
        ModelEnsemble,
        EnhancedEarlyStopping,
        TrainingAnomalyDetector,
        ValidationIntervalManager,
        SeedManager,
        create_training_enhancements,
    )
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from typing import Any

import torch.nn as nn
import torch.optim as optim

try:
    from app.quality.unified_quality import QualityWeights, UnifiedQualityScorer
    HAS_UNIFIED_QUALITY = True
except ImportError:
    HAS_UNIFIED_QUALITY = False
    QualityWeights = None
    UnifiedQualityScorer = None

# Anomaly detection extracted to dedicated module (December 2025)
from app.training.anomaly_detection import (
    AnomalyEvent,
    TrainingAnomalyDetector,
    TrainingLossAnomalyHandler,
    wire_training_loss_anomaly_handler,
)

# Import from modularized subpackage (December 2025)
from app.training.enhancements import (
    AdaptiveGradientClipper,
    AdaptiveLRScheduler,
    CalibrationAutomation,
    CheckpointAverager,
    DataQualityScorer,
    EvaluationFeedbackHandler,
    EWCRegularizer,
    GameQualityScore,
    GradientAccumulator,
    HardExample,
    HardExampleMiner,
    ModelEnsemble,
    PerSampleLossRecord,
    PerSampleLossTracker,
    QualityWeightedSampler,
    SeedManager,
    TrainingConfig,
    WarmRestartsScheduler,
    average_checkpoints,
    compute_per_sample_loss,
    create_evaluation_feedback_handler,
    set_reproducible_seed,
)

# Validation scheduling extracted to dedicated module (December 2025)
from app.training.validation_scheduling import (
    EarlyStopping,  # Backwards compatible alias
    EnhancedEarlyStopping,
    ValidationIntervalManager,
    ValidationResult,
)

logger = logging.getLogger(__name__)

# Distillation integration (December 2025)
# Re-export distillation classes for unified training enhancements API
try:
    from app.training.distillation import (
        DistillationConfig,
        DistillationTrainer,
        EnsembleTeacher,
        SoftTargetLoss,
        create_distillation_trainer,
        distill_checkpoint_ensemble,
    )
    HAS_DISTILLATION = True
except ImportError:
    HAS_DISTILLATION = False
    DistillationConfig = None
    DistillationTrainer = None
    EnsembleTeacher = None
    SoftTargetLoss = None
    create_distillation_trainer = None
    distill_checkpoint_ensemble = None

__all__ = [
    "HAS_DISTILLATION",
    "HAS_UNIFIED_QUALITY",
    "AdaptiveGradientClipper",
    "AdaptiveLRScheduler",
    "AnomalyEvent",
    "CalibrationAutomation",
    "CheckpointAverager",
    "DataQualityScorer",
    "DistillationConfig",
    "DistillationTrainer",
    "EWCRegularizer",
    "EarlyStopping",
    "EnhancedEarlyStopping",
    "EnsembleTeacher",
    "EvaluationFeedbackHandler",
    "GameQualityScore",
    "GradientAccumulator",
    "HardExample",
    "HardExampleMiner",
    "ModelEnsemble",
    "PerSampleLossRecord",
    "PerSampleLossTracker",
    "QualityWeightedSampler",
    "SeedManager",
    "SoftTargetLoss",
    "TrainingAnomalyDetector",
    "TrainingConfig",
    "TrainingLossAnomalyHandler",
    "ValidationIntervalManager",
    "ValidationResult",
    "WarmRestartsScheduler",
    "average_checkpoints",
    "compute_per_sample_loss",
    "create_distillation_trainer",
    "create_evaluation_feedback_handler",
    "create_training_enhancements",
    "distill_checkpoint_ensemble",
    "set_reproducible_seed",
    "wire_training_loss_anomaly_handler",
]


# =============================================================================
# 0. Consolidated Training Configuration (Phase 7)
# =============================================================================

# MOVED: TrainingConfig is now imported from app.training.enhancements.training_config
# The class definition has been extracted to the enhancements subpackage.
# Import statement at top of file maintains backward compatibility.

# =============================================================================
# 1. Checkpoint Averaging
# =============================================================================


# MOVED: CheckpointAverager and average_checkpoints() are now imported from
# app.training.enhancements.checkpoint_averaging
# The class definitions have been extracted to the enhancements subpackage.

# =============================================================================
# 2. Gradient Accumulation
# =============================================================================


# MOVED: GradientAccumulator is now imported from
# app.training.enhancements.gradient_management
# The class definition has been extracted to the enhancements subpackage.

# =============================================================================
# 2b. Adaptive Gradient Clipping
# =============================================================================


# MOVED: AdaptiveGradientClipper is now imported from
# app.training.enhancements.gradient_management
# The class definition has been extracted to the enhancements subpackage.


# =============================================================================
# 3. Data Quality Scoring (MOVED December 2025)
# =============================================================================
# GameQualityScore, DataQualityScorer, QualityWeightedSampler moved to
# app.training.enhancements.data_quality_scoring
# Import at top of file maintains backward compatibility.


# =============================================================================
# 3b. Per-Sample Loss Tracking (MOVED December 2025)
# =============================================================================
# compute_per_sample_loss, PerSampleLossRecord, PerSampleLossTracker moved to
# app.training.enhancements.per_sample_loss
# Import at top of file maintains backward compatibility.


# =============================================================================
# 3c. Hard Example Mining (MOVED December 2025)
# =============================================================================
# HardExample, HardExampleMiner moved to
# app.training.enhancements.hard_example_mining
# Import at top of file maintains backward compatibility.


# =============================================================================
# 4. Adaptive Learning Rate (MOVED to enhancements/learning_rate_scheduling.py)
# =============================================================================
# AdaptiveLRScheduler - moved to app.training.enhancements.learning_rate_scheduling
# WarmRestartsScheduler - moved to app.training.enhancements.learning_rate_scheduling


# =============================================================================
# 4b. Training Anomaly Detection (MOVED December 2025)
# =============================================================================
# AnomalyEvent, TrainingAnomalyDetector moved to app.training.anomaly_detection
# Import at top of file maintains backward compatibility.


# =============================================================================
# 4c. Configurable Validation Intervals (MOVED December 2025)
# =============================================================================
# ValidationResult, ValidationIntervalManager moved to app.training.validation_scheduling
# Import at top of file maintains backward compatibility.


# =============================================================================
# 5. Enhanced Early Stopping (MOVED December 2025)
# =============================================================================
# EnhancedEarlyStopping, EarlyStopping moved to app.training.validation_scheduling
# Import at top of file maintains backward compatibility.


# =============================================================================
# 6. EWC (Elastic Weight Consolidation) for Continual Learning
# =============================================================================

# MOVED: EWCRegularizer is now imported from
# app.training.enhancements.ewc_regularization
# The class definition has been extracted to the enhancements subpackage.


# =============================================================================
# 7. Model Ensemble for Self-Play
# =============================================================================

# MOVED: ModelEnsemble is now imported from
# app.training.enhancements.model_ensemble
# The class definition has been extracted to the enhancements subpackage.


# Note: Value Head Calibration Automation moved to app.training.enhancements.calibration


# =============================================================================
# 8. Calibration & Seed Management (MOVED to enhancements/ subpackage)
# =============================================================================
# CalibrationAutomation - moved to app.training.enhancements.calibration
# SeedManager - moved to app.training.enhancements.seed_management
# set_reproducible_seed() - moved to app.training.enhancements.seed_management


# =============================================================================
# Convenience Functions
# =============================================================================


def _validate_int(
    name: str,
    value: Any,
    *,
    min_value: int | None = None,
) -> int:
    """Validate an integer configuration parameter (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _validate_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    """Validate a finite numeric configuration parameter (rejecting booleans/NaN/Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and numeric <= 0.0:
        raise ValueError(f"{name} must be > 0, got {numeric}")
    if min_value is not None and numeric < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {numeric}")
    if max_value is not None and numeric > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {numeric}")
    return numeric


def _get_non_none(cfg: Mapping[str, Any], key: str, default: Any) -> Any:
    """Return cfg[key] when present and not None, otherwise default."""
    value = cfg.get(key)
    return default if value is None else value


def create_training_enhancements(
    model: nn.Module,
    optimizer: optim.Optimizer,
    config: Mapping[str, Any] | TrainingConfig | None = None,
    validation_fn: Callable[[nn.Module], tuple[float, dict[str, float]]] | None = None,
) -> dict[str, Any]:
    """
    Create a suite of training enhancements with default configuration.

    Args:
        model: Model to enhance training for
        optimizer: Optimizer to use
        config: Optional configuration overrides (mapping or TrainingConfig)
        validation_fn: Optional validation function for ValidationIntervalManager

    Returns:
        Dictionary of enhancement objects
    """
    if config is None:
        cfg: dict[str, Any] = {}
    elif isinstance(config, TrainingConfig):
        cfg = config.to_dict()
    elif isinstance(config, Mapping):
        cfg = dict(config)
    else:
        raise TypeError(
            f"config must be a Mapping, TrainingConfig, or None; got {type(config).__name__}"
        )

    freshness_decay_raw = cfg.get("freshness_decay_hours")
    freshness_weight_raw = cfg.get("freshness_weight")
    freshness_decay_hours = (
        _validate_float("freshness_decay_hours", freshness_decay_raw, strictly_positive=True)
        if freshness_decay_raw is not None
        else None
    )
    freshness_weight = (
        _validate_float("freshness_weight", freshness_weight_raw, min_value=0.0, max_value=1.0)
        if freshness_weight_raw is not None
        else None
    )

    if HAS_UNIFIED_QUALITY and QualityWeights is not None and UnifiedQualityScorer is not None:
        quality_weights = QualityWeights.from_config()
        # Keep the two legacy knobs wired for callers that still pass them via
        # create_training_enhancements(), even though scoring now comes from the
        # unified quality stack.
        if freshness_decay_hours is not None:
            quality_weights.recency_half_life_hours = freshness_decay_hours
        if freshness_weight is not None:
            quality_weights.recency_weight = freshness_weight
        quality_scorer: Any = UnifiedQualityScorer(weights=quality_weights)
    else:
        quality_scorer = DataQualityScorer(
            freshness_decay_hours=24.0 if freshness_decay_hours is None else freshness_decay_hours,
            freshness_weight=0.2 if freshness_weight is None else freshness_weight,
        )

    avg_checkpoints = _validate_int(
        "avg_checkpoints", _get_non_none(cfg, "avg_checkpoints", 5), min_value=1
    )
    keep_checkpoints_on_disk = bool(cfg.get("keep_checkpoints_on_disk", False))
    checkpoint_dir = cfg.get("checkpoint_dir")
    if keep_checkpoints_on_disk and not checkpoint_dir:
        raise ValueError(
            "keep_checkpoints_on_disk=True requires checkpoint_dir to be specified"
        )

    accumulation_steps = _validate_int(
        "accumulation_steps", _get_non_none(cfg, "accumulation_steps", 1), min_value=1
    )
    max_grad_norm_raw = cfg.get("max_grad_norm", 1.0)
    max_grad_norm = (
        None
        if max_grad_norm_raw is None
        else _validate_float("max_grad_norm", max_grad_norm_raw, min_value=0.0)
    )

    base_lr_raw = cfg.get("base_lr")
    if base_lr_raw is None:
        base_lr_raw = cfg.get("learning_rate", 0.001)
    base_lr = _validate_float("base_lr", base_lr_raw, strictly_positive=True)

    min_lr_raw = cfg.get("min_lr")
    max_lr_raw = cfg.get("max_lr")
    min_lr = (
        _validate_float("min_lr", min_lr_raw, strictly_positive=True)
        if min_lr_raw is not None
        else min(1e-6, base_lr)
    )
    max_lr = (
        _validate_float("max_lr", max_lr_raw, strictly_positive=True)
        if max_lr_raw is not None
        else max(0.01, base_lr)
    )
    if min_lr > max_lr:
        raise ValueError(f"min_lr ({min_lr}) must be <= max_lr ({max_lr})")
    warmup_epochs = _validate_int(
        "warmup_epochs", _get_non_none(cfg, "warmup_epochs", 5), min_value=0
    )

    patience_raw = cfg.get("patience")
    if patience_raw is None:
        patience_raw = cfg.get("early_stopping_patience", 10)
    patience = _validate_int("patience", patience_raw, min_value=0)
    min_delta_raw = cfg.get("min_delta")
    if min_delta_raw is None:
        min_delta_raw = cfg.get("early_stopping_min_delta", 1e-4)
    min_delta = _validate_float("min_delta", min_delta_raw, min_value=0.0)
    elo_patience_raw = cfg.get("elo_patience")
    elo_patience = (
        None
        if elo_patience_raw is None
        else _validate_int("elo_patience", elo_patience_raw, min_value=1)
    )
    elo_min_improvement = _validate_float(
        "elo_min_improvement", _get_non_none(cfg, "elo_min_improvement", 5.0), min_value=0.0
    )

    lambda_ewc = _validate_float(
        "lambda_ewc", _get_non_none(cfg, "lambda_ewc", 1000.0), min_value=0.0
    )

    calibration_threshold = _validate_float(
        "calibration_threshold",
        _get_non_none(cfg, "calibration_threshold", 0.05),
        strictly_positive=True,
    )
    calibration_check_interval = _validate_int(
        "calibration_check_interval",
        _get_non_none(cfg, "calibration_check_interval", 5),
        min_value=1,
    )

    loss_spike_threshold = _validate_float(
        "loss_spike_threshold",
        _get_non_none(cfg, "loss_spike_threshold", 3.0),
        strictly_positive=True,
    )
    gradient_norm_threshold = _validate_float(
        "gradient_norm_threshold",
        _get_non_none(cfg, "gradient_norm_threshold", 100.0),
        strictly_positive=True,
    )
    max_consecutive_anomalies = _validate_int(
        "max_consecutive_anomalies",
        _get_non_none(cfg, "max_consecutive_anomalies", 20),
        min_value=1,
    )

    # ValidationIntervalManager computes -interval_steps in __init__, so when
    # TrainingConfig sets validation_interval_steps=None for epoch-based
    # validation we preserve a positive fallback interval_steps.
    val_steps_raw = cfg.get("validation_interval_steps")
    validation_interval_steps = (
        1000
        if val_steps_raw is None
        else _validate_int("validation_interval_steps", val_steps_raw, min_value=1)
    )
    val_epochs_raw = cfg.get("validation_interval_epochs")
    validation_interval_epochs = (
        None
        if val_epochs_raw is None
        else _validate_float(
            "validation_interval_epochs", val_epochs_raw, strictly_positive=True
        )
    )
    validation_subset_size = _validate_float(
        "validation_subset_size",
        _get_non_none(cfg, "validation_subset_size", 1.0),
        strictly_positive=True,
        max_value=1.0,
    )

    hard_example_buffer_size = _validate_int(
        "hard_example_buffer_size",
        _get_non_none(cfg, "hard_example_buffer_size", 10000),
        min_value=1,
    )
    hard_example_fraction = _validate_float(
        "hard_example_fraction",
        _get_non_none(cfg, "hard_example_fraction", 0.3),
        min_value=0.0,
        max_value=1.0,
    )
    hard_example_percentile = _validate_float(
        "hard_example_percentile",
        _get_non_none(cfg, "hard_example_percentile", 80.0),
        min_value=0.0,
        max_value=100.0,
    )
    min_samples_before_mining = _validate_int(
        "min_samples_before_mining",
        _get_non_none(cfg, "min_samples_before_mining", 1000),
        min_value=0,
    )

    enhancements = {
        'checkpoint_averager': CheckpointAverager(
            num_checkpoints=avg_checkpoints,
            checkpoint_dir=checkpoint_dir,
            keep_on_disk=keep_checkpoints_on_disk,
        ),
        'gradient_accumulator': GradientAccumulator(
            accumulation_steps=accumulation_steps,
            max_grad_norm=max_grad_norm,
        ),
        'quality_scorer': quality_scorer,
        'adaptive_lr': AdaptiveLRScheduler(
            optimizer=optimizer,
            base_lr=base_lr,
            min_lr=min_lr,
            max_lr=max_lr,
            warmup_epochs=warmup_epochs,
        ),
        'early_stopping': EnhancedEarlyStopping(
            patience=patience,
            min_delta=min_delta,
            elo_patience=elo_patience,
            elo_min_improvement=elo_min_improvement,
        ),
        'ewc': EWCRegularizer(
            model=model,
            lambda_ewc=lambda_ewc,
        ),
        'calibration': CalibrationAutomation(
            deviation_threshold=calibration_threshold,
            check_interval=calibration_check_interval,
        ),
        'anomaly_detector': TrainingAnomalyDetector(
            loss_spike_threshold=loss_spike_threshold,
            gradient_norm_threshold=gradient_norm_threshold,
            halt_on_nan=bool(cfg.get('halt_on_nan', True)),
            halt_on_spike=bool(cfg.get('halt_on_spike', False)),
            max_consecutive_anomalies=max_consecutive_anomalies,
        ),
        'validation_manager': ValidationIntervalManager(
            validation_fn=validation_fn,
            interval_steps=validation_interval_steps,
            interval_epochs=validation_interval_epochs,
            subset_size=validation_subset_size,
            adaptive_interval=bool(cfg.get('adaptive_validation_interval', False)),
        ),
        'hard_example_miner': HardExampleMiner(
            buffer_size=hard_example_buffer_size,
            hard_fraction=hard_example_fraction,
            loss_threshold_percentile=hard_example_percentile,
            min_samples_before_mining=min_samples_before_mining,
        ),
        'seed_manager': SeedManager(
            seed=cfg.get('seed'),
            deterministic=bool(cfg.get('deterministic', False)),
            benchmark=bool(cfg.get('benchmark', True)),
        ),
    }

    # Optionally add warm restarts scheduler
    lr_scheduler = cfg.get('lr_scheduler')
    if isinstance(lr_scheduler, str) and lr_scheduler.strip().lower() == 'warm_restarts':
        warm_restart_t0 = _validate_int(
            "warm_restart_t0", _get_non_none(cfg, "warm_restart_t0", 10), min_value=1
        )
        warm_restart_t_mult = _validate_int(
            "warm_restart_t_mult", _get_non_none(cfg, "warm_restart_t_mult", 2), min_value=1
        )
        warm_restart_eta_min = _validate_float(
            "warm_restart_eta_min",
            _get_non_none(cfg, "warm_restart_eta_min", 1e-6),
            min_value=0.0,
        )
        warmup_steps = _validate_int(
            "warmup_steps", _get_non_none(cfg, "warmup_steps", 0), min_value=0
        )
        enhancements['warm_restarts_scheduler'] = WarmRestartsScheduler(
            optimizer=optimizer,
            T_0=warm_restart_t0,
            T_mult=warm_restart_t_mult,
            eta_min=warm_restart_eta_min,
            warmup_steps=warmup_steps,
        )

    return enhancements


# =============================================================================
# Evaluation Feedback Handler (Phase 2 - December 2025)
# =============================================================================

# MOVED: EvaluationFeedbackHandler and create_evaluation_feedback_handler are now imported from
# app.training.enhancements.evaluation_feedback
# The class and factory function have been extracted to the enhancements subpackage.


# =============================================================================
# TRAINING_LOSS_ANOMALY → QUALITY_CHECK Handler (MOVED December 2025)
# =============================================================================
# TrainingLossAnomalyHandler, wire_training_loss_anomaly_handler moved to
# app.training.anomaly_detection
# Import at top of file maintains backward compatibility.
