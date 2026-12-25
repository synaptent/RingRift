"""Validation Scheduling Module.

Provides validation interval management and early stopping:
- ValidationResult: Result dataclass from validation runs
- ValidationIntervalManager: Configurable validation during training
- EnhancedEarlyStopping: Multi-criteria early stopping with plateau detection

Extracted from training_enhancements.py (December 2025).

Usage:
    from app.training.validation_scheduling import (
        ValidationIntervalManager,
        EnhancedEarlyStopping,
        EarlyStopping,  # Backwards compatible alias
    )

    # Create validation manager
    val_manager = ValidationIntervalManager(
        validation_fn=lambda model: validate(model, val_loader),
        interval_steps=1000,
    )

    # Create early stopping
    early_stopping = EnhancedEarlyStopping(patience=10)

    for epoch in range(epochs):
        # Train...

        if early_stopping.should_stop(val_loss=val_loss, current_elo=elo):
            early_stopping.restore_best_model(model)
            break
"""

from __future__ import annotations

import copy
import logging
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a finite real number (excluding bool)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@dataclass
class ValidationResult:
    """Result from a validation run.

    Attributes:
        step: Training step when validation occurred.
        epoch: Training epoch when validation occurred.
        val_loss: Validation loss value.
        val_metrics: Dictionary of additional validation metrics.
        samples_validated: Number of samples used in validation.
        duration_seconds: Time taken for validation.
        is_improvement: Whether this was a new best result.
    """

    step: int
    epoch: int
    val_loss: float
    val_metrics: dict[str, float]
    samples_validated: int
    duration_seconds: float
    is_improvement: bool = False


class ValidationIntervalManager:
    """Manages configurable validation during training.

    Instead of validating only at epoch boundaries, this allows:
    - Validation every N steps
    - Validation on a subset of data for speed
    - Adaptive validation frequency based on loss trends
    - Early detection of overfitting

    Usage:
        val_manager = ValidationIntervalManager(
            validation_fn=lambda model: validate(model, val_loader),
            interval_steps=1000,
            subset_size=0.1,
        )

        for step, batch in enumerate(train_loader):
            # Train step...

            # Check if validation is due
            if val_manager.should_validate(step, epoch):
                result = val_manager.validate(model, step, epoch)
                if result.is_improvement:
                    save_checkpoint(model)
    """

    def __init__(
        self,
        validation_fn: Callable[[nn.Module], tuple[float, dict[str, float]]] | None = None,
        interval_steps: int = 1000,
        interval_epochs: float | None = None,
        subset_size: float = 1.0,
        adaptive_interval: bool = False,
        min_interval_steps: int = 100,
        max_interval_steps: int = 10000,
        warmup_steps: int = 0,
        track_best: bool = True,
    ):
        """Initialize the validation interval manager.

        Args:
            validation_fn: Function that takes model and returns (loss, metrics_dict).
            interval_steps: Validate every N training steps.
            interval_epochs: Alternative: validate every N epochs (overrides interval_steps).
            subset_size: Fraction of validation data to use (0-1).
            adaptive_interval: Adjust interval based on loss variance.
            min_interval_steps: Minimum interval when adaptive.
            max_interval_steps: Maximum interval when adaptive.
            warmup_steps: Skip validation for first N steps.
            track_best: Track and report best validation loss.
        """
        if isinstance(interval_steps, bool) or interval_steps <= 0:
            raise ValueError(f"interval_steps must be > 0, got {interval_steps!r}")
        if interval_epochs is not None and (
            not _is_finite_number(interval_epochs) or interval_epochs <= 0.0
        ):
            raise ValueError(
                f"interval_epochs must be a positive finite float, got {interval_epochs!r}"
            )
        if not _is_finite_number(subset_size):
            raise ValueError(f"subset_size must be finite, got {subset_size!r}")
        if isinstance(min_interval_steps, bool) or min_interval_steps <= 0:
            raise ValueError(
                f"min_interval_steps must be > 0, got {min_interval_steps!r}"
            )
        if isinstance(max_interval_steps, bool) or max_interval_steps < min_interval_steps:
            raise ValueError(
                f"max_interval_steps ({max_interval_steps!r}) must be >= "
                f"min_interval_steps ({min_interval_steps!r})"
            )
        if isinstance(warmup_steps, bool) or warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps!r}")

        self.validation_fn = validation_fn
        self.interval_steps = interval_steps
        self.interval_epochs = float(interval_epochs) if interval_epochs is not None else None
        self.subset_size = min(1.0, max(0.01, float(subset_size)))
        self.adaptive_interval = adaptive_interval
        self.min_interval_steps = min_interval_steps
        self.max_interval_steps = max_interval_steps
        self.warmup_steps = warmup_steps
        self.track_best = track_best

        self._last_val_step = -interval_steps  # Allow immediate first validation
        self._last_val_epoch = (
            -self.interval_epochs if self.interval_epochs is not None else -1.0
        )
        self._current_interval = interval_steps
        self._results: list[ValidationResult] = []
        self._best_loss = float("inf")
        self._best_step = 0
        self._loss_history: deque[float] = deque(maxlen=10)

    def should_validate(self, step: int, epoch: int = 0, epoch_fraction: float = 0.0) -> bool:
        """Check if validation should be performed.

        Args:
            step: Current training step.
            epoch: Current epoch number.
            epoch_fraction: Fraction through current epoch (0-1).

        Returns:
            True if validation should be performed.
        """
        # Skip during warmup
        if step < self.warmup_steps:
            return False

        # Epoch-based interval
        if self.interval_epochs is not None:
            current_epoch_float = epoch + epoch_fraction
            return current_epoch_float - self._last_val_epoch >= self.interval_epochs

        # Step-based interval
        return (step - self._last_val_step) >= self._current_interval

    def validate(
        self,
        model: nn.Module,
        step: int,
        epoch: int = 0,
        val_loader: torch.utils.data.DataLoader | None = None,
        device: torch.device | None = None,
        epoch_fraction: float = 0.0,
    ) -> ValidationResult:
        """Perform validation and record results.

        Args:
            model: Model to validate.
            step: Current training step.
            epoch: Current epoch.
            val_loader: Optional validation dataloader (if validation_fn not set).
            device: Device for validation.
            epoch_fraction: Fraction through current epoch (0-1) for sub-epoch tracking.

        Returns:
            ValidationResult with loss and metrics.
        """
        start_time = time.time()

        if self.validation_fn is not None:
            # Use provided validation function
            val_loss, val_metrics = self.validation_fn(model)
            samples = int(val_metrics.get("samples", 0))
        elif val_loader is not None:
            # Default validation loop
            val_loss, val_metrics, samples = self._default_validate(model, val_loader, device)
        else:
            raise ValueError("Either validation_fn or val_loader must be provided")

        val_loss = float(val_loss)
        duration = max(0.0, time.time() - start_time)

        # Check for improvement (non-finite losses are never valid improvements)
        is_finite_loss = math.isfinite(val_loss)
        is_improvement = is_finite_loss and val_loss < self._best_loss
        if is_improvement and self.track_best:
            self._best_loss = val_loss
            self._best_step = step

        # Record result
        result = ValidationResult(
            step=step,
            epoch=epoch,
            val_loss=val_loss,
            val_metrics=val_metrics,
            samples_validated=samples,
            duration_seconds=duration,
            is_improvement=is_improvement,
        )
        self._results.append(result)

        # Update tracking
        self._last_val_step = step
        self._last_val_epoch = float(epoch) + float(epoch_fraction)
        if is_finite_loss:
            self._loss_history.append(val_loss)

        # Adapt interval if enabled
        if self.adaptive_interval and len(self._loss_history) >= 3:
            self._adapt_interval()

        logger.info(
            f"Validation at step {step}: loss={val_loss:.4f} "
            f"({'new best' if is_improvement else f'best={self._best_loss:.4f}'}) "
            f"[{duration:.1f}s, {samples} samples]"
        )

        return result

    def _default_validate(
        self,
        model: nn.Module,
        val_loader: torch.utils.data.DataLoader,
        device: torch.device | None = None,
    ) -> tuple[float, dict[str, float], int]:
        """Default validation loop."""
        if device is None:
            first_param = next(model.parameters(), None)
            device = first_param.device if first_param is not None else torch.device("cpu")

        was_training = model.training
        model.eval()
        total_loss = 0.0
        total_samples = 0
        loss_samples = 0
        saw_targets = False
        metrics: dict[str, float] = {}
        batches_used = 0

        # Determine subset size (IterableDataset loaders may not implement __len__)
        batches_to_use: int | None
        try:
            total_batches = len(val_loader)
            batches_to_use = 0 if total_batches == 0 else max(1, int(total_batches * self.subset_size))
        except TypeError:
            batches_to_use = None

        try:
            with torch.no_grad():
                for i, batch in enumerate(val_loader):
                    if batches_to_use is not None and i >= batches_to_use:
                        break

                    # Handle different batch formats
                    if isinstance(batch, (list, tuple)):
                        inputs = batch[0].to(device)
                        targets = batch[1].to(device) if len(batch) > 1 else None
                    else:
                        inputs = batch.to(device)
                        targets = None

                    outputs = model(inputs)
                    batch_size = len(inputs)

                    # Compute loss if targets available
                    if targets is not None:
                        saw_targets = True
                        if isinstance(outputs, tuple):
                            # Assume (policy, value) outputs
                            loss = nn.functional.mse_loss(outputs[1], targets)
                        else:
                            loss = nn.functional.mse_loss(outputs, targets)
                        batch_loss = float(loss.item())
                        if math.isfinite(batch_loss):
                            total_loss += batch_loss * batch_size
                            loss_samples += batch_size

                    total_samples += batch_size
                    batches_used = i + 1
        finally:
            model.train(was_training)

        if total_samples == 0:
            avg_loss = float("inf")
        elif loss_samples > 0:
            avg_loss = total_loss / loss_samples
        elif saw_targets:
            avg_loss = float("nan")
        else:
            avg_loss = 0.0

        metrics["samples"] = float(total_samples)
        metrics["batches"] = float(
            min(batches_to_use, batches_used) if batches_to_use is not None else batches_used
        )

        return avg_loss, metrics, total_samples

    def _adapt_interval(self) -> None:
        """Adapt validation interval based on loss variance."""
        losses = [loss for loss in self._loss_history if math.isfinite(loss)]
        if len(losses) < 3:
            return

        # Compute coefficient of variation
        mean_loss = float(np.mean(losses))
        std_loss = float(np.std(losses))

        if abs(mean_loss) > 0.0:
            cv = std_loss / abs(mean_loss)
        else:
            cv = 0.0

        # High variance = validate more frequently
        # Low variance = validate less frequently
        if cv > 0.1:  # High variance
            shrunk = min(self._current_interval - 1, int(self._current_interval * 0.8))
            self._current_interval = max(self.min_interval_steps, shrunk)
        elif cv < 0.02:  # Low variance
            grown = max(self._current_interval + 1, int(self._current_interval * 1.2))
            self._current_interval = min(self.max_interval_steps, grown)

    def get_best(self) -> tuple[float, int]:
        """Get best validation loss and step."""
        return self._best_loss, self._best_step

    def get_results(self) -> list[ValidationResult]:
        """Get all validation results."""
        return self._results.copy()

    def get_summary(self) -> dict[str, Any]:
        """Get validation summary statistics."""
        if not self._results:
            return {"num_validations": 0}

        losses = [r.val_loss for r in self._results]
        finite_losses = [loss for loss in losses if math.isfinite(loss)]
        durations = [r.duration_seconds for r in self._results]

        return {
            "num_validations": len(self._results),
            "best_loss": self._best_loss,
            "best_step": self._best_step,
            "latest_loss": losses[-1],
            "mean_loss": float(np.mean(finite_losses)) if finite_losses else float("nan"),
            "mean_duration": float(np.mean(durations)),
            "current_interval": self._current_interval,
            "improvements": sum(1 for r in self._results if r.is_improvement),
        }

    def reset(self) -> None:
        """Reset validation state for new training run."""
        self._last_val_step = -self.interval_steps
        self._last_val_epoch = (
            -self.interval_epochs if self.interval_epochs is not None else -1.0
        )
        self._current_interval = self.interval_steps
        self._results.clear()
        self._best_loss = float("inf")
        self._best_step = 0
        self._loss_history.clear()


class EnhancedEarlyStopping:
    """Enhanced early stopping with multiple criteria and plateau detection.

    Features:
    - Track both loss and Elo for stopping criteria
    - Plateau detection with configurable patience
    - Best model state preservation
    - Restore on stop

    Usage:
        early_stopping = EnhancedEarlyStopping(patience=10)

        for epoch in range(epochs):
            val_loss = validate()

            if early_stopping.should_stop(val_loss=val_loss, current_elo=elo):
                early_stopping.restore_best_model(model)
                break
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        elo_patience: int | None = None,
        elo_min_improvement: float = 5.0,
        mode: str = "min",
        restore_best: bool = True,
        min_epochs: int = 3,
        emit_events: bool = True,
        plateau_warning_threshold: float = 0.5,
        config_name: str = "unknown",
    ):
        """Initialize enhanced early stopping.

        Args:
            patience: Number of epochs without improvement before stopping.
            min_delta: Minimum change to qualify as improvement.
            elo_patience: Separate patience for Elo (None = use patience).
            elo_min_improvement: Minimum Elo improvement to reset counter.
            mode: 'min' for loss, 'max' for accuracy.
            restore_best: Whether to restore best model on stop.
            min_epochs: Minimum epochs before early stopping can trigger.
            emit_events: Whether to emit PLATEAU_DETECTED events (default True).
            plateau_warning_threshold: Emit warning when counter reaches this
                fraction of patience (default 0.5 = 50%).
            config_name: Config name for event emission (e.g., "hex8_2p").
        """
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        if isinstance(patience, bool) or patience <= 0:
            raise ValueError(f"patience must be > 0, got {patience!r}")
        resolved_elo_patience = patience if elo_patience is None else elo_patience
        if isinstance(resolved_elo_patience, bool) or resolved_elo_patience <= 0:
            raise ValueError(
                f"elo_patience must be > 0, got {resolved_elo_patience!r}"
            )
        if not _is_finite_number(min_delta) or min_delta < 0.0:
            raise ValueError(f"min_delta must be finite and >= 0, got {min_delta!r}")
        if not _is_finite_number(elo_min_improvement) or elo_min_improvement < 0.0:
            raise ValueError(
                f"elo_min_improvement must be finite and >= 0, got {elo_min_improvement!r}"
            )
        if isinstance(min_epochs, bool) or min_epochs < 0:
            raise ValueError(f"min_epochs must be >= 0, got {min_epochs!r}")
        if (
            not _is_finite_number(plateau_warning_threshold)
            or not 0.0 <= plateau_warning_threshold <= 1.0
        ):
            raise ValueError(
                "plateau_warning_threshold must be a finite float in [0.0, 1.0], "
                f"got {plateau_warning_threshold!r}"
            )

        self.patience = patience
        self.min_delta = float(min_delta)
        self.elo_patience = resolved_elo_patience
        self.elo_min_improvement = float(elo_min_improvement)
        self.mode = mode
        self.restore_best = restore_best
        self.min_epochs = min_epochs
        self.emit_events = emit_events
        self.plateau_warning_threshold = float(plateau_warning_threshold)
        self.config_name = config_name

        self.best_loss = float("inf") if mode == "min" else float("-inf")
        self.best_elo = float("-inf")
        self.loss_counter = 0
        self.elo_counter = 0
        self.best_state: dict[str, torch.Tensor] | None = None
        self.best_epoch = 0
        self._stopped = False
        self._call_epoch = 0  # Epoch counter for __call__ legacy interface
        self._loss_plateau_emitted = False  # Track if loss plateau warning emitted
        self._elo_plateau_emitted = False  # Track if elo plateau warning emitted

    def should_stop(
        self,
        val_loss: float | None = None,
        current_elo: float | None = None,
        model: nn.Module | None = None,
        epoch: int = 0,
        rated_weights: dict[str, Any] | None = None,
    ) -> bool:
        """Check if training should stop.

        A better rating keeps rated_weights as the best state, not the model, which has trained on since.
        Without them it keeps nothing. A better loss alone keeps the model.

        Args:
            val_loss: Validation loss.
            current_elo: Current Elo rating.
            model: Model to save best state from.
            epoch: Current epoch number.
            rated_weights: The weights that current_elo was measured with.

        Returns:
            True if training should stop.
        """
        loss_improved = False
        elo_improved = False

        # Check loss improvement
        if val_loss is not None:
            val_loss_f = float(val_loss)
            if self._is_improvement(val_loss_f, self.best_loss):
                self.best_loss = val_loss_f
                self.loss_counter = 0
                loss_improved = True
                self._loss_plateau_emitted = False
            else:
                self.loss_counter += 1

        # Check Elo improvement
        if current_elo is not None:
            current_elo_f = float(current_elo)
            if math.isfinite(current_elo_f) and (
                not math.isfinite(self.best_elo)
                or current_elo_f > self.best_elo + self.elo_min_improvement
            ):
                self.best_elo = current_elo_f
                self.elo_counter = 0
                elo_improved = True
                self._elo_plateau_emitted = False
            else:
                self.elo_counter += 1

        best_weights = None
        if elo_improved and rated_weights is not None:
            best_weights = rated_weights
        elif loss_improved and model is not None:
            best_weights = model.state_dict()

        # best_epoch goes with best_state. Without a model it follows every improvement
        if best_weights is not None or (model is None and (loss_improved or elo_improved)):
            self.best_epoch = epoch
        if best_weights is not None:
            self.best_state = {
                k: v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
                for k, v in best_weights.items()
            }

        # Check and emit plateau warnings (emit even during min_epochs for feedback)
        self._check_and_emit_plateau_warnings(val_loss, current_elo)

        # Don't allow early stopping before min_epochs
        # (but we still track improvements above)
        if epoch < self.min_epochs:
            self._stopped = False
            return False

        # Check if should stop
        loss_stop = val_loss is not None and self.loss_counter >= self.patience
        elo_stop = current_elo is not None and self.elo_counter >= self.elo_patience

        # Stop if both criteria suggest stopping (or one if only one is tracked)
        if val_loss is not None and current_elo is not None:
            self._stopped = loss_stop and elo_stop
        else:
            self._stopped = loss_stop or elo_stop

        if self._stopped:
            logger.info(
                f"Early stopping triggered at epoch {epoch}. "
                f"Best epoch: {self.best_epoch}, "
                f"Best loss: {self.best_loss:.4f}, "
                f"Best Elo: {self.best_elo:.1f}"
            )

        return self._stopped

    def _is_improvement(self, current: float, best: float) -> bool:
        """Check if current value is a valid finite improvement over best."""
        if not math.isfinite(current):
            return False
        if not math.isfinite(best):
            return True
        if self.mode == "min":
            return current < best - self.min_delta
        return current > best + self.min_delta

    def _emit_plateau_event(
        self,
        plateau_type: str,
        current_value: float,
        best_value: float,
        epochs_since_improvement: int,
    ) -> None:
        """Emit PLATEAU_DETECTED event for curriculum feedback.

        Args:
            plateau_type: "loss" or "elo".
            current_value: Current metric value.
            best_value: Best value seen.
            epochs_since_improvement: How many epochs without improvement.
        """
        if not self.emit_events:
            return

        try:
            from app.coordination.event_emission_helpers import safe_emit_event

            safe_emit_event(
                "PLATEAU_DETECTED",
                {
                    "metric_name": f"{self.config_name}_{plateau_type}",
                    "current_value": current_value,
                    "best_value": best_value,
                    "epochs_since_improvement": epochs_since_improvement,
                    "plateau_type": plateau_type,
                    "config_key": self.config_name,
                    "patience": self.patience if plateau_type == "loss" else self.elo_patience,
                    "threshold_pct": self.plateau_warning_threshold,
                },
                log_after=f"[EnhancedEarlyStopping] Emitted PLATEAU_DETECTED for {plateau_type} "
                f"(epochs={epochs_since_improvement}, config={self.config_name})",
                context="early_stopping",
            )
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError, OSError) as e:
            logger.debug(f"[EnhancedEarlyStopping] Event emission failed: {e}")

    def _check_and_emit_plateau_warnings(
        self,
        val_loss: float | None,
        current_elo: float | None,
    ) -> None:
        """Check if plateau warning threshold reached and emit events."""
        # Loss plateau warning
        if (
            val_loss is not None
            and math.isfinite(val_loss)
            and math.isfinite(self.best_loss)
            and not self._loss_plateau_emitted
        ):
            warning_threshold = int(self.patience * self.plateau_warning_threshold)
            if self.loss_counter >= warning_threshold and warning_threshold > 0:
                self._emit_plateau_event(
                    plateau_type="loss",
                    current_value=float(val_loss),
                    best_value=self.best_loss,
                    epochs_since_improvement=self.loss_counter,
                )
                self._loss_plateau_emitted = True

        # Elo plateau warning
        if (
            current_elo is not None
            and math.isfinite(current_elo)
            and math.isfinite(self.best_elo)
            and not self._elo_plateau_emitted
        ):
            warning_threshold = int(self.elo_patience * self.plateau_warning_threshold)
            if self.elo_counter >= warning_threshold and warning_threshold > 0:
                self._emit_plateau_event(
                    plateau_type="elo",
                    current_value=float(current_elo),
                    best_value=self.best_elo,
                    epochs_since_improvement=self.elo_counter,
                )
                self._elo_plateau_emitted = True

    def restore_best_model(self, model: nn.Module) -> bool:
        """Restore model to best state.

        Returns:
            True if restoration was successful.
        """
        if self.best_state is not None and self.restore_best:
            model.load_state_dict(self.best_state)
            logger.info(f"Restored model to best state from epoch {self.best_epoch}")
            return True
        return False

    def reset(self) -> None:
        """Reset early stopping state."""
        self.best_loss = float("inf") if self.mode == "min" else float("-inf")
        self.best_elo = float("-inf")
        self.loss_counter = 0
        self.elo_counter = 0
        self.best_state = None
        self.best_epoch = 0
        self._stopped = False
        self._call_epoch = 0  # Reset epoch counter for legacy interface
        self._loss_plateau_emitted = False
        self._elo_plateau_emitted = False

    # =========================================================================
    # Backwards Compatibility Methods (for drop-in replacement of basic EarlyStopping)
    # =========================================================================

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        """Check if training should stop (backwards compatible interface).

        This allows EnhancedEarlyStopping to be used as a drop-in replacement
        for the basic EarlyStopping class in train.py.

        Args:
            val_loss: Current validation loss.
            model: Model to save state from if this is best so far.

        Returns:
            True if training should stop, False otherwise.
        """
        # Track epoch internally for legacy interface
        result = self.should_stop(val_loss=val_loss, model=model, epoch=self._call_epoch)
        self._call_epoch += 1
        return result

    def restore_best_weights(self, model: nn.Module) -> None:
        """Restore the best weights to the model (backwards compatible alias).

        This is an alias for restore_best_model() to maintain compatibility
        with code using the basic EarlyStopping class.
        """
        self.restore_best_model(model)

    @property
    def counter(self) -> int:
        """Backwards compatible counter property (returns loss_counter)."""
        return self.loss_counter

    @counter.setter
    def counter(self, value: int) -> None:
        """Backwards compatible counter setter (sets loss_counter)."""
        self.loss_counter = value


# Backwards compatible alias
EarlyStopping = EnhancedEarlyStopping
