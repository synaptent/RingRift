"""Training Anomaly Detection Module.

Provides anomaly detection for training processes:
- AnomalyEvent: Record of detected anomalies
- TrainingAnomalyDetector: Real-time anomaly detection
- TrainingLossAnomalyHandler: Event-driven anomaly response

Extracted from training_enhancements.py (December 2025).

Usage:
    from app.training.anomaly_detection import (
        TrainingAnomalyDetector,
        TrainingLossAnomalyHandler,
        wire_training_loss_anomaly_handler,
    )

    # Create detector
    detector = TrainingAnomalyDetector(loss_spike_threshold=3.0)

    # Check loss during training
    if detector.check_loss(loss.item(), step):
        continue  # Skip anomalous batch

    # Check gradient norm
    if detector.check_gradient_norm(grad_norm, step):
        optimizer.zero_grad()
        continue
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AnomalyEvent:
    """Record of a training anomaly event.

    Attributes:
        timestamp: Unix timestamp when anomaly was detected.
        step: Training step when anomaly occurred.
        anomaly_type: Type of anomaly (nan, inf, loss_spike, gradient_explosion).
        value: The anomalous value that triggered detection.
        threshold: The threshold that was exceeded.
        message: Human-readable description.
    """

    timestamp: float
    step: int
    anomaly_type: str  # "nan", "inf", "loss_spike", "gradient_explosion"
    value: float
    threshold: float
    message: str


class TrainingAnomalyDetector:
    """Detects and handles training anomalies in real-time.

    Monitors for:
    - NaN/Inf in loss or gradients
    - Loss spikes (sudden large increases)
    - Gradient explosions (norm exceeds threshold)

    Features:
    - Rolling window for spike detection
    - **Adaptive thresholds** based on training epoch (January 2026)
    - Configurable thresholds
    - Event logging for post-analysis
    - Automatic halt option

    Adaptive Thresholds (January 2026):
    - Early training (epochs 0-4): Permissive (5.0σ) - high variance OK
    - Mid training (epochs 5-14): Standard (3.5σ)
    - Late training (epochs 15+): Strict (2.5σ) - catch regressions

    Usage:
        detector = TrainingAnomalyDetector(adaptive_thresholds=True)

        for epoch in range(epochs):
            detector.set_epoch(epoch)  # Enable adaptive thresholds

            for batch in dataloader:
                loss = model(batch)

                # Check for anomalies before backward
                if detector.check_loss(loss.item(), step):
                    continue

                loss.backward()

                # Check gradients
                grad_norm = compute_grad_norm(model)
                if detector.check_gradient_norm(grad_norm, step):
                    optimizer.zero_grad()
                    continue
    """

    def __init__(
        self,
        loss_spike_threshold: float = 4.0,
        gradient_norm_threshold: float = 100.0,
        loss_window_size: int = 100,
        halt_on_nan: bool = True,
        halt_on_spike: bool = False,
        halt_on_gradient_explosion: bool = False,
        max_consecutive_anomalies: int = 20,
        model_id: str = "unknown",
        adaptive_thresholds: bool = True,
        max_events: int = 1000,
    ):
        """Initialize the anomaly detector.

        Args:
            loss_spike_threshold: Standard deviations above mean to trigger spike.
                If adaptive_thresholds=True, this is used as fallback only.
            gradient_norm_threshold: Max gradient norm before explosion detection.
                If adaptive_thresholds=True, this is used as fallback only.
            loss_window_size: Rolling window size for loss statistics.
            halt_on_nan: Raise exception on NaN/Inf detection.
            halt_on_spike: Raise exception on loss spike.
            halt_on_gradient_explosion: Raise exception on gradient explosion.
            max_consecutive_anomalies: Max consecutive anomalies before halt.
            model_id: Model identifier for event emission (e.g., "hex8_2p").
            adaptive_thresholds: If True, use epoch-based adaptive thresholds
                (January 2026 improvement for +8-12 Elo). Default True.
            max_events: Maximum anomaly events retained in memory.
        """
        if (
            isinstance(loss_spike_threshold, bool)
            or not isinstance(loss_spike_threshold, (int, float))
            or not math.isfinite(loss_spike_threshold)
            or loss_spike_threshold <= 0
        ):
            raise ValueError(
                f"loss_spike_threshold must be a finite positive number, got {loss_spike_threshold!r}"
            )
        if (
            isinstance(gradient_norm_threshold, bool)
            or not isinstance(gradient_norm_threshold, (int, float))
            or not math.isfinite(gradient_norm_threshold)
            or gradient_norm_threshold <= 0
        ):
            raise ValueError(
                f"gradient_norm_threshold must be a finite positive number, got {gradient_norm_threshold!r}"
            )
        if (
            isinstance(loss_window_size, bool)
            or not isinstance(loss_window_size, int)
            or loss_window_size < 1
        ):
            raise ValueError(
                f"loss_window_size must be a positive integer, got {loss_window_size!r}"
            )
        if (
            isinstance(max_consecutive_anomalies, bool)
            or not isinstance(max_consecutive_anomalies, int)
            or max_consecutive_anomalies < 1
        ):
            raise ValueError(
                f"max_consecutive_anomalies must be a positive integer, got {max_consecutive_anomalies!r}"
            )
        if (
            isinstance(max_events, bool)
            or not isinstance(max_events, int)
            or max_events < 1
        ):
            raise ValueError(
                f"max_events must be a positive integer, got {max_events!r}"
            )

        self._base_loss_spike_threshold = float(loss_spike_threshold)
        self._base_gradient_norm_threshold = float(gradient_norm_threshold)
        self.loss_window_size = loss_window_size
        self.halt_on_nan = halt_on_nan
        self.halt_on_spike = halt_on_spike
        self.halt_on_gradient_explosion = halt_on_gradient_explosion
        self.max_consecutive_anomalies = max_consecutive_anomalies
        self._model_id = model_id
        self._adaptive_thresholds = adaptive_thresholds
        self.max_events = max_events

        # Current epoch tracking for adaptive thresholds
        self._current_epoch = 0

        self._loss_history: deque[float] = deque(maxlen=loss_window_size)
        self._events: deque[AnomalyEvent] = deque(maxlen=max_events)
        self._consecutive_anomalies = 0
        self._total_anomalies = 0
        self._halted = False

    @property
    def loss_spike_threshold(self) -> float:
        """Get effective loss spike threshold based on current epoch.

        Returns adaptive threshold if enabled, otherwise base threshold.
        """
        if self._adaptive_thresholds:
            from app.config.thresholds import get_loss_anomaly_threshold
            return get_loss_anomaly_threshold(self._current_epoch, self._base_loss_spike_threshold)
        return self._base_loss_spike_threshold

    @loss_spike_threshold.setter
    def loss_spike_threshold(self, value: float) -> None:
        """Set the base loss spike threshold."""
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                f"loss_spike_threshold must be a finite positive number, got {value!r}"
            )
        self._base_loss_spike_threshold = float(value)

    @property
    def gradient_norm_threshold(self) -> float:
        """Get effective gradient norm threshold based on current epoch.

        Returns adaptive threshold if enabled, otherwise base threshold.
        """
        if self._adaptive_thresholds:
            from app.config.thresholds import get_gradient_norm_threshold
            return get_gradient_norm_threshold(self._current_epoch, self._base_gradient_norm_threshold)
        return self._base_gradient_norm_threshold

    @gradient_norm_threshold.setter
    def gradient_norm_threshold(self, value: float) -> None:
        """Set the base gradient norm threshold."""
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                f"gradient_norm_threshold must be a finite positive number, got {value!r}"
            )
        self._base_gradient_norm_threshold = float(value)

    def set_epoch(self, epoch: int) -> None:
        """Set current training epoch for adaptive threshold calculation.

        Args:
            epoch: Current training epoch (0-indexed). Affects threshold
                permissiveness: early epochs are more permissive.
        """
        self._current_epoch = max(0, epoch)
        if self._adaptive_thresholds:
            logger.debug(
                f"[AnomalyDetector] Epoch {epoch}: loss_threshold={self.loss_spike_threshold:.2f}σ, "
                f"grad_threshold={self.gradient_norm_threshold:.1f}"
            )

    def set_model_id(self, model_id: str) -> None:
        """Set the model identifier for event emission.

        Args:
            model_id: Model identifier (e.g., "hex8_2p", "square8_4p_v5").
        """
        self._model_id = model_id

    def check_loss(self, loss: float, step: int) -> bool:
        """Check loss value for anomalies.

        Args:
            loss: Current loss value.
            step: Current training step.

        Returns:
            True if anomaly detected, False otherwise.

        Raises:
            RuntimeError: If halt_on_nan/halt_on_spike is True and anomaly detected.
        """
        # Check for NaN/Inf
        if math.isnan(loss) or math.isinf(loss):
            event = AnomalyEvent(
                timestamp=time.time(),
                step=step,
                anomaly_type="nan" if math.isnan(loss) else "inf",
                value=loss,
                threshold=0.0,
                message=f"Loss is {'NaN' if math.isnan(loss) else 'Inf'} at step {step}",
            )
            self._record_anomaly(event)

            if self.halt_on_nan:
                self._halted = True
                raise RuntimeError(event.message)
            return True

        # Check for loss spike
        if len(self._loss_history) >= 10:
            mean_loss = np.mean(list(self._loss_history))
            std_loss = np.std(list(self._loss_history))

            if std_loss > 0 and (loss - mean_loss) > self.loss_spike_threshold * std_loss:
                event = AnomalyEvent(
                    timestamp=time.time(),
                    step=step,
                    anomaly_type="loss_spike",
                    value=loss,
                    threshold=mean_loss + self.loss_spike_threshold * std_loss,
                    message=f"Loss spike at step {step}: {loss:.4f} (mean: {mean_loss:.4f}, threshold: {self.loss_spike_threshold}σ)",
                )
                self._record_anomaly(event)

                if self.halt_on_spike:
                    self._halted = True
                    raise RuntimeError(event.message)
                return True

        # Record valid loss
        self._loss_history.append(loss)
        self._consecutive_anomalies = 0
        return False

    def check_gradient_norm(self, grad_norm: float, step: int) -> bool:
        """Check gradient norm for explosion.

        Args:
            grad_norm: Current gradient norm.
            step: Current training step.

        Returns:
            True if anomaly detected, False otherwise.

        Raises:
            RuntimeError: If halt_on_gradient_explosion is True and anomaly detected.
        """
        # Check for NaN/Inf
        if math.isnan(grad_norm) or math.isinf(grad_norm):
            event = AnomalyEvent(
                timestamp=time.time(),
                step=step,
                anomaly_type="nan" if math.isnan(grad_norm) else "inf",
                value=grad_norm,
                threshold=0.0,
                message=f"Gradient norm is {'NaN' if math.isnan(grad_norm) else 'Inf'} at step {step}",
            )
            self._record_anomaly(event)

            if self.halt_on_nan:
                self._halted = True
                raise RuntimeError(event.message)
            return True

        # Check for explosion
        if grad_norm > self.gradient_norm_threshold:
            event = AnomalyEvent(
                timestamp=time.time(),
                step=step,
                anomaly_type="gradient_explosion",
                value=grad_norm,
                threshold=self.gradient_norm_threshold,
                message=f"Gradient explosion at step {step}: norm={grad_norm:.4f} > threshold={self.gradient_norm_threshold}",
            )
            self._record_anomaly(event)

            if self.halt_on_gradient_explosion:
                self._halted = True
                raise RuntimeError(event.message)
            return True

        return False

    def _record_anomaly(self, event: AnomalyEvent) -> None:
        """Record an anomaly event and emit rollback event for critical anomalies."""
        self._events.append(event)
        self._consecutive_anomalies += 1
        self._total_anomalies += 1

        logger.warning(f"[AnomalyDetector] {event.message}")

        # Emit TRAINING_ROLLBACK_NEEDED for critical anomalies (NaN, Inf, halt conditions)
        is_critical = event.anomaly_type in ("nan", "inf")
        needs_rollback = is_critical or self._consecutive_anomalies >= self.max_consecutive_anomalies

        if needs_rollback:
            self._emit_rollback_needed(event)

        # Check for too many consecutive anomalies
        if self._consecutive_anomalies >= self.max_consecutive_anomalies:
            self._halted = True
            raise RuntimeError(
                f"Training halted: {self._consecutive_anomalies} consecutive anomalies detected"
            )

    def _emit_rollback_needed(self, event: AnomalyEvent) -> None:
        """Emit TRAINING_ROLLBACK_NEEDED event for critical training anomalies.

        This closes the feedback loop: anomaly detection -> rollback consideration.
        Subscribers (FeedbackLoopController, TrainingCoordinator) can decide whether
        to actually perform a rollback based on model history and recovery options.
        """
        try:
            from app.coordination.event_emission_helpers import safe_emit_event

            # Determine severity based on anomaly type and count
            if event.anomaly_type in ("nan", "inf"):
                severity = "critical"
            elif self._consecutive_anomalies >= self.max_consecutive_anomalies:
                severity = "severe"
            else:
                severity = "moderate"

            safe_emit_event(
                "TRAINING_ROLLBACK_NEEDED",
                {
                    "model_id": self._model_id,
                    "reason": event.message,
                    "severity": severity,
                    "anomaly_type": event.anomaly_type,
                    "step": event.step,
                    "value": event.value,
                    "consecutive_anomalies": self._consecutive_anomalies,
                    "total_anomalies": self._total_anomalies,
                },
                log_after=f"Emitted TRAINING_ROLLBACK_NEEDED ({severity}): {event.anomaly_type} at step {event.step}",
                context="anomaly_detector",
            )

        except ImportError:
            logger.debug("[AnomalyDetector] Event emission helpers not available")

    def reset(self, reset_epoch: bool = False) -> None:
        """Reset detector state (e.g., for new training run).

        Args:
            reset_epoch: If True, reset epoch to 0. Default False preserves
                the current epoch for continued training.
        """
        self._loss_history.clear()
        self._events.clear()
        self._consecutive_anomalies = 0
        self._total_anomalies = 0
        self._halted = False
        if reset_epoch:
            self._current_epoch = 0

    @property
    def is_halted(self) -> bool:
        """Check if training should be halted."""
        return self._halted

    @property
    def total_anomalies(self) -> int:
        """Get total number of anomalies detected."""
        return self._total_anomalies

    @property
    def current_epoch(self) -> int:
        """Get current training epoch."""
        return self._current_epoch

    def get_events(self) -> list[AnomalyEvent]:
        """Get all recorded anomaly events."""
        return list(self._events)

    def get_summary(self) -> dict[str, Any]:
        """Get summary of detected anomalies."""
        type_counts: dict[str, int] = {}
        for event in self._events:
            type_counts[event.anomaly_type] = type_counts.get(event.anomaly_type, 0) + 1

        # Include adaptive threshold info
        recent_events = list(self._events)[-10:]
        summary = {
            "total_anomalies": self._total_anomalies,
            "consecutive_anomalies": self._consecutive_anomalies,
            "halted": self._halted,
            "anomaly_types": type_counts,
            "recent_events": [
                {
                    "step": e.step,
                    "type": e.anomaly_type,
                    "value": e.value,
                    "message": e.message,
                }
                for e in recent_events
            ],
        }

        # Add adaptive threshold info if enabled
        if self._adaptive_thresholds:
            summary["adaptive_thresholds"] = {
                "enabled": True,
                "current_epoch": self._current_epoch,
                "loss_spike_threshold": self.loss_spike_threshold,
                "gradient_norm_threshold": self.gradient_norm_threshold,
            }

        return summary


class TrainingLossAnomalyHandler:
    """Handles TRAINING_LOSS_ANOMALY events by triggering quality checks.

    When training loss spikes are detected, this handler:
    1. Logs the anomaly for investigation
    2. Emits a LOW_QUALITY_DATA_WARNING to trigger quality-aware responses
    3. Optionally pauses or reduces training rate

    This closes the feedback loop: training loss problems -> data quality investigation.
    """

    def __init__(
        self,
        config_key: str,
        anomaly_threshold: float = 2.0,
        cooldown_seconds: float = 300.0,
    ):
        """Initialize the handler.

        Args:
            config_key: Board configuration (e.g., "hex8_2p").
            anomaly_threshold: Factor above average loss to consider anomaly.
            cooldown_seconds: Minimum time between quality check triggers.
        """
        if (
            isinstance(anomaly_threshold, bool)
            or not isinstance(anomaly_threshold, (int, float))
            or not math.isfinite(anomaly_threshold)
            or anomaly_threshold <= 0
        ):
            raise ValueError(
                f"anomaly_threshold must be a finite positive number, got {anomaly_threshold!r}"
            )
        if (
            isinstance(cooldown_seconds, bool)
            or not isinstance(cooldown_seconds, (int, float))
            or not math.isfinite(cooldown_seconds)
            or cooldown_seconds < 0
        ):
            raise ValueError(
                f"cooldown_seconds must be a finite non-negative number, got {cooldown_seconds!r}"
            )

        self.config_key = config_key
        self.anomaly_threshold = float(anomaly_threshold)
        self.cooldown_seconds = float(cooldown_seconds)

        self._subscribed = False
        self._last_trigger_time = 0.0
        self._anomaly_count = 0

    def subscribe(self) -> bool:
        """Subscribe to TRAINING_LOSS_ANOMALY events.

        Returns:
            True if subscription was successful.
        """
        if self._subscribed:
            return True

        try:
            from app.coordination.event_router import DataEventType, subscribe

            def on_training_loss_anomaly(event):
                """Handle TRAINING_LOSS_ANOMALY event."""
                payload = event.payload
                event_config = payload.get("config_key", "")

                # Only handle events for our config
                if event_config and event_config != self.config_key:
                    return

                self._handle_anomaly(payload)

            subscribe(DataEventType.TRAINING_LOSS_ANOMALY, on_training_loss_anomaly)
            self._subscribed = True
            logger.info(
                f"[TrainingLossAnomalyHandler] Subscribed to TRAINING_LOSS_ANOMALY "
                f"for {self.config_key}"
            )
            return True

        except ImportError as e:
            logger.debug(f"[TrainingLossAnomalyHandler] Event system not available: {e}")
            return False

    @staticmethod
    def _coerce_float(value: Any, default: float = 0.0) -> float:
        """Safely convert payload numeric fields without raising TypeError/ValueError."""
        if isinstance(value, bool) or value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _handle_anomaly(self, payload: dict[str, Any]) -> None:
        """Handle a training loss anomaly.

        Args:
            payload: Event payload with loss details.
        """
        current_time = time.time()
        loss = self._coerce_float(payload.get("loss", 0.0))
        average_loss = self._coerce_float(payload.get("average_loss", 0.0))
        epoch = payload.get("epoch", 0)

        self._anomaly_count += 1

        # Check cooldown (allow immediate re-sync on backward wall-clock skew)
        elapsed = current_time - self._last_trigger_time
        if self._last_trigger_time > 0.0 and 0.0 <= elapsed < self.cooldown_seconds:
            logger.debug(
                f"[TrainingLossAnomalyHandler] Anomaly #{self._anomaly_count} for "
                f"{self.config_key} (in cooldown, skipping quality check)"
            )
            return

        # Trigger quality warning
        self._last_trigger_time = current_time

        logger.warning(
            f"[TrainingLossAnomalyHandler] Loss anomaly #{self._anomaly_count} for "
            f"{self.config_key}: loss={loss:.4f}, avg={average_loss:.4f}, "
            f"epoch={epoch}. Triggering quality check."
        )

        # Emit LOW_QUALITY_DATA_WARNING to trigger quality investigation
        try:
            from app.coordination.event_emission_helpers import safe_emit_event

            safe_emit_event(
                "LOW_QUALITY_DATA_WARNING",
                {
                    "config_key": self.config_key,
                    "reason": "training_loss_anomaly",
                    "loss": loss,
                    "average_loss": average_loss,
                    "anomaly_count": self._anomaly_count,
                },
                context="training_loss_anomaly_handler",
            )

        except (ImportError, RuntimeError, ValueError, TypeError, OSError) as e:
            logger.debug(f"[TrainingLossAnomalyHandler] Failed to emit warning: {e}")

    def get_stats(self) -> dict[str, Any]:
        """Get handler statistics."""
        return {
            "config_key": self.config_key,
            "subscribed": self._subscribed,
            "anomaly_count": self._anomaly_count,
            "last_trigger_time": self._last_trigger_time,
        }


def wire_training_loss_anomaly_handler(config_key: str) -> TrainingLossAnomalyHandler:
    """Wire TRAINING_LOSS_ANOMALY events to quality check triggers.

    Args:
        config_key: Board configuration (e.g., "hex8_2p").

    Returns:
        Subscribed handler instance.
    """
    handler = TrainingLossAnomalyHandler(config_key)
    handler.subscribe()
    return handler
