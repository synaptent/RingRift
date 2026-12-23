"""Optimization Orchestrator - Unified monitoring for CMAES/NAS/PBT runs (December 2025).

This module provides centralized monitoring and coordination for all optimization runs:
- CMAES (Covariance Matrix Adaptation Evolution Strategy) for hyperparameter tuning
- NAS (Neural Architecture Search) for architecture optimization
- PBT (Population Based Training) for dynamic hyperparameter scheduling

These optimization runs can consume significant compute resources ($2M+) and
previously had no unified monitoring or event handling.

Usage:
    from app.training.optimization_orchestrator import (
        OptimizationOrchestrator,
        get_optimization_orchestrator,
        wire_optimization_events,
    )

    # Wire all optimization events
    orchestrator = wire_optimization_events()

    # Check optimization status
    status = orchestrator.get_status()
    print(f"Active runs: {status['active_runs']}")
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.coordination.contracts import CoordinatorStatus, HealthCheckResult

logger = logging.getLogger(__name__)


class OptimizationType(Enum):
    """Types of optimization runs."""
    CMAES = "cmaes"
    NAS = "nas"
    PBT = "pbt"


class OptimizationState(Enum):
    """State of an optimization run."""
    PENDING = "pending"
    RUNNING = "running"
    GENERATION_COMPLETE = "generation_complete"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class OptimizationRun:
    """Tracks a single optimization run."""
    run_id: str
    opt_type: OptimizationType
    state: OptimizationState
    config: str  # board_type_num_players config
    started_at: float
    updated_at: float
    current_generation: int = 0
    total_generations: int = 0
    best_score: float | None = None
    best_params: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        if self.state in (OptimizationState.COMPLETED, OptimizationState.FAILED):
            end_time = self.updated_at
        else:
            end_time = time.time()
        return {
            "run_id": self.run_id,
            "type": self.opt_type.value,
            "state": self.state.value,
            "config": self.config,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "current_generation": self.current_generation,
            "total_generations": self.total_generations,
            "best_score": self.best_score,
            "best_params": dict(self.best_params),
            "duration_seconds": max(0.0, end_time - self.started_at),
        }


class OptimizationOrchestrator:
    """Unified orchestrator for all optimization runs.

    Subscribes to CMAES, NAS, and PBT events to track optimization lifecycles,
    record metrics, and coordinate resources.
    """

    def __init__(self, max_history: int = 100):
        if isinstance(max_history, bool) or not isinstance(max_history, int) or max_history < 1:
            raise ValueError(f"max_history must be a positive integer, got {max_history!r}")
        self._active_runs: dict[str, OptimizationRun] = {}
        self._completed_runs: list[OptimizationRun] = []
        self._max_history = max_history
        self._subscribed = False
        self._subscriptions: list[tuple[Any, Any]] = []
        self._event_counts: dict[str, int] = {}
        self._run_seq = 0

    def subscribe_to_events(self) -> bool:
        """Subscribe to all optimization-related events.

        Returns:
            True if successfully subscribed
        """
        if self._subscribed:
            return True

        try:
            from app.coordination.event_router import (
                DataEventType,
                get_event_bus,
            )

            bus = get_event_bus()
            pairs = [
                # CMAES events
                (DataEventType.CMAES_TRIGGERED, self._on_cmaes_triggered),
                (DataEventType.CMAES_COMPLETED, self._on_cmaes_completed),
                # NAS events
                (DataEventType.NAS_TRIGGERED, self._on_nas_triggered),
                (DataEventType.NAS_STARTED, self._on_nas_started),
                (DataEventType.NAS_GENERATION_COMPLETE, self._on_nas_generation),
                (DataEventType.NAS_COMPLETED, self._on_nas_completed),
                (DataEventType.NAS_BEST_ARCHITECTURE, self._on_nas_best),
                # PBT events
                (DataEventType.PBT_STARTED, self._on_pbt_started),
                (DataEventType.PBT_GENERATION_COMPLETE, self._on_pbt_generation),
                (DataEventType.PBT_COMPLETED, self._on_pbt_completed),
            ]
            registered: list[tuple[Any, Any]] = []
            for event_type, handler in pairs:
                bus.subscribe(event_type, handler)
                registered.append((event_type, handler))

            self._subscriptions = registered
            self._subscribed = True
            logger.info("[OptimizationOrchestrator] Subscribed to all optimization events")
            return True

        except (ImportError, ModuleNotFoundError, RuntimeError, AttributeError, TypeError, ValueError) as e:
            logger.warning(f"[OptimizationOrchestrator] Failed to subscribe: {e}")
            return False

    def unsubscribe(self) -> None:
        """Unsubscribe from all events."""
        if not self._subscribed:
            return

        try:
            from app.coordination.event_router import get_event_bus

            bus = get_event_bus()

            for event_type, handler in list(self._subscriptions):
                with contextlib.suppress(AttributeError, KeyError, RuntimeError, ValueError, TypeError):
                    bus.unsubscribe(event_type, handler)

            self._subscriptions.clear()
            self._subscribed = False
        except (ImportError, ModuleNotFoundError, RuntimeError, AttributeError):
            pass

    @staticmethod
    def _extract_payload(event: Any) -> dict[str, Any]:
        """Safely extract a dict payload from an event object."""
        payload = getattr(event, "payload", None)
        return payload if isinstance(payload, dict) else {}

    def _track_event(self, event_type: str) -> None:
        """Track event count for metrics."""
        self._event_counts[event_type] = self._event_counts.get(event_type, 0) + 1

    def _get_run_id(self, payload: dict[str, Any], opt_type: OptimizationType) -> str:
        """Generate or extract collision-safe run ID from event payload."""
        explicit = payload.get("run_id")
        if explicit:
            return str(explicit)
        config = payload.get("config", payload.get("board_type", "unknown"))
        base = f"{opt_type.value}_{config}_{int(time.time())}"
        candidate = base
        while candidate in self._active_runs:
            self._run_seq += 1
            candidate = f"{base}_{self._run_seq}"
        return candidate

    # =========================================================================
    # CMAES Event Handlers
    # =========================================================================

    def _on_cmaes_triggered(self, event) -> None:
        """Handle CMAES_TRIGGERED event."""
        self._track_event("cmaes_triggered")
        payload = self._extract_payload(event)

        run_id = self._get_run_id(payload, OptimizationType.CMAES)
        config = payload.get("config", payload.get("board_type", "unknown"))

        now = time.time()
        run = OptimizationRun(
            run_id=run_id,
            opt_type=OptimizationType.CMAES,
            state=OptimizationState.RUNNING,
            config=config,
            started_at=now,
            updated_at=now,
            total_generations=payload.get("generations", 0),
            metadata=payload,
        )

        self._active_runs[run_id] = run
        logger.info(f"[OptimizationOrchestrator] CMAES started: {run_id} for {config}")
        self._emit_optimization_event("started", run)

    def _on_cmaes_completed(self, event) -> None:
        """Handle CMAES_COMPLETED event."""
        self._track_event("cmaes_completed")
        payload = self._extract_payload(event)

        run_id = self._find_active_run(OptimizationType.CMAES, payload)
        if run_id and run_id in self._active_runs:
            run = self._active_runs.pop(run_id)
            run.state = OptimizationState.COMPLETED
            run.updated_at = time.time()
            new_score = payload.get("best_score", payload.get("best_fitness"))
            if new_score is not None:
                run.best_score = new_score
            if isinstance(payload.get("best_params"), dict):
                run.best_params = dict(payload["best_params"])
            self._add_to_history(run)

            logger.info(
                f"[OptimizationOrchestrator] CMAES completed: {run_id} "
                f"(best_score={run.best_score})"
            )
            self._emit_optimization_event("completed", run)

    # =========================================================================
    # NAS Event Handlers
    # =========================================================================

    def _on_nas_triggered(self, event) -> None:
        """Handle NAS_TRIGGERED event."""
        self._track_event("nas_triggered")
        payload = self._extract_payload(event)

        run_id = self._get_run_id(payload, OptimizationType.NAS)
        config = payload.get("config", payload.get("board_type", "unknown"))

        now = time.time()
        run = OptimizationRun(
            run_id=run_id,
            opt_type=OptimizationType.NAS,
            state=OptimizationState.PENDING,
            config=config,
            started_at=now,
            updated_at=now,
            total_generations=payload.get("generations", 0),
            metadata=payload,
        )

        self._active_runs[run_id] = run
        logger.info(f"[OptimizationOrchestrator] NAS triggered: {run_id}")

    def _on_nas_started(self, event) -> None:
        """Handle NAS_STARTED event."""
        self._track_event("nas_started")
        payload = self._extract_payload(event)

        run_id = self._find_active_run(OptimizationType.NAS, payload)
        if run_id and run_id in self._active_runs:
            self._active_runs[run_id].state = OptimizationState.RUNNING
            self._active_runs[run_id].updated_at = time.time()
            logger.info(f"[OptimizationOrchestrator] NAS started: {run_id}")
            self._emit_optimization_event("started", self._active_runs[run_id])

    def _on_nas_generation(self, event) -> None:
        """Handle NAS_GENERATION_COMPLETE event."""
        self._track_event("nas_generation_complete")
        payload = self._extract_payload(event)

        run_id = self._find_active_run(OptimizationType.NAS, payload)
        if run_id and run_id in self._active_runs:
            run = self._active_runs[run_id]
            run.current_generation = payload.get("generation", run.current_generation + 1)
            run.updated_at = time.time()
            run.state = OptimizationState.GENERATION_COMPLETE

            if payload.get("best_score") is not None:
                run.best_score = payload["best_score"]

            logger.debug(
                f"[OptimizationOrchestrator] NAS generation {run.current_generation}: {run_id}"
            )

    def _on_nas_completed(self, event) -> None:
        """Handle NAS_COMPLETED event."""
        self._track_event("nas_completed")
        payload = self._extract_payload(event)

        run_id = self._find_active_run(OptimizationType.NAS, payload)
        if run_id and run_id in self._active_runs:
            run = self._active_runs.pop(run_id)
            run.state = OptimizationState.COMPLETED
            run.updated_at = time.time()
            if payload.get("best_score") is not None:
                run.best_score = payload["best_score"]
            if isinstance(payload.get("best_architecture"), dict):
                run.best_params = dict(payload["best_architecture"])
            self._add_to_history(run)

            logger.info(f"[OptimizationOrchestrator] NAS completed: {run_id}")
            self._emit_optimization_event("completed", run)

    def _on_nas_best(self, event) -> None:
        """Handle NAS_BEST_ARCHITECTURE event."""
        self._track_event("nas_best_architecture")
        payload = self._extract_payload(event)

        run_id = self._find_active_run(OptimizationType.NAS, payload)
        if run_id and run_id in self._active_runs:
            run = self._active_runs[run_id]
            arch = payload.get("architecture")
            run.best_params = dict(arch) if isinstance(arch, dict) else dict(payload)
            if payload.get("score") is not None:
                run.best_score = payload["score"]
            run.updated_at = time.time()

            logger.info(
                f"[OptimizationOrchestrator] NAS best architecture found: {run_id} "
                f"(score={run.best_score})"
            )

    # =========================================================================
    # PBT Event Handlers
    # =========================================================================

    def _on_pbt_started(self, event) -> None:
        """Handle PBT_STARTED event."""
        self._track_event("pbt_started")
        payload = self._extract_payload(event)

        run_id = self._get_run_id(payload, OptimizationType.PBT)
        config = payload.get("config", payload.get("board_type", "unknown"))

        now = time.time()
        run = OptimizationRun(
            run_id=run_id,
            opt_type=OptimizationType.PBT,
            state=OptimizationState.RUNNING,
            config=config,
            started_at=now,
            updated_at=now,
            total_generations=payload.get("generations", 0),
            metadata=payload,
        )

        self._active_runs[run_id] = run
        logger.info(f"[OptimizationOrchestrator] PBT started: {run_id}")
        self._emit_optimization_event("started", run)

    def _on_pbt_generation(self, event) -> None:
        """Handle PBT_GENERATION_COMPLETE event."""
        self._track_event("pbt_generation_complete")
        payload = self._extract_payload(event)

        run_id = self._find_active_run(OptimizationType.PBT, payload)
        if run_id and run_id in self._active_runs:
            run = self._active_runs[run_id]
            run.current_generation = payload.get("generation", run.current_generation + 1)
            run.updated_at = time.time()

            if payload.get("best_score") is not None:
                run.best_score = payload["best_score"]

            logger.debug(
                f"[OptimizationOrchestrator] PBT generation {run.current_generation}: {run_id}"
            )

    def _on_pbt_completed(self, event) -> None:
        """Handle PBT_COMPLETED event."""
        self._track_event("pbt_completed")
        payload = self._extract_payload(event)

        run_id = self._find_active_run(OptimizationType.PBT, payload)
        if run_id and run_id in self._active_runs:
            run = self._active_runs.pop(run_id)
            run.state = OptimizationState.COMPLETED
            run.updated_at = time.time()
            if payload.get("best_score") is not None:
                run.best_score = payload["best_score"]
            if isinstance(payload.get("best_params"), dict):
                run.best_params = dict(payload["best_params"])
            self._add_to_history(run)

            logger.info(f"[OptimizationOrchestrator] PBT completed: {run_id}")
            self._emit_optimization_event("completed", run)

    # =========================================================================
    # Helper Methods
    # =========================================================================

    def _find_active_run(
        self,
        opt_type: OptimizationType,
        payload: dict[str, Any],
    ) -> str | None:
        """Find active run matching the event payload."""
        # Check for explicit run_id
        if "run_id" in payload:
            return payload["run_id"]

        # Find by config match
        config = payload.get("config", payload.get("board_type", ""))
        for run_id, run in self._active_runs.items():
            if run.opt_type == opt_type and (not config or run.config == config):
                return run_id

        # Return most recent run of this type
        for run_id, run in reversed(list(self._active_runs.items())):
            if run.opt_type == opt_type:
                return run_id

        return None

    def _add_to_history(self, run: OptimizationRun) -> None:
        """Add completed run to history."""
        self._completed_runs.append(run)
        if len(self._completed_runs) > self._max_history:
            self._completed_runs = self._completed_runs[-self._max_history:]

    def _emit_optimization_event(self, action: str, run: OptimizationRun) -> None:
        """Emit optimization lifecycle event."""
        try:
            from app.coordination.event_router import (
                DataEvent,
                DataEventType,
                get_event_bus,
            )

            # Use a generic event type for optimization lifecycle
            event = DataEvent(
                event_type=DataEventType.QUALITY_SCORE_UPDATED,  # Reuse for now
                payload={
                    "event_subtype": f"optimization_{action}",
                    "optimization_type": run.opt_type.value,
                    "run_id": run.run_id,
                    "config": run.config,
                    "state": run.state.value,
                    "best_score": run.best_score,
                    "duration_seconds": max(0.0, time.time() - run.started_at),
                },
                source="optimization_orchestrator",
            )

            bus = get_event_bus()
            bus.publish_sync(event)

        except (ImportError, ModuleNotFoundError, RuntimeError, AttributeError, TypeError, ValueError) as e:
            logger.debug(f"Failed to emit optimization event: {e}")

    # =========================================================================
    # Public API
    # =========================================================================

    def get_active_runs(self) -> list[dict[str, Any]]:
        """Get all currently active optimization runs."""
        return [run.to_dict() for run in self._active_runs.values()]

    def get_completed_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Get recently completed runs."""
        if limit <= 0:
            return []
        return [run.to_dict() for run in self._completed_runs[-limit:]]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Get a specific run by ID."""
        if run_id in self._active_runs:
            return self._active_runs[run_id].to_dict()
        for run in self._completed_runs:
            if run.run_id == run_id:
                return run.to_dict()
        return None

    def get_status(self) -> dict[str, Any]:
        """Get orchestrator status summary."""
        active_by_type: dict[str, int] = {}
        for run in self._active_runs.values():
            key = run.opt_type.value
            active_by_type[key] = active_by_type.get(key, 0) + 1

        return {
            "subscribed": self._subscribed,
            "active_runs": len(self._active_runs),
            "active_by_type": active_by_type,
            "completed_runs": len(self._completed_runs),
            "event_counts": self._event_counts.copy(),
        }

    def health_check(self) -> HealthCheckResult:
        """Return health check status for DaemonManager integration.

        Returns:
            HealthCheckResult with healthy status, message, and details.
        """
        try:
            active_count = len(self._active_runs)
            completed_count = len(self._completed_runs)
            total_events = sum(self._event_counts.values())

            # Healthy if subscribed (or has processed events)
            is_healthy = self._subscribed or total_events > 0

            # Determine status based on subscription and activity
            if not self._subscribed and total_events == 0:
                status = CoordinatorStatus.INITIALIZING
                message = "Not yet subscribed to optimization events"
            elif active_count > 0:
                status = CoordinatorStatus.RUNNING
                message = f"{active_count} active runs, {completed_count} completed"
            else:
                status = CoordinatorStatus.READY
                message = f"Subscribed, {completed_count} completed runs"

            return HealthCheckResult(
                healthy=is_healthy,
                status=status,
                message=message,
                details={
                    "subscribed": self._subscribed,
                    "active_runs": active_count,
                    "completed_runs": completed_count,
                    "total_events_processed": total_events,
                    "event_counts": self._event_counts.copy(),
                },
            )
        except (RuntimeError, ValueError, TypeError, AttributeError, KeyError) as e:
            return HealthCheckResult.unhealthy(
                message=f"Health check failed: {e}",
                error=str(e),
            )


# Singleton instance
_optimization_orchestrator: OptimizationOrchestrator | None = None
_orchestrator_lock = threading.RLock()


def get_optimization_orchestrator() -> OptimizationOrchestrator:
    """Get the global optimization orchestrator singleton."""
    global _optimization_orchestrator
    with _orchestrator_lock:
        if _optimization_orchestrator is None:
            _optimization_orchestrator = OptimizationOrchestrator()
        return _optimization_orchestrator


def wire_optimization_events() -> OptimizationOrchestrator:
    """Wire all optimization events to the orchestrator.

    Returns:
        OptimizationOrchestrator instance
    """
    orchestrator = get_optimization_orchestrator()
    orchestrator.subscribe_to_events()

    logger.info(
        "[wire_optimization_events] Optimization events wired to orchestrator "
        "(CMAES, NAS, PBT)"
    )

    return orchestrator


def reset_optimization_orchestrator() -> None:
    """Reset the optimization orchestrator (for testing)."""
    global _optimization_orchestrator
    with _orchestrator_lock:
        old = _optimization_orchestrator
        _optimization_orchestrator = None
    if old:
        old.unsubscribe()
