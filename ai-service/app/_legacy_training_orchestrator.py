"""Shared implementation of the legacy training manager.

Keep this module outside app.training. An archived configuration must be
readable without importing the training stack or installing its dependencies.

.. deprecated:: December 2025
    This module is deprecated. Use ``UnifiedTrainingOrchestrator`` from
    ``unified_orchestrator.py`` instead, which now includes all manager
    coordination features.

    See ``app/training/ORCHESTRATOR_GUIDE.md`` for migration instructions.

Migration:
    # Compatibility path while migrating
    from app.training import TrainingOrchestrator
    orchestrator = TrainingOrchestrator(config)
    await orchestrator.initialize()

    # New
    from app.training.unified_orchestrator import (
        UnifiedTrainingOrchestrator,
        OrchestratorConfig,
    )
    orchestrator = UnifiedTrainingOrchestrator(model, config)
    with orchestrator:
        for batch in orchestrator.get_dataloader():
            loss = orchestrator.train_step(batch)

This module provided a single entry point for coordinating all training-related
managers and services. These features are now built into UnifiedTrainingOrchestrator.

Managers that were wrapped (now in UnifiedTrainingOrchestrator):
- UnifiedCheckpointManager: Checkpoint saving/loading
- IntegratedTrainingManager: Training enhancements
- RollbackManager: Model rollback on regression
- PromotionController: Model promotion decisions
- TrainingCoordinator: Cluster-wide training coordination
- DataCoordinator: Training data management
- EloService: Elo rating updates
- CurriculumFeedback: Curriculum weight adjustments
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from contextvars import copy_context
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class TrainingOrchestratorConfig:
    """Configuration for TrainingOrchestrator."""

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    checkpoint_interval_steps: int = 1000
    max_checkpoints: int = 5

    # Rollback
    enable_rollback: bool = True
    auto_rollback: bool = True

    # Promotion
    enable_promotion: bool = True
    promotion_cooldown_seconds: float = 900.0

    # Data coordination
    use_data_coordinator: bool = True
    prefetch_batches: int = 3

    # Curriculum
    enable_curriculum: bool = True
    curriculum_rebalance_interval: int = 5000


@dataclass
class TrainingOrchestratorState:
    """State tracking for the orchestrator."""

    initialized: bool = False
    current_step: int = 0
    current_epoch: int = 0
    last_checkpoint_step: int = 0
    last_evaluation_step: int = 0
    training_active: bool = False
    managers_loaded: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


async def _finish_slot_call(call: Callable[[], Any]) -> tuple[Any, asyncio.CancelledError | None]:
    """Keep the worker result so a cancelled caller can release its reservation."""
    # Unlike a Task wrapping to_thread(), the executor Future survives the
    # cancellation of all outstanding Tasks during asyncio.run shutdown.
    future = asyncio.get_running_loop().run_in_executor(None, copy_context().run, call)
    cancelled = None
    try:
        while not future.done():
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError as exc:
                cancelled = exc
        return future.result(), cancelled
    except Exception:
        if cancelled is None:
            raise
        logger.exception("Training slot operation failed after cancellation")
        raise cancelled


class TrainingOrchestrator:
    """Manager LIFECYCLE orchestrator for training infrastructure.

    .. note:: Orchestrator Hierarchy (2025-12)
        - **UnifiedTrainingOrchestrator** (unified_orchestrator.py): Step-level
          training operations (forward/backward pass, hot buffer, enhancements)
        - **TrainingOrchestrator** (this): Manager lifecycle coordination
          (checkpoint manager, rollback manager, data coordinator, Elo service)
        - **ModelSyncCoordinator** (model_lifecycle.py): Model registry sync
        - **P2P Coordinators** (p2p_integration.py): P2P cluster REST API wrappers

    Use this class when you need to coordinate multiple training managers.
    For step-level training operations, use UnifiedTrainingOrchestrator.

    This class coordinates multiple training-related managers, providing:
    - Unified initialization and shutdown
    - Coordinated checkpointing
    - Automatic rollback on regression
    - Promotion evaluation triggers
    - Data coordination
    """

    # Older serialized instances have no session fields.
    _session_open = False
    _active_job_id: str | None = None

    def __init__(self, config: TrainingOrchestratorConfig | None = None):
        self.config = config or TrainingOrchestratorConfig()
        self.state = TrainingOrchestratorState()

        # Manager instances (lazy loaded)
        self._checkpoint_manager = None
        self._rollback_manager = None
        self._promotion_controller = None
        self._training_coordinator = None
        self._data_coordinator = None
        self._elo_service = None
        self._curriculum_feedback = None

    async def initialize(self) -> bool:
        """Initialize all managers.

        Returns:
            True if all managers initialized successfully
        """
        if self.state.initialized:
            return not self.state.errors

        self.state.errors.clear()
        logger.info("[TrainingOrchestrator] Initializing managers...")
        start_time = time.time()
        managers_loaded = []

        # Load checkpoint manager
        try:
            from app.training.checkpoint_unified import create_checkpoint_manager

            self._checkpoint_manager = create_checkpoint_manager(
                checkpoint_dir=self.config.checkpoint_dir,
                max_checkpoints=self.config.max_checkpoints,
                checkpoint_interval_steps=self.config.checkpoint_interval_steps,
            )
            managers_loaded.append("checkpoint_manager")
        except ImportError as e:
            logger.warning(f"[TrainingOrchestrator] Could not load checkpoint_manager: {e}")
            self.state.errors.append(f"checkpoint_manager: {e}")

        # Both managers subscribe to process-wide events. Reuse them when
        # restarting this orchestrator so a single event has one listener.
        if self.config.enable_rollback:
            try:
                if self._rollback_manager is None:
                    from app.training.model_registry import get_model_registry
                    from app.training.rollback_manager import wire_regression_to_rollback

                    handler = wire_regression_to_rollback(
                        registry=get_model_registry(),
                        auto_rollback_enabled=self.config.auto_rollback,
                        require_approval_for_severe=True,
                        subscribe_to_events=True,
                    )
                    self._rollback_manager = handler.rollback_manager
                managers_loaded.append("rollback_manager")
            except ImportError as e:
                logger.warning(f"[TrainingOrchestrator] Could not load rollback_manager: {e}")
                self.state.errors.append(f"rollback_manager: {e}")

        # Load promotion controller
        if self.config.enable_promotion:
            try:
                if self._promotion_controller is None:
                    from app.training.promotion_controller import PromotionController

                    self._promotion_controller = PromotionController()
                managers_loaded.append("promotion_controller")
            except ImportError as e:
                logger.warning(f"[TrainingOrchestrator] Could not load promotion_controller: {e}")
                self.state.errors.append(f"promotion_controller: {e}")

        # Load training coordinator
        try:
            from app.coordination.training_coordinator import (
                get_training_coordinator,
            )

            self._training_coordinator = get_training_coordinator()
            managers_loaded.append("training_coordinator")
        except ImportError as e:
            logger.warning(f"[TrainingOrchestrator] Could not load training_coordinator: {e}")
            self.state.errors.append(f"training_coordinator: {e}")

        # Load data coordinator
        if self.config.use_data_coordinator:
            try:
                from app.training.data_coordinator import get_data_coordinator

                self._data_coordinator = get_data_coordinator()
                managers_loaded.append("data_coordinator")
            except ImportError as e:
                logger.warning(f"[TrainingOrchestrator] Could not load data_coordinator: {e}")
                self.state.errors.append(f"data_coordinator: {e}")

        # Load curriculum feedback
        if self.config.enable_curriculum:
            try:
                from app.training.curriculum_feedback import get_curriculum_feedback

                self._curriculum_feedback = get_curriculum_feedback()
                managers_loaded.append("curriculum_feedback")
            except ImportError as e:
                logger.warning(f"[TrainingOrchestrator] Could not load curriculum_feedback: {e}")
                self.state.errors.append(f"curriculum_feedback: {e}")

        # Load EloService (SSoT for Elo ratings in training pipeline)
        try:
            from app.training.elo_service import get_elo_service

            self._elo_service = get_elo_service()
            managers_loaded.append("elo_service")
        except ImportError as e:
            logger.debug(f"[TrainingOrchestrator] Could not load elo_service: {e}")
            # EloService is optional, don't add to errors

        self.state.managers_loaded = managers_loaded
        self.state.initialized = True

        duration_ms = (time.time() - start_time) * 1000
        logger.info(
            f"[TrainingOrchestrator] Initialized {len(managers_loaded)} managers "
            f"in {duration_ms:.1f}ms: {', '.join(managers_loaded)}"
        )

        return len(self.state.errors) == 0

    async def shutdown(self) -> None:
        """Shutdown all managers gracefully."""
        if not self.state.initialized:
            return

        logger.info("[TrainingOrchestrator] Shutting down managers...")

        # Only the caller owns the model. It must pass model_state to
        # save_checkpoint before shutdown, never save an empty placeholder.
        self.state.initialized = False
        self.state.training_active = False
        logger.info("[TrainingOrchestrator] Shutdown complete")

    @asynccontextmanager
    async def training_context(self, *, board_type: str, num_players: int):
        """Run a session only while its board and player count own a slot."""
        if self._session_open or self.state.training_active:
            raise RuntimeError("A training session is already active")
        self._session_open = True
        try:
            if not await self.initialize() or self._training_coordinator is None:
                raise RuntimeError("Training managers failed to initialize")
            coordinator = self._training_coordinator
            job_id = None
            status = "failed"
            try:
                job_id, cancelled = await _finish_slot_call(lambda: coordinator.start_training(board_type, num_players))
                if cancelled is not None:
                    raise cancelled
                if not job_id:
                    raise RuntimeError("Could not acquire a training slot")
                self._active_job_id = job_id
                self.state.training_active = True
                yield self
                status = "completed"
            finally:
                self._active_job_id = None
                self.state.training_active = False
                if job_id:
                    try:
                        released, cancelled = await _finish_slot_call(
                            lambda: coordinator.complete_training(job_id, status=status)
                        )
                        if not released:
                            logger.warning("Could not release training slot %s", job_id)
                        if cancelled is not None:
                            raise cancelled
                    except Exception:
                        logger.exception("Could not release training slot %s", job_id)
        finally:
            self._session_open = False

    async def report_progress(self) -> None:
        """Refresh the session's reservation from a long-running training loop."""
        job_id, coordinator = self._active_job_id, self._training_coordinator
        if not job_id or not self.state.training_active or coordinator is None:
            raise RuntimeError("No active training session")
        epoch = self.state.current_epoch
        updated, cancelled = await _finish_slot_call(
            lambda: coordinator.update_progress(job_id, epochs_completed=epoch)
        )
        if cancelled is not None:
            raise cancelled
        if not updated:
            raise RuntimeError("Training slot lost")

    def should_checkpoint(self) -> bool:
        """Check if we should save a checkpoint."""
        steps_since_checkpoint = self.state.current_step - self.state.last_checkpoint_step
        return steps_since_checkpoint >= self.config.checkpoint_interval_steps

    def record_step(self, step: int) -> None:
        """Record a completed training step."""
        self.state.current_step = step

    def record_epoch(self, epoch: int) -> None:
        """Record a completed epoch."""
        self.state.current_epoch = epoch

    def save_checkpoint(self, **kwargs) -> str | None:
        """Save a checkpoint using the checkpoint manager.

        Returns:
            Checkpoint path if successful, None otherwise
        """
        if not self._checkpoint_manager:
            return None

        try:
            from app.training.checkpoint_unified import TrainingProgress

            progress = TrainingProgress(epoch=self.state.current_epoch, global_step=self.state.current_step)
            saved = self._checkpoint_manager.save_checkpoint(progress=progress, **kwargs)
            if not saved.file_path:
                return None
            self.state.last_checkpoint_step = progress.global_step
            return saved.file_path
        except Exception:
            logger.exception("[TrainingOrchestrator] Checkpoint save failed")
            return None

    def get_latest_checkpoint(self) -> str | None:
        """Get path to latest checkpoint."""
        if not self._checkpoint_manager:
            return None
        latest = self._checkpoint_manager.get_latest_checkpoint()
        return latest.file_path if latest is not None else None

    def get_state(self) -> dict[str, Any]:
        """Get orchestrator state for monitoring."""
        return {
            "initialized": self.state.initialized,
            "training_active": self.state.training_active,
            "current_step": self.state.current_step,
            "current_epoch": self.state.current_epoch,
            "managers_loaded": self.state.managers_loaded,
            "errors": self.state.errors,
            "config": {
                "enable_rollback": self.config.enable_rollback,
                "enable_promotion": self.config.enable_promotion,
                "use_data_coordinator": self.config.use_data_coordinator,
                "checkpoint_interval": self.config.checkpoint_interval_steps,
            },
        }


# Singleton instance
_training_orchestrator: TrainingOrchestrator | None = None


def get_training_orchestrator(
    config: TrainingOrchestratorConfig | None = None,
) -> TrainingOrchestrator:
    """Get the global training orchestrator singleton.

    Args:
        config: Configuration (only used on first call)

    Returns:
        TrainingOrchestrator instance
    """
    global _training_orchestrator
    if _training_orchestrator is None:
        _training_orchestrator = TrainingOrchestrator(config)
    return _training_orchestrator


def reset_training_orchestrator() -> None:
    """Reset the training orchestrator singleton (for testing)."""
    global _training_orchestrator
    _training_orchestrator = None
