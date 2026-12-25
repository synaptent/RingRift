"""Unified Training Orchestrator for RingRift AI.

Central orchestration module that integrates ALL training components:
- Distributed training (multi-GPU/multi-node)
- Hot data buffer (priority experience replay)
- Integrated enhancements (auxiliary tasks, gradient surgery, etc.)
- Checkpoint management (fault tolerance)
- Background evaluation (continuous Elo tracking)
- Adaptive controllers (learning rate, batch size)
- Online learning (TD-energy + outcome-contrastive for EBMO)

This provides a single entry point for advanced training with all features
properly integrated and coordinated.

Related Modules:
    - archive/deprecated_training/orchestrated_training.py: Archived manager
      lifecycle compatibility surface, re-exported from ``app.training`` for
      migrations only.
    - This module (unified_orchestrator.py): Low-level training execution
      (GPU training, data loading, distributed). Use for actual training runs.

Usage:
    from app.training.unified_orchestrator import (
        UnifiedTrainingOrchestrator,
        OrchestratorConfig,
    )

    config = OrchestratorConfig(
        board_type="square8",
        num_players=2,
        enable_distributed=True,
        enable_hot_buffer=True,
        enable_background_eval=True,
    )

    orchestrator = UnifiedTrainingOrchestrator(model, config)

    with orchestrator:
        for epoch in range(epochs):
            for batch in orchestrator.get_dataloader():
                loss = orchestrator.train_step(batch)
"""

from __future__ import annotations

import contextlib
import logging
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Use shared lazy torch import to prevent OOM in orchestrator processes
from app.training.utils import get_torch

# Training metrics publishing (December 2025 consolidation)
try:
    from app.training.metrics_integration import TrainingMetrics
    _HAS_TRAINING_METRICS = True
except ImportError:
    _HAS_TRAINING_METRICS = False
    TrainingMetrics = None

# Training event publishing (December 2025 consolidation)
try:
    from app.training.event_integration import (
        publish_checkpoint_saved_sync,
        publish_step_completed_sync,
    )
    _HAS_TRAINING_EVENTS = True
except ImportError:
    _HAS_TRAINING_EVENTS = False
    publish_step_completed_sync = None
    publish_checkpoint_saved_sync = None

# Distributed locking for cross-node coordination (December 2025)
try:
    from app.training.locking_integration import TrainingLocks
    _HAS_DISTRIBUTED_LOCKS = True
except ImportError:
    _HAS_DISTRIBUTED_LOCKS = False
    TrainingLocks = None

# Improvement optimizer for positive feedback acceleration (December 2025)
try:
    from app.training.improvement_optimizer import (
        get_improvement_optimizer,
        ImprovementOptimizer,
    )
    _HAS_IMPROVEMENT_OPTIMIZER = True
except ImportError:
    _HAS_IMPROVEMENT_OPTIMIZER = False
    get_improvement_optimizer = None
    ImprovementOptimizer = None

# Curriculum feedback for dynamic weight adjustment (December 2025)
try:
    from app.training.curriculum_feedback import (
        CurriculumFeedback,
        get_curriculum_feedback,
        wire_elo_to_curriculum,
        wire_plateau_to_curriculum,
        wire_tournament_to_curriculum,
    )
    _HAS_CURRICULUM_FEEDBACK = True
except ImportError:
    _HAS_CURRICULUM_FEEDBACK = False
    CurriculumFeedback = None
    get_curriculum_feedback = None
    wire_elo_to_curriculum = None
    wire_plateau_to_curriculum = None
    wire_tournament_to_curriculum = None

# Rollback manager for automatic rollback on regression (December 2025)
try:
    from app.training.rollback_manager import (
        AutoRollbackHandler,
        RollbackManager,
        wire_regression_to_rollback,
    )
    _HAS_ROLLBACK_MANAGER = True
except ImportError:
    _HAS_ROLLBACK_MANAGER = False
    AutoRollbackHandler = None
    RollbackManager = None
    wire_regression_to_rollback = None

# Quality bridge for quality-weighted sampling (December 2025)
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from app.training.quality_bridge import (
            QualityBridge,
            get_quality_bridge,
        )
    _HAS_QUALITY_BRIDGE = True
except ImportError:
    _HAS_QUALITY_BRIDGE = False
    QualityBridge = None
    get_quality_bridge = None

# High-tier training config for 2000+ Elo (December 2025)
try:
    from app.training.high_tier_config import (
        HighTierTrainingConfig,
        get_engine_mode_for_tier,
        get_high_tier_training_config,
        should_use_gumbel_engine,
    )
    _HAS_HIGH_TIER_CONFIG = True
except ImportError:
    _HAS_HIGH_TIER_CONFIG = False
    HighTierTrainingConfig = None
    get_engine_mode_for_tier = None
    get_high_tier_training_config = None
    should_use_gumbel_engine = None

# Online learning for continuous in-game learning (December 2025)
try:
    from app.training.online_learning import (
        EBMOOnlineLearner,
        OnlineLearningConfig,
        OnlineLearningMetrics,
        create_online_learner,
    )
    _HAS_ONLINE_LEARNING = True
except ImportError:
    _HAS_ONLINE_LEARNING = False
    EBMOOnlineLearner = None
    OnlineLearningConfig = None
    OnlineLearningMetrics = None
    create_online_learner = None


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class OrchestratorConfig:
    """Unified configuration for training orchestration.

    Combines all training subsystem configurations into a single config.
    """
    # Basic training settings
    board_type: str = "square8"
    num_players: int = 2
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 0.001
    auto_tune_batch_size: bool = True  # Auto-tune batch size via profiling

    # Data settings
    data_path: str | None = None
    train_val_split: float = 0.1

    # =========================================================================
    # Feature Flags
    # =========================================================================

    # Distributed training
    enable_distributed: bool = False
    world_size: int = 1
    compress_gradients: bool = False
    use_amp: bool = True

    # Hot data buffer (priority experience replay)
    enable_hot_buffer: bool = True
    hot_buffer_size: int = 10000
    hot_buffer_priority_alpha: float = 0.6

    # Quality bridge for quality-weighted sampling
    enable_quality_bridge: bool = True  # Use quality scores for sampling priority
    quality_weight_in_sampling: float = 0.4  # Weight for quality in combined sampling

    # Integrated enhancements
    enable_enhancements: bool = True
    enable_auxiliary_tasks: bool = True  # Aux heads: game length, outcome (+5-15 Elo)
    enable_gradient_surgery: bool = False
    enable_batch_scheduling: bool = False
    enable_elo_weighting: bool = True
    enable_curriculum: bool = True
    enable_augmentation: bool = True
    enable_reanalysis: bool = True  # Reanalyze historical games with current model (+20-40 Elo)
    reanalysis_blend_ratio: float = 0.7  # Blend: 0.7*new + 0.3*old values

    # Background evaluation (enabled by default for continuous Elo tracking)
    enable_background_eval: bool = True
    eval_interval_steps: int = 1000
    eval_games_per_check: int = 20

    # Checkpoint settings
    checkpoint_dir: str = "data/checkpoints"
    checkpoint_interval: int = 1000
    keep_top_k_checkpoints: int = 3
    auto_resume: bool = True

    # Adaptive settings
    enable_adaptive_lr: bool = True
    enable_adaptive_batch: bool = False

    # Improvement optimizer (positive feedback acceleration)
    enable_improvement_optimizer: bool = True
    improvement_feedback_interval: int = 100  # Steps between feedback updates

    # Curriculum feedback (dynamic weight adjustment based on performance)
    enable_curriculum_feedback: bool = True
    curriculum_wire_elo_events: bool = True  # Wire ELO_UPDATED → curriculum
    curriculum_wire_plateau_events: bool = True  # Wire PLATEAU_DETECTED → curriculum
    curriculum_wire_tournament_events: bool = True  # Wire EVALUATION_COMPLETED → curriculum

    # Rollback manager (automatic rollback on regression)
    enable_rollback: bool = True  # Enable rollback manager integration
    auto_rollback: bool = True  # Auto-rollback on CRITICAL regressions
    require_approval_for_severe: bool = True  # Require approval for SEVERE regressions

    # Online learning (continuous in-game learning)
    enable_online_learning: bool = False  # Off by default; use for EBMO online AI
    online_learning_buffer_size: int = 20
    online_learning_rate: float = 1e-5  # Very conservative for stability
    online_td_weight: float = 0.5  # Weight for TD-energy loss
    online_outcome_weight: float = 0.5  # Weight for outcome-contrastive loss

    # Logging
    log_interval: int = 100
    verbose: bool = False

    # =========================================================================
    # High-Tier Training (2000+ Elo) - December 2025
    # =========================================================================

    # Gumbel MCTS engine (default for D7+)
    use_gumbel_engine: bool = False  # Set True for high-tier training
    gumbel_simulation_budget: int = 800  # Increased Dec 2025 for 2000+ Elo target
    gumbel_temperature: float = 1.0

    # Multi-config training (all 12 board/player configurations)
    multi_config_training: bool = False  # Train across all configs
    config_round_robin: bool = True  # Rotate through configs

    # Crossboard promotion
    crossboard_promotion: bool = False  # Require 2000+ on all configs
    target_tier: str = "D8"
    target_elo: float = 2000.0

    # Vector value head for multi-player
    use_vector_value_head: bool = False  # Enable for 3p/4p games

    def __post_init__(self) -> None:
        if hasattr(self.board_type, "value"):
            self.board_type = str(self.board_type.value)


# =============================================================================
# Component Wrappers
# =============================================================================

class HotBufferWrapper:
    """Wrapper for hot data buffer integration."""

    def __init__(self, config: OrchestratorConfig):
        self.config = config
        self._buffer = None

    def initialize(self):
        """Initialize hot data buffer if enabled."""
        if not self.config.enable_hot_buffer:
            return

        try:
            from app.training.hot_data_buffer import HotDataBuffer
            self._buffer = HotDataBuffer(
                max_size=self.config.hot_buffer_size,
                training_threshold=self.config.batch_size * 10,
            )
            logger.info(f"[Orchestrator] HotDataBuffer initialized (size={self.config.hot_buffer_size})")
        except ImportError:
            logger.warning("[Orchestrator] HotDataBuffer not available")

    def add_game(self, game_record: Any):
        """Add a game to the buffer."""
        if self._buffer is not None:
            self._buffer.add_game(game_record)

    def get_batch(self, batch_size: int) -> tuple | None:
        """Get a training batch from the buffer."""
        if self._buffer is not None:
            return self._buffer.get_training_batch(batch_size)
        return None

    @property
    def available(self) -> bool:
        return self._buffer is not None


class EnhancementsWrapper:
    """Wrapper for integrated enhancements."""

    def __init__(self, config: OrchestratorConfig):
        self.config = config
        self._manager = None

    def initialize(self, model: Any = None):
        """Initialize enhancements manager if enabled."""
        if not self.config.enable_enhancements:
            return

        try:
            from app.training.integrated_enhancements import (
                IntegratedEnhancementsConfig,
                IntegratedTrainingManager,
            )

            enh_config = IntegratedEnhancementsConfig(
                auxiliary_tasks_enabled=self.config.enable_auxiliary_tasks,
                gradient_surgery_enabled=self.config.enable_gradient_surgery,
                batch_scheduling_enabled=self.config.enable_batch_scheduling,
                elo_weighting_enabled=self.config.enable_elo_weighting,
                curriculum_enabled=self.config.enable_curriculum,
                augmentation_enabled=self.config.enable_augmentation,
                reanalysis_enabled=self.config.enable_reanalysis,
                reanalysis_blend_ratio=self.config.reanalysis_blend_ratio,
            )

            self._manager = IntegratedTrainingManager(
                config=enh_config,
                model=model,
                board_type=self.config.board_type,
            )
            self._manager.initialize_all()
            logger.info("[Orchestrator] IntegratedEnhancements initialized")
        except ImportError as e:
            logger.warning(f"[Orchestrator] IntegratedEnhancements not available: {e}")

    def get_batch_size(self) -> int:
        """Get current batch size (may be dynamic)."""
        if self._manager is not None:
            return self._manager.get_batch_size()
        return self.config.batch_size

    def compute_sample_weights(self, opponent_elos: np.ndarray) -> np.ndarray:
        """Compute sample weights based on opponent Elo."""
        if self._manager is not None:
            return self._manager.compute_sample_weights(opponent_elos)
        return np.ones(len(opponent_elos))

    def augment_batch(self, features, policy_indices, policy_values):
        """Apply data augmentation to batch."""
        if self._manager is not None:
            return self._manager.augment_batch(features, policy_indices, policy_values)
        return features, policy_indices, policy_values

    def update_step(self, game_won: bool | None = None):
        """Update step counter and related components."""
        if self._manager is not None:
            self._manager.update_step(game_won)

    def get_curriculum_params(self) -> dict[str, Any]:
        """Get current curriculum stage parameters."""
        if self._manager is not None:
            return self._manager.get_curriculum_parameters()
        return {}

    def should_distill(self, current_epoch: int) -> bool:
        """Check if knowledge distillation should be triggered.

        Args:
            current_epoch: Current training epoch number

        Returns:
            True if distillation should be performed
        """
        if self._manager is not None:
            return self._manager.should_distill(current_epoch)
        return False

    def run_distillation(self, current_epoch: int, dataloader: Any) -> bool:
        """Run knowledge distillation from ensemble to current model.

        Args:
            current_epoch: Current training epoch
            dataloader: Training data loader

        Returns:
            True if distillation was successful
        """
        if self._manager is not None:
            return self._manager.run_distillation(current_epoch, dataloader)
        return False

    def get_distillation_stats(self) -> dict[str, Any]:
        """Get distillation statistics.

        Returns:
            Dictionary with distillation statistics
        """
        if self._manager is not None:
            return self._manager.get_distillation_stats()
        return {"enabled": False}

    @property
    def available(self) -> bool:
        return self._manager is not None


class DistributedWrapper:
    """Wrapper for distributed training."""

    def __init__(self, config: OrchestratorConfig):
        self.config = config
        self._trainer = None

    def initialize(self, model: Any, optimizer: Any = None):
        """Initialize distributed trainer if enabled."""
        if not self.config.enable_distributed or self.config.world_size <= 1:
            return

        try:
            from app.training.distributed_unified import (
                UnifiedDistributedConfig,
                UnifiedDistributedTrainer,
            )

            dist_config = UnifiedDistributedConfig(
                world_size=self.config.world_size,
                compress_gradients=self.config.compress_gradients,
                use_amp=self.config.use_amp,
                checkpoint_dir=self.config.checkpoint_dir,
                checkpoint_interval=self.config.checkpoint_interval,
            )

            self._trainer = UnifiedDistributedTrainer(model, dist_config, optimizer)
            self._trainer.setup()
            logger.info(f"[Orchestrator] Distributed training initialized (world_size={self.config.world_size})")
        except ImportError as e:
            logger.warning(f"[Orchestrator] Distributed training not available: {e}")

    def wrap_model(self, model: Any) -> Any:
        """Wrap model with DDP if distributed is enabled."""
        if self._trainer is not None:
            return self._trainer.model
        return model

    def train_step(self, batch: tuple, loss_fn: Callable) -> float:
        """Execute distributed training step."""
        if self._trainer is not None:
            return self._trainer.train_step(batch, loss_fn)
        return 0.0

    def barrier(self):
        """Synchronization barrier."""
        if self._trainer is not None:
            self._trainer.barrier()

    def cleanup(self):
        """Cleanup distributed resources."""
        if self._trainer is not None:
            self._trainer.cleanup()

    @property
    def is_main_process(self) -> bool:
        if self._trainer is not None:
            return self._trainer.is_main_process
        return True

    @property
    def available(self) -> bool:
        return self._trainer is not None


class QualityBridgeWrapper:
    """Wrapper for quality-weighted sampling integration."""

    def __init__(self, config: OrchestratorConfig):
        self.config = config
        self._bridge = None

    def initialize(self):
        """Initialize quality bridge if enabled."""
        if not self.config.enable_quality_bridge:
            return

        if not _HAS_QUALITY_BRIDGE:
            logger.debug("[Orchestrator] QualityBridge not available")
            return

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                from app.training.quality_bridge import QualityBridgeConfig

            bridge_config = QualityBridgeConfig(
                enable_quality_scoring=True,
                quality_weight_in_sampling=self.config.quality_weight_in_sampling,
            )
            self._bridge = get_quality_bridge(bridge_config)
            # Force initial refresh
            game_count = self._bridge.refresh(force=True)
            logger.info(
                f"[Orchestrator] QualityBridge initialized ({game_count} games, "
                f"weight={self.config.quality_weight_in_sampling})"
            )
        except Exception as e:
            logger.warning(f"[Orchestrator] QualityBridge initialization failed: {e}")

    def configure_hot_buffer(self, buffer_wrapper: HotBufferWrapper) -> int:
        """Configure HotDataBuffer with quality lookups.

        Args:
            buffer_wrapper: HotBufferWrapper with initialized buffer

        Returns:
            Number of games configured with quality scores
        """
        if self._bridge is None or buffer_wrapper._buffer is None:
            return 0

        try:
            count = self._bridge.configure_hot_data_buffer(buffer_wrapper._buffer)
            logger.info(f"[Orchestrator] Configured HotDataBuffer with {count} quality scores")
            return count
        except Exception as e:
            logger.warning(f"[Orchestrator] Failed to configure HotDataBuffer quality: {e}")
            return 0

    def get_quality_lookup(self) -> dict[str, float]:
        """Get quality score lookup dictionary."""
        if self._bridge is None:
            return {}
        return self._bridge.get_quality_lookup(auto_refresh=False)

    def get_stats(self) -> dict:
        """Get quality bridge statistics."""
        if self._bridge is None:
            return {}
        stats = self._bridge.get_stats()
        return {
            "quality_lookup_size": stats.quality_lookup_size,
            "avg_quality_score": stats.avg_quality_score,
            "high_quality_count": stats.high_quality_count,
        }

    @property
    def available(self) -> bool:
        return self._bridge is not None


class OnlineLearningWrapper:
    """Wrapper for online learning integration.

    Enables continuous in-game learning with EBMO-style TD-energy updates.
    Games can be fed back into the hot buffer for prioritized replay.
    """

    def __init__(self, config: OrchestratorConfig):
        self.config = config
        self._learner = None
        self._metrics_history: list[OnlineLearningMetrics] = []

    def initialize(self, network: Any):
        """Initialize online learner if enabled."""
        if not self.config.enable_online_learning:
            return

        if not _HAS_ONLINE_LEARNING:
            logger.debug("[Orchestrator] OnlineLearning not available")
            return

        try:
            online_config = OnlineLearningConfig(
                buffer_size=self.config.online_learning_buffer_size,
                learning_rate=self.config.online_learning_rate,
                td_weight=self.config.online_td_weight,
                outcome_weight=self.config.online_outcome_weight,
            )
            self._learner = create_online_learner(network, config=online_config)
            logger.info(
                f"[Orchestrator] OnlineLearning initialized "
                f"(buffer={self.config.online_learning_buffer_size}, "
                f"lr={self.config.online_learning_rate})"
            )
        except Exception as e:
            logger.warning(f"[Orchestrator] OnlineLearning initialization failed: {e}")

    def record_transition(self, state: Any, move: Any, player: int, next_state: Any):
        """Record a state transition for online learning."""
        if self._learner is not None:
            self._learner.record_transition(state, move, player, next_state)

    def update_from_game(self, winner: int | None) -> OnlineLearningMetrics | None:
        """Run online learning update after game completes."""
        if self._learner is not None:
            metrics = self._learner.update_from_game(winner)
            if metrics is not None:
                self._metrics_history.append(metrics)
            return metrics
        return None

    def get_game_record(self) -> Any:
        """Get current game record for hot buffer integration."""
        if self._learner is not None and hasattr(self._learner, "get_game_record"):
            return self._learner.get_game_record()
        return None

    def get_stats(self) -> dict:
        """Get online learning statistics."""
        if not self._metrics_history:
            return {}
        recent = self._metrics_history[-10:]  # Last 10 updates
        td_losses = [
            float(m.td_loss)
            for m in recent
            if isinstance(m.td_loss, (int, float))
            and not isinstance(m.td_loss, bool)
            and math.isfinite(m.td_loss)
        ]
        outcome_losses = [
            float(m.outcome_loss)
            for m in recent
            if isinstance(m.outcome_loss, (int, float))
            and not isinstance(m.outcome_loss, bool)
            and math.isfinite(m.outcome_loss)
        ]
        return {
            "total_updates": len(self._metrics_history),
            "avg_td_loss": sum(td_losses) / len(td_losses) if td_losses else 0.0,
            "avg_outcome_loss": (
                sum(outcome_losses) / len(outcome_losses) if outcome_losses else 0.0
            ),
        }

    @property
    def available(self) -> bool:
        return self._learner is not None


class BackgroundEvalWrapper:
    """Wrapper for background evaluation."""

    def __init__(self, config: OrchestratorConfig):
        self.config = config
        self._evaluator = None

    def initialize(self, model_getter: Callable):
        """Initialize background evaluator if enabled."""
        if not self.config.enable_background_eval:
            return

        try:
            from app.training.background_eval import (
                BackgroundEvaluator,
                EvalConfig,
            )

            eval_config = EvalConfig(
                eval_interval_steps=self.config.eval_interval_steps,
                games_per_eval=self.config.eval_games_per_check,
            )

            self._evaluator = BackgroundEvaluator(model_getter, eval_config)
            logger.info("[Orchestrator] BackgroundEvaluator initialized")
        except ImportError as e:
            logger.warning(f"[Orchestrator] BackgroundEvaluator not available: {e}")

    def start(self):
        """Start background evaluation thread."""
        if self._evaluator is not None:
            self._evaluator.start()

    def stop(self):
        """Stop background evaluation thread."""
        if self._evaluator is not None:
            self._evaluator.stop()

    def update_step(self, step: int):
        """Update current training step."""
        if self._evaluator is not None:
            self._evaluator.update_step(step)

    def get_current_elo(self) -> float | None:
        """Get current Elo estimate, or None if the latest check gave no rating."""
        if self._evaluator is not None:
            return self._evaluator.get_current_elo()
        # Use canonical INITIAL_ELO_RATING from app.config.thresholds
        from app.config.thresholds import INITIAL_ELO_RATING
        return INITIAL_ELO_RATING

    def should_early_stop(self) -> bool:
        """Check if training should early stop."""
        if self._evaluator is not None:
            return self._evaluator.should_early_stop()
        return False

    @property
    def available(self) -> bool:
        return self._evaluator is not None


class CheckpointWrapper:
    """Wrapper for unified checkpoint management.

    Uses checkpoint_unified.py which consolidates:
    - fault_tolerance.py: Comprehensive metadata, hash verification, types
    - advanced_training.py SmartCheckpointManager: Adaptive frequency
    """

    def __init__(self, config: OrchestratorConfig):
        self.config = config
        self._manager = None

    def initialize(self):
        """Initialize unified checkpoint manager."""
        try:
            from app.training.checkpoint_unified import (
                UnifiedCheckpointConfig,
                UnifiedCheckpointManager,
            )

            ckpt_config = UnifiedCheckpointConfig(
                checkpoint_dir=Path(self.config.checkpoint_dir),
                max_checkpoints=self.config.keep_top_k_checkpoints + 5,
                keep_best=self.config.keep_top_k_checkpoints,
                checkpoint_interval_steps=self.config.checkpoint_interval,
                adaptive_enabled=True,
            )

            self._manager = UnifiedCheckpointManager(ckpt_config)
            logger.info(f"[Orchestrator] UnifiedCheckpointManager initialized (dir={self.config.checkpoint_dir})")
        except ImportError as e:
            logger.warning(f"[Orchestrator] Checkpoint manager not available: {e}")

    def should_save(self, epoch: int, loss: float, step: int | None = None) -> bool:
        """Check if checkpoint should be saved using adaptive logic."""
        if self._manager is None:
            return False
        if hasattr(self._manager, 'should_save'):
            return self._manager.should_save(epoch=epoch, loss=loss, step=step)
        # Fallback for non-unified manager
        return (
            step is not None
            and self.config.checkpoint_interval > 0
            and step % self.config.checkpoint_interval == 0
        )

    def save(self, model_state: dict, progress: Any, metrics: dict | None = None):
        """Save checkpoint."""
        if self._manager is not None:
            # Import from canonical source (fault_tolerance re-exports from checkpoint_unified)
            from app.training.fault_tolerance import CheckpointType

            self._manager.save_checkpoint(
                model_state=model_state,
                progress=progress,
                checkpoint_type=CheckpointType.REGULAR,
                metrics=metrics,
            )

    def save_best(self, model_state: dict, progress: Any, metric_name: str, metric_value: float):
        """Save checkpoint if this is the best by metric."""
        if self._manager is None:
            return
        if hasattr(self._manager, 'save_best_if_improved'):
            self._manager.save_best_if_improved(
                model_state=model_state,
                progress=progress,
                metric_name=metric_name,
                metric_value=metric_value,
            )

    def load_latest(self) -> dict | None:
        """Load latest checkpoint."""
        if self._manager is not None:
            return self._manager.load_checkpoint()
        return None

    def load_best(self, metric_name: str = 'loss') -> dict | None:
        """Load best checkpoint by metric."""
        if self._manager is not None and hasattr(self._manager, 'load_checkpoint'):
            return self._manager.load_checkpoint(best_by_metric=metric_name)
        return None

    def get_stats(self) -> dict[str, Any]:
        """Get checkpoint manager statistics."""
        if self._manager is not None and hasattr(self._manager, 'get_stats'):
            return self._manager.get_stats()
        return {}

    @property
    def available(self) -> bool:
        return self._manager is not None


# =============================================================================
# Unified Orchestrator
# =============================================================================

class UnifiedTrainingOrchestrator:
    """Unified training orchestrator for STEP-LEVEL training operations.

    .. note:: Orchestrator Hierarchy (2025-12)
        - **UnifiedTrainingOrchestrator** (this): Step-level training operations
          (forward/backward pass, hot buffer, checkpoints, enhancements)
        - **TrainingOrchestrator** (archived compatibility re-export from
          ``app.training``): Manager lifecycle coordination for legacy callers
        - **ModelSyncCoordinator** (model_lifecycle.py): Model registry sync
        - **P2P Coordinators** (p2p_integration.py): P2P cluster REST API wrappers

    Use this class when you need to run training steps with advanced features.
    For higher-level pipeline orchestration, use
    ``app.training.train_loop.run_training_loop`` or the archived
    ``TrainingOrchestrator`` compatibility re-export from ``app.training`` only
    while migrating older code.

    Provides a single entry point for training with:
    - Distributed training support
    - Priority experience replay (hot buffer)
    - Integrated enhancements (auxiliary tasks, gradient surgery, etc.)
    - Background Elo evaluation
    - Fault-tolerant checkpointing
    - Adaptive learning rate and batch size

    All components are optional and can be enabled/disabled via config.
    """

    def __init__(
        self,
        model: Any,
        config: OrchestratorConfig | None = None,
        optimizer: Any | None = None,
        loss_fn: Callable | None = None,
    ):
        """Initialize unified training orchestrator.

        Args:
            model: PyTorch model to train
            config: Orchestrator configuration
            optimizer: Optional optimizer (created if not provided)
            loss_fn: Optional loss function
        """
        self.config = config or OrchestratorConfig()
        self._model = model
        self._optimizer = optimizer
        self._loss_fn = loss_fn

        # State
        self._step = 0
        self._epoch = 0
        self._initialized = False

        # Loss history for training quality feedback (plateau/overfit detection)
        self._loss_history: list[float] = []
        self._val_loss_history: list[float] = []
        self._loss_history_maxlen = 100  # Keep last 100 steps

        # Component wrappers
        self._hot_buffer = HotBufferWrapper(self.config)
        self._quality_bridge = QualityBridgeWrapper(self.config)
        self._enhancements = EnhancementsWrapper(self.config)
        self._distributed = DistributedWrapper(self.config)
        self._background_eval = BackgroundEvalWrapper(self.config)
        self._checkpoint = CheckpointWrapper(self.config)
        self._online_learning = OnlineLearningWrapper(self.config)

        # Improvement optimizer (singleton, shared across orchestrators)
        self._improvement_optimizer: ImprovementOptimizer | None = None
        self._training_start_time: float = 0.0
        self._epoch_start_time: float = 0.0

        # Curriculum feedback (singleton, shared across orchestrators)
        self._curriculum_feedback: CurriculumFeedback | None = None
        self._elo_watcher = None
        self._plateau_watcher = None

        # Rollback handler (wires regression detection to automatic rollback)
        self._rollback_handler: AutoRollbackHandler | None = None

        logger.info(f"[Orchestrator] Created for {self.config.board_type}_{self.config.num_players}p")

    def initialize(self):
        """Initialize all enabled components with health tracking."""
        if self._initialized:
            return

        import time as _time
        torch = get_torch()

        # Track component health and initialization times
        component_health: dict[str, dict[str, Any]] = {}
        total_start = _time.perf_counter()

        # Create optimizer if not provided
        if self._optimizer is None:
            self._optimizer = torch.optim.AdamW(
                self._model.parameters(),
                lr=self.config.learning_rate,
            )

        # Auto-tune batch size if enabled and on GPU
        if self.config.auto_tune_batch_size and torch.cuda.is_available():
            self._auto_tune_batch_size(torch)

        # Initialize components in order with timing and error tracking
        def _init_component(name: str, init_fn, *args) -> bool:
            """Initialize a component with health tracking."""
            start = _time.perf_counter()
            try:
                init_fn(*args)
                elapsed_ms = (_time.perf_counter() - start) * 1000
                component_health[name] = {
                    "status": "ok",
                    "init_time_ms": round(elapsed_ms, 2),
                    "error": None,
                }
                logger.debug(f"[Orchestrator] {name} initialized in {elapsed_ms:.1f}ms")
                return True
            except Exception as e:
                elapsed_ms = (_time.perf_counter() - start) * 1000
                component_health[name] = {
                    "status": "failed",
                    "init_time_ms": round(elapsed_ms, 2),
                    "error": str(e),
                }
                logger.warning(f"[Orchestrator] {name} initialization failed: {e}")
                return False

        _init_component("Checkpoint", self._checkpoint.initialize)
        _init_component("HotBuffer", self._hot_buffer.initialize)
        _init_component("QualityBridge", self._quality_bridge.initialize)

        # Configure HotBuffer with quality lookups (must happen after both are initialized)
        if self._hot_buffer.available and self._quality_bridge.available:
            try:
                quality_count = self._quality_bridge.configure_hot_buffer(self._hot_buffer)
                if quality_count > 0:
                    logger.debug(f"[Orchestrator] HotBuffer quality configured: {quality_count} games")
            except Exception as e:
                logger.debug(f"[Orchestrator] HotBuffer quality configuration skipped: {e}")

        _init_component("Enhancements", self._enhancements.initialize, self._model)
        _init_component("Distributed", self._distributed.initialize, self._model, self._optimizer)
        _init_component("BackgroundEval", self._background_eval.initialize, lambda: self._model)
        _init_component("OnlineLearning", self._online_learning.initialize, self._model)

        # Wire online learning to hot buffer for experience replay
        if self._online_learning.available and self._hot_buffer.available:
            logger.debug("[Orchestrator] OnlineLearning→HotBuffer pipeline enabled")

        # Initialize improvement optimizer (singleton)
        if self.config.enable_improvement_optimizer and _HAS_IMPROVEMENT_OPTIMIZER:
            try:
                self._improvement_optimizer = get_improvement_optimizer()
                self._training_start_time = _time.time()
                component_health["ImprovementOptimizer"] = {
                    "status": "ok",
                    "init_time_ms": 0.1,
                    "error": None,
                }
                logger.debug("[Orchestrator] ImprovementOptimizer connected")
            except Exception as e:
                component_health["ImprovementOptimizer"] = {
                    "status": "failed",
                    "init_time_ms": 0,
                    "error": str(e),
                }
                logger.warning(f"[Orchestrator] ImprovementOptimizer initialization failed: {e}")

        # Initialize curriculum feedback (singleton with event watchers)
        if self.config.enable_curriculum_feedback and _HAS_CURRICULUM_FEEDBACK:
            try:
                self._curriculum_feedback = get_curriculum_feedback()

                # Wire event-based curriculum updates
                if self.config.curriculum_wire_elo_events and wire_elo_to_curriculum:
                    self._elo_watcher = wire_elo_to_curriculum(
                        significant_elo_change=30.0,
                        auto_export=True,
                    )
                if self.config.curriculum_wire_plateau_events and wire_plateau_to_curriculum:
                    self._plateau_watcher = wire_plateau_to_curriculum(
                        rebalance_cooldown_seconds=600.0,
                        auto_export=True,
                    )
                if self.config.curriculum_wire_tournament_events and wire_tournament_to_curriculum:
                    self._tournament_watcher = wire_tournament_to_curriculum(
                        rebalance_cooldown_seconds=300.0,
                        auto_export=True,
                    )

                component_health["CurriculumFeedback"] = {
                    "status": "ok",
                    "init_time_ms": 0.1,
                    "error": None,
                }
                logger.debug("[Orchestrator] CurriculumFeedback connected")
            except Exception as e:
                component_health["CurriculumFeedback"] = {
                    "status": "failed",
                    "init_time_ms": 0,
                    "error": str(e),
                }
                logger.warning(f"[Orchestrator] CurriculumFeedback initialization failed: {e}")

        # Initialize rollback manager with regression→rollback wiring (December 2025)
        if self.config.enable_rollback and _HAS_ROLLBACK_MANAGER:
            try:
                from app.training.model_registry import get_model_registry

                # Get registry and wire regression detection to automatic rollback
                registry = get_model_registry()
                self._rollback_handler = wire_regression_to_rollback(
                    registry=registry,
                    auto_rollback_enabled=self.config.auto_rollback,
                    require_approval_for_severe=self.config.require_approval_for_severe,
                    subscribe_to_events=True,
                )

                component_health["RollbackManager"] = {
                    "status": "ok",
                    "init_time_ms": 0.1,
                    "error": None,
                }
                logger.info(
                    f"[Orchestrator] RollbackManager wired "
                    f"(auto={self.config.auto_rollback}, "
                    f"require_approval={self.config.require_approval_for_severe})"
                )
            except Exception as e:
                component_health["RollbackManager"] = {
                    "status": "failed",
                    "init_time_ms": 0,
                    "error": str(e),
                }
                logger.warning(f"[Orchestrator] RollbackManager initialization failed: {e}")

        # Wrap model if distributed
        if self._distributed.available:
            self._model = self._distributed.wrap_model(self._model)

        # Try to resume from checkpoint
        if self.config.auto_resume:
            self._try_resume()

        self._initialized = True
        total_elapsed = (_time.perf_counter() - total_start) * 1000

        # Build component status summary
        wrapper_attr_map = {
            "Distributed": "_distributed",
            "HotBuffer": "_hot_buffer",
            "QualityBridge": "_quality_bridge",
            "Enhancements": "_enhancements",
            "BackgroundEval": "_background_eval",
            "Checkpoint": "_checkpoint",
            "OnlineLearning": "_online_learning",
        }
        active = []
        failed = []
        for name, health in component_health.items():
            attr = wrapper_attr_map.get(name, f"_{name.lower()}")
            wrapper = getattr(self, attr, None)
            if wrapper is not None and hasattr(wrapper, "available"):
                if getattr(wrapper, "available", False):
                    active.append(name)
                elif health["status"] == "failed":
                    failed.append(name)
            elif health["status"] == "ok":
                active.append(name)
            elif health["status"] == "failed":
                failed.append(name)

        # Store health status for monitoring
        self._component_health = component_health
        self._init_time_ms = round(total_elapsed, 2)

        # Log summary
        if failed:
            logger.warning(
                f"[Orchestrator] Initialized in {total_elapsed:.0f}ms. "
                f"Active: [{', '.join(active) or 'none'}], "
                f"Failed: [{', '.join(failed)}]"
            )
        else:
            logger.info(
                f"[Orchestrator] Initialized in {total_elapsed:.0f}ms. "
                f"Active: [{', '.join(active) or 'basic'}]"
            )

        # Log detailed timing in debug mode
        if logger.isEnabledFor(logging.DEBUG):
            for name, health in component_health.items():
                logger.debug(
                    f"[Orchestrator] Component {name}: "
                    f"status={health['status']}, time={health['init_time_ms']}ms"
                )

    def get_health_status(self) -> dict[str, Any]:
        """Get component health status for monitoring.

        Returns:
            Dict with component health info including:
            - initialized: Whether orchestrator is initialized
            - init_time_ms: Total initialization time
            - components: Per-component health details
        """
        return {
            "initialized": self._initialized,
            "init_time_ms": getattr(self, '_init_time_ms', 0),
            "components": getattr(self, '_component_health', {}),
            "active_components": [
                name for name, health in getattr(self, '_component_health', {}).items()
                if health.get("status") == "ok"
            ],
        }

    def _try_resume(self):
        """Try to resume from checkpoint."""
        if not self._checkpoint.available:
            return

        checkpoint = self._checkpoint.load_latest()
        if isinstance(checkpoint, dict):
            get_torch()
            state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict")
            if not isinstance(state_dict, dict) or not state_dict:
                raise ValueError(
                    "Checkpoint has no model weights (model_state_dict/state_dict); refusing to resume"
                )
            self._model.load_state_dict(state_dict)
            if self._optimizer and isinstance(checkpoint.get("optimizer_state_dict"), dict):
                self._optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            raw_progress = checkpoint.get("progress")
            progress = raw_progress if isinstance(raw_progress, dict) else {}
            self._step = progress.get("global_step", checkpoint.get("step", 0))
            self._epoch = progress.get("epoch", checkpoint.get("epoch", 0))
            logger.info(f"[Orchestrator] Resumed from step {self._step}, epoch {self._epoch}")

    def _auto_tune_batch_size(self, _torch_module) -> None:
        """Auto-tune batch size via GPU profiling.

        Uses binary search with actual forward/backward passes to find the
        largest batch size that fits in GPU memory. Updates config.batch_size
        with the tuned value.
        """
        try:
            from app.training.config import auto_tune_batch_size as tune_batch_fn

            original_batch = self.config.batch_size
            device = next(self._model.parameters()).device

            # Determine feature shape based on board type
            # Board sizes are bounding boxes: hex8=9 (radius 4), hexagonal=25 (radius 12)
            board_key = (
                self.config.board_type.value
                if hasattr(self.config.board_type, "value")
                else str(self.config.board_type)
            )
            board_size_map = {
                "square8": 8,
                "square19": 19,
                "hex8": 9,  # Hex8 bounding box = 2*radius + 1 = 9 for radius=4
                "hexagonal": 25,
            }
            board_size = board_size_map.get(board_key, 8)
            history_length = 3  # Default history length
            base_channels = 16 if board_key in ("hex8", "hexagonal") else 14

            # Feature channels: base_channels * (history_length + 1) frames (current + history)
            feature_shape = (base_channels * (history_length + 1), board_size, board_size)
            globals_shape = (20,)  # 20 global features
            policy_size = board_size * board_size * 15  # Approximate policy size

            logger.info(f"[Orchestrator] Auto-tuning batch size (current: {original_batch})...")

            tuned_batch = tune_batch_fn(
                model=self._model,
                device=device,
                feature_shape=feature_shape,
                globals_shape=globals_shape,
                policy_size=policy_size,
                min_batch=max(32, original_batch // 4),
                max_batch=min(8192, original_batch * 8),
            )

            # Update config with tuned value (create a new dataclass if frozen)
            if tuned_batch != original_batch:
                # OrchestratorConfig is a dataclass, update via object.__setattr__
                object.__setattr__(self.config, 'batch_size', tuned_batch)
                logger.info(f"[Orchestrator] Auto-tuned batch size: {tuned_batch} (was {original_batch})")
            else:
                logger.info(f"[Orchestrator] Batch size unchanged after auto-tune: {tuned_batch}")

        except Exception as e:
            logger.warning(f"[Orchestrator] Batch size auto-tuning failed: {e}. Using original.")

    def train_step(self, batch: tuple[Any, ...]) -> dict[str, float]:
        """Execute a single training step.

        Args:
            batch: Input batch (features, policy_targets, value_targets, ...)

        Returns:
            Dictionary of losses and metrics
        """
        torch = get_torch()

        if not self._initialized:
            self.initialize()

        # Get dynamic batch size from enhancements
        if self._enhancements.available and self.config.enable_batch_scheduling:
            self._enhancements.get_batch_size()
        else:
            pass

        # Apply data augmentation
        effective_batch = batch
        if self._enhancements.available and self.config.enable_augmentation:
            features = batch[0]
            if len(batch) > 2:
                # Sparse policy format
                orig_idx_is_list = isinstance(batch[1], list)
                orig_val_is_list = isinstance(batch[2], list)
                policy_indices = batch[1] if orig_idx_is_list else [batch[1]]
                policy_values = batch[2] if orig_val_is_list else [batch[2]]
                aug_features, aug_indices, aug_values = self._enhancements.augment_batch(
                    features, policy_indices, policy_values
                )
                unwrapped_idx = (
                    aug_indices
                    if orig_idx_is_list or not (isinstance(aug_indices, list) and len(aug_indices) == 1)
                    else aug_indices[0]
                )
                unwrapped_val = (
                    aug_values
                    if orig_val_is_list or not (isinstance(aug_values, list) and len(aug_values) == 1)
                    else aug_values[0]
                )
                effective_batch = (aug_features, unwrapped_idx, unwrapped_val, *batch[3:])

        # Forward pass
        self._model.train()

        if self._distributed.available:
            loss = self._distributed.train_step(effective_batch, self._loss_fn)
            metrics = {"loss": loss}
        else:
            # Standard training step
            inputs = effective_batch[0]
            first_param = next(self._model.parameters(), None)
            model_device = getattr(first_param, "device", None)
            if isinstance(model_device, torch.device):
                if hasattr(inputs, "to"):
                    inputs = inputs.to(model_device)
            elif torch.cuda.is_available() and hasattr(inputs, "cuda"):
                inputs = inputs.cuda()

            self._optimizer.zero_grad()
            outputs = self._model(inputs)

            if self._loss_fn is not None:
                targets = effective_batch[1] if len(effective_batch) > 1 else None
                if targets is not None:
                    if isinstance(model_device, torch.device):
                        if hasattr(targets, "to"):
                            targets = targets.to(model_device)
                    elif torch.cuda.is_available() and hasattr(targets, "cuda"):
                        targets = targets.cuda()
                loss = self._loss_fn(outputs, targets)
            else:
                loss = outputs if isinstance(outputs, torch.Tensor) else outputs[0]

            loss.backward()
            self._optimizer.step()

            metrics = {"loss": loss.item()}

        # Update step counters
        self._step += 1
        self._enhancements.update_step()
        self._background_eval.update_step(self._step)

        # Publish training metrics
        config_key = f"{self.config.board_type}_{self.config.num_players}p"
        if _HAS_TRAINING_METRICS and TrainingMetrics is not None:
            lr = self._optimizer.param_groups[0].get("lr", 0.0) if self._optimizer else 0.0
            TrainingMetrics.step(
                config_key=config_key,
                step=self._step,
                loss=metrics.get("loss", 0.0),
                learning_rate=lr,
            )

        # Publish step completed event (every N steps to avoid event flood)
        if (
            _HAS_TRAINING_EVENTS
            and self.config.log_interval > 0
            and self._step % self.config.log_interval == 0
        ):
            try:
                publish_step_completed_sync(
                    config_key=config_key,
                    step=self._step,
                    loss=metrics.get("loss", 0.0),
                )
            except Exception as e:
                logger.debug(f"[Orchestrator] Event publish failed: {e}")

        # Periodic checkpointing
        if (
            self.config.checkpoint_interval > 0
            and self._step % self.config.checkpoint_interval == 0
        ):
            self._save_checkpoint(metrics)

        # Log progress
        if (
            self.config.verbose
            and self.config.log_interval > 0
            and self._step % self.config.log_interval == 0
        ):
            self._log_progress(metrics)

        # Track loss history for training quality feedback (finite values only)
        if "loss" in metrics:
            loss_val = metrics["loss"]
            if (
                isinstance(loss_val, (int, float))
                and not isinstance(loss_val, bool)
                and math.isfinite(loss_val)
            ):
                self._loss_history.append(float(loss_val))
                if len(self._loss_history) > self._loss_history_maxlen:
                    self._loss_history.pop(0)
        if "val_loss" in metrics:
            val_loss = metrics["val_loss"]
            if (
                isinstance(val_loss, (int, float))
                and not isinstance(val_loss, bool)
                and math.isfinite(val_loss)
            ):
                self._val_loss_history.append(float(val_loss))
                if len(self._val_loss_history) > self._loss_history_maxlen:
                    self._val_loss_history.pop(0)

        # Improvement optimizer feedback (periodic to avoid overhead)
        if (
            self._improvement_optimizer is not None
            and self.config.improvement_feedback_interval > 0
            and self._step % self.config.improvement_feedback_interval == 0
        ):
            self._emit_improvement_feedback(metrics)

        return metrics

    def _save_checkpoint(self, metrics: dict[str, float]):
        """Save training checkpoint."""
        if not self._checkpoint.available:
            return

        if not self._distributed.is_main_process:
            return

        config_key = f"{self.config.board_type}_{self.config.num_players}p"

        # Use distributed lock for cross-node coordination (December 2025)
        if _HAS_DISTRIBUTED_LOCKS and TrainingLocks is not None:
            with TrainingLocks.checkpoint_save(config_key, timeout=120) as lock:
                if not lock:
                    logger.warning(
                        f"[Orchestrator] Could not acquire checkpoint lock for {config_key}, "
                        f"another node may be saving"
                    )
                    return
                self._save_checkpoint_locked(metrics, config_key)
        else:
            # Fallback to unlocked save if distributed locks unavailable
            self._save_checkpoint_locked(metrics, config_key)

    def _save_checkpoint_locked(self, metrics: dict[str, float], config_key: str):
        """Save checkpoint while holding the distributed lock.

        Args:
            metrics: Training metrics to save
            config_key: Configuration key for event publishing
        """
        try:
            # Import from canonical source (fault_tolerance re-exports from checkpoint_unified)
            from app.training.fault_tolerance import TrainingProgress

            progress = TrainingProgress(
                epoch=self._epoch,
                global_step=self._step,
                learning_rate=self.config.learning_rate,
            )

            self._checkpoint.save(
                model_state=self._model.state_dict(),
                progress=progress,
                metrics=metrics,
            )

            # Publish checkpoint metric and event
            if _HAS_TRAINING_METRICS and TrainingMetrics is not None:
                TrainingMetrics.checkpoint(
                    config_key=config_key,
                    step=self._step,
                    is_best=False,  # Best checkpoint tracking handled separately
                )
            if _HAS_TRAINING_EVENTS and publish_checkpoint_saved_sync is not None:
                try:
                    checkpoint_path = str(self._checkpoint._manager._checkpoint_dir) if hasattr(self._checkpoint, '_manager') else ""
                    publish_checkpoint_saved_sync(
                        config_key=config_key,
                        checkpoint_path=checkpoint_path,
                        step=self._step,
                    )
                except Exception as evt_e:
                    logger.debug(f"[Orchestrator] Checkpoint event publish failed: {evt_e}")
        except Exception as e:
            logger.warning(f"[Orchestrator] Checkpoint save failed: {e}")

    def _log_progress(self, metrics: dict[str, float]):
        """Log training progress."""
        elo = self._background_eval.get_current_elo()
        curriculum = self._enhancements.get_curriculum_params()
        stage = curriculum.get("name", "default")

        logger.info(
            f"[Orchestrator] Step {self._step}: "
            f"loss={metrics.get('loss', 0):.4f}, "
            f"elo={'none' if elo is None else f'{elo:.0f}'}, "
            f"stage={stage}"
        )

    def _emit_improvement_feedback(self, metrics: dict[str, float]):
        """Emit periodic feedback to improvement optimizer.

        Called every `improvement_feedback_interval` steps to update
        the optimizer with current training quality signals.
        """
        if self._improvement_optimizer is None:
            return

        try:
            # Get training quality metrics
            quality = self.get_training_quality()

            # Log improvement metrics at lower frequency
            if self._step % (self.config.improvement_feedback_interval * 10) == 0:
                imp_metrics = self._improvement_optimizer.get_improvement_metrics()
                logger.info(
                    f"[Orchestrator] Improvement: threshold={imp_metrics.get('effective_threshold', 500)}, "
                    f"multiplier={imp_metrics.get('threshold_multiplier', 1.0):.2f}, "
                    f"promotions_24h={imp_metrics.get('promotions_24h', 0)}"
                )

            # Record data quality if plateau detected (signals need for more data)
            if quality.get("loss_plateau", False):
                self._improvement_optimizer.record_data_quality(
                    parity_success_rate=0.9,  # Default, actual value from parity checks
                    data_quality_score=0.85 if quality.get("overfit_detected") else 0.95,
                )
        except Exception as e:
            logger.debug(f"[Orchestrator] Improvement feedback error: {e}")

    def complete_epoch(self, val_loss: float | None = None, calibration_ece: float | None = None):
        """Report epoch completion to improvement optimizer.

        Call this at the end of each training epoch to record training
        progress and trigger positive feedback acceleration when training
        is going well.

        Args:
            val_loss: Validation loss for this epoch (if available)
            calibration_ece: Expected calibration error (if measured)
        """
        import time as _time

        if self._improvement_optimizer is None:
            return

        config_key = f"{self.config.board_type}_{self.config.num_players}p"
        duration = _time.time() - self._epoch_start_time if self._epoch_start_time > 0 else 0.0

        try:
            self._improvement_optimizer.record_training_complete(
                config_key=config_key,
                duration_seconds=duration,
                val_loss=val_loss if val_loss is not None else self._loss_history[-1] if self._loss_history else 0.0,
                calibration_ece=calibration_ece,
            )
            logger.debug(f"[Orchestrator] Epoch {self._epoch} complete, reported to improvement optimizer")
        except Exception as e:
            logger.debug(f"[Orchestrator] Epoch completion report failed: {e}")

        # Reset epoch timer
        self._epoch_start_time = _time.time()

    def get_dynamic_training_threshold(self) -> int:
        """Get dynamically adjusted training threshold from improvement optimizer.

        Returns:
            Adjusted threshold for training (lower = faster iteration)
        """
        if self._improvement_optimizer is None:
            return 500  # Default baseline

        config_key = f"{self.config.board_type}_{self.config.num_players}p"
        return self._improvement_optimizer.get_dynamic_threshold(config_key)

    def should_fast_track(self) -> bool:
        """Check if training should be fast-tracked (reduced threshold).

        Returns:
            True if conditions favor faster training cycles
        """
        if self._improvement_optimizer is None:
            return False

        config_key = f"{self.config.board_type}_{self.config.num_players}p"
        return self._improvement_optimizer.should_fast_track_training(config_key)

    def report_promotion_success(self, elo_gain: float, model_id: str = ""):
        """Report successful model promotion for positive feedback.

        This accelerates future training cycles when promotions succeed.

        Args:
            elo_gain: Elo improvement from promotion
            model_id: Optional model identifier
        """
        if self._improvement_optimizer is None:
            return

        config_key = f"{self.config.board_type}_{self.config.num_players}p"
        try:
            rec = self._improvement_optimizer.record_promotion_success(
                config_key=config_key,
                elo_gain=elo_gain,
                model_id=model_id,
            )
            logger.info(
                f"[Orchestrator] Promotion success recorded: +{elo_gain:.0f} Elo, "
                f"new threshold={rec.threshold_adjustment:.2f}x"
            )
        except Exception as e:
            logger.debug(f"[Orchestrator] Promotion success report failed: {e}")

    def report_promotion_failure(self, reason: str = ""):
        """Report failed promotion attempt.

        This slightly slows down training cycles to allow more data accumulation.

        Args:
            reason: Optional failure reason
        """
        if self._improvement_optimizer is None:
            return

        config_key = f"{self.config.board_type}_{self.config.num_players}p"
        try:
            self._improvement_optimizer.record_promotion_failure(config_key, reason)
            logger.debug(f"[Orchestrator] Promotion failure recorded: {reason}")
        except Exception as e:
            logger.debug(f"[Orchestrator] Promotion failure report failed: {e}")

    # =========================================================================
    # Curriculum Feedback Integration
    # =========================================================================

    def record_game_result(self, winner: int, model_elo: float = 1500.0):
        """Record a game result for curriculum feedback.

        Updates curriculum weights based on training game outcomes.

        Args:
            winner: 1 = model won, -1 = model lost, 0 = draw
            model_elo: Current model Elo rating
        """
        if self._curriculum_feedback is None:
            return

        config_key = f"{self.config.board_type}_{self.config.num_players}p"
        try:
            self._curriculum_feedback.record_game(
                config_key=config_key,
                winner=winner,
                model_elo=model_elo,
                opponent_type="training",
            )
        except Exception as e:
            logger.debug(f"[Orchestrator] Curriculum game record failed: {e}")

    def record_training_completed(self):
        """Record that a training epoch/run completed for this config.

        Updates curriculum feedback to track training frequency.
        """
        if self._curriculum_feedback is None:
            return

        config_key = f"{self.config.board_type}_{self.config.num_players}p"
        try:
            self._curriculum_feedback.record_training(config_key)
        except Exception as e:
            logger.debug(f"[Orchestrator] Curriculum training record failed: {e}")

    def get_curriculum_weights(self) -> dict[str, float]:
        """Get current curriculum weights for all configs.

        Higher weights indicate configs that need more training.

        Returns:
            Dict mapping config_key → weight (0.5 to 2.0)
        """
        if self._curriculum_feedback is None:
            return {}

        try:
            return self._curriculum_feedback.get_curriculum_weights()
        except Exception as e:
            logger.debug(f"[Orchestrator] Curriculum weights fetch failed: {e}")
            return {}

    def get_curriculum_config_metrics(self) -> dict[str, Any]:
        """Get detailed curriculum metrics for current config.

        Returns:
            Dict with curriculum metrics (win_rate, elo_trend, etc.)
        """
        if self._curriculum_feedback is None:
            return {}

        config_key = f"{self.config.board_type}_{self.config.num_players}p"
        try:
            metrics = self._curriculum_feedback.get_config_metrics(config_key)
            return {
                "games_recent": metrics.games_recent,
                "win_rate": round(metrics.win_rate, 3),
                "avg_elo": round(metrics.avg_elo, 1),
                "elo_trend": round(metrics.elo_trend, 1),
                "model_count": metrics.model_count,
            }
        except Exception as e:
            logger.debug(f"[Orchestrator] Curriculum metrics fetch failed: {e}")
            return {}

    def force_curriculum_rebalance(self) -> dict[str, float]:
        """Force an immediate curriculum weight rebalance.

        Useful when significant training events occur outside the normal
        event-driven flow.

        Returns:
            Updated curriculum weights
        """
        if self._elo_watcher is not None:
            try:
                return self._elo_watcher.force_rebalance()
            except Exception as e:
                logger.debug(f"[Orchestrator] Curriculum rebalance failed: {e}")

        return self.get_curriculum_weights()

    def start_background_services(self):
        """Start background services (evaluation, etc.)."""
        self._background_eval.start()

    def stop_background_services(self):
        """Stop background services."""
        self._background_eval.stop()

    def cleanup(self):
        """Cleanup all resources."""
        try:
            self.stop_background_services()
        except (AttributeError, RuntimeError, OSError, ValueError, TypeError) as e:
            logger.debug(f"[Orchestrator] stop_background_services failed during cleanup: {e}")

        try:
            self._distributed.cleanup()
        except (AttributeError, RuntimeError, OSError, ValueError, TypeError) as e:
            logger.debug(f"[Orchestrator] distributed cleanup failed: {e}")

        # Unsubscribe all event watchers / handlers
        for attr in (
            "_elo_watcher",
            "_plateau_watcher",
            "_tournament_watcher",
            "_rollback_handler",
        ):
            watcher = getattr(self, attr, None)
            if watcher is not None:
                if hasattr(watcher, "unsubscribe"):
                    with contextlib.suppress(AttributeError, RuntimeError, OSError):
                        watcher.unsubscribe()
                setattr(self, attr, None)

        self._initialized = False
        logger.info("[Orchestrator] Cleanup complete")

    @property
    def model(self) -> Any:
        """Get the model (possibly DDP-wrapped)."""
        return self._model

    @property
    def step(self) -> int:
        """Current training step."""
        return self._step

    @property
    def epoch(self) -> int:
        """Current epoch."""
        return self._epoch

    def set_epoch(self, epoch: int):
        """Set current epoch."""
        self._epoch = epoch

    def should_stop(self) -> bool:
        """Check if training should stop (early stopping)."""
        return self._background_eval.should_early_stop()

    def get_training_quality(self, config_key: str = "") -> dict[str, Any]:
        """Get training quality metrics for selfplay feedback loop.

        Analyzes recent loss history to detect plateau and overfitting,
        which signals that selfplay should generate more diverse data.

        Args:
            config_key: Config identifier (unused, for API compatibility)

        Returns:
            Dict with training quality indicators:
            - loss_plateau: True if loss not improving
            - overfit_detected: True if train/val loss diverging
            - last_loss: Most recent loss value
            - loss_trend: Slope of recent losses (negative = improving)
            - train_val_gap: Gap between train and val loss
        """
        result = {
            "loss_plateau": False,
            "overfit_detected": False,
            "last_loss": None,
            "loss_trend": 0.0,
            "train_val_gap": 0.0,
        }

        # Need at least 10 finite samples for meaningful analysis
        finite_losses = [
            float(v)
            for v in self._loss_history
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
        ]
        if len(finite_losses) < 10:
            return result

        # Get recent finite loss values
        recent = finite_losses[-20:]  # Last 20 steps
        result["last_loss"] = recent[-1]

        # Detect plateau: loss not decreasing significantly
        # Compare first half to second half of recent history
        first_half = sum(recent[:len(recent)//2]) / max(1, len(recent)//2)
        second_half = sum(recent[len(recent)//2:]) / max(1, len(recent) - len(recent)//2)
        improvement = (first_half - second_half) / max(first_half, 1e-6)

        # Plateau if improvement < 1% over recent window
        result["loss_plateau"] = improvement < 0.01
        result["loss_trend"] = -improvement  # Negative = improving

        # Detect overfitting: train loss decreasing but val loss increasing
        finite_val_losses = [
            float(v)
            for v in self._val_loss_history
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
        ]
        if len(finite_val_losses) >= 10:
            val_recent = finite_val_losses[-20:]
            val_first_half = sum(val_recent[:len(val_recent)//2]) / max(1, len(val_recent)//2)
            val_second_half = sum(val_recent[len(val_recent)//2:]) / max(1, len(val_recent) - len(val_recent)//2)
            val_improvement = (val_first_half - val_second_half) / max(val_first_half, 1e-6)

            # Overfit if train improving but val getting worse
            if improvement > 0.02 and val_improvement < -0.02:
                result["overfit_detected"] = True

            result["train_val_gap"] = val_recent[-1] - recent[-1] if val_recent else 0.0

        return result

    def get_metrics(self) -> dict[str, Any]:
        """Get comprehensive metrics from all components."""
        metrics = {
            "step": self._step,
            "epoch": self._epoch,
            "elo": self._background_eval.get_current_elo(),
        }

        if self._enhancements.available:
            metrics["curriculum"] = self._enhancements.get_curriculum_params()

        # Add improvement optimizer metrics
        if self._improvement_optimizer is not None:
            try:
                imp_metrics = self._improvement_optimizer.get_improvement_metrics()
                metrics["improvement"] = {
                    "threshold_multiplier": imp_metrics.get("threshold_multiplier", 1.0),
                    "effective_threshold": imp_metrics.get("effective_threshold", 500),
                    "consecutive_promotions": imp_metrics.get("consecutive_promotions", 0),
                    "promotions_24h": imp_metrics.get("promotions_24h", 0),
                    "avg_elo_gain": imp_metrics.get("avg_elo_gain", 0.0),
                }
            except (AttributeError, KeyError, ValueError, TypeError):
                pass  # Metrics are optional

        # Add curriculum feedback metrics
        if self._curriculum_feedback is not None:
            try:
                curriculum_metrics = self.get_curriculum_config_metrics()
                if curriculum_metrics:
                    metrics["curriculum_feedback"] = curriculum_metrics
                # Also include current weight for this config
                weights = self._curriculum_feedback.get_curriculum_weights()
                config_key = f"{self.config.board_type}_{self.config.num_players}p"
                if config_key in weights:
                    if "curriculum_feedback" not in metrics:
                        metrics["curriculum_feedback"] = {}
                    metrics["curriculum_feedback"]["weight"] = weights[config_key]
            except (AttributeError, KeyError, ValueError, TypeError):
                pass  # Metrics are optional

        # Add quality bridge metrics
        if self._quality_bridge.available:
            try:
                quality_stats = self._quality_bridge.get_stats()
                if quality_stats:
                    metrics["quality_bridge"] = quality_stats
            except (AttributeError, KeyError, ValueError, TypeError):
                pass  # Metrics are optional

        return metrics

    # =========================================================================
    # Online Learning Integration
    # =========================================================================

    def record_online_transition(
        self,
        state: Any,
        move: Any,
        player: int,
        next_state: Any,
    ):
        """Record a state transition for online learning.

        Call this during gameplay to accumulate transitions for
        TD-energy and outcome-contrastive learning.

        Args:
            state: Current game state
            move: Move taken
            player: Player who made the move
            next_state: Resulting game state
        """
        self._online_learning.record_transition(state, move, player, next_state)

    def complete_online_game(self, winner: int | None) -> dict[str, float] | None:
        """Complete an online learning game and optionally update model.

        Call this when a game ends. Updates the model using TD-energy
        and outcome-contrastive loss, then optionally feeds the game
        record to the hot buffer for prioritized replay.

        Args:
            winner: Winning player number (1-indexed), or None for draw

        Returns:
            Online learning metrics dict if update occurred, else None
        """
        metrics = self._online_learning.update_from_game(winner)

        # Feed completed game to hot buffer for experience replay
        if self._hot_buffer.available:
            game_record = self._online_learning.get_game_record()
            if game_record is not None:
                self._hot_buffer.add_game(game_record)
                logger.debug("[Orchestrator] Online game added to HotBuffer")

        if metrics is not None:
            return {
                "td_loss": metrics.td_loss,
                "outcome_loss": metrics.outcome_loss,
                "total_loss": metrics.total_loss,
            }
        return None

    def get_online_learning_stats(self) -> dict[str, Any]:
        """Get online learning statistics.

        Returns:
            Dict with online learning metrics:
            - total_updates: Number of game updates performed
            - avg_td_loss: Average TD-energy loss
            - avg_outcome_loss: Average outcome-contrastive loss
        """
        return self._online_learning.get_stats()

    @property
    def online_learning_available(self) -> bool:
        """Check if online learning is available."""
        return self._online_learning.available

    # =========================================================================
    # Reanalysis Pipeline Integration
    # =========================================================================

    def should_reanalyze(self, config_key: str = "") -> bool:
        """Check if reanalysis should be triggered.

        Reanalysis improves training data quality by using MCTS to generate
        higher-quality value targets, providing +40-120 Elo improvement.

        Reanalysis is triggered when:
        1. Reanalysis is enabled
        2. Reanalysis engine is initialized
        3. Model has improved by at least min_model_elo_delta
        4. Sufficient time has passed since last reanalysis

        Args:
            config_key: Config identifier (unused, for API compatibility)

        Returns:
            True if reanalysis should be performed
        """
        if not self._enhancements.available:
            return False

        try:
            return self._enhancements._manager.should_reanalyze()
        except (AttributeError, TypeError):
            return False

    def run_reanalysis(
        self,
        config_key: str = "",
        npz_path: str | None = None,
        db_path: str | None = None,
        num_players: int | None = None,
    ) -> dict[str, Any]:
        """Execute reanalysis on cached training data.

        Reanalyzes positions using the current model and blends values
        with original targets using MuZero-style weighted averaging.

        If MCTS mode is enabled and a database path is provided, uses GPU
        Gumbel MCTS search for higher-quality soft policy targets.

        Args:
            config_key: Config identifier (unused, for API compatibility)
            npz_path: Path to NPZ file to reanalyze (for inference-only mode)
            db_path: Path to game database for MCTS-based reanalysis
            num_players: Number of players (defaults to config.num_players)

        Returns:
            Result dict with:
            - success: True if reanalysis completed successfully
            - output_path: Path to reanalyzed NPZ file (if success=True)
            - positions_reanalyzed: Number of positions reanalyzed
            - error: Error message (if success=False)
        """
        if not self._enhancements.available:
            return {
                "success": False,
                "error": "Enhancements not available",
                "positions_reanalyzed": 0,
            }

        # Use configured num_players if not provided
        if num_players is None:
            num_players = self.config.num_players

        try:
            output_path = self._enhancements._manager.process_reanalysis(
                npz_path=npz_path,
                db_path=db_path,
                num_players=num_players,
            )

            if output_path is not None:
                # Get stats from reanalysis engine
                stats = self._enhancements._manager.get_reanalysis_stats()
                return {
                    "success": True,
                    "output_path": output_path,
                    "positions_reanalyzed": stats.get("positions_reanalyzed", 0),
                    "games_reanalyzed": stats.get("games_reanalyzed", 0),
                }
            else:
                return {
                    "success": False,
                    "error": "Reanalysis returned None",
                    "positions_reanalyzed": 0,
                }
        except Exception as e:
            logger.error(f"[Orchestrator] Reanalysis failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "positions_reanalyzed": 0,
            }

    def get_reanalysis_stats(self) -> dict[str, Any]:
        """Get reanalysis statistics.

        Returns:
            Dictionary with reanalysis statistics:
            - enabled: Whether reanalysis is enabled
            - positions_reanalyzed: Total positions reanalyzed
            - games_reanalyzed: Total games reanalyzed
            - last_reanalysis_time: Unix timestamp of last reanalysis
            - last_reanalysis_step: Training step of last reanalysis
            - blend_ratio: Value blend ratio (new vs old)
            - use_mcts: Whether MCTS mode is enabled
            - mcts_simulations: Number of MCTS simulations per position
            - capture_q_values: Whether Q-values are captured
            - capture_uncertainty: Whether uncertainty is captured
        """
        if not self._enhancements.available:
            return {"enabled": False}

        try:
            return self._enhancements._manager.get_reanalysis_stats()
        except (AttributeError, TypeError):
            return {"enabled": False}

    # =========================================================================
    # Knowledge Distillation Pipeline Integration
    # =========================================================================

    def should_distill(self, config_key: str = "") -> bool:
        """Check if knowledge distillation should be triggered.

        Distillation compresses ensemble knowledge into the current model,
        providing +15-25 Elo improvement through teacher ensemble averaging.

        Distillation is triggered when:
        1. Distillation is enabled
        2. Checkpoint directory is set
        3. Sufficient epochs have passed since last distillation
        4. At least 2 teacher checkpoints are available

        Args:
            config_key: Config identifier (unused, for API compatibility)

        Returns:
            True if distillation should be performed
        """
        if not self._enhancements.available:
            return False

        try:
            return self._enhancements.should_distill(self._epoch)
        except (AttributeError, TypeError):
            return False

    def run_distillation(
        self,
        config_key: str = "",
        dataloader: Any | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Execute knowledge distillation from ensemble to current model.

        Distills knowledge from best historical checkpoints into the
        current model using soft targets (high temperature softmax).

        Args:
            config_key: Config identifier (unused, for API compatibility)
            dataloader: Training data loader (required)
            **kwargs: Additional arguments (reserved for future use)

        Returns:
            Result dict with:
            - success: True if distillation completed successfully
            - teachers_used: Number of teacher checkpoints used
            - epochs_trained: Number of distillation epochs
            - error: Error message (if success=False)
        """
        if not self._enhancements.available:
            return {
                "success": False,
                "error": "Enhancements not available",
                "teachers_used": 0,
            }

        if dataloader is None:
            return {
                "success": False,
                "error": "Dataloader required for distillation",
                "teachers_used": 0,
            }

        try:
            success = self._enhancements.run_distillation(self._epoch, dataloader)

            if success:
                # Get stats from distillation
                stats = self._enhancements.get_distillation_stats()
                return {
                    "success": True,
                    "teachers_used": stats.get("available_teachers", 0),
                    "epochs_trained": stats.get(
                        "epochs_trained", stats.get("distillation_epochs", 1)
                    ),
                }
            else:
                return {
                    "success": False,
                    "error": "Distillation returned False",
                    "teachers_used": 0,
                }
        except Exception as e:
            logger.error(f"[Orchestrator] Distillation failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "teachers_used": 0,
            }

    def get_distillation_stats(self) -> dict[str, Any]:
        """Get distillation statistics.

        Returns:
            Dictionary with distillation statistics:
            - enabled: Whether distillation is enabled
            - temperature: Softmax temperature for soft targets
            - alpha: Weight of soft targets vs hard targets
            - last_distillation_epoch: Epoch of last distillation
            - available_teachers: Number of teacher checkpoints available
            - interval_epochs: Epochs between distillation runs
        """
        if not self._enhancements.available:
            return {"enabled": False}

        try:
            return self._enhancements.get_distillation_stats()
        except (AttributeError, TypeError):
            return {"enabled": False}

    # =========================================================================
    # Rollback Manager Integration
    # =========================================================================

    @property
    def rollback_available(self) -> bool:
        """Check if rollback manager is available."""
        return self._rollback_handler is not None

    def get_pending_rollbacks(self) -> dict[str, Any]:
        """Get pending rollbacks awaiting approval.

        Returns:
            Dict mapping model_id to pending rollback info
        """
        if self._rollback_handler is None:
            return {}
        return self._rollback_handler.get_pending_rollbacks()

    def approve_rollback(self, model_id: str) -> dict[str, Any]:
        """Approve a pending rollback.

        Args:
            model_id: Model to rollback

        Returns:
            Result dict with success/failure info
        """
        if self._rollback_handler is None:
            return {"success": False, "error": "Rollback manager not available"}
        return self._rollback_handler.approve_rollback(model_id)

    def __enter__(self):
        """Context manager entry."""
        self.initialize()
        self.start_background_services()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.cleanup()


# =============================================================================
# Factory Functions
# =============================================================================

def create_orchestrator(
    model: Any,
    board_type: str = "square8",
    num_players: int = 2,
    **kwargs,
) -> UnifiedTrainingOrchestrator:
    """Factory function to create a training orchestrator.

    Args:
        model: PyTorch model
        board_type: Board type string
        num_players: Number of players
        **kwargs: Additional config options

    Returns:
        Configured UnifiedTrainingOrchestrator
    """
    config = OrchestratorConfig(
        board_type=board_type,
        num_players=num_players,
        **kwargs,
    )
    return UnifiedTrainingOrchestrator(model, config)


def create_high_tier_orchestrator(
    model: Any,
    target_tier: str = "D8",
    target_elo: float = 2000.0,
    **kwargs,
) -> UnifiedTrainingOrchestrator:
    """Factory function to create a high-tier training orchestrator.

    Creates an orchestrator configured for 2000+ Elo training with:
    - Gumbel MCTS selfplay engine
    - Multi-config training
    - Crossboard promotion
    - Vector value head for multi-player

    Args:
        model: PyTorch model
        target_tier: Target tier (D7, D8, D9, D10)
        target_elo: Target Elo threshold (default: 2000)
        **kwargs: Additional config overrides

    Returns:
        Configured UnifiedTrainingOrchestrator for high-tier training
    """
    # Merge high-tier defaults with user overrides
    high_tier_defaults = {
        "use_gumbel_engine": True,
        "gumbel_simulation_budget": 800,  # Quality budget for 2000+ Elo
        "multi_config_training": True,
        "crossboard_promotion": True,
        "target_tier": target_tier,
        "target_elo": target_elo,
        "use_vector_value_head": True,
        "enable_curriculum": True,
        "enable_reanalysis": True,
        "enable_background_eval": True,
    }
    high_tier_defaults.update(kwargs)

    config = OrchestratorConfig(**high_tier_defaults)
    return UnifiedTrainingOrchestrator(model, config)


def get_high_tier_config(
    target_tier: str = "D8",
    target_elo: float = 2000.0,
    **kwargs,
) -> OrchestratorConfig:
    """Get a high-tier OrchestratorConfig without creating an orchestrator.

    Useful for inspecting or modifying config before orchestrator creation.

    Args:
        target_tier: Target tier (D7, D8, D9, D10)
        target_elo: Target Elo threshold
        **kwargs: Additional config overrides

    Returns:
        OrchestratorConfig for high-tier training
    """
    high_tier_defaults = {
        "use_gumbel_engine": True,
        "gumbel_simulation_budget": 800,  # Quality budget for 2000+ Elo
        "multi_config_training": True,
        "crossboard_promotion": True,
        "target_tier": target_tier,
        "target_elo": target_elo,
        "use_vector_value_head": True,
        "enable_curriculum": True,
        "enable_reanalysis": True,
        "enable_background_eval": True,
    }
    high_tier_defaults.update(kwargs)
    return OrchestratorConfig(**high_tier_defaults)
