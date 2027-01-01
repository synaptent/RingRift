"""Training module for RingRift AI.

This package provides training infrastructure including:
- Promotion controller for model promotion decisions
- Elo service for rating management
- Model registry for lifecycle tracking
- Tier promotion for difficulty ladder
- Consolidated training components (December 2025)

The root package is intentionally narrow. Prefer direct submodule imports for
specialized features (`app.training.elo_service`, `app.training.data_validation`,
`app.training.parallel_selfplay`, etc.) rather than treating ``app.training`` as
a grab-bag facade for the entire training tree.

Architecture Overview (December 2025)
=====================================

1. DATA LOADING & AUGMENTATION
   - data_loader.py: StreamingDataLoader, WeightedStreamingDataLoader
   - hot_data_buffer.py: HotDataBuffer for priority experience replay
   - data_augmentation.py: DataAugmentor (unified factory)
   - elo_weighting.py: EloWeightedSampler for opponent-strength weighting

2. DISTRIBUTED TRAINING
   - distributed_unified.py: CANONICAL - UnifiedDistributedTrainer
     (gradient compression, async SGD, mixed precision)
   - distributed.py: Helper functions + basic DistributedTrainer
     (setup_distributed, cleanup_distributed, is_main_process, etc.)
   - checkpoint_unified.py: UnifiedCheckpointManager
     (adaptive checkpointing, hash verification, lineage tracking)

3. ADVANCED FEATURES
   - integrated_enhancements.py: Unified config combining:
     * auxiliary_tasks.py: Multi-task heads (game length, piece count, outcome)
     * gradient_surgery.py: PCGrad/CAGrad for multi-task gradients
     * batch_scheduling.py: Dynamic batch size scheduling
     * curriculum.py: Progressive difficulty staging
   - unified_orchestrator.py: UnifiedTrainingOrchestrator
     (combines all components with context manager interface)
   - TrainingOrchestrator: DEPRECATED (archived Dec 2025)
     Use UnifiedTrainingOrchestrator instead

4. SCHEDULING & CONTROL
   - temperature_scheduling.py: CANONICAL scheduler module
     (TemperatureScheduler, multiple schedule types)
   - promotion_controller.py: Model promotion decisions
   - regression_detector.py: Elo regression detection

5. UTILITIES
   - significance.py: Statistical utilities (wilson_score_interval)
   - value_calibration.py: CalibrationTracker for value head
   - seed_utils.py: Reproducibility helpers
   - checkpointing.py: save_checkpoint, load_checkpoint, AsyncCheckpointer
   - schedulers.py: LR scheduler creation (warmup, cosine, step decay)
   - selfplay_config.py: Unified selfplay configuration
   - datasets.py: RingRiftDataset, WeightedRingRiftDataset

Quick Start
-----------
    # Basic training with unified orchestrator
    from app.training import (
        UnifiedTrainingOrchestrator,
        OrchestratorConfig,
    )

    config = OrchestratorConfig(
        board_type="square8",
        enable_hot_buffer=True,
        enable_curriculum=True,
    )

    with UnifiedTrainingOrchestrator(model, config) as orchestrator:
        for batch in dataloader:
            metrics = orchestrator.train_step(batch)

    # Distributed training
    from app.training.distributed import (
        setup_distributed,
        cleanup_distributed,
        is_main_process,
    )

    setup_distributed()
    # ... training loop ...
    cleanup_distributed()

    # Model promotion
    from app.training import PromotionController, get_promotion_controller

    controller = get_promotion_controller()
    decision = controller.should_promote(model_id, metrics)
"""

import importlib
import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # The same names as in _MODULES, for editors and type checkers
    from app.training._deprecated_orchestrated_training import (
        TrainingOrchestrator,
        TrainingOrchestratorConfig,
        TrainingOrchestratorState,
        get_training_orchestrator,
    )
    from app.training.promotion_controller import (
        PromotionController,
        PromotionCriteria,
        PromotionDecision,
        PromotionType,
        get_promotion_controller,
    )
    from app.training.regression_detector import (
        RegressionConfig,
        RegressionDetector,
        RegressionSeverity,
        get_regression_detector,
    )
    from app.training.unified_model_store import (
        ModelInfo,
        ModelStoreStage,
        ModelStoreType,
        UnifiedModelStore,
        get_model_store,
        get_production_model,
        promote_model,
        register_model,
    )
    from app.training.unified_orchestrator import OrchestratorConfig, UnifiedTrainingOrchestrator

# Public root-package surface (April 2026)
# Keep this list intentionally small. Specialized functionality should be
# imported from owning submodules instead of the top-level training facade.
__all__ = [
    "UnifiedTrainingOrchestrator",
    "OrchestratorConfig",
    "TrainingOrchestrator",
    "TrainingOrchestratorConfig",
    "TrainingOrchestratorState",
    "get_training_orchestrator",
    "UnifiedModelStore",
    "ModelInfo",
    "ModelStoreStage",
    "ModelStoreType",
    "get_model_store",
    "get_production_model",
    "register_model",
    "promote_model",
    "PromotionController",
    "PromotionCriteria",
    "PromotionDecision",
    "PromotionType",
    "get_promotion_controller",
    "RegressionConfig",
    "RegressionDetector",
    "RegressionSeverity",
    "get_regression_detector",
]

# The names above, by the module that has them. They are loaded at first use: most users of
# this package only want one small submodule and not torch with half of the training code.
_MODULES = {
    "app.training.unified_orchestrator": ("UnifiedTrainingOrchestrator", "OrchestratorConfig"),
    "app.training._deprecated_orchestrated_training": (
        "TrainingOrchestrator",
        "TrainingOrchestratorConfig",
        "TrainingOrchestratorState",
        "get_training_orchestrator",
    ),
    "app.training.unified_model_store": (
        "UnifiedModelStore",
        "ModelInfo",
        "ModelStoreStage",
        "ModelStoreType",
        "get_model_store",
        "get_production_model",
        "register_model",
        "promote_model",
    ),
    "app.training.promotion_controller": (
        "PromotionController",
        "PromotionCriteria",
        "PromotionDecision",
        "PromotionType",
        "get_promotion_controller",
    ),
    "app.training.regression_detector": (
        "RegressionConfig",
        "RegressionDetector",
        "RegressionSeverity",
        "get_regression_detector",
    ),
}
_MODULE_OF = {name: module for module, names in _MODULES.items() for name in names}


def __getattr__(name: str) -> Any:
    if name not in _MODULE_OF:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            module = importlib.import_module(_MODULE_OF[name])
    except ImportError as error:
        # As if the name did not exist, so that hasattr() and "from ... import" can tell.
        raise AttributeError(f"{__name__}.{name} cannot be loaded: {error}") from error
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose the intended package surface for discoverability and tests."""
    return sorted(set(globals()) | set(__all__))
