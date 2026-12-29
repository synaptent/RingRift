"""Archived training orchestrator imports.

Use `from app.training import TrainingOrchestrator` while migrating. Both
historical paths must share the same classes and singleton, including reset.
"""

import warnings

from app._legacy_training_orchestrator import (
    TrainingOrchestrator,
    TrainingOrchestratorConfig,
    TrainingOrchestratorState,
    get_training_orchestrator,
    reset_training_orchestrator,
)

warnings.warn(
    "orchestrated_training.py is deprecated. "
    "Use UnifiedTrainingOrchestrator from unified_orchestrator.py instead. "
    "See app/training/ORCHESTRATOR_GUIDE.md for migration instructions.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "TrainingOrchestrator",
    "TrainingOrchestratorConfig",
    "TrainingOrchestratorState",
    "get_training_orchestrator",
    "reset_training_orchestrator",
]
