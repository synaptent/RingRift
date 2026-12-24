"""UnifiedModelStore - Consolidated facade for model storage operations (December 2025).

This module provides a single entry point for all model storage needs,
consolidating multiple components into a unified interface:

- ModelRegistry: Lifecycle and stage management
- Model versioning: Checkpoint integrity
- Model loading: Runtime model access
- Event emission: Model lifecycle events

Benefits:
- Single import for all model operations
- Consistent patterns across the system
- Automatic event emission for lifecycle changes
- Graceful fallback when components unavailable

Usage:
    from app.training.unified_model_store import (
        UnifiedModelStore,
        get_model_store,
        register_model,
        get_production_model,
    )

    # Get singleton store
    store = get_model_store()

    # Register a new model
    model_id, version = store.register(
        name="square8_2p_v42",
        model_path="models/trained.pt",
        elo=1650,
    )

    # Get production model
    model = store.get_production("square8_2p")

    # Promote to staging
    store.promote(model_id, "staging")
"""

from __future__ import annotations

import logging
import math
import pickle
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from app.utils.torch_utils import (
    InvalidCheckpointFormatError,
    ModelCorruptionError,
    safe_load_checkpoint,
)

logger = logging.getLogger(__name__)

# Composite ELO integration (Sprint 5)
try:
    from app.training.elo_service import get_elo_service
    HAS_COMPOSITE_ELO = True
except ImportError:
    HAS_COMPOSITE_ELO = False
    get_elo_service = None


def _parse_config_from_name(name: str) -> tuple[str, int] | None:
    """Extract board_type and num_players from model name.

    Parses naming conventions like:
    - sq8_2p_model_v1 -> ("square8", 2)
    - square19_4p_best -> ("square19", 4)
    - hex_3p_trained -> ("hexagonal", 3)

    Returns:
        Tuple of (board_type, num_players) or None if not parseable
    """
    name_lower = name.lower()

    # Common board type mappings (check longer patterns first)
    board_patterns = [
        ('square19', 'square19'),
        ('square8', 'square8'),
        ('hexagonal', 'hexagonal'),
        ('hex8', 'hex8'),
        ('sq19', 'square19'),
        ('sq8', 'square8'),
        ('hex', 'hexagonal'),
    ]

    # Find board type
    board_type = None
    for pattern, bt in board_patterns:
        if pattern in name_lower:
            board_type = bt
            break

    if not board_type:
        return None

    # Find valid RingRift player count (2p, 3p, or 4p only)
    player_match = re.search(r'(?:^|[_-])([234])p(?:[_.-]|$|\b)', name_lower)
    if player_match:
        num_players = int(player_match.group(1))
        return (board_type, num_players)

    return None


def _matches_config_key(name: str, config_key: str) -> bool:
    """Check whether a model name matches a config_key filter (e.g. 'square8_2p')."""
    parsed_name = _parse_config_from_name(name)
    parsed_key = _parse_config_from_name(config_key)
    if parsed_name is not None and parsed_key is not None:
        return parsed_name == parsed_key
    return config_key.lower() in name.lower()


class ModelStoreStage(Enum):
    """Model lifecycle stages."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"
    ROLLBACK = "rollback"


class ModelStoreType(Enum):
    """Types of models."""
    POLICY_VALUE = "policy_value"
    NNUE = "nnue"
    HEURISTIC = "heuristic"


@dataclass
class ModelInfo:
    """Information about a registered model."""
    model_id: str
    version: int
    name: str
    model_type: ModelStoreType
    stage: ModelStoreStage
    model_path: str
    elo: float | None = None
    win_rate: float | None = None
    created_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "name": self.name,
            "model_type": self.model_type.value,
            "stage": self.stage.value,
            "model_path": self.model_path,
            "elo": self.elo,
            "win_rate": self.win_rate,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }


class UnifiedModelStore:
    """Unified facade for model storage operations.

    Provides a single entry point that delegates to appropriate components
    (ModelRegistry, versioning, loading) with consistent patterns.
    """

    _instance: UnifiedModelStore | None = None

    def __init__(self, registry_dir: Path | None = None):
        """Initialize the unified model store.

        Args:
            registry_dir: Directory for model registry (uses default if None)
        """
        self.registry_dir = registry_dir
        self._registry = None
        self._loader = None

        # Statistics
        self._models_registered = 0
        self._models_promoted = 0
        self._models_loaded = 0

    @classmethod
    def get_instance(cls, registry_dir: Path | None = None) -> UnifiedModelStore:
        """Get the singleton instance."""
        if cls._instance is None:
            cls._instance = cls(registry_dir)
        return cls._instance

    def _get_registry(self):
        """Lazy-load the model registry."""
        if self._registry is None:
            try:
                from app.training.model_registry import ModelRegistry
                self._registry = ModelRegistry(self.registry_dir)
            except ImportError:
                logger.debug("ModelRegistry not available")
        return self._registry

    def _get_loader(self):
        """Lazy-load the model loader."""
        if self._loader is None:
            try:
                from app.models.loader import ModelLoader
                self._loader = ModelLoader.get_instance()
            except ImportError:
                logger.debug("ModelLoader not available")
        return self._loader

    def register(
        self,
        name: str,
        model_path: str | Path,
        model_type: ModelStoreType = ModelStoreType.POLICY_VALUE,
        elo: float | None = None,
        win_rate: float | None = None,
        description: str = "",
        tags: list[str] | None = None,
        initial_stage: ModelStoreStage = ModelStoreStage.DEVELOPMENT,
        **metadata,
    ) -> tuple[str, int]:
        """Register a new model or version.

        Args:
            name: Model name (used to generate ID)
            model_path: Path to the model file
            model_type: Type of model
            elo: Elo rating if available
            win_rate: Win rate if available
            description: Model description
            tags: Optional tags
            initial_stage: Initial lifecycle stage
            **metadata: Additional metadata

        Returns:
            Tuple of (model_id, version)
        """
        if elo is not None and (
            not isinstance(elo, (int, float))
            or isinstance(elo, bool)
            or not math.isfinite(elo)
        ):
            raise ValueError(f"elo must be a finite number, got {elo!r}")
        if win_rate is not None and (
            not isinstance(win_rate, (int, float))
            or isinstance(win_rate, bool)
            or not math.isfinite(win_rate)
            or not (0.0 <= float(win_rate) <= 1.0)
        ):
            raise ValueError(f"win_rate must be a finite number in [0.0, 1.0], got {win_rate!r}")

        model_path = Path(model_path)

        registry = self._get_registry()
        if registry is None:
            raise RuntimeError("ModelRegistry not available")

        try:
            # Map stage to registry enum (ModelStage may not define ROLLBACK)
            from app.training.model_registry import ModelMetrics, ModelStage, ModelType

            # Build metrics if available (preserve explicit 0.0 values)
            metrics = None
            if elo is not None or win_rate is not None:
                metrics = ModelMetrics(
                    elo=float(elo) if elo is not None else 1500.0,
                    win_rate=float(win_rate) if win_rate is not None else 0.5,
                )

            model_id, version = registry.register_model(
                name=name,
                model_path=model_path,
                model_type=self._to_registry_type(model_type, ModelType),
                description=description,
                metrics=metrics,
                tags=tags,
                initial_stage=self._to_registry_stage(initial_stage, ModelStage),
            )

            self._models_registered += 1

            # Emit registration event
            self._emit_model_event("registered", model_id, version, {
                "name": name,
                "stage": initial_stage.value,
                "elo": elo,
            })

            # Auto-register as composite participant (Sprint 5)
            self._register_composite_participant(
                model_id=model_id,
                name=name,
                model_path=model_path,
                elo=elo,
            )

            logger.info(f"[UnifiedModelStore] Registered {model_id} v{version}")
            return model_id, version

        except Exception as e:
            logger.error(f"[UnifiedModelStore] Registration failed: {e}")
            raise

    def get(
        self,
        model_id: str,
        version: int | None = None,
    ) -> ModelInfo | None:
        """Get model information.

        Args:
            model_id: Model identifier
            version: Specific version (latest if None)

        Returns:
            ModelInfo or None if not found
        """
        registry = self._get_registry()
        if registry is None:
            return None

        try:
            model = registry.get_model(model_id, version)
            if model is None:
                return None

            return self._to_model_info(model)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as e:
            logger.debug(f"[UnifiedModelStore] Error getting model: {e}")
            return None

    def get_production(
        self,
        config_key: str | None = None,
    ) -> ModelInfo | None:
        """Get the current production model.

        Args:
            config_key: Optional config filter (e.g., "square8_2p")

        Returns:
            ModelInfo for production model or None
        """
        registry = self._get_registry()
        if registry is None:
            return None

        try:
            model = registry.get_production_model()
            if model is not None:
                info = self._to_model_info(model, default_stage=ModelStoreStage.PRODUCTION)
                if config_key is None or _matches_config_key(info.name, config_key):
                    return info

            if config_key is not None:
                for candidate in self.list_models(stage=ModelStoreStage.PRODUCTION, limit=1000):
                    if _matches_config_key(candidate.name, config_key):
                        return candidate
            return None
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as e:
            logger.debug(f"[UnifiedModelStore] Error getting production model: {e}")
            return None

    def promote(
        self,
        model_id: str,
        target_stage: str | ModelStoreStage,
        version: int | None = None,
    ) -> bool:
        """Promote a model to a new stage.

        Args:
            model_id: Model identifier
            target_stage: Target stage (can be string or enum)
            version: Specific version (latest if None)

        Returns:
            True if promotion succeeded
        """
        registry = self._get_registry()
        if registry is None:
            return False

        try:
            from app.training.model_registry import ModelStage

            # Map stage
            if isinstance(target_stage, str):
                target_stage = ModelStoreStage(target_stage)

            registry_stage = self._to_registry_stage(target_stage, ModelStage)
            resolved_version = version
            if resolved_version is None and hasattr(registry, "get_model"):
                latest = registry.get_model(model_id)
                if latest is None:
                    return False
                resolved_version = latest.version

            if hasattr(registry, "promote") and resolved_version is not None:
                registry.promote(model_id, resolved_version, registry_stage)
            elif hasattr(registry, "promote_model"):
                registry.promote_model(model_id, registry_stage, resolved_version)
            else:
                return False

            self._models_promoted += 1

            # Emit promotion event
            self._emit_model_event("promoted", model_id, resolved_version or 0, {
                "stage": target_stage.value,
            })

            logger.info(f"[UnifiedModelStore] Promoted {model_id} to {target_stage.value}")
            return True

        except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as e:
            logger.error(f"[UnifiedModelStore] Promotion failed: {e}")
            return False

    def list_models(
        self,
        stage: ModelStoreStage | None = None,
        model_type: ModelStoreType | None = None,
        limit: int = 100,
    ) -> list[ModelInfo]:
        """List registered models.

        Args:
            stage: Filter by stage
            model_type: Filter by type
            limit: Maximum number to return

        Returns:
            List of ModelInfo
        """
        if limit <= 0:
            return []

        registry = self._get_registry()
        if registry is None:
            return []

        try:
            from app.training.model_registry import ModelStage, ModelType

            stage_filter = self._to_registry_stage(stage, ModelStage) if stage is not None else None
            type_filter = (
                self._to_registry_type(model_type, ModelType)
                if model_type is not None
                else None
            )

            models = registry.list_models(stage=stage_filter, model_type=type_filter)

            return [self._to_model_info(m) for m in models[:limit]]

        except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as e:
            logger.debug(f"[UnifiedModelStore] Error listing models: {e}")
            return []

    def load_model(
        self,
        model_id: str,
        version: int | None = None,
        device: str = "cpu",
    ) -> Any | None:
        """Load a model for inference.

        Args:
            model_id: Model identifier
            version: Specific version (latest if None)
            device: Device to load on ("cpu", "cuda", etc.)

        Returns:
            Loaded model or None
        """
        loader = self._get_loader()
        if loader is None:
            # Fallback: try direct loading from registry
            model_info = self.get(model_id, version)
            if model_info and model_info.model_path:
                try:
                    loaded = safe_load_checkpoint(
                        model_info.model_path,
                        map_location=device,
                        warn_on_unsafe=False,
                    )
                    self._models_loaded += 1
                    return loaded
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    TypeError,
                    EOFError,
                    pickle.PickleError,
                    InvalidCheckpointFormatError,
                    ModelCorruptionError,
                ) as e:
                    logger.error(f"[UnifiedModelStore] Direct load failed: {e}")
            return None

        try:
            model = loader.load(model_id, version, device=device)
            self._models_loaded += 1
            return model
        except (
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            pickle.PickleError,
        ) as e:
            logger.error(f"[UnifiedModelStore] Load failed: {e}")
            return None

    @staticmethod
    def _to_registry_stage(stage: ModelStoreStage, model_stage_cls: Any) -> Any:
        """Map unified ModelStoreStage to registry ModelStage (with safe ROLLBACK fallback)."""
        stage_map = {
            ModelStoreStage.DEVELOPMENT: model_stage_cls.DEVELOPMENT,
            ModelStoreStage.STAGING: model_stage_cls.STAGING,
            ModelStoreStage.PRODUCTION: model_stage_cls.PRODUCTION,
            ModelStoreStage.ARCHIVED: model_stage_cls.ARCHIVED,
            ModelStoreStage.ROLLBACK: getattr(model_stage_cls, "ROLLBACK", model_stage_cls.ARCHIVED),
        }
        return stage_map.get(stage, model_stage_cls.DEVELOPMENT)

    @staticmethod
    def _to_registry_type(model_type: ModelStoreType, model_type_cls: Any) -> Any:
        """Map unified ModelStoreType to registry ModelType (with safe NNUE fallback)."""
        type_map = {
            ModelStoreType.POLICY_VALUE: model_type_cls.POLICY_VALUE,
            ModelStoreType.NNUE: getattr(
                model_type_cls,
                "NNUE",
                getattr(model_type_cls, "EXPERIMENTAL", model_type_cls.POLICY_VALUE),
            ),
            ModelStoreType.HEURISTIC: model_type_cls.HEURISTIC,
        }
        return type_map.get(model_type, model_type_cls.POLICY_VALUE)

    def _to_model_info(
        self,
        model: Any,
        default_stage: ModelStoreStage | None = None,
    ) -> ModelInfo:
        """Convert either a ModelVersion dataclass or a registry dict into ModelInfo."""
        if isinstance(model, dict):
            raw_metrics = model.get("metrics") or {}
            elo = raw_metrics.get("elo") if isinstance(raw_metrics, dict) else getattr(raw_metrics, "elo", None)
            win_rate = (
                raw_metrics.get("win_rate")
                if isinstance(raw_metrics, dict)
                else getattr(raw_metrics, "win_rate", None)
            )
            raw_path = model.get("file_path") or model.get("storage_path") or ""
            raw_created = model.get("created_at") or model.get("updated_at")
            created_str = raw_created.isoformat() if isinstance(raw_created, datetime) else raw_created
            return ModelInfo(
                model_id=model["model_id"],
                version=int(model["version"]),
                name=model.get("name", ""),
                model_type=self._map_model_type(model.get("model_type")),
                stage=default_stage or self._map_stage(model.get("stage")),
                model_path=str(raw_path) if raw_path else "",
                elo=elo,
                win_rate=win_rate,
                created_at=created_str,
            )

        raw_path = getattr(model, "file_path", None) or getattr(model, "storage_path", None) or ""
        raw_created = getattr(model, "created_at", None)
        created_str = raw_created.isoformat() if isinstance(raw_created, datetime) else raw_created
        metrics = getattr(model, "metrics", None)
        return ModelInfo(
            model_id=model.model_id,
            version=int(model.version),
            name=model.name,
            model_type=self._map_model_type(model.model_type),
            stage=default_stage or self._map_stage(model.stage),
            model_path=str(raw_path) if raw_path else "",
            elo=metrics.elo if metrics is not None else None,
            win_rate=metrics.win_rate if metrics is not None else None,
            created_at=created_str,
        )

    def _map_stage(self, stage: Any) -> ModelStoreStage:
        """Map internal stage enum or string value to unified stage."""
        if isinstance(stage, ModelStoreStage):
            return stage
        if isinstance(stage, str):
            try:
                return ModelStoreStage(stage.lower())
            except ValueError:
                return ModelStoreStage.DEVELOPMENT
        try:
            from app.training.model_registry import ModelStage
            mapping = {
                ModelStage.DEVELOPMENT: ModelStoreStage.DEVELOPMENT,
                ModelStage.STAGING: ModelStoreStage.STAGING,
                ModelStage.PRODUCTION: ModelStoreStage.PRODUCTION,
                ModelStage.ARCHIVED: ModelStoreStage.ARCHIVED,
            }
            rollback_member = getattr(ModelStage, "ROLLBACK", None)
            if rollback_member is not None:
                mapping[rollback_member] = ModelStoreStage.ROLLBACK
            return mapping.get(stage, ModelStoreStage.DEVELOPMENT)
        except ImportError:
            return ModelStoreStage.DEVELOPMENT

    def _map_model_type(self, model_type: Any) -> ModelStoreType:
        """Map internal type enum or string value to unified type."""
        if isinstance(model_type, ModelStoreType):
            return model_type
        if isinstance(model_type, str):
            try:
                return ModelStoreType(model_type.lower())
            except ValueError:
                return ModelStoreType.POLICY_VALUE
        try:
            from app.training.model_registry import ModelType
            mapping = {
                ModelType.POLICY_VALUE: ModelStoreType.POLICY_VALUE,
                ModelType.HEURISTIC: ModelStoreType.HEURISTIC,
            }
            nnue_member = getattr(ModelType, "NNUE", None)
            if nnue_member is not None:
                mapping[nnue_member] = ModelStoreType.NNUE
            return mapping.get(model_type, ModelStoreType.POLICY_VALUE)
        except ImportError:
            return ModelStoreType.POLICY_VALUE

    def _register_composite_participant(
        self,
        model_id: str,
        name: str,
        model_path: Path,
        elo: float | None = None,
    ) -> None:
        """Auto-register model as composite participant for ELO tracking.

        Parses board_type and num_players from model name and registers
        with the EloService for composite participant tracking.

        Args:
            model_id: The model identifier
            name: Model name (used to parse config)
            model_path: Path to model file
            elo: Optional initial Elo rating
        """
        if not HAS_COMPOSITE_ELO or get_elo_service is None:
            return

        # Parse config from name
        config = _parse_config_from_name(name)
        if config is None:
            logger.debug(f"[CompositeELO] Could not parse config from name: {name}")
            return

        board_type, num_players = config

        try:
            elo_service = get_elo_service()

            # Register as composite participant with default algorithm (policy_only)
            participant_id = elo_service.register_composite_participant(
                nn_id=model_id,
                ai_type="policy_only",  # Default, can be updated later
                board_type=board_type,
                num_players=num_players,
                nn_model_path=str(model_path),
            )

            logger.info(
                f"[CompositeELO] Registered {model_id} as composite participant "
                f"({board_type}/{num_players}p): {participant_id}"
            )

        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as e:
            # Don't fail model registration if composite registration fails
            logger.debug(f"[CompositeELO] Failed to register composite participant: {e}")

    def _emit_model_event(
        self,
        action: str,
        model_id: str,
        version: int,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Emit model lifecycle event."""
        try:
            from app.coordination.event_router import (
                DataEvent,
                DataEventType,
                get_event_bus,
            )

            event = DataEvent(
                event_type=DataEventType.REGISTRY_UPDATED,
                payload={
                    "action": action,
                    "model_id": model_id,
                    "version": version,
                    "timestamp": time.time(),
                    **(extra or {}),
                },
                source="unified_model_store",
            )

            bus = get_event_bus()
            bus.publish_sync(event)

        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as e:
            logger.debug(f"Failed to emit model event: {e}")

    def get_stats(self) -> dict[str, Any]:
        """Get store statistics."""
        return {
            "models_registered": self._models_registered,
            "models_promoted": self._models_promoted,
            "models_loaded": self._models_loaded,
            "registry_available": self._registry is not None,
            "loader_available": self._loader is not None,
        }


# Singleton access
_store: UnifiedModelStore | None = None


def get_model_store(registry_dir: Path | None = None) -> UnifiedModelStore:
    """Get the global UnifiedModelStore singleton."""
    global _store
    if _store is None:
        _store = UnifiedModelStore.get_instance(registry_dir)
    return _store


# Convenience functions

def register_model(
    name: str,
    model_path: str | Path,
    **kwargs,
) -> tuple[str, int]:
    """Register a model."""
    return get_model_store().register(name, model_path, **kwargs)


def get_production_model(config_key: str | None = None) -> ModelInfo | None:
    """Get the production model."""
    return get_model_store().get_production(config_key)


def promote_model(
    model_id: str,
    target_stage: str | ModelStoreStage,
    version: int | None = None,
) -> bool:
    """Promote a model."""
    return get_model_store().promote(model_id, target_stage, version)


# Backward-compatible re-exports from model_registry (December 2025)
# These allow gradual migration from model_registry to unified_model_store
try:
    from app.training.model_registry import (
        AutoPromoter,
        ModelMetrics,
        ModelRegistry,
        ModelStage,
        ModelType,
        ModelVersion,
        RegistryDatabase,
        TrainingConfig,
        ValidationStatus,
        get_model_registry,
    )
    _legacy_exports_available = True
except ImportError:
    _legacy_exports_available = False
    ModelRegistry = None
    RegistryDatabase = None
    ModelStage = None
    ModelType = None
    ModelMetrics = None
    TrainingConfig = None
    ModelVersion = None
    ValidationStatus = None
    AutoPromoter = None

    def get_model_registry():
        raise ImportError("model_registry not available")


__all__ = [
    "AutoPromoter",
    "ModelInfo",
    "ModelMetrics",
    # Legacy re-exports for backward compatibility
    "ModelRegistry",
    "ModelStage",
    "ModelStoreStage",
    "ModelStoreType",
    "ModelType",
    "ModelVersion",
    "RegistryDatabase",
    "TrainingConfig",
    # Unified API (preferred)
    "UnifiedModelStore",
    "ValidationStatus",
    "get_model_registry",
    "get_model_store",
    "get_production_model",
    "promote_model",
    "register_model",
]
