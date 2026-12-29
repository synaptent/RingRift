"""Unified Model Loader for RingRift AI service.

This module provides a centralized interface for loading AI models,
abstracting away the details of model registry, versioning, and caching.
All orchestrators should use this module for model loading to ensure
consistent behavior.

Usage:
    from app.models.loader import ModelLoader, get_model, get_latest_model

    # Get a model by ID
    model, metadata = get_model("model_123")

    # Get the latest production model
    model, metadata = get_latest_model(
        board_type="square8",
        num_players=2,
        stage="production",
    )

    # Use the loader directly for more control
    loader = ModelLoader()
    model = loader.load_nnue("square8", 2)
    policy = loader.load_policy("square8", 2)
"""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn

from app.models import BoardType

# Import sidecar reading from unified discovery API
try:
    from app.models.discovery import read_model_sidecar
    HAS_SIDECAR_SUPPORT = True
except ImportError:
    HAS_SIDECAR_SUPPORT = False
    read_model_sidecar = None

logger = logging.getLogger(__name__)


# =============================================================================
# Model metadata
# =============================================================================


@dataclass
class ModelInfo:
    """Information about a loaded model."""
    model_id: str
    model_type: str  # "nnue", "policy", "value", "policy_value"
    board_type: str
    num_players: int
    path: str
    version: str | None = None
    elo: float | None = None
    stage: str | None = None
    architecture: str | None = None
    loaded_from_cache: bool = False


# =============================================================================
# Model cache
# =============================================================================


class ModelCache:
    """Thread-safe cache for loaded models.

    This singleton cache prevents loading the same model multiple times
    and manages memory by limiting cache size.
    """

    _instance: ModelCache | None = None
    _lock = threading.RLock()

    # Default max cache sizes
    MAX_NNUE_MODELS = 4
    MAX_POLICY_MODELS = 2
    MAX_VALUE_MODELS = 2

    def __new__(cls) -> ModelCache:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._initialized = True
        self._nnue_cache: dict[str, tuple[nn.Module, ModelInfo]] = {}
        self._policy_cache: dict[str, tuple[nn.Module, ModelInfo]] = {}
        self._value_cache: dict[str, tuple[nn.Module, ModelInfo]] = {}
        self._cache_lock = threading.RLock()

    def get_nnue(self, key: str) -> tuple[nn.Module, ModelInfo] | None:
        """Get a cached NNUE model."""
        with self._cache_lock:
            return self._nnue_cache.get(key)

    def put_nnue(self, key: str, model: nn.Module, info: ModelInfo) -> None:
        """Cache a NNUE model, evicting oldest if at capacity."""
        with self._cache_lock:
            if len(self._nnue_cache) >= self.MAX_NNUE_MODELS:
                # Evict oldest (first inserted)
                oldest_key = next(iter(self._nnue_cache))
                self._evict_model(self._nnue_cache, oldest_key)
            self._nnue_cache[key] = (model, info)

    def get_policy(self, key: str) -> tuple[nn.Module, ModelInfo] | None:
        """Get a cached policy model."""
        with self._cache_lock:
            return self._policy_cache.get(key)

    def put_policy(self, key: str, model: nn.Module, info: ModelInfo) -> None:
        """Cache a policy model."""
        with self._cache_lock:
            if len(self._policy_cache) >= self.MAX_POLICY_MODELS:
                oldest_key = next(iter(self._policy_cache))
                self._evict_model(self._policy_cache, oldest_key)
            self._policy_cache[key] = (model, info)

    def get_value(self, key: str) -> tuple[nn.Module, ModelInfo] | None:
        """Get a cached value model."""
        with self._cache_lock:
            return self._value_cache.get(key)

    def put_value(self, key: str, model: nn.Module, info: ModelInfo) -> None:
        """Cache a value model."""
        with self._cache_lock:
            if len(self._value_cache) >= self.MAX_VALUE_MODELS:
                oldest_key = next(iter(self._value_cache))
                self._evict_model(self._value_cache, oldest_key)
            self._value_cache[key] = (model, info)

    def _evict_model(self, cache: dict, key: str) -> None:
        """Evict a model from cache and free memory."""
        if key in cache:
            # A caller may still be using the module on its original device.
            del cache[key]
            gc.collect()
            logger.debug(f"Evicted model from cache: {key}")

    def clear(self) -> None:
        """Clear all caches and free memory."""
        with self._cache_lock:
            for cache in [self._nnue_cache, self._policy_cache, self._value_cache]:
                for key in list(cache.keys()):
                    self._evict_model(cache, key)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                with contextlib.suppress(RuntimeError, AttributeError):
                    torch.mps.empty_cache()

            gc.collect()
            logger.info("Cleared all model caches")

    def stats(self) -> dict[str, int]:
        """Get cache statistics."""
        with self._cache_lock:
            return {
                "nnue_models": len(self._nnue_cache),
                "policy_models": len(self._policy_cache),
                "value_models": len(self._value_cache),
            }


# =============================================================================
# Model Loader
# =============================================================================


class ModelLoader:
    """Unified model loading interface.

    This class provides a consistent way to load models across the codebase,
    with automatic caching, version validation, and error handling.
    """

    # Default model directories (relative to ai-service root)
    DEFAULT_NNUE_DIR = "models/nnue"
    DEFAULT_POLICY_DIR = "models/policy"
    DEFAULT_VALUE_DIR = "models/value"

    def __init__(
        self,
        base_path: Path | None = None,
        use_cache: bool = True,
        device: str | None = None,
    ):
        """Initialize the model loader.

        Args:
            base_path: Base path for model directories (auto-detected if None)
            use_cache: Whether to use the model cache
            device: Device to load models on (auto-detected if None)
        """
        self._base_path = self._detect_base_path(base_path)
        self._use_cache = use_cache
        self._cache = ModelCache() if use_cache else None
        self._device = device or self._detect_device()
        self._registry = None

    @staticmethod
    def read_registered_checkpoint(
        path: str | Path,
        file_hash: str,
        device: str = "cpu",
    ) -> dict[str, object]:
        """Read the registry's exact copy without filename discovery or caching."""
        from app.utils.torch_utils import safe_load_checkpoint, verify_model_checksum

        # Registry copies are named by version and normally have no sidecar.
        # Check the recorded digest and let the reader also check any sidecar.
        if not file_hash:
            raise ValueError("Missing registered checkpoint digest")
        verify_model_checksum(path, expected_checksum=file_hash, strict=True)
        checkpoint = safe_load_checkpoint(path, map_location=device, allow_unsafe=False)
        if not isinstance(checkpoint, dict):
            raise ValueError("Expected a checkpoint dictionary")
        return checkpoint

    def _detect_base_path(self, base_path: Path | None) -> Path:
        """Detect the ai-service base path."""
        if base_path:
            return Path(base_path)

        candidates = [
            Path(__file__).parent.parent.parent,
            Path.cwd() / "ai-service",
            Path.cwd(),
            Path(os.getenv("RINGRIFT_AI_SERVICE_PATH", "")),
        ]

        for candidate in candidates:
            if candidate and (candidate / "models").exists():
                return candidate

        return Path.cwd()

    def _detect_device(self) -> str:
        """Detect the best available device."""
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @property
    def registry(self):
        """Lazy-load the model registry."""
        if self._registry is None:
            try:
                from app.training.model_registry import ModelRegistry
                self._registry = ModelRegistry()
            except ImportError:
                logger.warning("ModelRegistry not available")
                self._registry = None
        return self._registry

    def load_nnue(
        self,
        board_type: str,
        num_players: int,
        model_id: str | None = None,
        stage: str = "production",
    ) -> tuple[nn.Module, ModelInfo]:
        """Load the selected NNUE file, including historical .pth names.

        Missing files raise FileNotFoundError. An existing checkpoint can
        raise a validation or decoding error if its weights cannot be used.
        """
        board = BoardType(board_type)
        path = self._find_nnue_path(board.value, num_players, model_id, stage)
        return self._load_selected(path, board, num_players, model_id, "nnue")

    def load_policy(
        self,
        board_type: str,
        num_players: int,
        model_id: str | None = None,
    ) -> tuple[nn.Module, ModelInfo]:
        """Load a policy checkpoint from either the old or the trainer's directory."""
        board = BoardType(board_type)
        policy = self._base_path / self.DEFAULT_POLICY_DIR
        nnue = self._base_path / self.DEFAULT_NNUE_DIR
        name = f"{board.value}_{num_players}p"
        if model_id:
            path = self._named_checkpoint(model_id, policy, nnue)
        else:
            options = (
                policy / f"policy_{name}.pth",
                policy / f"{name}_policy.pth",
                nnue / f"nnue_policy_{name}.pt",
            )
            path = next((candidate for candidate in options if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"No policy model found for {model_id or name}")
        return self._load_selected(path, board, num_players, model_id, "policy")

    @staticmethod
    def _named_checkpoint(model_id: str, *directories: Path) -> Path | None:
        """A named request must never fall through to unrelated default weights."""
        if Path(model_id).name != model_id or model_id in (".", ".."):
            raise ValueError("Expected a model ID, not a path")
        names = (model_id,) if model_id.endswith((".pth", ".pt")) else (model_id + ".pth", model_id + ".pt")
        for directory in directories:
            for name in names:
                candidate = directory / name
                if candidate.is_file():
                    return candidate
        return None

    def _load_selected(
        self,
        path: Path,
        board: BoardType,
        num_players: int,
        model_id: str | None,
        kind: str,
    ) -> tuple[nn.Module, ModelInfo]:
        from app.ai.nnue import _read_verified_nnue
        from app.ai.serving_checkpoint import checkpoint_digest, checkpoint_permitted
        from app.utils.torch_utils import force_cpu_inference

        if type(num_players) is not int or num_players not in (2, 3, 4):
            raise ValueError("Expected 2, 3 or 4 players")
        # The policy trainer writes the seat count in the name, but older
        # checkpoints do not always carry it in their metadata.
        named = re.fullmatch(
            r"(?:(?:nnue_policy|policy|nnue|canonical)_)?"
            r"(square8|square19|hex8|hexagonal)_(\d+)p(?:[-_.]([\w.-]+))?",
            path.stem,
        )
        if named and (named[1] != board.value or int(named[2]) != num_players):
            raise ValueError("Checkpoint filename does not match requested board or player count")
        if path.name == f"nnue_{board.value}.pt" and num_players != 2:
            raise ValueError("Legacy NNUE filename requires a player count of two")
        suffix = named[3] if named else None
        stage = suffix if suffix in {"production", "staging", "development", "archived", "rejected"} else None
        device = "cpu" if force_cpu_inference() else self._device
        digest = checkpoint_digest(path)
        if not digest or not checkpoint_permitted(path, digest):
            raise ValueError(f"Checkpoint unavailable, blocked or checksum mismatch: {path}")
        # Resolve the file before consulting the process-wide cache. Two roots,
        # stages or devices may contain different models under the same ID.
        selected_id = model_id or path.stem
        key = repr((str(path.absolute()), digest, board.value, num_players, device, selected_id))
        policy = kind == "policy"
        cache = self._cache
        if cache:
            cached = cache.get_policy(key) if policy else cache.get_nnue(key)
            if cached:
                model, info = cached
                return model, self._with_sidecar(replace(info, loaded_from_cache=True))

        if policy:
            model = self._read_policy(path, board, num_players)
            if checkpoint_digest(path) != digest or not checkpoint_permitted(path, digest):
                raise ValueError("Policy checkpoint changed during load")
        else:
            model = _read_verified_nnue(path, board, num_players, digest)
        model.to(device).eval()
        info = ModelInfo(
            model_id=selected_id,
            model_type=kind,
            board_type=board.value,
            num_players=num_players,
            path=str(path),
            stage=stage,
        )
        if cache:
            put = cache.put_policy if policy else cache.put_nnue
            put(key, model, replace(info))
        return model, self._with_sidecar(info)

    @staticmethod
    def _with_sidecar(info: ModelInfo) -> ModelInfo:
        # Version and rating can change independently of the cached weights.
        if HAS_SIDECAR_SUPPORT and read_model_sidecar is not None:
            try:
                sidecar = read_model_sidecar(Path(info.path))
                if sidecar:
                    info.elo = sidecar.get("elo")
                    info.architecture = sidecar.get("architecture_version")
                    info.version = sidecar.get("version")
            except (OSError, ValueError, KeyError) as exc:
                logger.debug("Could not read sidecar for %s: %s", info.path, exc)
        return info

    @staticmethod
    def _read_policy(path: Path, board: BoardType, num_players: int) -> nn.Module:
        from app.ai.nnue_policy import RingRiftNNUEWithPolicy, prepare_policy_checkpoint

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("Expected a policy checkpoint")
        metadata = checkpoint.get("_versioning_metadata", {})
        if not isinstance(metadata, dict) or not isinstance(metadata.get("config", {}), dict):
            raise ValueError("Invalid policy checkpoint metadata")
        for source in (checkpoint, metadata, metadata.get("config", {})):
            seats = source.get("num_players", num_players)
            if source.get("board_type", board.value) != board.value or type(seats) is not int or seats != num_players:
                raise ValueError("Policy checkpoint does not match requested board or player count")
        weights, width, layers = prepare_policy_checkpoint(checkpoint, board)
        model = RingRiftNNUEWithPolicy(board, hidden_dim=width, num_hidden_layers=layers)
        model.load_state_dict(weights, strict=True)
        if not all(torch.isfinite(param).all().item() for param in model.parameters()):
            raise ValueError("Non-finite policy parameters")
        return model

    def _find_nnue_path(
        self,
        board_type: str,
        num_players: int,
        model_id: str | None,
        stage: str,
    ) -> Path:
        """Find the path to a NNUE model."""
        from app.ai.nnue import get_nnue_model_path

        nnue_dir = self._base_path / self.DEFAULT_NNUE_DIR
        if model_id:
            selected = self._named_checkpoint(model_id, nnue_dir)
            if selected:
                return selected
            if model_id != f"canonical_{board_type}_{num_players}p":
                raise FileNotFoundError(f"No NNUE model found for {model_id}")

        name = f"{board_type}_{num_players}p"
        for candidate in (
            nnue_dir / f"nnue_{name}_{stage}.pth",
            nnue_dir / f"nnue_{name}_{stage}.pt",
            nnue_dir / f"nnue_{name}.pth",
            nnue_dir / f"{name}_nnue.pth",
            nnue_dir / f"{name}.pth",
            get_nnue_model_path(BoardType(board_type), num_players, models_root=nnue_dir.parent),
        ):
            if candidate.is_file():
                return candidate

        # Try to find from registry
        if self.registry:
            try:
                from app.training.model_registry import ModelStage

                stage_enum = getattr(ModelStage, stage.upper(), ModelStage.PRODUCTION)
                records = self.registry.get_models_by_stage(stage_enum)
                for record in records:
                    if (
                        record.board_type == board_type
                        and record.num_players == num_players
                        and record.checkpoint_path
                        and Path(record.checkpoint_path).exists()
                    ):
                        return Path(record.checkpoint_path)
            except (RuntimeError, ValueError, AttributeError, OSError) as e:
                logger.debug(f"Registry lookup failed: {e}")

        raise FileNotFoundError(f"No NNUE model found for {board_type}_{num_players}p (stage={stage})")

    def get_available_models(
        self,
        board_type: str | None = None,
        model_type: str | None = None,
    ) -> dict[str, list]:
        """List available models.

        Args:
            board_type: Filter by board type
            model_type: Filter by model type (nnue, policy, value)

        Returns:
            Dict of model_type -> list of available models
        """
        result: dict[str, list] = {"nnue": [], "policy": [], "value": []}

        for kind, directory in (
            ("nnue", self.DEFAULT_NNUE_DIR),
            ("policy", self.DEFAULT_POLICY_DIR),
            ("value", self.DEFAULT_VALUE_DIR),
        ):
            for f in (self._base_path / directory).glob("*.pt*"):
                if f.suffix not in {".pth", ".pt"} or not f.is_file():
                    continue
                actual = "policy" if kind == "nnue" and f.stem.startswith("nnue_policy_") else kind
                if (model_type and model_type != actual) or (board_type and board_type not in f.stem):
                    continue
                result[actual].append(
                    {
                        "name": f.stem,
                        "path": str(f),
                        "size_mb": f.stat().st_size / (1024 * 1024),
                    }
                )

        return result

    def clear_cache(self) -> None:
        """Clear the model cache."""
        if self._cache:
            self._cache.clear()


# =============================================================================
# Module-level convenience functions
# =============================================================================

_default_loader: ModelLoader | None = None


def get_loader() -> ModelLoader:
    """Get the default model loader instance."""
    global _default_loader
    if _default_loader is None:
        _default_loader = ModelLoader()
    return _default_loader


def get_model(
    model_id: str,
    model_type: str = "nnue",
    board_type: str = "square8",
    num_players: int = 2,
) -> tuple[nn.Module, ModelInfo]:
    """Load a model by ID.

    Args:
        model_id: Model identifier
        model_type: Type of model (nnue, policy, value)
        board_type: Board type
        num_players: Number of players

    Returns:
        Tuple of (model, info)
    """
    loader = get_loader()

    if model_type == "nnue":
        return loader.load_nnue(board_type, num_players, model_id)
    elif model_type == "policy":
        return loader.load_policy(board_type, num_players, model_id)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def get_latest_model(
    board_type: str = "square8",
    num_players: int = 2,
    model_type: str = "nnue",
    stage: str = "production",
) -> tuple[nn.Module, ModelInfo]:
    """Load the latest model for a configuration.

    Args:
        board_type: Board type
        num_players: Number of players
        model_type: Type of model
        stage: Model stage (production, staging, development)

    Returns:
        Tuple of (model, info)
    """
    loader = get_loader()

    if model_type == "nnue":
        return loader.load_nnue(board_type, num_players, stage=stage)
    elif model_type == "policy":
        return loader.load_policy(board_type, num_players)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def clear_model_cache() -> None:
    """Clear the model cache and free memory."""
    if _default_loader:
        _default_loader.clear_cache()
