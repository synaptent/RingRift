"""Checkpointing utilities for training.

.. deprecated:: December 2025
    Scheduled for removal in Q2 2026.

    For new code, prefer importing from :mod:`app.training.checkpoint_unified`
    which provides a unified checkpoint manager with additional features::

        from app.training.checkpoint_unified import (
            UnifiedCheckpointManager,
            get_checkpoint_manager,
        )

    This module remains available for backward compatibility and provides
    lower-level checkpoint operations.

This module provides checkpoint save/load functionality with:
- Atomic saves (temp file + rename) to prevent corruption
- Version-aware loading with backwards compatibility
- Async background saving for non-blocking I/O
- Graceful shutdown handling with emergency checkpoints

Usage:
    from app.training.checkpointing import (
        save_checkpoint,
        load_checkpoint,
        AsyncCheckpointer,
        GracefulShutdownHandler,
    )

    # Synchronous save
    save_checkpoint(model, optimizer, epoch, loss, "checkpoint.pth")

    # Async save (non-blocking)
    checkpointer = AsyncCheckpointer()
    checkpointer.save_async(model, optimizer, epoch, loss, "checkpoint.pth")
    checkpointer.shutdown()

    # Graceful shutdown
    handler = GracefulShutdownHandler()
    handler.setup(lambda: save_checkpoint(...))
"""

from __future__ import annotations

import contextlib
import copy
import logging
import os
import pickle
import random
import signal
import uuid
import warnings
from collections import deque
from collections.abc import Callable
from concurrent.futures import (
    CancelledError,
    ThreadPoolExecutor,
    TimeoutError as FuturesTimeoutError,
)
from pathlib import Path
from typing import Any

warnings.warn(
    "app.training.checkpointing is deprecated and scheduled for removal in Q2 2026. "
    "Use app.training.checkpoint_unified instead. "
    "See the module docstring for migration instructions.",
    DeprecationWarning,
    stacklevel=2,
)

# Use centralized executor pool (December 2025)
try:
    from app.coordination.async_bridge_manager import (
        get_bridge_manager,
        get_shared_executor,
    )
    HAS_BRIDGE_MANAGER = True
except ImportError:
    HAS_BRIDGE_MANAGER = False

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from app.ai.feature_versions import version_record
from app.training.model_versioning import (
    ArchitectureMismatchError,
    LegacyCheckpointError,
    ModelVersionManager,
    VersionMismatchError,
    get_model_config,
)
from app.training.training_enhancements import EarlyStopping
from app.utils.resource_guard import LIMITS, check_disk_space, get_disk_usage
from app.utils.torch_utils import safe_load_checkpoint

logger = logging.getLogger(__name__)


RNG_STATE_KEY = 'rng_state'


def _early_stopping_path(path: str | Path) -> Path:
    """Build sibling path for early stopping state without corrupting suffix or directories."""
    p = Path(path)
    suffix = p.suffix or ".pth"
    return p.with_name(f"{p.stem}_early_stopping{suffix}")


def _unique_temp_path(target: Path) -> Path:
    """Create a collision-free temporary file path in the target directory."""
    return target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


def capture_rng_state() -> dict[str, Any]:
    """Snapshot torch (CPU/CUDA/MPS), numpy and python RNG state as plain data."""
    state: dict[str, Any] = {
        'torch': torch.get_rng_state().tolist(),
        'python': list(random.getstate()),
    }
    np_state = np.random.get_state()
    state['numpy'] = [np_state[0], np_state[1].tolist(), int(np_state[2]), int(np_state[3]), float(np_state[4])]
    if torch.cuda.is_available():
        state['cuda'] = [s.tolist() for s in torch.cuda.get_rng_state_all()]
    mps = getattr(torch, 'mps', None)
    if mps is not None and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        state['mps'] = mps.get_rng_state().tolist()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> bool:
    """Restore RNG state from capture_rng_state(); no-op (False) when absent."""
    if not state:
        return False
    try:
        if 'torch' in state:
            torch.set_rng_state(torch.tensor(state['torch'], dtype=torch.uint8))
        if 'python' in state:
            ver, internal, gauss = state['python']
            random.setstate((ver, tuple(internal), gauss))
        if 'numpy' in state:
            name, keys, pos, has_gauss, cached = state['numpy']
            np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
        if 'cuda' in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([torch.tensor(s, dtype=torch.uint8) for s in state['cuda']])
        if 'mps' in state and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            torch.mps.set_rng_state(torch.tensor(state['mps'], dtype=torch.uint8))
    except Exception as e:  # noqa: BLE001 - never block a resume on RNG restoration
        logger.warning(f"Could not restore RNG state from checkpoint: {e}")
        return False
    return True


def resolve_resume_rng_state(state: dict[str, Any] | None) -> dict[str, Any] | None:
    """Decide whether a saved RNG state may be applied on resume.

    Returns ``state`` for a single-process run and None for distributed runs
    (world size > 1): checkpoints are written by rank 0 only, so applying that
    one stream on every rank would erase the per-rank seeding. Logs one
    WARNING per process in that case.
    """
    if not state:
        return None
    from app.training.distributed import get_world_size

    if get_world_size() > 1:
        logger.warning(
            "Exact-equivalence resume is not supported for distributed training "
            "(world size %d): not restoring the saved RNG state; keeping this "
            "rank's own seeding.",
            get_world_size(),
        )
        return None
    return state


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    loss: float,
    path: str,
    scheduler: Any | None = None,
    early_stopping: EarlyStopping | None = None,
    use_versioning: bool = True,
) -> None:
    """
    Save a training checkpoint with optional versioning metadata.

    Args:
        model: The model to save
        optimizer: The optimizer to save state from
        epoch: Current epoch number
        loss: Current loss value
        path: Path to save checkpoint to
        scheduler: Optional LR scheduler to save state from
        early_stopping: Optional early stopping tracker to save state from
        use_versioning: Whether to include versioning metadata (default True)

    Raises:
        IOError: If disk space is insufficient (>70% used or <1GB available)
    """
    # Check disk space before saving (checkpoints can be 50-200MB)
    dir_path = os.path.dirname(path) if os.path.dirname(path) else '.'
    if not check_disk_space(required_gb=1.0, path=dir_path, log_warning=False):
        disk_pct, available_gb, _ = get_disk_usage(dir_path)
        raise OSError(
            f"Insufficient disk space to save checkpoint: "
            f"{disk_pct:.1f}% used (limit: {LIMITS.DISK_MAX_PERCENT}%), "
            f"{available_gb:.1f}GB available. Path: {path}"
        )

    # Ensure directory exists
    os.makedirs(dir_path, exist_ok=True)

    if use_versioning:
        # Use versioned checkpoint format
        manager = ModelVersionManager()
        training_info = {
            'epoch': epoch,
            'loss': float(loss),
            RNG_STATE_KEY: capture_rng_state(),
        }
        if early_stopping is not None:
            training_info['early_stopping'] = {
                'best_loss': early_stopping.best_loss,
                'counter': early_stopping.counter,
            }

        metadata = manager.create_metadata(
            model,
            training_info=training_info,
        )

        manager.save_checkpoint(
            model,
            metadata,
            path,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            loss=loss,
        )

        # Also save early stopping best_state if needed for resume
        if (
            early_stopping is not None
            and early_stopping.best_state is not None
        ):
            # Save early stopping state separately so it survives reloading
            # Use atomic save pattern to prevent corruption
            es_path = _early_stopping_path(path)
            es_temp_path = _unique_temp_path(es_path)
            try:
                torch.save(
                    {
                        'best_loss': early_stopping.best_loss,
                        'counter': early_stopping.counter,
                        'best_state': early_stopping.best_state,
                    },
                    es_temp_path,
                )
                # Ensure flushed to disk before rename (December 2025)
                with contextlib.suppress(OSError), open(es_temp_path, 'rb') as f:
                    os.fsync(f.fileno())
                os.replace(es_temp_path, es_path)
            except (OSError, RuntimeError, ValueError, TypeError, pickle.PickleError) as e:
                es_temp_path.unlink(missing_ok=True)
                logger.warning(f"Failed to save early stopping state: {e}")

        logger.info(
            f"Saved versioned checkpoint to {path} "
            f"(epoch {epoch}, loss {loss:.4f}, "
            f"version {metadata.architecture_version})"
        )
    else:
        # Legacy format for backwards compatibility
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            RNG_STATE_KEY: capture_rng_state(),
            **version_record(model),
        }
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        if early_stopping is not None:
            checkpoint['early_stopping'] = {
                'best_loss': early_stopping.best_loss,
                'counter': early_stopping.counter,
                'best_state': early_stopping.best_state,
            }

        # Use atomic save pattern to prevent corruption
        path_obj = Path(path)
        temp_path = _unique_temp_path(path_obj)
        try:
            torch.save(checkpoint, temp_path)
            # Ensure checkpoint is flushed to disk before rename (December 2025)
            try:
                with open(temp_path, 'rb') as f:
                    os.fsync(f.fileno())
            except OSError:
                os.sync()  # Fallback for NFS/network filesystems
            os.replace(temp_path, path_obj)
        except (OSError, RuntimeError, ValueError, TypeError, pickle.PickleError) as e:
            temp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to save checkpoint: {e}") from e

        logger.info(
            "Saved legacy checkpoint to %s (epoch %d, loss %.4f)",
            path,
            epoch,
            loss,
        )


class AsyncCheckpointer:
    """
    Background checkpoint saver for non-blocking checkpoint I/O.

    Saves checkpoints in a background thread to avoid blocking the training loop.
    Provides 5-10% speedup by overlapping checkpoint I/O with GPU computation.

    Usage:
        checkpointer = AsyncCheckpointer(max_pending=2)

        # In training loop:
        checkpointer.save_async(model, optimizer, epoch, loss, path, ...)

        # At training end:
        checkpointer.wait_for_pending()
        checkpointer.shutdown()
    """

    def __init__(self, max_pending: int = 2, use_shared_executor: bool = True):
        """
        Initialize the async checkpointer.

        Args:
            max_pending: Maximum number of pending checkpoint saves.
                Older pending saves will be waited on before new ones start.
            use_shared_executor: If True and AsyncBridgeManager is available,
                use the shared executor pool. Otherwise create a private executor.
        """
        if max_pending < 1:
            raise ValueError(f"max_pending must be >= 1, got {max_pending}")

        self._owns_executor = False
        self._use_shared = use_shared_executor and HAS_BRIDGE_MANAGER

        if self._use_shared:
            # Use centralized executor pool (December 2025)
            self._executor = get_shared_executor()
            # Register with bridge manager for lifecycle coordination
            try:
                manager = get_bridge_manager()
                manager.register_bridge(
                    "async_checkpointer",
                    self,
                    self._on_bridge_shutdown,
                )
            except (RuntimeError, ValueError, TypeError, AttributeError, ImportError) as e:
                logger.debug(f"Could not register with bridge manager: {e}")
        else:
            # Fallback to private executor
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint")
            self._owns_executor = True

        self._pending: deque = deque(maxlen=max_pending)
        self._max_pending = max_pending

    def __enter__(self) -> AsyncCheckpointer:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown()

    def _on_bridge_shutdown(self) -> None:
        """Callback when bridge manager is shutting down."""
        self.wait_for_pending()

    def save_async(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        epoch: int,
        loss: float,
        path: str,
        scheduler: Any | None = None,
        early_stopping: EarlyStopping | None = None,
        use_versioning: bool = True,
    ) -> None:
        """
        Queue a checkpoint for background saving.

        Makes a deep copy of model/optimizer state to avoid mutation during save.
        """
        # Wait for oldest pending save if at capacity
        if len(self._pending) >= self._max_pending:
            oldest_path, oldest_future = self._pending.popleft()
            try:
                oldest_future.result(timeout=120)
            except (
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                FuturesTimeoutError,
                CancelledError,
            ) as e:
                logger.error(f"Async checkpoint save failed for {oldest_path}: {e}")

        # Deep copy state dicts to prevent mutation during background save
        # Move tensors to CPU to reduce GPU memory and enable background copy
        model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        optimizer_state = copy.deepcopy(optimizer.state_dict())
        scheduler_state = copy.deepcopy(scheduler.state_dict()) if scheduler else None
        early_stopping_state = None
        if early_stopping is not None:
            early_stopping_state = {
                'best_loss': early_stopping.best_loss,
                'counter': early_stopping.counter,
                'best_state': {k: v.cpu().clone() for k, v in early_stopping.best_state.items()}
                if early_stopping.best_state else None,
            }

        rng_state = capture_rng_state()

        # Submit to background thread
        future = self._executor.submit(
            self._save_worker,
            model_state,
            optimizer_state,
            epoch,
            loss,
            path,
            scheduler_state,
            early_stopping_state,
            use_versioning,
            rng_state,
            version_record(model),
        )
        self._pending.append((path, future))
        logger.debug(f"Queued async checkpoint save: {path}")

    def _save_worker(
        self,
        model_state: dict,
        optimizer_state: dict,
        epoch: int,
        loss: float,
        path: str,
        scheduler_state: dict | None,
        early_stopping_state: dict | None,
        use_versioning: bool,
        rng_state: dict[str, Any] | None = None,
        feature_version: dict[str, int] | None = None,
    ) -> None:
        """Background worker that performs the actual save."""
        dir_path = os.path.dirname(path) if os.path.dirname(path) else '.'
        os.makedirs(dir_path, exist_ok=True)

        # Build checkpoint dict
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_state,
            'optimizer_state_dict': optimizer_state,
            'loss': loss,
            **(feature_version or {}),
        }
        if rng_state is not None:
            checkpoint[RNG_STATE_KEY] = rng_state
        if scheduler_state is not None:
            checkpoint['scheduler_state_dict'] = scheduler_state
        if early_stopping_state is not None:
            checkpoint['early_stopping'] = early_stopping_state

        # Atomic save with unique temp file in same directory
        path_obj = Path(path)
        temp_path = _unique_temp_path(path_obj)
        try:
            torch.save(checkpoint, temp_path)
            with contextlib.suppress(OSError), open(temp_path, 'rb') as f:
                os.fsync(f.fileno())
            os.replace(temp_path, path_obj)
            logger.info(f"Async checkpoint saved: {path} (epoch {epoch}, loss {loss:.4f})")
        except (OSError, RuntimeError, ValueError, TypeError, pickle.PickleError) as e:
            temp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to save async checkpoint: {e}") from e

    def wait_for_pending(self, timeout: float = 120) -> None:
        """Wait for all pending checkpoint saves to complete."""
        for path, future in list(self._pending):
            try:
                future.result(timeout=timeout)
            except (
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                FuturesTimeoutError,
                CancelledError,
            ) as e:
                logger.error(f"Async checkpoint save failed for {path}: {e}")
        self._pending.clear()

    def shutdown(self) -> None:
        """Shutdown the executor and wait for pending saves."""
        self.wait_for_pending()
        # Only shutdown if we own the executor (not using shared pool)
        if self._owns_executor:
            self._executor.shutdown(wait=True)
        else:
            # Unregister from bridge manager
            try:
                manager = get_bridge_manager()
                manager.unregister_bridge("async_checkpointer")
            except (RuntimeError, ImportError):
                pass


class GracefulShutdownHandler:
    """
    Handles graceful shutdown on SIGTERM/SIGINT signals.

    Saves an emergency checkpoint when the process receives a shutdown signal,
    preventing loss of training progress.

    Usage:
        handler = GracefulShutdownHandler()
        handler.setup(lambda: save_checkpoint(model, opt, epoch, loss, path))

        # Training loop...

        handler.teardown()
    """

    def __init__(self):
        self._shutdown_requested = False
        self._original_handlers: dict[int, Any] = {}
        self._checkpoint_callback: Callable[[], None] | None = None

    def setup(self, checkpoint_callback: Callable[[], None]) -> None:
        """
        Setup signal handlers for graceful shutdown.

        Args:
            checkpoint_callback: Function to call to save a checkpoint when shutdown is requested
        """
        self._checkpoint_callback = checkpoint_callback

        # Install signal handlers (only on main thread)
        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                prev = signal.signal(sig, self._handle_signal)
                if sig not in self._original_handlers and prev != self._handle_signal:
                    self._original_handlers[sig] = prev
            logger.info("Graceful shutdown handlers installed")
        except ValueError:
            # Signal handling can only be set in main thread
            logger.debug("Signal handlers not installed (not main thread)")

    def teardown(self) -> None:
        """Restore original signal handlers."""
        for sig, handler in self._original_handlers.items():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, handler)
        self._original_handlers.clear()

    def _handle_signal(self, signum: int, frame) -> None:
        """Handle shutdown signal."""
        sig_name = signal.Signals(signum).name if hasattr(signal, 'Signals') else str(signum)
        logger.warning(f"Received {sig_name}, initiating graceful shutdown...")
        already_requested = self._shutdown_requested
        self._shutdown_requested = True

        # Save emergency checkpoint (only once, guarding against re-entrant signals)
        if self._checkpoint_callback and not already_requested:
            try:
                logger.info("Saving emergency checkpoint before shutdown...")
                self._checkpoint_callback()
                logger.info("Emergency checkpoint saved successfully")
            except Exception as e:  # noqa: BLE001
                logger.error(f"Failed to save emergency checkpoint: {e}")

        # Re-raise the signal to allow normal termination after checkpoint
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    @property
    def shutdown_requested(self) -> bool:
        """Check if shutdown has been requested."""
        return self._shutdown_requested


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: optim.Optimizer | None = None,
    scheduler: Any | None = None,
    early_stopping: EarlyStopping | None = None,
    device: torch.device | None = None,
    strict_versioning: bool = False,
    rng_state_out: dict[str, Any] | None = None,
) -> tuple[int, float]:
    """
    Load a training checkpoint with optional version validation.

    This function never touches the global RNG. The saved RNG state, if any,
    is stored under ``RNG_STATE_KEY`` in ``rng_state_out`` (when given) so the
    caller can apply it later with ``restore_rng_state`` -- after any data
    split or loader construction that draws from the seeded stream.

    Args:
        path: Path to checkpoint file
        model: Model to load state into
        optimizer: Optional optimizer to load state into
        scheduler: Optional LR scheduler to load state into
        early_stopping: Optional early stopping tracker to restore state into
        device: Device to map checkpoint tensors to
        strict_versioning: If True, fail on version mismatch. If False,
            log warnings but continue (default: False for backwards compat)
        rng_state_out: Optional dict that receives the saved RNG state under
            ``RNG_STATE_KEY`` (left empty for checkpoints without one)

    Returns:
        Tuple of (epoch, loss) from the checkpoint

    Raises:
        VersionMismatchError: If strict_versioning and version mismatch
        ArchitectureMismatchError: If checkpoint architecture (num_filters,
            num_res_blocks, etc.) doesn't match model architecture. This is
            always raised regardless of strict_versioning since architecture
            mismatches will cause load_state_dict to fail.
    """
    # Use safe loading utility - tries weights_only=True first
    map_loc = str(device) if device else "cpu"
    checkpoint = safe_load_checkpoint(path, map_location=map_loc, warn_on_unsafe=False)

    # Check if this is a versioned checkpoint
    manager = ModelVersionManager(default_device=device)
    if manager.METADATA_KEY in checkpoint:
        # Versioned checkpoint
        try:
            state_dict, metadata = manager.load_checkpoint(
                path,
                strict=strict_versioning,
                verify_checksum=True,
                device=device,
            )

            # December 2025: Validate architecture BEFORE load_state_dict
            # Critical keys that MUST match to prevent silent architecture mismatch
            CRITICAL_KEYS = ["num_filters", "num_res_blocks", "num_players", "policy_size"]
            current_config = get_model_config(model)
            checkpoint_config = metadata.config if metadata.config else {}

            for key in CRITICAL_KEYS:
                checkpoint_val = checkpoint_config.get(key)
                current_val = current_config.get(key)
                if (
                    checkpoint_val is not None
                    and current_val is not None
                    and checkpoint_val != current_val
                ):
                    # Infer memory tier from num_filters for helpful error message
                    memory_tier = None
                    if key == "num_filters":
                        tier_map = {
                            128: "v4", 192: "v3-high", 96: "v3-low",
                            160: "v5", 256: "v5-heavy-large", 320: "v5-heavy-xl",
                        }
                        memory_tier = tier_map.get(checkpoint_val)
                    raise ArchitectureMismatchError(
                        checkpoint_path=path,
                        key=key,
                        checkpoint_value=checkpoint_val,
                        model_value=current_val,
                        memory_tier=memory_tier,
                    )

            model.load_state_dict(state_dict)
            logger.info(
                f"Loaded versioned checkpoint from {path} "
                f"(version {metadata.architecture_version})"
            )

            # Extract epoch/loss from metadata or checkpoint
            epoch = checkpoint.get('epoch', 0)
            loss = checkpoint.get('loss', float('inf'))

        except (VersionMismatchError, LegacyCheckpointError) as e:
            if strict_versioning:
                raise
            logger.warning(f"Version issue loading checkpoint: {e}")
            # Fall back to direct loading
            model.load_state_dict(checkpoint['model_state_dict'])
            epoch = checkpoint.get('epoch', 0)
            loss = checkpoint.get('loss', float('inf'))
    else:
        # Legacy checkpoint format
        logger.info(f"Loading legacy checkpoint from {path}")
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch = checkpoint.get('epoch', 0)
        loss = checkpoint.get('loss', float('inf'))

    # Load optimizer state
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Load scheduler state
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # Load early stopping state
    if early_stopping is not None:
        if 'early_stopping' in checkpoint:
            es_state = checkpoint['early_stopping']
            early_stopping.best_loss = es_state['best_loss']
            early_stopping.counter = es_state['counter']
            early_stopping.best_state = es_state.get('best_state')
        else:
            # Check for separate early stopping file (written when best_state is present)
            es_path = _early_stopping_path(path)
            if es_path.exists():
                es_state = safe_load_checkpoint(
                    str(es_path),
                    map_location=map_loc,
                    warn_on_unsafe=False,
                )
                early_stopping.best_loss = es_state['best_loss']
                early_stopping.counter = es_state['counter']
                early_stopping.best_state = es_state.get('best_state')
            else:
                # Fall back to versioned metadata training_info (when best_state was None)
                meta = checkpoint.get(manager.METADATA_KEY)
                if isinstance(meta, dict):
                    es_meta = (meta.get('training_info') or {}).get('early_stopping')
                    if isinstance(es_meta, dict):
                        if 'best_loss' in es_meta:
                            early_stopping.best_loss = es_meta['best_loss']
                        if 'counter' in es_meta:
                            early_stopping.counter = es_meta['counter']

    # Hand back the saved RNG state (optional key; absent in older checkpoints).
    # Not applied here: see the docstring.
    rng_state = checkpoint.get(RNG_STATE_KEY)
    if rng_state is None:
        meta = checkpoint.get(manager.METADATA_KEY)
        if isinstance(meta, dict):
            rng_state = (meta.get('training_info') or {}).get(RNG_STATE_KEY)
    if rng_state_out is not None and rng_state is not None:
        rng_state_out[RNG_STATE_KEY] = rng_state

    logger.info(
        f"Loaded checkpoint from {path} (epoch {epoch}, loss {loss:.4f})"
    )
    return epoch, loss


def load_weights_only(
    path: str,
    model: nn.Module,
    device: torch.device | None = None,
    strict: bool = False,
) -> dict[str, list[str]]:
    """
    Load only model weights from a checkpoint (for transfer learning).

    Unlike load_checkpoint, this function:
    - Does NOT load optimizer/scheduler/early_stopping state
    - Allows partial loading when strict=False (skips mismatched layers)
    - Useful for transfer learning (e.g., 2-player model to 4-player)

    Args:
        path: Path to checkpoint file
        model: Model to load weights into
        device: Device to map checkpoint tensors to
        strict: If True, require all keys to match. If False, skip mismatched layers.

    Returns:
        Dict with 'missing_keys' and 'unexpected_keys' lists

    Example:
        # Initialize 4-player model with 2-player weights
        result = load_weights_only(
            "models/canonical_sq8_2p.pth",
            model_4p,
            strict=False
        )
        print(f"Skipped layers: {result['missing_keys']}")
    """
    map_loc = str(device) if device else "cpu"
    checkpoint = safe_load_checkpoint(path, map_location=map_loc, warn_on_unsafe=False)

    # Extract state dict from checkpoint
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint and isinstance(checkpoint['state_dict'], dict):
        state_dict = checkpoint['state_dict']
    elif (
        isinstance(checkpoint, dict)
        and checkpoint
        and (
            all(isinstance(v, torch.Tensor) for v in checkpoint.values())
            or any('conv' in k or 'res_blocks' in k for k in checkpoint)
        )
    ):
        state_dict = checkpoint
    else:
        raise ValueError(f"Cannot find model weights in checkpoint: {path}")

    # Load with strict=False to allow partial loading
    result = model.load_state_dict(state_dict, strict=strict)

    if not strict:
        if result.missing_keys:
            logger.warning(
                f"Transfer learning: {len(result.missing_keys)} layers not in checkpoint "
                f"(initialized fresh): {result.missing_keys[:5]}..."
            )
        if result.unexpected_keys:
            logger.warning(
                f"Transfer learning: {len(result.unexpected_keys)} layers in checkpoint "
                f"but not in model (skipped): {result.unexpected_keys[:5]}..."
            )

    logger.info(
        f"Loaded weights from {path} (strict={strict}, "
        f"loaded={len(state_dict) - len(result.unexpected_keys)} layers)"
    )

    return {
        'missing_keys': list(result.missing_keys),
        'unexpected_keys': list(result.unexpected_keys),
    }


__all__ = [
    "AsyncCheckpointer",
    "GracefulShutdownHandler",
    "load_checkpoint",
    "load_weights_only",
    "save_checkpoint",
]
