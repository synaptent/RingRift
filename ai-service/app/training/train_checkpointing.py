"""
Training checkpoint utilities.

Extracted from train.py (December 2025) to reduce module size.
Provides high-level checkpoint management for training loops.

.. note:: December 2025
    For new code, prefer :mod:`app.training.checkpoint_unified` which provides
    the canonical ``UnifiedCheckpointManager`` with advanced features including:
    - Comprehensive metadata tracking
    - SHA256 hash verification
    - Multiple checkpoint types
    - Adaptive checkpoint frequency
    - Event emission for observability

    This module remains available for backward compatibility with existing
    training code.

Usage (new code):
    from app.training.checkpoint_unified import UnifiedCheckpointManager
    manager = UnifiedCheckpointManager(checkpoint_dir="checkpoints/")
    manager.save_checkpoint(model=model, optimizer=optimizer, epoch=epoch, ...)

Usage (legacy - this module):
    from app.training.train_checkpointing import save_checkpoint
    save_checkpoint("epoch_1.pt", model, optimizer, epoch=1)
"""

from __future__ import annotations

import copy
import logging
import os
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from app.ai.feature_versions import refuse_weights_of_other_version
from app.utils.file_utils import atomic_write

# December 2025: Runtime deprecation warning
warnings.warn(
    "train_checkpointing is deprecated and scheduled for removal in Q2 2026. "
    "Use checkpoint_unified.UnifiedCheckpointManager instead. "
    "See app.training.checkpoint_unified for the new API.",
    DeprecationWarning,
    stacklevel=2,
)

logger = logging.getLogger(__name__)


@dataclass
class CheckpointState:
    """State loaded from or saved to a checkpoint."""

    epoch: int
    model_state_dict: dict[str, Any]
    optimizer_state_dict: dict[str, Any] | None = None
    scheduler_state_dict: dict[str, Any] | None = None
    best_val_loss: float | None = None
    best_policy_acc: float | None = None
    training_config: dict[str, Any] | None = None
    ema_state_dict: dict[str, Any] | None = None


def _write_checkpoint(path: Path, state: dict[str, Any]) -> None:
    # A failed serialization must leave the last usable checkpoint in place.
    with atomic_write(path, mode="wb") as output:
        torch.save(state, output)


class AsyncCheckpointer:
    """Non-blocking checkpoint saver using background threads.

    Capture values at submission. Writes to the same path through this
    instance finish in order, even when other paths are written in parallel.
    """

    def __init__(self, max_pending: int = 2):
        """Initialize async checkpointer.

        Args:
            max_pending: Maximum number of pending saves before blocking
        """
        if max_pending < 1:
            raise ValueError("max_pending must be at least 1")
        self.max_pending = max_pending
        self._pending: dict[threading.Thread, Path] = {}
        self._lock = threading.Lock()

    def save_async(
        self,
        state_dict: dict[str, Any],
        path: str,
        callback: Callable[[], None] | None = None,
    ) -> None:
        """Save checkpoint asynchronously.

        Args:
            state_dict: Checkpoint state to save
            path: Path to save checkpoint
            callback: Optional callback after save completes
        """
        target = Path(path)
        target = target.parent.resolve() / target.name

        def _save() -> None:
            try:
                if previous is not None:
                    previous.join()
                _write_checkpoint(target, snapshot)
                if callback:
                    callback()
            except Exception:
                logger.exception("Async checkpoint save failed for %s", target)

        while True:
            with self._lock:
                self._pending = {t: p for t, p in self._pending.items() if t.is_alive()}
                if len(self._pending) < self.max_pending:
                    previous = next((t for t in reversed(self._pending) if self._pending[t] == target), None)
                    # Module.state_dict() still shares tensor storage with the model.
                    snapshot = copy.deepcopy(state_dict)
                    thread = threading.Thread(target=_save, daemon=True)
                    thread.start()
                    self._pending[thread] = target
                    return
                oldest = next(iter(self._pending))
            oldest.join()

    def wait_all(self) -> None:
        """Wait for saves already submitted, without losing concurrent additions."""
        with self._lock:
            pending = list(self._pending)
        for thread in pending:
            thread.join()
        with self._lock:
            for thread in pending:
                self._pending.pop(thread, None)


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    epoch: int = 0,
    best_val_loss: float | None = None,
    best_policy_acc: float | None = None,
    training_config: dict[str, Any] | None = None,
    ema_model: nn.Module | None = None,
    async_checkpointer: AsyncCheckpointer | None = None,
) -> None:
    """Save a training checkpoint.

    Args:
        path: Path to save checkpoint
        model: Model to checkpoint
        optimizer: Optimizer state (optional)
        scheduler: LR scheduler state (optional)
        epoch: Current epoch number
        best_val_loss: Best validation loss seen
        best_policy_acc: Best policy accuracy seen
        training_config: Training configuration dict
        ema_model: EMA model if using exponential moving average
        async_checkpointer: If provided, save asynchronously
    """
    # Handle DDP wrapped models
    model_to_save = model.module if hasattr(model, "module") else model

    state_dict = {
        "epoch": epoch,
        "model_state_dict": model_to_save.state_dict(),
    }

    if optimizer is not None:
        state_dict["optimizer_state_dict"] = optimizer.state_dict()

    if scheduler is not None:
        state_dict["scheduler_state_dict"] = scheduler.state_dict()

    if best_val_loss is not None:
        state_dict["best_val_loss"] = best_val_loss

    if best_policy_acc is not None:
        state_dict["best_policy_acc"] = best_policy_acc

    if training_config is not None:
        state_dict["training_config"] = training_config

    if ema_model is not None:
        ema_to_save = ema_model.module if hasattr(ema_model, "module") else ema_model
        state_dict["ema_state_dict"] = ema_to_save.state_dict()

    if async_checkpointer is not None:
        async_checkpointer.save_async(state_dict, path)
    else:
        # The synchronous API historically followed symlinks.
        _write_checkpoint(Path(path).resolve(), state_dict)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> CheckpointState:
    """Load a training checkpoint.

    Args:
        path: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optimizer to restore state (optional)
        scheduler: LR scheduler to restore state (optional)
        device: Device to load checkpoint to
        strict: If True, require exact key match for model

    Returns:
        CheckpointState with loaded values
    """
    from app.utils.torch_utils import safe_load_checkpoint

    checkpoint = safe_load_checkpoint(path, map_location=device)

    # Load model state
    model_state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", {}))

    # Remove 'module.' prefix if present
    cleaned_state = {}
    for k, v in model_state.items():
        if k.startswith("module."):
            cleaned_state[k[7:]] = v
        else:
            cleaned_state[k] = v

    model_to_load = model.module if hasattr(model, "module") else model
    refuse_weights_of_other_version(model_to_load, cleaned_state)
    model_to_load.load_state_dict(cleaned_state, strict=strict)

    # Load optimizer state
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Load scheduler state
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return CheckpointState(
        epoch=checkpoint.get("epoch", 0),
        model_state_dict=cleaned_state,
        optimizer_state_dict=checkpoint.get("optimizer_state_dict"),
        scheduler_state_dict=checkpoint.get("scheduler_state_dict"),
        best_val_loss=checkpoint.get("best_val_loss"),
        best_policy_acc=checkpoint.get("best_policy_acc"),
        training_config=checkpoint.get("training_config"),
        ema_state_dict=checkpoint.get("ema_state_dict"),
    )


def _epoch_paths(checkpoint_dir: str, prefix: str) -> list[str]:
    """Newest first. Match exactly one .pt suffix and a decimal epoch."""
    if not os.path.isdir(checkpoint_dir):
        return []
    checkpoints = []
    with os.scandir(checkpoint_dir) as entries:
        for entry in entries:
            name = entry.name
            if not name.startswith(prefix) or not name.endswith(".pt"):
                continue
            number = name[len(prefix) : -len(".pt")]
            if number.isdecimal() and entry.is_file():
                checkpoints.append((int(number), entry.path))
    checkpoints.sort(key=lambda item: item[0], reverse=True)
    return [path for _, path in checkpoints]


def get_latest_checkpoint(checkpoint_dir: str, prefix: str = "epoch_") -> str | None:
    """Find the latest checkpoint in a directory.

    Args:
        checkpoint_dir: Directory containing checkpoints
        prefix: Checkpoint filename prefix

    Returns:
        Path to latest checkpoint, or None if not found
    """
    paths = _epoch_paths(checkpoint_dir, prefix)
    return paths[0] if paths else None


def cleanup_old_checkpoints(
    checkpoint_dir: str,
    keep_last: int = 5,
    keep_best: bool = True,
    prefix: str = "epoch_",
) -> int:
    """Remove old checkpoints, keeping only the most recent.

    Args:
        checkpoint_dir: Directory containing checkpoints
        keep_last: Number of recent checkpoints to keep
        keep_best: If True, also keep 'best_model.pt'
        prefix: Checkpoint filename prefix

    Returns:
        Number of checkpoints removed
    """
    if keep_last < 0:
        raise ValueError("keep_last cannot be negative")

    # Neither count a link as a separate save nor leave it dangling.
    files = []
    protected = set()
    if keep_best:
        protected.add(os.path.realpath(os.path.join(checkpoint_dir, "best_model.pt")))
    for path in _epoch_paths(checkpoint_dir, prefix):
        if os.path.islink(path):
            protected.add(os.path.realpath(path))
        else:
            files.append(path)

    removed = 0
    for path in files[keep_last:]:
        if os.path.realpath(path) in protected:
            continue
        try:
            os.remove(path)
            removed += 1
            logger.debug(f"Removed old checkpoint: {path}")
        except OSError as e:
            logger.warning(f"Failed to remove checkpoint {path}: {e}")

    return removed


class EarlyStopper:
    """Early stopping helper for training loops."""

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "min",
    ):
        """Initialize early stopper.

        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as an improvement
            mode: 'min' for loss-like metrics, 'max' for accuracy-like
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value: float | None = None
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        """Check if training should stop.

        Args:
            value: Current metric value

        Returns:
            True if training should stop
        """
        if self.best_value is None:
            self.best_value = value
            return False

        if self.mode == "min":
            improved = value < self.best_value - self.min_delta
        else:
            improved = value > self.best_value + self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop

    def reset(self) -> None:
        """Reset the early stopper state."""
        self.counter = 0
        self.best_value = None
        self.should_stop = False
