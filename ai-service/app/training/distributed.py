"""Distributed Training Orchestration for RingRift AI.

.. deprecated:: 2025-12
    Use ``distributed_unified.py`` for new code. This module is deprecated
    except for helper functions which remain canonical.

    Migration::

        # DistributedTrainer → UnifiedDistributedTrainer
        # Old:
        from app.training.distributed import DistributedTrainer, DistributedConfig
        # New:
        from app.training.distributed_unified import (
            UnifiedDistributedTrainer,
            UnifiedDistributedConfig,
        )

    Keep using this module for helper functions:
    - setup_distributed(), cleanup_distributed()
    - is_main_process(), get_rank(), get_world_size()
    - get_distributed_sampler(), wrap_model_ddp()
    - seed_everything(), scale_learning_rate()
    - DistributedMetrics

Coordinates training across multiple GPUs and nodes using PyTorch
Distributed Data Parallel (DDP) with gradient synchronization.

Features:
1. Multi-GPU training on a single node
2. Multi-node training with TCP/NCCL backend
3. Gradient averaging and synchronization
4. Fault tolerance with checkpoint recovery
5. Elastic scaling support

Helper Functions (use these regardless of trainer choice):
    - setup_distributed(): Initialize process group
    - cleanup_distributed(): Destroy process group
    - is_main_process(): Check if rank 0
    - get_rank(), get_world_size(), get_local_rank()
    - get_distributed_sampler(): Create DistributedSampler
    - wrap_model_ddp(): Wrap model with DDP
    - seed_everything(): Seed all RNGs
    - scale_learning_rate(): Scale LR for distributed
    - DistributedMetrics: Cross-process metric aggregation

Usage:
    from app.training.distributed import DistributedTrainer, DistributedConfig

    config = DistributedConfig(
        world_size=4,
        backend="nccl",
    )

    trainer = DistributedTrainer(model, config)
    trainer.setup()

    for batch in dataloader:
        loss = trainer.train_step(batch)
"""

from __future__ import annotations

import logging
import math
import os
import re
import socket
import tempfile
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Phase 21.2 (December 2025): Runtime deprecation warning
# The DistributedTrainer class is deprecated in favor of UnifiedDistributedTrainer.
# Helper functions (setup_distributed, is_main_process, etc.) remain canonical.
warnings.warn(
    "app.training.distributed is deprecated for DistributedTrainer. "
    "Use 'from app.training.distributed_unified import UnifiedDistributedTrainer' instead. "
    "Helper functions (setup_distributed, is_main_process, get_rank, etc.) remain available here. "
    "Removal scheduled for Q2 2026.",
    DeprecationWarning,
    stacklevel=2,
)

# Try to import torch distributed
try:
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DistributedSampler
    HAS_TORCH_DISTRIBUTED = True
except ImportError:
    HAS_TORCH_DISTRIBUTED = False
    torch = None
    dist = None
    DDP = None

from app.utils.torch_utils import safe_load_checkpoint

_CHECKPOINT_STEP_RE = re.compile(r"^checkpoint_(\d+)\.pt$")


def _parse_env_int(name: str, default: int) -> int:
    """Parse an integer environment variable, treating empty/whitespace values as unset."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


@dataclass
class DistributedConfig:
    """Configuration for distributed training."""
    world_size: int = 1
    rank: int = 0
    local_rank: int = 0
    backend: str = "nccl"
    master_addr: str = "localhost"
    master_port: int = 29500
    init_method: str | None = None
    gradient_sync_every: int = 1
    use_sync_batchnorm: bool = True
    checkpoint_dir: str = "data/distributed_checkpoints"
    checkpoint_interval: int = 1000
    auto_resume: bool = True
    find_unused_parameters: bool = False
    broadcast_buffers: bool = True
    bucket_cap_mb: int = 25

    def __post_init__(self) -> None:
        if isinstance(self.world_size, bool) or self.world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {self.world_size!r}")
        if isinstance(self.rank, bool) or not 0 <= self.rank < self.world_size:
            raise ValueError(
                f"rank must satisfy 0 <= rank < world_size ({self.world_size}), got {self.rank!r}"
            )
        if isinstance(self.local_rank, bool) or self.local_rank < 0:
            raise ValueError(f"local_rank must be >= 0, got {self.local_rank!r}")
        if isinstance(self.master_port, bool) or not 1 <= self.master_port <= 65535:
            raise ValueError(
                f"master_port must be in [1, 65535], got {self.master_port!r}"
            )
        if isinstance(self.gradient_sync_every, bool) or self.gradient_sync_every < 1:
            raise ValueError(
                f"gradient_sync_every must be >= 1, got {self.gradient_sync_every!r}"
            )
        if isinstance(self.checkpoint_interval, bool) or self.checkpoint_interval < 0:
            raise ValueError(
                f"checkpoint_interval must be >= 0, got {self.checkpoint_interval!r}"
            )
        if isinstance(self.bucket_cap_mb, bool) or self.bucket_cap_mb <= 0:
            raise ValueError(f"bucket_cap_mb must be > 0, got {self.bucket_cap_mb!r}")


@dataclass
class NodeInfo:
    """Information about a node in the cluster."""
    node_id: str
    hostname: str
    rank: int
    local_rank: int
    device: str
    status: str = "active"
    last_heartbeat: float = 0.0


class DistributedTrainer:
    """Orchestrates distributed training across multiple GPUs/nodes.

    .. deprecated:: 2025-12
        Use :class:`app.training.distributed_unified.UnifiedDistributedTrainer`
        for new code. This class remains for backward compatibility.
    """

    def __init__(
        self,
        model: nn.Module,
        config: DistributedConfig,
        optimizer: torch.optim.Optimizer | None = None,
    ):
        import warnings
        warnings.warn(
            "DistributedTrainer is deprecated. "
            "Use app.training.distributed_unified.UnifiedDistributedTrainer for new code.",
            DeprecationWarning,
            stacklevel=2,
        )
        if not HAS_TORCH_DISTRIBUTED:
            raise ImportError("PyTorch distributed not available")

        self.model = model
        self.config = config
        self.optimizer = optimizer
        self.ddp_model: DDP | None = None
        self.is_initialized = False
        self.step_count = 0
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.nodes: dict[int, NodeInfo] = {}

    def setup(self) -> bool:
        """Initialize distributed training environment."""
        config = self.config
        os.environ["MASTER_ADDR"] = config.master_addr
        os.environ["MASTER_PORT"] = str(config.master_port)
        initialized_here = False

        try:
            if not dist.is_initialized():
                if config.init_method:
                    dist.init_process_group(
                        backend=config.backend,
                        init_method=config.init_method,
                        world_size=config.world_size,
                        rank=config.rank,
                    )
                else:
                    dist.init_process_group(
                        backend=config.backend,
                        world_size=config.world_size,
                        rank=config.rank,
                    )
                initialized_here = True

            device = self._get_device()
            if device.type == "cuda":
                torch.cuda.set_device(config.local_rank)

            self.model = self.model.to(device)

            if config.use_sync_batchnorm and config.world_size > 1:
                self.model = nn.SyncBatchNorm.convert_sync_batchnorm(self.model)

            is_cuda = device.type == "cuda"
            self.ddp_model = DDP(
                self.model,
                device_ids=[config.local_rank] if is_cuda else None,
                output_device=config.local_rank if is_cuda else None,
                find_unused_parameters=config.find_unused_parameters,
                broadcast_buffers=config.broadcast_buffers,
                bucket_cap_mb=config.bucket_cap_mb,
            )

            self.is_initialized = True
            self._register_node(device)

            if config.auto_resume:
                self._try_resume()

            logger.info(f"[Distributed] Initialized rank {config.rank}/{config.world_size}")
            return True

        except (RuntimeError, OSError, ValueError, TypeError, AttributeError) as e:
            if initialized_here and dist.is_initialized():
                try:
                    dist.destroy_process_group()
                except (RuntimeError, OSError) as cleanup_err:
                    logger.debug(f"[Distributed] Failed to destroy process group after error: {cleanup_err}")
            self.is_initialized = False
            logger.error(f"[Distributed] Setup failed: {e}")
            return False

    def _register_node(self, device: torch.device | None = None):
        config = self.config
        resolved_device = device if device is not None else self._get_device()
        self.nodes[config.rank] = NodeInfo(
            node_id=f"node_{config.rank}",
            hostname=socket.gethostname(),
            rank=config.rank,
            local_rank=config.local_rank,
            device=str(resolved_device),
            status="active",
            last_heartbeat=time.time(),
        )

    def cleanup(self):
        if self.is_initialized:
            if dist.is_initialized():
                dist.destroy_process_group()
            self.is_initialized = False

    def train_step(self, batch: tuple[torch.Tensor, ...], loss_fn: Callable) -> float:
        if not self.is_initialized or self.ddp_model is None:
            raise RuntimeError("Distributed trainer not initialized")

        self.ddp_model.train()
        inputs = batch[0]
        targets = batch[1] if len(batch) > 1 else None

        sync_every = self.config.gradient_sync_every
        if self.optimizer and self.step_count % sync_every == 0:
            self.optimizer.zero_grad()

        outputs = self.ddp_model(inputs)
        loss = loss_fn(outputs, targets) if targets is not None else loss_fn(outputs)

        scaled_loss = loss / sync_every if sync_every > 1 else loss
        scaled_loss.backward()

        self.step_count += 1

        if self.optimizer and self.step_count % sync_every == 0:
            self.optimizer.step()

        if (
            self.config.checkpoint_interval > 0
            and self.step_count % self.config.checkpoint_interval == 0
        ):
            self.save_checkpoint()

        return float(loss.item())

    def save_checkpoint(self, path: Path | None = None):
        if self.config.rank != 0:
            return
        path = Path(path) if path is not None else (self.checkpoint_dir / f"checkpoint_{self.step_count}.pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "step_count": self.step_count,
            "model_state_dict": self.model.state_dict(),
        }
        if self.optimizer:
            checkpoint["optimizer_state_dict"] = self.optimizer.state_dict()

        fd, tmp_name = tempfile.mkstemp(
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        logger.info(f"[Distributed] Checkpoint saved to {path}")

    def _try_resume(self):
        candidates: list[tuple[int, Path]] = []
        for ckpt_path in self.checkpoint_dir.glob("checkpoint_*.pt"):
            match = _CHECKPOINT_STEP_RE.match(ckpt_path.name)
            if match is not None:
                candidates.append((int(match.group(1)), ckpt_path))
        if not candidates:
            return
        candidates.sort(key=lambda item: item[0])
        latest = candidates[-1][1]
        try:
            checkpoint = safe_load_checkpoint(latest, map_location=self._get_device(), warn_on_unsafe=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.step_count = checkpoint["step_count"]
            if self.optimizer and "optimizer_state_dict" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            logger.info(f"[Distributed] Resumed from {latest}")
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as e:
            logger.warning(f"[Distributed] Failed to resume: {e}")

    def _get_device(self) -> torch.device:
        if torch.cuda.is_available() and self.config.backend == "nccl":
            return torch.device(f"cuda:{self.config.local_rank}")
        return torch.device("cpu")

    @property
    def is_main_process(self) -> bool:
        return self.config.rank == 0

    def barrier(self):
        if self.is_initialized:
            dist.barrier()


def create_distributed_trainer(
    model: nn.Module,
    world_size: int = 1,
    rank: int = 0,
    backend: str = "nccl",
) -> DistributedTrainer:
    """Factory function to create a distributed trainer."""
    config = DistributedConfig(
        world_size=world_size,
        rank=rank,
        local_rank=rank,
        backend=backend,
    )
    return DistributedTrainer(model, config)


# =============================================================================
# Helper Functions for train.py Compatibility
# =============================================================================

def setup_distributed(
    local_rank: int = -1,
    rank: int | None = None,
    world_size: int | None = None,
    backend: str | None = None,
) -> None:
    """Initialize distributed training process group.

    Args:
        local_rank: Local rank from torchrun/launcher (-1 for auto-detect)
        rank: Global rank (auto-detect from env if not provided)
        world_size: Total processes (auto-detect from env if not provided)
        backend: Communication backend ('nccl', 'gloo', auto-detect if not provided)
    """
    if not HAS_TORCH_DISTRIBUTED:
        return

    if dist.is_initialized():
        return

    # Auto-detect from environment
    if local_rank == -1:
        local_rank = _parse_env_int("LOCAL_RANK", 0)

    if rank is None:
        rank = _parse_env_int("RANK", 0)
    if world_size is None:
        world_size = _parse_env_int("WORLD_SIZE", 1)

    if isinstance(world_size, bool) or world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size!r}")
    if isinstance(rank, bool) or not 0 <= rank < world_size:
        raise ValueError(
            f"rank must satisfy 0 <= rank < world_size ({world_size}), got {rank!r}"
        )
    if isinstance(local_rank, bool) or local_rank < 0:
        raise ValueError(f"local_rank must be >= 0, got {local_rank!r}")

    if world_size == 1:
        logger.info("Single process, skipping distributed setup")
        return

    # Set device
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    # Determine backend
    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"

    # Initialize process group
    dist.init_process_group(
        backend=backend,
        init_method="env://",
        world_size=world_size,
        rank=rank,
    )

    logger.info(f"Initialized distributed: rank={rank}, world_size={world_size}, backend={backend}")


def cleanup_distributed() -> None:
    """Cleanup distributed training resources."""
    if HAS_TORCH_DISTRIBUTED and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    """Check if this is the main process (rank 0)."""
    if not HAS_TORCH_DISTRIBUTED or not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def get_rank() -> int:
    """Get current process rank."""
    if not HAS_TORCH_DISTRIBUTED or not dist.is_initialized():
        return 0
    return dist.get_rank()


def get_world_size() -> int:
    """Get total number of processes."""
    if not HAS_TORCH_DISTRIBUTED or not dist.is_initialized():
        return 1
    return dist.get_world_size()


def is_distributed() -> bool:
    """Check if distributed training is available and initialized."""
    if not HAS_TORCH_DISTRIBUTED:
        return False
    return dist.is_available() and dist.is_initialized()


def get_local_rank() -> int:
    """Get local rank from environment variable."""
    return _parse_env_int("LOCAL_RANK", 0)


def synchronize() -> None:
    """Synchronize all processes with a barrier."""
    if is_distributed():
        dist.barrier()


def reduce_tensor(tensor: torch.Tensor, op: str = "sum") -> torch.Tensor:
    """Reduce tensor across all processes.

    Args:
        tensor: Tensor to reduce
        op: Reduce operation ('sum', 'mean', 'max', 'min')

    Returns:
        Reduced tensor
    """
    valid_ops = ("sum", "mean", "max", "min")
    if op not in valid_ops:
        raise ValueError(f"Unknown reduce op: {op!r}. Expected one of {valid_ops}")

    if not is_distributed():
        return tensor

    ops = {
        "sum": dist.ReduceOp.SUM,
        "mean": dist.ReduceOp.SUM,  # Will divide by world_size
        "max": dist.ReduceOp.MAX,
        "min": dist.ReduceOp.MIN,
    }
    reduce_op = ops[op]

    dist.all_reduce(tensor, op=reduce_op)

    if op == "mean":
        world_size = max(get_world_size(), 1)
        if tensor.is_floating_point():
            tensor.div_(world_size)
        else:
            tensor = tensor.float().div_(world_size)

    return tensor


def all_gather_object(obj: Any) -> list:
    """Gather objects from all processes.

    Args:
        obj: Object to gather

    Returns:
        List of objects from all processes
    """
    if not is_distributed():
        return [obj]

    output = [None] * get_world_size()
    dist.all_gather_object(output, obj)
    return output


def broadcast_object(obj: Any, src: int = 0) -> Any:
    """Broadcast object from source rank to all processes.

    Args:
        obj: Object to broadcast (only used on src rank)
        src: Source rank

    Returns:
        Broadcasted object
    """
    if not is_distributed():
        return obj

    object_list = [obj]
    dist.broadcast_object_list(object_list, src=src)
    return object_list[0]


def get_device_for_rank() -> torch.device:
    """Get the device for the current rank.

    Returns:
        torch.device for this rank
    """
    if torch.cuda.is_available():
        return torch.device(f"cuda:{get_local_rank()}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_distributed_sampler(
    dataset: Any,
    shuffle: bool = True,
    seed: int = 0,
    drop_last: bool = False,
) -> DistributedSampler | None:
    """Create a DistributedSampler for the dataset.

    Args:
        dataset: Dataset to sample from
        shuffle: Whether to shuffle
        seed: Random seed
        drop_last: Drop last incomplete batch

    Returns:
        DistributedSampler or None if not distributed
    """
    if not HAS_TORCH_DISTRIBUTED or not dist.is_initialized():
        return None

    return DistributedSampler(
        dataset,
        num_replicas=get_world_size(),
        rank=get_rank(),
        shuffle=shuffle,
        seed=seed,
        drop_last=drop_last,
    )


def wrap_model_ddp(
    model: nn.Module,
    device: Any,
    find_unused_parameters: bool = False,
    broadcast_buffers: bool = True,
) -> nn.Module:
    """Wrap model with DistributedDataParallel.

    Args:
        model: Model to wrap
        device: Device to use
        find_unused_parameters: Enable for models with unused parameters
        broadcast_buffers: Broadcast buffers from rank 0

    Returns:
        DDP-wrapped model or original if not distributed
    """
    if not HAS_TORCH_DISTRIBUTED or not dist.is_initialized():
        return model

    resolved_device = torch.device(device)

    # Move to device first
    model = model.to(resolved_device)

    if resolved_device.type == "cuda":
        device_idx = (
            resolved_device.index
            if resolved_device.index is not None
            else torch.cuda.current_device()
        )
        device_ids: list[int] | None = [device_idx]
        output_device: int | None = device_idx
    else:
        device_ids = None
        output_device = None

    # Wrap with DDP
    ddp_model = DDP(
        model,
        device_ids=device_ids,
        output_device=output_device,
        find_unused_parameters=find_unused_parameters,
        broadcast_buffers=broadcast_buffers,
    )

    return ddp_model


def seed_everything(seed: int = 42, rank_offset: bool = False) -> None:
    """Seed all random number generators for reproducibility.

    Args:
        seed: Base random seed
        rank_offset: If True, add rank to seed for different random states per process
    """
    import random

    import numpy as np

    if rank_offset and HAS_TORCH_DISTRIBUTED and dist.is_initialized():
        seed = seed + get_rank()

    random.seed(seed)
    np.random.seed(seed)

    if HAS_TORCH_DISTRIBUTED:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def scale_learning_rate(
    base_lr: float,
    world_size: int | None = None,
    scale_type: str = "linear",
) -> float:
    """Scale learning rate for distributed training.

    Args:
        base_lr: Base learning rate
        world_size: Number of processes (defaults to get_world_size())
        scale_type: "linear", "sqrt", or "none"

    Returns:
        Scaled learning rate
    """
    if isinstance(base_lr, bool) or not math.isfinite(base_lr) or base_lr < 0.0:
        raise ValueError(f"base_lr must be a finite float >= 0.0, got {base_lr!r}")

    if scale_type not in ("linear", "sqrt", "none"):
        raise ValueError(f"Unknown scale_type: {scale_type}. Use 'linear', 'sqrt', or 'none'")

    if world_size is None:
        world_size = get_world_size()

    if isinstance(world_size, bool) or world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size!r}")

    if scale_type == "none" or world_size == 1:
        return float(base_lr)

    if scale_type == "sqrt":
        return float(base_lr) * (world_size ** 0.5)
    return float(base_lr) * world_size


class DistributedMetrics:
    """Track and aggregate metrics across distributed processes."""

    def __init__(self):
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    @property
    def _metrics(self) -> dict[str, float]:
        """Alias for backward compatibility."""
        return self._sums

    def reset(self):
        """Reset all metrics."""
        self._sums.clear()
        self._counts.clear()

    def update(self, name: str, value: float, count: int = 1):
        """Update a metric with a new value."""
        if isinstance(count, bool) or count < 0:
            raise ValueError(f"count must be >= 0, got {count!r}")
        if count == 0:
            return
        if isinstance(value, bool) or not math.isfinite(value):
            logger.debug(f"[DistributedMetrics] Ignoring non-finite metric {name}={value!r}")
            return
        if name not in self._sums:
            self._sums[name] = 0.0
            self._counts[name] = 0
        self._sums[name] += float(value) * count
        self._counts[name] += count

    def add(self, name: str, value: float, count: int = 1):
        """Add a metric value. Alias for update()."""
        self.update(name, value, count)

    def reduce_all(self) -> dict[str, float]:
        """Reduce metrics across all processes and return averages."""
        if not is_distributed():
            return {k: v / max(self._counts[k], 1) for k, v in self._sums.items()}

        device = "cuda" if torch.cuda.is_available() else "cpu"
        result: dict[str, float] = {}
        for name in sorted(self._sums.keys()):
            value = self._sums[name]
            count = self._counts[name]

            # Create tensors for reduction
            value_tensor = torch.tensor([value], dtype=torch.float64, device=device)
            count_tensor = torch.tensor([count], dtype=torch.float64, device=device)

            # All-reduce sum via canonical helper
            value_tensor = reduce_tensor(value_tensor, op="sum")
            count_tensor = reduce_tensor(count_tensor, op="sum")

            # Compute average
            result[name] = value_tensor.item() / max(count_tensor.item(), 1.0)

        return result

    def reduce_and_reset(self) -> dict[str, float]:
        """Reduce metrics and reset accumulators."""
        result = self.reduce_all()
        self.reset()
        return result

    def get(self, name: str, default: float = 0.0) -> float:
        """Get a metric value (local, not reduced)."""
        if name not in self._sums:
            return default
        return self._sums[name] / max(self._counts[name], 1)
