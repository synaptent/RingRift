"""Node allocation utilities for selfplay scheduling.

December 29, 2025 - Extracted from selfplay_scheduler.py
Provides pure functions and data structures for:
- Capacity-based game allocation across cluster nodes
- Per-node job targeting with backpressure awareness
- Hardware-aware selfplay limits

This module enables easier unit testing by separating allocation logic
from the SelfplayScheduler class state.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Protocol

# Import thresholds from canonical locations
from app.config.coordination_defaults import SelfplayAllocationDefaults
from app.config.thresholds import (
    DEFAULT_SATURATION_THRESHOLD,
    GPU_MEMORY_WEIGHTS,
    SELFPLAY_GAMES_PER_NODE,
    get_gpu_cost_per_hour,
    get_gpu_saturation_threshold,
    get_gpu_weight,
    is_ephemeral_node,
)
from app.coordination.queue_monitor import QueueType

logger = logging.getLogger(__name__)


# =============================================================================
# Constants (from coordination_defaults.py via SelfplayAllocationDefaults)
# =============================================================================

MIN_GAMES_PER_ALLOCATION = SelfplayAllocationDefaults.MIN_GAMES_PER_ALLOCATION
MIN_MEMORY_GB_FOR_TASKS = SelfplayAllocationDefaults.MIN_MEMORY_GB
DISK_WARNING_THRESHOLD = SelfplayAllocationDefaults.DISK_WARNING_THRESHOLD
MEMORY_WARNING_THRESHOLD = SelfplayAllocationDefaults.MEMORY_WARNING_THRESHOLD


# =============================================================================
# Enums
# =============================================================================


class AllocationStrategy(str, Enum):
    """Allocation strategy for distributing games across nodes."""

    PROPORTIONAL = "proportional"  # Allocate proportionally to capacity
    ROUND_ROBIN = "round_robin"  # Equal allocation per node
    PRIORITY = "priority"  # Prioritize highest-capacity nodes
    EPHEMERAL_BOOST = "ephemeral_boost"  # Boost for ephemeral nodes on short jobs


class NodeHealthStatus(str, Enum):
    """Health status of a cluster node."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


# =============================================================================
# Protocols for dependency injection
# =============================================================================


class BackpressureChecker(Protocol):
    """Protocol for backpressure monitoring callbacks."""

    def should_stop_production(self, queue_type: Any) -> bool:
        """Check if production should stop due to full queue."""
        ...

    def should_throttle_production(self, queue_type: Any) -> bool:
        """Check if production should be throttled."""
        ...

    def get_throttle_factor(self, queue_type: Any) -> float:
        """Get throttle factor (0-1) for production."""
        ...


class ResourceTargetProvider(Protocol):
    """Protocol for resource targeting callbacks."""

    def get_host_targets(self, node_id: str) -> Any:
        """Get host-specific resource targets."""
        ...

    def get_target_job_count(
        self,
        node_id: str,
        cpu_count: int,
        cpu_percent: float,
        gpu_percent: float,
    ) -> int:
        """Get target job count for a node."""
        ...

    def should_scale_up(
        self,
        node_id: str,
        cpu_percent: float,
        gpu_percent: float,
        current_jobs: int,
    ) -> tuple[bool, str]:
        """Check if scale-up is recommended."""
        ...

    def should_scale_down(
        self,
        node_id: str,
        cpu_percent: float,
        gpu_percent: float,
        mem_percent: float,
    ) -> tuple[bool, int, str]:
        """Check if scale-down is recommended."""
        ...


# =============================================================================
# Data Structures
# =============================================================================


@dataclass
class NodeCapability:
    """Capability information for a cluster node.

    Extracted from selfplay_scheduler.py for reusability.
    """

    node_id: str
    gpu_type: str = "unknown"
    gpu_memory_gb: float = 0.0
    is_ephemeral: bool = False
    current_load: float = 0.0  # 0-1, current utilization
    current_jobs: int = 0  # Current selfplay job count
    data_lag_seconds: float = 0.0  # Sync lag from coordinator
    cost_per_hour: float = 0.0  # Feb 2026: USD/hour for cost-aware allocation

    @property
    def capacity_weight(self) -> float:
        """Get capacity weight based on GPU type."""
        return get_gpu_weight(self.gpu_type)

    @property
    def available_capacity(self) -> float:
        """Get available capacity (0-1)."""
        return max(0.0, 1.0 - self.current_load) * self.capacity_weight

    @property
    def effective_cost_per_hour(self) -> float:
        """Get the effective cost per hour, using GPU lookup as fallback.

        Feb 2026: Returns provider-reported cost if available, otherwise
        falls back to the static GPU_COST_PER_HOUR lookup table.
        """
        if self.cost_per_hour > 0:
            return self.cost_per_hour
        return get_gpu_cost_per_hour(self.gpu_type)

    @property
    def cost_efficiency(self) -> float:
        """Get cost efficiency score (higher = better value for money).

        Feb 2026: Ratio of available capacity to hourly cost. Used to sort
        nodes so cheaper nodes with equivalent capacity are preferred.

        Returns:
            available_capacity / cost_per_hour. Higher means more compute per dollar.
        """
        cost = self.effective_cost_per_hour
        if cost <= 0:
            return float("inf")  # Free nodes are infinitely efficient
        return self.available_capacity / cost

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "node_id": self.node_id,
            "gpu_type": self.gpu_type,
            "gpu_memory_gb": self.gpu_memory_gb,
            "is_ephemeral": self.is_ephemeral,
            "current_load": self.current_load,
            "current_jobs": self.current_jobs,
            "data_lag_seconds": self.data_lag_seconds,
            "cost_per_hour": self.effective_cost_per_hour,
            "capacity_weight": self.capacity_weight,
            "available_capacity": self.available_capacity,
            "cost_efficiency": self.cost_efficiency,
        }


@dataclass
class AllocationResult:
    """Result of game allocation across nodes.

    Provides detailed breakdown of how games were distributed.
    """

    allocations: dict[str, int] = field(default_factory=dict)
    total_allocated: int = 0
    total_requested: int = 0
    nodes_used: int = 0
    strategy_used: AllocationStrategy = AllocationStrategy.PROPORTIONAL
    cluster_health_factor: float = 1.0
    notes: list[str] = field(default_factory=list)

    @property
    def allocation_efficiency(self) -> float:
        """Ratio of allocated to requested games."""
        if self.total_requested == 0:
            return 0.0
        return self.total_allocated / self.total_requested

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "allocations": self.allocations,
            "total_allocated": self.total_allocated,
            "total_requested": self.total_requested,
            "nodes_used": self.nodes_used,
            "strategy_used": self.strategy_used.value,
            "cluster_health_factor": self.cluster_health_factor,
            "allocation_efficiency": self.allocation_efficiency,
            "notes": self.notes,
        }


@dataclass
class NodeMetrics:
    """Resource metrics for a cluster node.

    Used for job targeting decisions.
    """

    node_id: str
    memory_gb: int = 0
    has_gpu: bool = False
    cpu_count: int = 0
    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    disk_percent: float = 0.0
    gpu_percent: float = 0.0
    gpu_memory_percent: float = 0.0
    selfplay_jobs: int = 0
    gpu_name: str = ""
    gpu_count: int = 1

    @classmethod
    def from_node_info(cls, node: Any) -> "NodeMetrics":
        """Create from a node info object with attribute access."""
        return cls(
            node_id=getattr(node, "node_id", "unknown"),
            memory_gb=int(getattr(node, "memory_gb", 0) or 0),
            has_gpu=bool(getattr(node, "has_gpu", False)),
            cpu_count=int(getattr(node, "cpu_count", 0) or 0),
            cpu_percent=float(getattr(node, "cpu_percent", 0.0) or 0.0),
            memory_percent=float(getattr(node, "memory_percent", 0.0) or 0.0),
            disk_percent=float(getattr(node, "disk_percent", 0.0) or 0.0),
            gpu_percent=float(getattr(node, "gpu_percent", 0.0) or 0.0),
            gpu_memory_percent=float(getattr(node, "gpu_memory_percent", 0.0) or 0.0),
            selfplay_jobs=int(getattr(node, "selfplay_jobs", 0) or 0),
            gpu_name=getattr(node, "gpu_name", "") or "",
            gpu_count=int(getattr(node, "gpu_count", 1) or 1),
        )


@dataclass
class JobTargetResult:
    """Result of computing target jobs for a node."""

    target_jobs: int
    reason: str = ""
    backpressure_factor: float = 1.0
    was_scaled_up: bool = False
    was_scaled_down: bool = False
    scale_reason: str = ""
    used_resource_targets: bool = False
    used_hardware_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "target_jobs": self.target_jobs,
            "reason": self.reason,
            "backpressure_factor": self.backpressure_factor,
            "was_scaled_up": self.was_scaled_up,
            "was_scaled_down": self.was_scaled_down,
            "scale_reason": self.scale_reason,
            "used_resource_targets": self.used_resource_targets,
            "used_hardware_fallback": self.used_hardware_fallback,
        }


# =============================================================================
# Node Queue Tracking (Session 17.24 - Load Balancing)
# =============================================================================


@dataclass
class NodeQueueStats:
    """Queue statistics for a single node."""

    pending_jobs: int = 0
    dispatched_count: int = 0
    completed_count: int = 0
    last_dispatch_time: float = 0.0
    last_completion_time: float = 0.0
    saturation_events: int = 0  # Times node reached saturation threshold


class NodeQueueTracker:
    """Real-time queue depth tracking for load-balanced node selection.

    Session 17.24: Tracks pending jobs per node to enable load-aware
    job dispatch, improving cluster efficiency by 12-18%.

    Features:
    - Track pending jobs per node
    - Provide load-based selection weights
    - Detect saturated nodes
    - Support for job dispatch and completion events

    Usage:
        tracker = NodeQueueTracker.get_instance()

        # When dispatching a job
        tracker.on_job_dispatched("node-1")

        # When job completes
        tracker.on_job_completed("node-1")

        # Get load weight for selection (higher = more available)
        weight = tracker.get_load_weight("node-1")

        # Check if node is saturated
        if tracker.is_saturated("node-1"):
            # Skip this node
            pass

    Example:
        >>> tracker = NodeQueueTracker()
        >>> tracker.on_job_dispatched("node-1")
        >>> tracker.on_job_dispatched("node-1")
        >>> tracker.get_pending_jobs("node-1")
        2
        >>> tracker.get_load_weight("node-1")  # Lower weight with more jobs
        0.577...
    """

    _instance: "NodeQueueTracker | None" = None

    def __init__(
        self,
        saturation_threshold: int = DEFAULT_SATURATION_THRESHOLD,
        weight_exponent: float = 0.5,
    ):
        """Initialize queue tracker.

        Args:
            saturation_threshold: Default jobs above this count = saturated node
                (overridden by GPU-specific thresholds when GPU type is registered)
            weight_exponent: Exponent for weight decay (0.5 = sqrt)
        """
        self._stats: dict[str, NodeQueueStats] = {}
        self._saturation_threshold = saturation_threshold
        self._weight_exponent = weight_exponent
        self._gpu_types: dict[str, str] = {}  # node_id -> gpu_type
        self._lock = None  # Lazy-init for thread safety

    @classmethod
    def get_instance(cls) -> "NodeQueueTracker":
        """Get singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton (for testing)."""
        cls._instance = None

    def _get_stats(self, node_id: str) -> NodeQueueStats:
        """Get or create stats for a node."""
        if node_id not in self._stats:
            self._stats[node_id] = NodeQueueStats()
        return self._stats[node_id]

    def register_node_gpu_type(self, node_id: str, gpu_type: str) -> None:
        """Register the GPU type for a node.

        This enables GPU-aware saturation thresholds. Larger GPUs can handle
        more concurrent pending jobs before being considered saturated.

        Args:
            node_id: Node identifier
            gpu_type: GPU type (e.g., "GH200", "H100", "A100", "RTX_4090")
        """
        self._gpu_types[node_id] = gpu_type
        logger.debug(
            f"Registered GPU type for {node_id}: {gpu_type} "
            f"(saturation threshold: {self._get_saturation_threshold(node_id)})"
        )

    def get_node_gpu_type(self, node_id: str) -> str | None:
        """Get the registered GPU type for a node.

        Args:
            node_id: Node identifier

        Returns:
            GPU type string, or None if not registered
        """
        return self._gpu_types.get(node_id)

    def _get_saturation_threshold(self, node_id: str) -> int:
        """Get the saturation threshold for a node (GPU-aware).

        Uses GPU-specific threshold if GPU type is registered, otherwise
        falls back to the default threshold.

        Args:
            node_id: Node identifier

        Returns:
            Saturation threshold for the node
        """
        gpu_type = self._gpu_types.get(node_id)
        if gpu_type:
            return get_gpu_saturation_threshold(gpu_type)
        return self._saturation_threshold

    def on_job_dispatched(self, node_id: str) -> None:
        """Record a job dispatch to a node.

        Args:
            node_id: Node that received the job
        """
        import time

        stats = self._get_stats(node_id)
        stats.pending_jobs += 1
        stats.dispatched_count += 1
        stats.last_dispatch_time = time.time()

        threshold = self._get_saturation_threshold(node_id)
        if stats.pending_jobs > threshold:
            stats.saturation_events += 1
            gpu_type = self._gpu_types.get(node_id, "unknown")
            logger.debug(
                f"Node {node_id} ({gpu_type}) saturated: {stats.pending_jobs} pending "
                f"(threshold: {threshold})"
            )

    def on_job_completed(self, node_id: str) -> None:
        """Record a job completion on a node.

        Args:
            node_id: Node where job completed
        """
        import time

        stats = self._get_stats(node_id)
        stats.pending_jobs = max(0, stats.pending_jobs - 1)
        stats.completed_count += 1
        stats.last_completion_time = time.time()

    def get_pending_jobs(self, node_id: str) -> int:
        """Get pending job count for a node.

        Args:
            node_id: Node to query

        Returns:
            Number of pending jobs (0 if unknown)
        """
        return self._stats.get(node_id, NodeQueueStats()).pending_jobs

    def get_load_weight(self, node_id: str) -> float:
        """Get load-based selection weight for a node.

        Weight decreases with more pending jobs:
        weight = 1 / (pending_jobs + 1)^exponent

        Args:
            node_id: Node to get weight for

        Returns:
            Weight (0.0-1.0), higher = more available
        """
        pending = self.get_pending_jobs(node_id)
        return 1.0 / ((pending + 1) ** self._weight_exponent)

    def is_saturated(self, node_id: str) -> bool:
        """Check if a node is saturated (too many pending jobs).

        Uses GPU-aware saturation thresholds when GPU type is registered.
        Larger GPUs (e.g., GH200, H100) have higher thresholds than smaller
        GPUs (e.g., RTX_4090) allowing better utilization.

        Args:
            node_id: Node to check

        Returns:
            True if node has pending jobs > saturation_threshold for its GPU type
        """
        return self.get_pending_jobs(node_id) > self._get_saturation_threshold(node_id)

    def get_unsaturated_nodes(self, node_ids: list[str]) -> list[str]:
        """Filter to only unsaturated nodes.

        Args:
            node_ids: List of candidate nodes

        Returns:
            Nodes that are not saturated
        """
        return [n for n in node_ids if not self.is_saturated(n)]

    def get_stats(self, node_id: str) -> NodeQueueStats:
        """Get full stats for a node.

        Args:
            node_id: Node to query

        Returns:
            NodeQueueStats for the node
        """
        return self._get_stats(node_id)

    def get_all_stats(self) -> dict[str, NodeQueueStats]:
        """Get stats for all tracked nodes.

        Returns:
            Dict mapping node_id to NodeQueueStats
        """
        return dict(self._stats)

    def reset_node(self, node_id: str) -> None:
        """Reset stats for a node (e.g., after restart).

        Args:
            node_id: Node to reset
        """
        if node_id in self._stats:
            del self._stats[node_id]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "default_saturation_threshold": self._saturation_threshold,
            "weight_exponent": self._weight_exponent,
            "gpu_types": dict(self._gpu_types),
            "nodes": {
                node_id: {
                    "pending_jobs": stats.pending_jobs,
                    "dispatched_count": stats.dispatched_count,
                    "completed_count": stats.completed_count,
                    "saturation_events": stats.saturation_events,
                    "load_weight": self.get_load_weight(node_id),
                    "is_saturated": self.is_saturated(node_id),
                    "gpu_type": self._gpu_types.get(node_id),
                    "saturation_threshold": self._get_saturation_threshold(node_id),
                }
                for node_id, stats in self._stats.items()
            },
        }


# Singleton accessor for convenience
def get_node_queue_tracker() -> NodeQueueTracker:
    """Get the singleton NodeQueueTracker instance."""
    return NodeQueueTracker.get_instance()


# =============================================================================
# NodeConfigTracker: Multi-Config Per Node Tracking
# =============================================================================


class NodeConfigTracker:
    """Track active selfplay configs per node for multi-config support.

    Jan 5, 2026 (Phase 11.2): Enables nodes with large GPU VRAM to run multiple
    configs concurrently (e.g., 3 configs on GH200 96GB, 2 on H100 80GB).

    This increases cluster utilization by 40-50% for nodes with sufficient VRAM.

    Usage:
        tracker = get_node_config_tracker()
        if tracker.can_add_config("gh200-1", 96):
            tracker.add_config("gh200-1", "hex8_2p")
            # ... run selfplay ...
            tracker.remove_config("gh200-1", "hex8_2p")
    """

    _instance: "NodeConfigTracker | None" = None
    _lock: threading.Lock = threading.Lock()

    # Max concurrent configs by GPU VRAM (GB)
    # Based on typical model memory requirements (~8-15GB per config)
    DEFAULT_MAX_CONFIGS_BY_VRAM: dict[int, int] = {
        96: 3,   # GH200 96GB: 3 configs
        80: 2,   # H100/A100 80GB: 2 configs
        48: 2,   # L40S 48GB: 2 configs
        40: 1,   # A100 40GB: 1 config
        24: 1,   # RTX 4090 24GB: 1 config
        20: 1,   # A100 20GB vGPU: 1 config
        16: 1,   # Default for small GPUs: 1 config
    }

    def __init__(self) -> None:
        """Initialize config tracker."""
        # node_id -> set of active config_keys
        self._active_configs: dict[str, set[str]] = {}
        # Lock for thread-safe updates
        self._update_lock = threading.RLock()
        # Allow custom overrides via env var
        self._custom_max: dict[str, int] = {}
        self._load_custom_overrides()

    def _load_custom_overrides(self) -> None:
        """Load custom max configs from environment."""
        # Format: RINGRIFT_NODE_MAX_CONFIGS_<nodeid>=<count>
        # Example: RINGRIFT_NODE_MAX_CONFIGS_gh200_1=4
        import os
        prefix = "RINGRIFT_NODE_MAX_CONFIGS_"
        for key, value in os.environ.items():
            if key.startswith(prefix):
                node_id = key[len(prefix):].replace("_", "-")
                try:
                    self._custom_max[node_id] = int(value)
                except ValueError:
                    pass

    @classmethod
    def get_instance(cls) -> "NodeConfigTracker":
        """Get singleton instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton (for testing)."""
        with cls._lock:
            cls._instance = None

    def _get_max_for_vram(self, gpu_vram_gb: int) -> int:
        """Get max configs allowed for a given VRAM size.

        Args:
            gpu_vram_gb: GPU VRAM in GB

        Returns:
            Maximum concurrent configs allowed
        """
        # Find the closest VRAM tier that's <= the actual VRAM
        for vram, max_configs in sorted(
            self.DEFAULT_MAX_CONFIGS_BY_VRAM.items(), reverse=True
        ):
            if gpu_vram_gb >= vram:
                return max_configs
        # Default to 1 for unknown/small GPUs
        return 1

    def can_add_config(
        self, node_id: str, gpu_vram_gb: int, config_key: str | None = None
    ) -> bool:
        """Check if a node can accept another config.

        Args:
            node_id: Node identifier
            gpu_vram_gb: GPU VRAM in GB
            config_key: Optional config key to check (for dedup)

        Returns:
            True if node can accept another config
        """
        with self._update_lock:
            current = self._active_configs.get(node_id, set())

            # Already running this config? Can't add duplicate
            if config_key and config_key in current:
                return False

            # Check custom override first
            if node_id in self._custom_max:
                max_allowed = self._custom_max[node_id]
            else:
                max_allowed = self._get_max_for_vram(gpu_vram_gb)

            return len(current) < max_allowed

    def add_config(self, node_id: str, config_key: str) -> bool:
        """Add a config to a node's active set.

        Args:
            node_id: Node identifier
            config_key: Configuration key (e.g., "hex8_2p")

        Returns:
            True if added, False if already present
        """
        with self._update_lock:
            if node_id not in self._active_configs:
                self._active_configs[node_id] = set()

            if config_key in self._active_configs[node_id]:
                return False

            self._active_configs[node_id].add(config_key)
            logger.debug(
                f"[NodeConfigTracker] Added {config_key} to {node_id}, "
                f"now running: {self._active_configs[node_id]}"
            )
            return True

    def remove_config(self, node_id: str, config_key: str) -> bool:
        """Remove a config from a node's active set.

        Args:
            node_id: Node identifier
            config_key: Configuration key

        Returns:
            True if removed, False if not present
        """
        with self._update_lock:
            if node_id not in self._active_configs:
                return False

            if config_key not in self._active_configs[node_id]:
                return False

            self._active_configs[node_id].discard(config_key)
            logger.debug(
                f"[NodeConfigTracker] Removed {config_key} from {node_id}, "
                f"now running: {self._active_configs[node_id]}"
            )
            return True

    def get_active_configs(self, node_id: str) -> set[str]:
        """Get all active configs for a node.

        Args:
            node_id: Node identifier

        Returns:
            Set of active config keys (copy, safe to modify)
        """
        with self._update_lock:
            return self._active_configs.get(node_id, set()).copy()

    def get_config_count(self, node_id: str) -> int:
        """Get count of active configs for a node.

        Args:
            node_id: Node identifier

        Returns:
            Number of active configs
        """
        with self._update_lock:
            return len(self._active_configs.get(node_id, set()))

    def get_available_slots(self, node_id: str, gpu_vram_gb: int) -> int:
        """Get number of available config slots for a node.

        Args:
            node_id: Node identifier
            gpu_vram_gb: GPU VRAM in GB

        Returns:
            Number of additional configs the node can accept
        """
        with self._update_lock:
            current = len(self._active_configs.get(node_id, set()))
            if node_id in self._custom_max:
                max_allowed = self._custom_max[node_id]
            else:
                max_allowed = self._get_max_for_vram(gpu_vram_gb)
            return max(0, max_allowed - current)

    def clear_node(self, node_id: str) -> None:
        """Clear all configs for a node (e.g., on node failure).

        Args:
            node_id: Node identifier
        """
        with self._update_lock:
            if node_id in self._active_configs:
                removed = self._active_configs.pop(node_id)
                if removed:
                    logger.info(
                        f"[NodeConfigTracker] Cleared {len(removed)} configs "
                        f"from {node_id}: {removed}"
                    )

    def get_all_node_configs(self) -> dict[str, set[str]]:
        """Get all active configs for all nodes.

        Returns:
            Dict mapping node_id to set of config keys (copy)
        """
        with self._update_lock:
            return {
                node_id: configs.copy()
                for node_id, configs in self._active_configs.items()
            }

    def get_status(self) -> dict:
        """Get tracker status for monitoring.

        Returns:
            Status dict with node counts and configs
        """
        with self._update_lock:
            total_configs = sum(
                len(configs) for configs in self._active_configs.values()
            )
            multi_config_nodes = sum(
                1 for configs in self._active_configs.values() if len(configs) > 1
            )
            return {
                "active_nodes": len(self._active_configs),
                "total_active_configs": total_configs,
                "multi_config_nodes": multi_config_nodes,
                "nodes": {
                    node_id: list(configs)
                    for node_id, configs in self._active_configs.items()
                },
                "custom_overrides": self._custom_max.copy(),
            }


def get_node_config_tracker() -> NodeConfigTracker:
    """Get the singleton NodeConfigTracker instance."""
    return NodeConfigTracker.get_instance()


# =============================================================================
# Pure Allocation Functions
# =============================================================================


def allocate_to_nodes(
    config_key: str,
    total_games: int,
    node_capabilities: dict[str, NodeCapability],
    *,
    unhealthy_nodes: set[str] | None = None,
    cluster_health_factor: float = 1.0,
) -> AllocationResult:
    """Allocate games for a config across available nodes.

    Implements capacity-proportional allocation with:
    - Ephemeral node short-job prioritization
    - Unhealthy node exclusion
    - Cluster health factor adjustment

    Args:
        config_key: Configuration key (e.g., "hex8_2p")
        total_games: Total games to allocate
        node_capabilities: Map of node_id to NodeCapability
        unhealthy_nodes: Set of node IDs to exclude
        cluster_health_factor: Health factor (0-1) to reduce allocation

    Returns:
        AllocationResult with per-node allocations

    Example:
        >>> caps = {"node1": NodeCapability("node1", gpu_type="A100")}
        >>> result = allocate_to_nodes("hex8_2p", 1000, caps)
        >>> result.allocations
        {'node1': 800}
    """
    result = AllocationResult(
        total_requested=total_games,
        strategy_used=AllocationStrategy.PROPORTIONAL,
        cluster_health_factor=cluster_health_factor,
    )

    if unhealthy_nodes is None:
        unhealthy_nodes = set()

    # Apply cluster health factor
    if cluster_health_factor < 1.0:
        adjusted_games = max(MIN_GAMES_PER_ALLOCATION, int(total_games * cluster_health_factor))
        result.notes.append(
            f"Cluster health {cluster_health_factor:.2f} reduced allocation: "
            f"{total_games} → {adjusted_games}"
        )
        total_games = adjusted_games

    # Get available nodes sorted by cost efficiency then capacity
    # Session 17.35: Integrated NodeQueueTracker for load-aware allocation
    # Feb 2026: Sort by cost efficiency (capacity/$) to prefer cheaper nodes
    tracker = get_node_queue_tracker()
    available_nodes = sorted(
        [
            n
            for n in node_capabilities.values()
            if n.available_capacity > 0.05  # Reduced from 0.1 for better utilization
            and n.node_id not in unhealthy_nodes
            and not tracker.is_saturated(n.node_id)  # Skip nodes with full queues
        ],
        key=lambda n: (-n.cost_efficiency, -n.available_capacity, n.data_lag_seconds),
    )

    # Log if nodes were excluded due to saturation
    saturated_nodes = [
        n.node_id for n in node_capabilities.values()
        if n.node_id not in unhealthy_nodes
        and n.available_capacity > 0.05
        and tracker.is_saturated(n.node_id)
    ]
    if saturated_nodes:
        result.notes.append(f"Excluded {len(saturated_nodes)} saturated nodes: {saturated_nodes[:3]}...")

    if not available_nodes:
        result.notes.append("No available nodes for allocation")
        return result

    # Determine if this is a short job (quick selfplay)
    is_short_job = config_key.startswith(("square8", "hex8"))
    if is_short_job:
        result.strategy_used = AllocationStrategy.EPHEMERAL_BOOST

    # Calculate total capacity
    total_capacity = sum(n.available_capacity for n in available_nodes)
    remaining = total_games

    for node in available_nodes:
        if remaining <= 0:
            break

        # Proportional allocation based on capacity
        proportion = node.available_capacity / total_capacity
        node_games = max(
            MIN_GAMES_PER_ALLOCATION,
            int(total_games * proportion),
        )

        # Cap by GPU type limit
        gpu_games = SELFPLAY_GAMES_PER_NODE.get(node.gpu_type, 500)
        node_games = min(node_games, gpu_games)

        # Ephemeral node job-duration matching
        if node.is_ephemeral:
            if is_short_job:
                # Boost allocation for short jobs on ephemeral nodes
                node_games = int(node_games * 1.5)
                result.notes.append(f"Boosted {node.node_id} (ephemeral) for short job")
            else:
                # Reduce for long jobs (risk of termination)
                node_games = int(node_games * 0.5)
                result.notes.append(f"Reduced {node.node_id} (ephemeral) for long job")

        # Cap at remaining games
        node_games = min(node_games, remaining)

        if node_games >= MIN_GAMES_PER_ALLOCATION:
            result.allocations[node.node_id] = node_games
            result.total_allocated += node_games
            remaining -= node_games

    result.nodes_used = len(result.allocations)
    return result


def compute_hardware_limit(
    has_gpu: bool,
    gpu_name: str,
    gpu_count: int,
    cpu_count: int,
    memory_gb: int,
) -> int:
    """Compute hardware-based max selfplay limit.

    This is a fallback when resource optimizer callbacks are unavailable.
    Uses GPU type and count to estimate reasonable job limits.

    Args:
        has_gpu: Whether node has GPU
        gpu_name: GPU name string (e.g., "NVIDIA H100")
        gpu_count: Number of GPUs
        cpu_count: Number of CPU cores
        memory_gb: Total system memory in GB

    Returns:
        Maximum recommended selfplay jobs for the hardware

    Example:
        >>> compute_hardware_limit(True, "H100", 1, 64, 128)
        32
    """
    if has_gpu:
        gpu_upper = gpu_name.upper()
        if any(g in gpu_upper for g in ["GH200"]):
            return int(cpu_count * 0.8) if cpu_count > 0 else 48
        elif any(g in gpu_upper for g in ["H100", "H200"]):
            return min(int(cpu_count * 0.5), 48) if cpu_count > 0 else 32
        elif any(g in gpu_upper for g in ["A100", "L40"]):
            return min(int(cpu_count * 0.4), 32) if cpu_count > 0 else 24
        elif any(g in gpu_upper for g in ["5090"]):
            return min(int(cpu_count * 0.3), gpu_count * 12, 64) if cpu_count > 0 else 48
        elif any(g in gpu_upper for g in ["A10", "4090", "3090"]):
            return min(int(cpu_count * 0.3), gpu_count * 8, 32) if cpu_count > 0 else 16
        elif any(g in gpu_upper for g in ["4060", "3060", "A40"]):
            return min(int(cpu_count * 0.25), gpu_count * 6, 16) if cpu_count > 0 else 8
        else:
            # Unknown GPU - conservative estimate
            return max(4, min(int(cpu_count * 0.2), 8))
    else:
        # CPU-only node
        if cpu_count >= 32 and memory_gb >= 64:
            return min(int(cpu_count * 0.5), 16)
        elif cpu_count >= 16:
            return min(int(cpu_count * 0.4), 8)
        else:
            return max(2, min(cpu_count // 4, 4))


def compute_target_jobs_for_node(
    metrics: NodeMetrics,
    *,
    # Backpressure callbacks (optional)
    should_stop_production_fn: Callable[..., bool] | None = None,
    should_throttle_production_fn: Callable[..., bool] | None = None,
    get_throttle_factor_fn: Callable[..., float] | None = None,
    # Resource target callbacks (optional)
    get_host_targets_fn: Callable[[str], Any] | None = None,
    get_target_job_count_fn: Callable[..., int] | None = None,
    should_scale_up_fn: Callable[..., tuple[bool, str]] | None = None,
    should_scale_down_fn: Callable[..., tuple[bool, int, str]] | None = None,
    # Hardware limit callback (optional)
    get_max_selfplay_for_node_fn: Callable[..., int] | None = None,
    # Safeguard callback (optional)
    is_emergency_active_fn: Callable[[], bool] | None = None,
    # Utilization recording (optional)
    record_utilization_fn: Callable[..., None] | None = None,
    # Verbose logging
    verbose: bool = False,
) -> JobTargetResult:
    """Compute target selfplay jobs for a node.

    Uses unified resource targets for consistent 60-80% utilization:
    - Backpressure-aware: Reduces jobs when training queue is full
    - Adaptive scaling: Increases jobs when underutilized, decreases when overloaded
    - Host-tier aware: Adjusts targets based on hardware capability

    Args:
        metrics: Node resource metrics
        should_stop_production_fn: Check if production should stop
        should_throttle_production_fn: Check if production should throttle
        get_throttle_factor_fn: Get throttle factor for queue type
        get_host_targets_fn: Get host-specific resource targets
        get_target_job_count_fn: Get target job count for node
        should_scale_up_fn: Check if scale-up recommended
        should_scale_down_fn: Check if scale-down recommended
        get_max_selfplay_for_node_fn: Get hardware-based max limit
        is_emergency_active_fn: Check if emergency is active
        record_utilization_fn: Record utilization metrics
        verbose: Enable verbose logging

    Returns:
        JobTargetResult with target job count and metadata
    """
    result = JobTargetResult(target_jobs=0)

    # Check emergency safeguard first
    if is_emergency_active_fn:
        try:
            if is_emergency_active_fn():
                result.reason = "emergency_active"
                return result
        except (TypeError, AttributeError, RuntimeError) as e:
            logger.debug(f"Emergency check callback error: {e}")

    # Check backpressure - reduce production when training queue is full
    backpressure_factor = 1.0
    if should_stop_production_fn:
        try:
            if should_stop_production_fn(QueueType.TRAINING_DATA):
                if verbose:
                    logger.info(
                        f"Backpressure STOP: training queue full, "
                        f"halting selfplay on {metrics.node_id}"
                    )
                result.reason = "backpressure_stop"
                return result
        except (ImportError, Exception) as e:
            if verbose:
                logger.debug(f"Backpressure stop check error: {e}")

    if should_throttle_production_fn and get_throttle_factor_fn:
        try:
            if should_throttle_production_fn(QueueType.TRAINING_DATA):
                backpressure_factor = get_throttle_factor_fn(QueueType.TRAINING_DATA)
                result.backpressure_factor = backpressure_factor
                if verbose:
                    logger.info(f"Backpressure throttle: factor={backpressure_factor:.2f}")
        except (ImportError, Exception) as e:
            if verbose:
                logger.debug(f"Backpressure throttle check error: {e}")

    # Minimum memory requirement
    if metrics.memory_gb > 0 and metrics.memory_gb < MIN_MEMORY_GB_FOR_TASKS:
        result.reason = "insufficient_memory"
        return result

    # Record utilization for adaptive feedback
    if record_utilization_fn:
        with contextlib.suppress(Exception):
            record_utilization_fn(
                metrics.node_id,
                metrics.cpu_percent,
                metrics.gpu_percent,
                metrics.memory_percent,
                metrics.selfplay_jobs,
            )

    # Try unified resource targets if available
    if get_host_targets_fn and get_target_job_count_fn:
        try:
            host_targets = get_host_targets_fn(metrics.node_id)
            target_selfplay = get_target_job_count_fn(
                metrics.node_id,
                metrics.cpu_count if metrics.cpu_count > 0 else 8,
                metrics.cpu_percent,
                metrics.gpu_percent if metrics.has_gpu else 0.0,
            )

            # Scale up if underutilized
            if should_scale_up_fn:
                scale_up, reason = should_scale_up_fn(
                    metrics.node_id,
                    metrics.cpu_percent,
                    metrics.gpu_percent,
                    metrics.selfplay_jobs,
                )
                if scale_up and metrics.selfplay_jobs < target_selfplay:
                    scale_up_increment = min(4, target_selfplay - metrics.selfplay_jobs)
                    target_selfplay = metrics.selfplay_jobs + scale_up_increment
                    result.was_scaled_up = True
                    result.scale_reason = reason
                    if verbose:
                        logger.info(f"Scale-up on {metrics.node_id}: {reason}, target={target_selfplay}")

            # Scale down if overloaded
            if should_scale_down_fn:
                scale_down, reduction, reason = should_scale_down_fn(
                    metrics.node_id,
                    metrics.cpu_percent,
                    metrics.gpu_percent,
                    metrics.memory_percent,
                )
                if scale_down:
                    target_selfplay = max(1, metrics.selfplay_jobs - reduction)
                    result.was_scaled_down = True
                    result.scale_reason = reason
                    logger.info(f"Scale-down on {metrics.node_id}: {reason}, target={target_selfplay}")

            # Apply backpressure factor
            target_selfplay = int(target_selfplay * backpressure_factor)

            # Apply host-specific max
            max_selfplay = getattr(host_targets, "max_selfplay", target_selfplay)
            target_selfplay = min(target_selfplay, max_selfplay)

            result.target_jobs = int(max(1, target_selfplay))
            result.used_resource_targets = True
            result.reason = "resource_targets"
            return result

        except Exception as e:
            if verbose:
                logger.info(f"Resource targets error, falling back to hardware-aware: {e}")

    # FALLBACK: Use hardware-aware limits
    result.used_hardware_fallback = True
    result.reason = "hardware_fallback"

    if get_max_selfplay_for_node_fn:
        max_selfplay = get_max_selfplay_for_node_fn(
            node_id=metrics.node_id,
            gpu_count=metrics.gpu_count if metrics.has_gpu else 0,
            gpu_name=metrics.gpu_name,
            cpu_count=metrics.cpu_count,
            memory_gb=metrics.memory_gb,
            has_gpu=metrics.has_gpu,
        )
    else:
        # Minimal fallback
        max_selfplay = compute_hardware_limit(
            metrics.has_gpu,
            metrics.gpu_name,
            metrics.gpu_count if metrics.has_gpu else 0,
            metrics.cpu_count,
            metrics.memory_gb,
        )

    target_selfplay = max_selfplay

    # Utilization-aware adjustments
    gpu_overloaded = metrics.gpu_percent > 85 or metrics.gpu_memory_percent > 85
    cpu_overloaded = metrics.cpu_percent > 80
    gpu_has_headroom = metrics.gpu_percent < 60 and metrics.gpu_memory_percent < 75
    cpu_has_headroom = metrics.cpu_percent < 60

    if gpu_overloaded:
        target_selfplay = max(2, target_selfplay - 2)
    if cpu_overloaded:
        target_selfplay = max(2, target_selfplay - 1)

    if (
        (metrics.has_gpu and gpu_has_headroom and cpu_has_headroom)
        or (not metrics.has_gpu and cpu_has_headroom)
    ) and metrics.selfplay_jobs < target_selfplay:
        target_selfplay = min(target_selfplay, metrics.selfplay_jobs + 2)

    # Resource pressure warnings
    if metrics.disk_percent >= DISK_WARNING_THRESHOLD:
        target_selfplay = min(target_selfplay, 4)
    if metrics.memory_percent >= MEMORY_WARNING_THRESHOLD:
        target_selfplay = min(target_selfplay, 2)

    # Apply backpressure factor
    target_selfplay = int(target_selfplay * backpressure_factor)

    result.target_jobs = int(max(1, target_selfplay))
    return result


# =============================================================================
# Convenience Functions
# =============================================================================


def is_node_eligible_for_allocation(
    node: NodeCapability,
    unhealthy_nodes: set[str] | None = None,
    min_capacity: float = 0.05,  # Reduced from 0.1 for better utilization
    check_queue_saturation: bool = True,
) -> bool:
    """Check if a node is eligible for game allocation.

    Args:
        node: Node capability info
        unhealthy_nodes: Set of unhealthy node IDs to exclude
        min_capacity: Minimum available capacity threshold
        check_queue_saturation: Whether to check NodeQueueTracker (Session 17.35)

    Returns:
        True if node can receive work
    """
    if unhealthy_nodes and node.node_id in unhealthy_nodes:
        return False
    if node.available_capacity < min_capacity:
        return False
    if check_queue_saturation:
        tracker = get_node_queue_tracker()
        if tracker.is_saturated(node.node_id):
            return False
    return True


def get_total_cluster_capacity(
    node_capabilities: dict[str, NodeCapability],
    unhealthy_nodes: set[str] | None = None,
) -> float:
    """Calculate total available capacity across cluster.

    Args:
        node_capabilities: Map of node_id to capability
        unhealthy_nodes: Nodes to exclude

    Returns:
        Sum of available capacity
    """
    if unhealthy_nodes is None:
        unhealthy_nodes = set()
    return sum(
        n.available_capacity
        for n in node_capabilities.values()
        if n.node_id not in unhealthy_nodes
    )


def rank_nodes_by_capacity(
    node_capabilities: dict[str, NodeCapability],
    unhealthy_nodes: set[str] | None = None,
    prefer_low_lag: bool = True,
    prefer_cost_efficiency: bool = True,
) -> list[NodeCapability]:
    """Rank nodes by available capacity and cost efficiency.

    Feb 2026: Added cost efficiency as primary sort key when enabled.

    Args:
        node_capabilities: Map of node_id to capability
        unhealthy_nodes: Nodes to exclude
        prefer_low_lag: Also sort by data lag (secondary)
        prefer_cost_efficiency: Prefer cheaper nodes (primary)

    Returns:
        List of nodes sorted by cost efficiency then capacity (descending)
    """
    if unhealthy_nodes is None:
        unhealthy_nodes = set()

    eligible = [
        n for n in node_capabilities.values() if n.node_id not in unhealthy_nodes
    ]

    if prefer_cost_efficiency:
        return sorted(eligible, key=lambda n: (-n.cost_efficiency, -n.available_capacity, n.data_lag_seconds))
    if prefer_low_lag:
        return sorted(eligible, key=lambda n: (-n.available_capacity, n.data_lag_seconds))
    return sorted(eligible, key=lambda n: -n.available_capacity)
