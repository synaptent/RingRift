"""
Distributed training infrastructure for local Mac cluster and cloud deployment.

This module provides:
- Worker discovery via Bonjour/mDNS
- HTTP client for distributed task execution
- Coordinator utilities for CMA-ES population evaluation
- Queue abstractions for cloud deployment (Redis, SQS)
- In-memory game collection for distributed recording
- Host configuration and memory detection for cluster operations
- Memory profiling and peak tracking utilities
"""

import importlib
import threading
import warnings
from types import ModuleType
from typing import Any

__all__ = [
    "BOARD_MEMORY_REQUIREMENTS",
    # Circuit breaker
    "CircuitBreaker",
    "CircuitOpenError",
    "CircuitState",
    "CircuitStatus",
    "ClusterSyncStats",
    "CollectedGame",
    "ComponentHealth",
    # Content deduplication
    "ContentDeduplicator",
    # Unified data sync
    "DataManifest",
    "DeduplicationResult",
    "DistributedEvaluator",
    "EvalResult",
    "EvalTask",
    "EvaluationStats",
    "FullSyncResult",
    "GameFingerprint",
    "GameReplayData",
    # Health checks
    "HealthChecker",
    "HealthSummary",
    # Host configuration and memory detection
    "HostConfig",
    "HostMemoryInfo",
    "HostSyncState",
    # Game recording
    "InMemoryGameCollector",
    # Deprecated WAL wrappers - use UnifiedWAL instead
    "IngestionWAL",  # DEPRECATED
    "LambdaNFSProvider",
    "LocalStorageProvider",
    # Manifest replication
    "ManifestReplicator",
    "MemoryProfile",
    # Memory profiling
    "MemorySample",
    "MemoryTracker",
    # P2P sync
    "P2PFallbackSync",
    "P2PSyncClient",
    "QueueDistributedEvaluator",
    "RedisQueue",
    "RemoteMemoryMonitor",
    "ReplicaHost",
    "SQSQueue",
    "SSHExecutor",
    "StorageCapabilities",
    "StoragePaths",
    # Storage provider abstraction
    "StorageProvider",
    "StorageProviderType",
    "SyncCategory",
    "SyncConfig",
    # Sync coordinator
    "SyncCoordinator",
    # Sync orchestrator
    "SyncOrchestrator",
    "SyncOrchestratorConfig",
    "SyncOrchestratorState",
    "SyncResult",
    "SyncStats",
    # Cloud deployment (queue-based)
    "TaskQueue",
    "TransactionManager",
    "UnifiedDataSyncService",
    # Unified WAL (recommended)
    "UnifiedWAL",
    "VastEphemeralProvider",
    "WALCheckpoint",
    "WALEntry",
    "WALEntryStatus",
    "WALEntryType",
    "WALStats",
    "WorkerClient",
    # Local cluster (HTTP-based)
    "WorkerDiscovery",
    "WorkerInfo",
    "atomic_json_update",
    # Database utilities
    "atomic_write",
    "clear_memory_cache",
    "create_deduplicator",
    "create_event",
    "create_ingestion_wal",
    "create_manifest",
    "create_replicator_from_config",
    "deserialize_game_data",
    "detect_all_host_memory",
    "detect_host_memory",
    "detect_storage_provider",
    "discover_workers",
    "emit_elo_updated_safe",
    "emit_error_safe",
    "emit_evaluation_completed_safe",
    "emit_event_safe",
    "emit_model_promoted_safe",
    "emit_new_games_safe",
    "emit_sync",
    "emit_training_completed_safe",
    "emit_training_failed_safe",
    "emit_training_started_safe",
    "exclusive_db_lock",
    "filter_healthy_workers",
    "format_circuit_status",
    "format_health_report",
    "format_memory_profile",
    "full_cluster_sync",
    "get_current_rss_mb",
    "get_eligible_hosts_for_board",
    "get_event_bus_safe",
    "get_event_types",
    "get_health_summary",
    "get_high_memory_hosts",
    "get_host_breaker",
    "get_local_memory_gb",
    "get_models_dir",
    "get_optimal_transport_config",
    "get_peak_rss_mb",
    "get_process_rss_mb",
    "get_remote_memory_gb",
    "get_scratch_dir",
    "get_selfplay_dir",
    "get_ssh_executor",
    "get_storage_provider",
    "get_sync_orchestrator",
    "get_task_queue",
    "get_training_breaker",
    "get_training_dir",
    "get_unified_wal",
    # Event helpers (safe wrappers)
    "has_event_bus",
    "is_nfs_available",
    "load_hosts_from_yaml",
    "load_remote_hosts",
    "load_state_safely",
    "parse_manual_workers",
    "profile_function",
    "reset_sync_orchestrator",
    "rsync_directory",
    # Sync utilities
    "rsync_file",
    "rsync_push_file",
    "safe_transaction",
    "save_state_atomically",
    "should_sync_to_node",
    "subscribe_safe",
    "sync_games",
    "sync_models",
    "sync_training_data",
    "wait_for_workers",
    "write_games_to_db",
    "write_memory_report",
]


# The names above, by the file that has them. They are loaded at first use: the AI server
# needs two small files of this package, and a fault in any other must not stop it.
_MODULES = {
    "client": (
        "DistributedEvaluator",
        "EvaluationStats",
        "QueueDistributedEvaluator",
        "WorkerClient",
    ),
    "discovery": (
        "WorkerDiscovery",
        "WorkerInfo",
        "discover_workers",
        "filter_healthy_workers",
        "parse_manual_workers",
        "wait_for_workers",
    ),
    "game_collector": (
        "CollectedGame",
        "InMemoryGameCollector",
        "deserialize_game_data",
        "write_games_to_db",
    ),
    "hosts": (
        "BOARD_MEMORY_REQUIREMENTS",
        "HostConfig",
        "HostMemoryInfo",
        "SSHExecutor",
        "clear_memory_cache",
        "detect_all_host_memory",
        "detect_host_memory",
        "get_eligible_hosts_for_board",
        "get_high_memory_hosts",
        "get_local_memory_gb",
        "get_remote_memory_gb",
        "get_ssh_executor",
        "load_remote_hosts",
    ),
    "memory": (
        "MemoryProfile",
        "MemorySample",
        "MemoryTracker",
        "RemoteMemoryMonitor",
        "format_memory_profile",
        "get_current_rss_mb",
        "get_peak_rss_mb",
        "get_process_rss_mb",
        "profile_function",
        "write_memory_report",
    ),
    "queue": (
        "EvalResult",
        "EvalTask",
        "GameReplayData",
        "RedisQueue",
        "SQSQueue",
        "TaskQueue",
        "get_task_queue",
    ),
    "circuit_breaker": (
        "CircuitBreaker",
        "CircuitOpenError",
        "CircuitState",
        "CircuitStatus",
        "format_circuit_status",
        "get_host_breaker",
        "get_training_breaker",
    ),
    "content_deduplication": (
        "ContentDeduplicator",
        "DeduplicationResult",
        "GameFingerprint",
        "create_deduplicator",
    ),
    "db_utils": (
        "TransactionManager",
        "atomic_json_update",
        "atomic_write",
        "exclusive_db_lock",
        "load_state_safely",
        "safe_transaction",
        "save_state_atomically",
    ),
    "event_helpers": (
        "create_event",
        "emit_elo_updated_safe",
        "emit_error_safe",
        "emit_evaluation_completed_safe",
        "emit_event_safe",
        "emit_model_promoted_safe",
        "emit_new_games_safe",
        "emit_sync",
        "emit_training_completed_safe",
        "emit_training_failed_safe",
        "emit_training_started_safe",
        "get_event_bus_safe",
        "get_event_types",
        "has_event_bus",
        "subscribe_safe",
    ),
    "health_checks": (
        "ComponentHealth",
        "HealthChecker",
        "HealthSummary",
        "format_health_report",
        "get_health_summary",
    ),
    "ingestion_wal": ("IngestionWAL", "create_ingestion_wal"),
    "manifest_replication": ("ManifestReplicator", "ReplicaHost", "create_replicator_from_config"),
    "p2p_sync_client": ("P2PFallbackSync", "P2PSyncClient"),
    "storage_provider": (
        "LambdaNFSProvider",
        "LocalStorageProvider",
        "StorageCapabilities",
        "StoragePaths",
        "StorageProvider",
        "StorageProviderType",
        "VastEphemeralProvider",
        "detect_storage_provider",
        "get_models_dir",
        "get_optimal_transport_config",
        "get_scratch_dir",
        "get_selfplay_dir",
        "get_storage_provider",
        "get_training_dir",
        "is_nfs_available",
        "should_sync_to_node",
    ),
    "sync_coordinator": (
        "ClusterSyncStats",
        "SyncCategory",
        "SyncCoordinator",
        "SyncStats",
        "full_cluster_sync",
        "sync_games",
        "sync_models",
        "sync_training_data",
    ),
    "sync_orchestrator": (
        "FullSyncResult",
        "SyncOrchestrator",
        "SyncOrchestratorConfig",
        "SyncOrchestratorState",
        "SyncResult",
        "get_sync_orchestrator",
        "reset_sync_orchestrator",
    ),
    "sync_utils": ("rsync_directory", "rsync_file", "rsync_push_file"),
    "unified_data_sync": ("SyncConfig", "UnifiedDataSyncService", "load_hosts_from_yaml"),
    "unified_manifest": ("DataManifest", "HostSyncState", "create_manifest"),
    "unified_wal": (
        "UnifiedWAL",
        "WALCheckpoint",
        "WALEntry",
        "WALEntryStatus",
        "WALEntryType",
        "WALStats",
        "get_unified_wal",
    ),
}
_MODULE_OF = {name: module for module, names in _MODULES.items() for name in names}

# These warn when imported, which is meant for code that names the file itself.
_WARN_ON_IMPORT = frozenset({"sync_orchestrator", "unified_data_sync"})
# catch_warnings swaps the filters of the whole process, so two threads must not overlap in it.
_WARNING_FILTERS = threading.RLock()


def _load(module: str) -> ModuleType:
    if module not in _WARN_ON_IMPORT:
        return importlib.import_module(f"{__name__}.{module}")
    with _WARNING_FILTERS, warnings.catch_warnings():
        warnings.simplefilter("ignore", PendingDeprecationWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        return importlib.import_module(f"{__name__}.{module}")


def __getattr__(name: str) -> Any:
    if name not in _MODULE_OF:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_load(_MODULE_OF[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose the intended distributed package surface."""

    return sorted(set(globals()) | set(__all__))
