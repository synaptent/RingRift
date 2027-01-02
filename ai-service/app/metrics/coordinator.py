"""Coordinator-specific Prometheus metrics.

This module provides metrics for tracking coordinator/manager components,
aggregating stats from CoordinatorBase implementations.

Usage:
    from app.metrics.coordinator import (
        update_coordinator_status,
        record_coordinator_operation,
        get_coordinator_metrics,
    )

    # Update coordinator status
    update_coordinator_status("UnifiedHealthManager", "running")

    # Record an operation
    record_coordinator_operation("BandwidthManager", "request", success=True)
"""

from __future__ import annotations

import inspect
import logging
import math
import threading
from typing import Any, Final

from prometheus_client import Counter, Gauge

logger = logging.getLogger(__name__)


# =============================================================================
# Safe Metric Registration (December 2025: Consolidated)
# =============================================================================
# Use the centralized registry to avoid duplicate metric registration.
from app.metrics.registry import safe_metric as _safe_metric

# =============================================================================
# Coordinator Status Metrics
# =============================================================================

COORDINATOR_STATUS: Final[Gauge] = _safe_metric(Gauge,
    "ringrift_coordinator_status",
    "Current status of coordinators (1=ready, 2=running, 3=paused, 4=draining, 5=error, 0=stopped).",
    labelnames=("coordinator_name",),
)

COORDINATOR_UPTIME: Final[Gauge] = _safe_metric(Gauge,
    "ringrift_coordinator_uptime_seconds",
    "Uptime of coordinators in seconds.",
    labelnames=("coordinator_name",),
)

COORDINATOR_OPERATIONS: Final[Counter] = _safe_metric(Counter,
    "ringrift_coordinator_operations_total",
    "Total operations performed by coordinators.",
    labelnames=("coordinator_name", "operation_type", "status"),
)

COORDINATOR_ERRORS: Final[Counter] = _safe_metric(Counter,
    "ringrift_coordinator_errors_total",
    "Total errors encountered by coordinators.",
    labelnames=("coordinator_name", "error_type"),
)


# =============================================================================
# Health Management Metrics (UnifiedHealthManager)
# =============================================================================

RECOVERY_ATTEMPTS: Final[Counter] = _safe_metric(Counter,
    "ringrift_recovery_attempts_total",
    "Total recovery attempts by UnifiedHealthManager.",
    labelnames=("target_type", "action", "result"),
)

RECOVERY_ESCALATIONS: Final[Counter] = _safe_metric(Counter,
    "ringrift_recovery_escalations_total",
    "Total escalations to human operators.",
    labelnames=("reason",),
)

NODES_TRACKED: Final[Gauge] = _safe_metric(Gauge,
    "ringrift_recovery_nodes_tracked",
    "Number of nodes being tracked by UnifiedHealthManager.",
)

JOBS_TRACKED: Final[Gauge] = _safe_metric(Gauge,
    "ringrift_recovery_jobs_tracked",
    "Number of jobs being tracked by UnifiedHealthManager.",
)


# =============================================================================
# Bandwidth Manager Specific Metrics
# =============================================================================

BANDWIDTH_ALLOCATIONS_ACTIVE: Final[Gauge] = _safe_metric(Gauge,
    "ringrift_bandwidth_allocations_active",
    "Number of active bandwidth allocations.",
    labelnames=("host",),
)

BANDWIDTH_TRANSFERS_TOTAL: Final[Counter] = _safe_metric(Counter,
    "ringrift_bandwidth_transfers_total",
    "Total transfers completed through BandwidthManager.",
    labelnames=("host", "priority"),
)

BANDWIDTH_BYTES_TOTAL: Final[Counter] = _safe_metric(Counter,
    "ringrift_bandwidth_bytes_total",
    "Total bytes transferred through BandwidthManager.",
    labelnames=("host",),
)


# =============================================================================
# Sync Coordinator Specific Metrics
# =============================================================================

SYNC_HOSTS_TOTAL: Final[Gauge] = _safe_metric(Gauge,
    "ringrift_sync_hosts_total",
    "Total number of hosts tracked by SyncCoordinator.",
)

SYNC_HOSTS_HEALTHY: Final[Gauge] = _safe_metric(Gauge,
    "ringrift_sync_hosts_healthy",
    "Number of healthy hosts in SyncCoordinator.",
)

SYNC_HOSTS_STALE: Final[Gauge] = _safe_metric(Gauge,
    "ringrift_sync_hosts_stale",
    "Number of hosts with stale data.",
)

SYNC_HOSTS_CRITICAL: Final[Gauge] = _safe_metric(Gauge,
    "ringrift_sync_hosts_critical",
    "Number of hosts in critical sync state.",
)

SYNC_GAMES_UNSYNCED: Final[Gauge] = _safe_metric(Gauge,
    "ringrift_sync_games_unsynced",
    "Estimated number of unsynced games across cluster.",
)

SYNC_CLUSTER_HEALTH: Final[Gauge] = _safe_metric(Gauge,
    "ringrift_sync_cluster_health_score",
    "Overall cluster health score (0-100).",
)


# =============================================================================
# Status Mapping
# =============================================================================

STATUS_MAP = {
    "initializing": 0.5,
    "ready": 1,
    "running": 2,
    "paused": 3,
    "draining": 4,
    "error": 5,
    "stopped": 0,
}


# =============================================================================
# Update Functions
# =============================================================================

def _normalize_status(status: Any) -> str:
    """Normalize coordinator status strings and Enums without raising on unhashable inputs."""
    raw = status.value if hasattr(status, "value") else status
    if isinstance(raw, str):
        normalized = raw.strip().lower()
        if normalized:
            return normalized
    return "unknown"


def _finite_number(value: Any) -> float | None:
    """Return finite float for numeric non-bool values, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _finite_nonnegative(value: Any) -> float | None:
    """Return finite non-negative float for numeric non-bool values, else None."""
    num = _finite_number(value)
    return num if num is not None and num >= 0.0 else None


def update_coordinator_status(name: str, status: str) -> None:
    """Update coordinator status metric.

    Args:
        name: Coordinator name
        status: Status string or Enum (initializing, ready, running, paused, draining, error, stopped)
    """
    numeric_status = STATUS_MAP.get(_normalize_status(status), 0)
    COORDINATOR_STATUS.labels(coordinator_name=name).set(numeric_status)


def update_coordinator_uptime(name: str, uptime_seconds: float) -> None:
    """Update coordinator uptime metric.

    Args:
        name: Coordinator name
        uptime_seconds: Uptime in seconds (must be finite and non-negative)
    """
    valid_uptime = _finite_nonnegative(uptime_seconds)
    if valid_uptime is None:
        return
    COORDINATOR_UPTIME.labels(coordinator_name=name).set(valid_uptime)


def record_coordinator_operation(
    name: str,
    operation_type: str,
    success: bool = True,
) -> None:
    """Record a coordinator operation.

    Args:
        name: Coordinator name
        operation_type: Type of operation (e.g., "sync", "request", "recover")
        success: Whether the operation succeeded
    """
    status = "success" if success else "failure"
    COORDINATOR_OPERATIONS.labels(
        coordinator_name=name,
        operation_type=operation_type,
        status=status,
    ).inc()


def record_coordinator_error(
    name: str,
    error_type: str = "unknown",
) -> None:
    """Record a coordinator error.

    Args:
        name: Coordinator name
        error_type: Type of error
    """
    COORDINATOR_ERRORS.labels(
        coordinator_name=name,
        error_type=error_type,
    ).inc()


_SNAPSHOT_LOCK = threading.Lock()
_LAST_RECOVERY_HOURLY: dict[str, float] = {}
_LAST_BANDWIDTH_TRANSFERS: dict[str, float] = {}


def _reset_snapshot_baselines() -> None:
    """Clear rolling-window counter baselines (used in tests)."""
    with _SNAPSHOT_LOCK:
        _LAST_RECOVERY_HOURLY.clear()
        _LAST_BANDWIDTH_TRANSFERS.clear()


def _counter_delta(tracker: dict[str, float], key: str, observed: float) -> float:
    """Convert a rolling-window snapshot value into a monotonic counter delta."""
    with _SNAPSHOT_LOCK:
        previous = tracker.get(key)
        tracker[key] = observed
    if previous is None:
        return observed
    return observed - previous if observed > previous else 0.0


def _collect_sync_facade_stats(sf: Any) -> dict[str, Any]:
    """Read SyncFacade stats and derive status from health_check() when omitted."""
    raw = sf.get_stats()
    stats = dict(raw) if isinstance(raw, dict) else {}
    if not stats.get("status"):
        health_check = getattr(sf, "health_check", None)
        if callable(health_check):
            hc = health_check()
            raw_status = getattr(hc, "status", None)
            status_val = raw_status.value if hasattr(raw_status, "value") else raw_status
            if isinstance(status_val, str) and status_val:
                stats["status"] = status_val
    return stats


# =============================================================================
# Health Manager Updates
# =============================================================================

def update_recovery_stats(stats: dict[str, Any]) -> None:
    """Update UnifiedHealthManager metrics from stats dict.

    Args:
        stats: Stats dict from UnifiedHealthManager.get_stats()
    """
    nodes_tracked = _finite_number(stats.get("nodes_tracked"))
    if nodes_tracked is not None:
        NODES_TRACKED.set(nodes_tracked)
    jobs_tracked = _finite_number(stats.get("jobs_tracked"))
    if jobs_tracked is not None:
        JOBS_TRACKED.set(jobs_tracked)

    # Record hourly rolling-window counts as monotonic deltas so repeated
    # health scrapes do not double-count the same recovery events.
    hourly = stats.get("recoveries_last_hour")
    if isinstance(hourly, dict):
        for result, count in hourly.items():
            observed = _finite_number(count)
            if observed is None or observed < 0:
                continue
            delta = _counter_delta(_LAST_RECOVERY_HOURLY, str(result), observed)
            if delta > 0:
                RECOVERY_ATTEMPTS.labels(
                    target_type="mixed",
                    action="recover",
                    result=str(result),
                ).inc(delta)


# =============================================================================
# Bandwidth Manager Updates
# =============================================================================

def update_bandwidth_stats(stats: dict[str, Any]) -> None:
    """Update BandwidthManager metrics from stats dict.

    Supports both legacy per-host dicts and the real BandwidthManager.get_stats_sync()
    payload where ``active_allocations`` is a list of allocation dicts, per-host
    counts live under ``per_host``, and ``history_24h`` is a summary dict.

    Args:
        stats: Stats dict from BandwidthManager.get_stats_sync() / get_stats()
    """
    per_host_active: dict[str, float] = {}
    active = stats.get("active_allocations")
    if isinstance(active, dict):
        for host, count in active.items():
            num = _finite_number(count)
            if num is not None and num >= 0:
                per_host_active[str(host)] = num
    else:
        per_host = stats.get("per_host")
        if isinstance(per_host, dict):
            for host, host_info in per_host.items():
                if not isinstance(host_info, dict):
                    continue
                num = _finite_number(
                    host_info.get("active_transfers", host_info.get("transfers"))
                )
                if num is not None and num >= 0:
                    per_host_active[str(host)] = num
        if isinstance(active, list):
            counted: dict[str, float] = {}
            for item in active:
                if isinstance(item, dict) and item.get("host"):
                    host_key = str(item["host"])
                    counted[host_key] = counted.get(host_key, 0.0) + 1.0
            for host_key, num in counted.items():
                per_host_active.setdefault(host_key, num)

    for host, count in per_host_active.items():
        BANDWIDTH_ALLOCATIONS_ACTIVE.labels(host=host).set(count)

    history = stats.get("history_24h")
    if isinstance(history, dict):
        has_host_dicts = False
        for host, data in history.items():
            if not isinstance(data, dict):
                continue
            has_host_dicts = True
            observed = _finite_number(data.get("transfers"))
            if observed is None or observed < 0:
                continue
            delta = _counter_delta(_LAST_BANDWIDTH_TRANSFERS, str(host), observed)
            if delta > 0:
                BANDWIDTH_TRANSFERS_TOTAL.labels(
                    host=str(host),
                    priority="mixed",
                ).inc(delta)
        if not has_host_dicts and "transfers_completed" in history:
            observed = _finite_number(history.get("transfers_completed"))
            if observed is not None and observed >= 0:
                delta = _counter_delta(_LAST_BANDWIDTH_TRANSFERS, "__summary__", observed)
                if delta > 0:
                    BANDWIDTH_TRANSFERS_TOTAL.labels(
                        host="all",
                        priority="mixed",
                    ).inc(delta)


# =============================================================================
# Sync Coordinator Updates
# =============================================================================

def update_sync_stats(stats: dict[str, Any]) -> None:
    """Update SyncCoordinator metrics from stats dict.

    Only updates gauges whose fields are present so callers like SyncFacade
    (which report per-backend totals rather than cluster host health) do not
    overwrite SyncCoordinator gauges with zeros.

    Args:
        stats: Stats dict from SyncCoordinator.get_stats()
    """
    for key, gauge in (
        ("total_hosts", SYNC_HOSTS_TOTAL),
        ("healthy_hosts", SYNC_HOSTS_HEALTHY),
        ("stale_hosts", SYNC_HOSTS_STALE),
        ("critical_hosts", SYNC_HOSTS_CRITICAL),
        ("estimated_unsynced_games", SYNC_GAMES_UNSYNCED),
        ("cluster_health_score", SYNC_CLUSTER_HEALTH),
    ):
        if key in stats:
            num = _finite_number(stats[key])
            if num is not None:
                gauge.set(num)


# =============================================================================
# Aggregation Function
# =============================================================================

_COORDINATOR_COLLECT_ERRORS = (
    ImportError,
    AttributeError,
    RuntimeError,
    TypeError,
    ValueError,
    OSError,
)


def _extract_uptime(stats: dict[str, Any], manager: Any) -> float | None:
    """Return a finite non-negative uptime from stats or manager attribute."""
    uptime = _finite_nonnegative(stats.get("uptime_seconds"))
    if uptime is not None:
        return round(uptime, 2)
    attr_uptime = _finite_nonnegative(getattr(manager, "uptime_seconds", None))
    return round(attr_uptime, 2) if attr_uptime is not None else None


async def collect_all_coordinator_metrics() -> dict[str, Any]:
    """Collect metrics from all coordinators.

    Returns:
        Dict with aggregated metrics from all coordinators
    """
    metrics = {
        "coordinators": {},
        "total_operations": 0,
        "total_errors": 0,
    }

    # Try to get UnifiedHealthManager stats (only if already running)
    try:
        from app.routes.running_parts import running_health_manager

        uhm = running_health_manager()
        if uhm is not None:
            raw_stats = await uhm.get_stats()
            stats = raw_stats if isinstance(raw_stats, dict) else {}
            status = _normalize_status(stats.get("status", "unknown"))
            uptime = _extract_uptime(stats, uhm)
            safe_uptime = uptime if uptime is not None else 0.0
            recovery_rate = _finite_number(stats.get("recovery_rate"))
            metrics["coordinators"]["UnifiedHealthManager"] = {
                "status": status,
                "total_errors": stats.get("total_errors", 0),
                "errors_by_severity": stats.get("errors_by_severity", {}),
                "recovery_attempts": stats.get("recovery_attempts", 0),
                "successful_recoveries": stats.get("successful_recoveries", 0),
                "failed_recoveries": stats.get("failed_recoveries", 0),
                "recovery_rate": recovery_rate if recovery_rate is not None else 0.0,
                "uptime_seconds": safe_uptime,
            }
            update_coordinator_status("UnifiedHealthManager", status)
            if uptime is not None:
                update_coordinator_uptime("UnifiedHealthManager", uptime)
            update_recovery_stats(stats)
    except _COORDINATOR_COLLECT_ERRORS as e:
        logger.debug(f"Could not collect UnifiedHealthManager metrics: {e}")

    # Try to get BandwidthManager stats (only if already running)
    try:
        from app.routes.running_parts import running_bandwidth_manager

        bm = running_bandwidth_manager()
        if bm is not None:
            get_stats_fn = getattr(bm, "get_stats", None)
            if callable(get_stats_fn):
                maybe_stats = get_stats_fn()
                raw_stats = await maybe_stats if inspect.isawaitable(maybe_stats) else maybe_stats
            else:
                raw_stats = bm.get_stats_sync()
            stats = raw_stats if isinstance(raw_stats, dict) else {}
            metrics["coordinators"]["BandwidthManager"] = stats
            update_coordinator_status("BandwidthManager", stats.get("status", "unknown"))
            bm_uptime = _extract_uptime(stats, bm)
            if bm_uptime is not None:
                update_coordinator_uptime("BandwidthManager", bm_uptime)
            update_bandwidth_stats(stats)
    except _COORDINATOR_COLLECT_ERRORS as e:
        logger.debug(f"Could not collect BandwidthManager metrics: {e}")

    # Try to get SyncFacade stats (only if already running)
    try:
        from app.routes.running_parts import running_sync_facade

        sf = running_sync_facade()
        if sf is not None:
            stats = _collect_sync_facade_stats(sf)  # Sync method, safe to call in async context
            metrics["coordinators"]["SyncFacade"] = stats
            update_coordinator_status("SyncFacade", stats.get("status", "unknown"))
            sf_uptime = _extract_uptime(stats, sf)
            if sf_uptime is not None:
                update_coordinator_uptime("SyncFacade", sf_uptime)
            update_sync_stats(stats)
    except _COORDINATOR_COLLECT_ERRORS as e:
        logger.debug(f"Could not collect SyncFacade metrics: {e}")

    return metrics


def collect_all_coordinator_metrics_sync() -> dict[str, Any]:
    """Synchronous collection of metrics from all already-running coordinators."""
    return _collect_sync()


def _collect_sync() -> dict[str, Any]:
    """Synchronous collection using sync stat methods on already-running coordinators."""
    metrics = {"coordinators": {}}

    try:
        from app.routes.running_parts import running_health_manager

        uhm = running_health_manager()
        if uhm is not None:
            raw_stats = uhm.get_status()
            stats = raw_stats if isinstance(raw_stats, dict) else {}
            status = _normalize_status(stats.get("status", "unknown"))
            uptime = _extract_uptime(stats, uhm)
            safe_uptime = uptime if uptime is not None else 0.0
            recovery_rate = _finite_number(stats.get("recovery_rate"))
            metrics["coordinators"]["UnifiedHealthManager"] = {
                "status": status,
                "total_errors": stats.get("total_errors", 0),
                "errors_by_severity": stats.get("errors_by_severity", {}),
                "recovery_attempts": stats.get("recovery_attempts", 0),
                "successful_recoveries": stats.get("successful_recoveries", 0),
                "failed_recoveries": stats.get("failed_recoveries", 0),
                "recovery_rate": recovery_rate if recovery_rate is not None else 0.0,
                "uptime_seconds": safe_uptime,
            }
            update_coordinator_status("UnifiedHealthManager", status)
            if uptime is not None:
                update_coordinator_uptime("UnifiedHealthManager", uptime)
            update_recovery_stats(stats)
    except _COORDINATOR_COLLECT_ERRORS as e:
        logger.debug(f"Could not collect UnifiedHealthManager metrics (sync): {e}")

    try:
        from app.routes.running_parts import running_bandwidth_manager

        bm = running_bandwidth_manager()
        if bm is not None:
            raw_stats = bm.get_stats_sync()
            stats = raw_stats if isinstance(raw_stats, dict) else {}
            metrics["coordinators"]["BandwidthManager"] = stats
            update_coordinator_status("BandwidthManager", stats.get("status", "unknown"))
            bm_uptime = _extract_uptime(stats, bm)
            if bm_uptime is not None:
                update_coordinator_uptime("BandwidthManager", bm_uptime)
            update_bandwidth_stats(stats)
    except _COORDINATOR_COLLECT_ERRORS as e:
        logger.debug(f"Could not collect BandwidthManager metrics (sync): {e}")

    try:
        from app.routes.running_parts import running_sync_facade

        sf = running_sync_facade()
        if sf is not None:
            stats = _collect_sync_facade_stats(sf)
            metrics["coordinators"]["SyncFacade"] = stats
            update_coordinator_status("SyncFacade", stats.get("status", "unknown"))
            sf_uptime = _extract_uptime(stats, sf)
            if sf_uptime is not None:
                update_coordinator_uptime("SyncFacade", sf_uptime)
            update_sync_stats(stats)
    except _COORDINATOR_COLLECT_ERRORS as e:
        logger.debug(f"Could not collect SyncFacade metrics (sync): {e}")

    return metrics
