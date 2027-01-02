#!/usr/bin/env python3
"""Component health checks for the RingRift AI improvement pipeline.

This module provides health monitoring for all pipeline components:
- Data sync daemon
- Training scheduler
- Evaluation/tournament service
- Model promotion service
- Cluster coordinator
- File descriptor and socket resource monitoring (December 2025)

Usage:
    from app.distributed.health_checks import HealthChecker, get_health_summary

    checker = HealthChecker()
    summary = checker.check_all()
    if not summary.healthy:
        for issue in summary.issues:
            print(f"UNHEALTHY: {issue}")

Resource Monitoring (for P2P stability):
    from app.distributed.health_checks import (
        check_file_descriptors,
        check_socket_connections,
    )

    # Check for file descriptor exhaustion
    fd_status = check_file_descriptors()
    if fd_status["status"] == "critical":
        print(f"WARNING: {fd_status['message']}")

    # Check for socket connection leaks
    socket_status = check_socket_connections()
    if socket_status["issues"]:
        for issue in socket_status["issues"]:
            print(f"Socket issue: {issue}")
"""

from __future__ import annotations

import logging
import math
import socket
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

logger = logging.getLogger(__name__)

# Path setup
from app.utils.paths import AI_SERVICE_ROOT
from app.utils.sqlite_utils import open_readonly_sqlite

# Unified resource checking utilities (80% max utilization)
try:
    from app.utils.resource_guard import LIMITS as RESOURCE_LIMITS
    HAS_RESOURCE_GUARD = True
except ImportError:
    HAS_RESOURCE_GUARD = False
    RESOURCE_LIMITS = None

# Coordinator metrics for monitoring
try:
    from app.metrics.coordinator import (
        collect_all_coordinator_metrics_sync,
        update_coordinator_status,
        update_coordinator_uptime,
    )
    HAS_COORDINATOR_METRICS = True
except ImportError:
    collect_all_coordinator_metrics_sync = None
    update_coordinator_status = None
    update_coordinator_uptime = None
    HAS_COORDINATOR_METRICS = False

# Import centralized thresholds (single source of truth)
try:
    from app.config.thresholds import (
        CIRCUIT_BREAKER_RECOVERY_TIMEOUT,
        CPU_CRITICAL_PERCENT,
        CPU_WARNING_PERCENT,
        DISK_CRITICAL_PERCENT,
        DISK_WARNING_PERCENT,
        FD_CRITICAL_PERCENT,
        FD_WARNING_PERCENT,
        MEMORY_CRITICAL_PERCENT,
        MEMORY_WARNING_PERCENT,
        SOCKET_CLOSE_WAIT_CRITICAL,
        SOCKET_CLOSE_WAIT_WARNING,
        SOCKET_TIME_WAIT_CRITICAL,
        SOCKET_TIME_WAIT_WARNING,
        SOCKET_TOTAL_CRITICAL,
        SOCKET_TOTAL_WARNING,
    )
    # Use centralized thresholds
    MEMORY_WARNING_THRESHOLD = MEMORY_WARNING_PERCENT
    MEMORY_CRITICAL_THRESHOLD = MEMORY_CRITICAL_PERCENT
    DISK_WARNING_THRESHOLD = DISK_WARNING_PERCENT
    DISK_CRITICAL_THRESHOLD = DISK_CRITICAL_PERCENT  # 90 = emergency halt
    CPU_WARNING_THRESHOLD = CPU_WARNING_PERCENT
    CPU_CRITICAL_THRESHOLD = CPU_CRITICAL_PERCENT
    RECOVERY_COOLDOWN = CIRCUIT_BREAKER_RECOVERY_TIMEOUT
    FD_WARNING_THRESHOLD = FD_WARNING_PERCENT
    FD_CRITICAL_THRESHOLD = FD_CRITICAL_PERCENT
except ImportError:
    # Fallback defaults matching thresholds.py canonical values
    MEMORY_WARNING_THRESHOLD = 70.0
    MEMORY_CRITICAL_THRESHOLD = 80.0
    DISK_WARNING_THRESHOLD = 70.0   # DISK_SYNC_TARGET_PERCENT
    DISK_CRITICAL_THRESHOLD = 90.0  # DISK_CRITICAL_PERCENT
    CPU_WARNING_THRESHOLD = 70.0
    CPU_CRITICAL_THRESHOLD = 80.0
    RECOVERY_COOLDOWN = 300
    FD_WARNING_THRESHOLD = 80.0
    FD_CRITICAL_THRESHOLD = 90.0
    SOCKET_TIME_WAIT_WARNING = 100
    SOCKET_TIME_WAIT_CRITICAL = 500
    SOCKET_CLOSE_WAIT_WARNING = 20
    SOCKET_CLOSE_WAIT_CRITICAL = 50
    SOCKET_TOTAL_WARNING = 200
    SOCKET_TOTAL_CRITICAL = 500

# Event router for health/recovery events (Phase 10 consolidation)
try:
    from app.coordination.event_router import DataEventType, get_router
    HAS_EVENT_BUS = True
except ImportError:
    HAS_EVENT_BUS = False
    get_router = None


@dataclass
class ComponentHealth:
    """Health status of a single component."""
    name: str
    healthy: bool
    status: str  # "ok", "warning", "error", "unknown"
    message: str = ""
    last_activity: float | None = None  # Unix timestamp
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class HealthSummary:
    """Overall health summary of all components."""
    healthy: bool
    timestamp: str
    components: list[ComponentHealth]
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def component_status(self) -> dict[str, str]:
        return {c.name: c.status for c in self.components}


# =============================================================================
# File Descriptor & Socket Monitoring (December 2025)
# =============================================================================


def check_file_descriptors() -> dict[str, Any]:
    """Check file descriptor usage for the current process.

    Monitors open file handles to prevent "too many open files" crashes.
    Uses psutil for cross-platform compatibility, with /proc fallback on Linux.

    Returns:
        Dict with keys:
            - count: Current open file descriptor count
            - limit: System/process limit (soft limit)
            - hard_limit: Hard limit (cannot exceed)
            - percent_used: Percentage of soft limit used
            - status: "ok", "warning", or "critical"
            - message: Human-readable status message
    """
    try:
        proc = psutil.Process()

        # Get file descriptor count
        # On Unix, use num_fds(); on Windows, use open_files() length
        try:
            fd_count = proc.num_fds()
        except AttributeError:
            # Windows fallback
            fd_count = len(proc.open_files())

        # Get limits - Unix only via resource module
        try:
            import resource
            soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
        except (ImportError, AttributeError):
            # Windows or resource not available - use reasonable defaults
            soft_limit = 1024
            hard_limit = 4096

        # Calculate percentage
        percent_used = (fd_count / soft_limit * 100) if soft_limit > 0 else 0

        # Determine status
        if percent_used >= FD_CRITICAL_THRESHOLD:
            status = "critical"
            message = f"File descriptors critical: {fd_count}/{soft_limit} ({percent_used:.1f}%)"
        elif percent_used >= FD_WARNING_THRESHOLD:
            status = "warning"
            message = f"File descriptors high: {fd_count}/{soft_limit} ({percent_used:.1f}%)"
        else:
            status = "ok"
            message = f"File descriptors: {fd_count}/{soft_limit} ({percent_used:.1f}%)"

        return {
            "count": fd_count,
            "limit": soft_limit,
            "hard_limit": hard_limit,
            "percent_used": percent_used,
            "status": status,
            "message": message,
        }

    except Exception as e:  # noqa: BLE001
        logger.warning(f"Failed to check file descriptors: {e}")
        return {
            "count": -1,
            "limit": -1,
            "hard_limit": -1,
            "percent_used": 0,
            "status": "unknown",
            "message": f"Failed to check file descriptors: {e}",
        }


def _process_connections(proc: Any) -> list[Any]:
    """Read process sockets using psutil 6+ net_connections(), keeping legacy fallback."""
    if hasattr(type(proc), "net_connections") or not hasattr(proc, "connections"):
        return proc.net_connections(kind="all")
    return proc.connections(kind="all")


def check_socket_connections() -> dict[str, Any]:
    """Check socket connection status for the current process.

    Monitors for connection leaks (TIME_WAIT, CLOSE_WAIT buildup) and
    excessive socket usage that could lead to resource exhaustion.

    Returns:
        Dict with keys:
            - total: Total socket connections
            - by_type: Dict of counts by socket type (TCP, UDP)
            - by_status: Dict of counts by connection status
            - issues: List of detected issues
            - status: "ok", "warning", or "critical"
            - message: Human-readable status message
    """
    try:
        proc = psutil.Process()
        connections = _process_connections(proc)

        # Count by type (check AF_UNIX first since Unix sockets also use SOCK_STREAM/SOCK_DGRAM)
        af_unix = getattr(socket, "AF_UNIX", None)
        by_type: dict[str, int] = {"tcp": 0, "udp": 0, "unix": 0, "other": 0}
        for conn in connections:
            family = getattr(conn, "family", None)
            family_name = family.name.lower() if hasattr(family, "name") else ""
            conn_type = conn.type.name.lower() if hasattr(conn.type, "name") else str(conn.type)
            if (af_unix is not None and family == af_unix) or "unix" in family_name or "unix" in conn_type:
                by_type["unix"] += 1
            elif "tcp" in conn_type or conn.type == 1:  # SOCK_STREAM
                by_type["tcp"] += 1
            elif "udp" in conn_type or conn.type == 2:  # SOCK_DGRAM
                by_type["udp"] += 1
            else:
                by_type["other"] += 1

        # Count by status (TCP states)
        by_status: dict[str, int] = {}
        for conn in connections:
            status_name = conn.status if conn.status else "NONE"
            by_status[status_name] = by_status.get(status_name, 0) + 1

        total = len(connections)
        issues: list[str] = []

        # Check for connection leaks
        time_wait = by_status.get("TIME_WAIT", 0)
        close_wait = by_status.get("CLOSE_WAIT", 0)

        # Detect TIME_WAIT buildup (connection churn)
        if time_wait >= SOCKET_TIME_WAIT_CRITICAL:
            issues.append(f"TIME_WAIT critical: {time_wait} connections (likely connection leak)")
        elif time_wait >= SOCKET_TIME_WAIT_WARNING:
            issues.append(f"TIME_WAIT high: {time_wait} connections")

        # Detect CLOSE_WAIT buildup (not closing connections properly)
        if close_wait >= SOCKET_CLOSE_WAIT_CRITICAL:
            issues.append(f"CLOSE_WAIT critical: {close_wait} connections (resource leak)")
        elif close_wait >= SOCKET_CLOSE_WAIT_WARNING:
            issues.append(f"CLOSE_WAIT high: {close_wait} connections")

        # Check total socket count
        if total >= SOCKET_TOTAL_CRITICAL:
            issues.append(f"Total sockets critical: {total}")
        elif total >= SOCKET_TOTAL_WARNING:
            issues.append(f"Total sockets high: {total}")

        # Determine overall status
        critical_issues = [i for i in issues if "critical" in i.lower()]
        if critical_issues:
            status = "critical"
        elif issues:
            status = "warning"
        else:
            status = "ok"

        message = "; ".join(issues) if issues else f"Sockets: {total} (TCP: {by_type['tcp']}, UDP: {by_type['udp']})"

        return {
            "total": total,
            "by_type": by_type,
            "by_status": by_status,
            "issues": issues,
            "status": status,
            "message": message,
        }

    except Exception as e:  # noqa: BLE001
        logger.warning(f"Failed to check socket connections: {e}")
        return {
            "total": -1,
            "by_type": {},
            "by_status": {},
            "issues": [f"Check failed: {e}"],
            "status": "unknown",
            "message": f"Failed to check socket connections: {e}",
        }


def _finite_float(value: Any) -> float | None:
    """Return a finite float or None (rejecting bool, NaN, and Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


class HealthChecker:
    """Checks health of all pipeline components."""

    # Thresholds for health checks
    DATA_SYNC_STALE_THRESHOLD = 3600  # 1 hour
    TRAINING_STALE_THRESHOLD = 14400  # 4 hours
    EVALUATION_STALE_THRESHOLD = 7200  # 2 hours
    COORDINATOR_STALE_THRESHOLD = 86400  # 24 hours

    def __init__(self, merged_db_path: Path | None = None):
        self.elo_db_path = AI_SERVICE_ROOT / "data" / "unified_elo.db"
        # Default to selfplay.db which is the actual merged training database
        self.merged_db_path = merged_db_path or AI_SERVICE_ROOT / "data" / "games" / "selfplay.db"
        self.coordinator_db_path = AI_SERVICE_ROOT / "data" / "coordination" / "task_registry.db"
        self.state_path = AI_SERVICE_ROOT / "logs" / "unified_loop" / "unified_loop_state.json"

    def check_all(self) -> HealthSummary:
        """Run all health checks and return summary."""
        checks = (
            ("data_sync", self.check_data_sync),
            ("training", self.check_training),
            ("evaluation", self.check_evaluation),
            ("coordinator", self.check_coordinator),
            ("coordinator_managers", self.check_coordinators),  # New: coordinator metrics
            ("resources", self.check_resources),
        )
        components: list[ComponentHealth] = []
        for component_name, check_fn in checks:
            try:
                components.append(check_fn())
            except Exception as e:  # noqa: BLE001 - isolate single component failure
                logger.warning("Health check %s failed: %s", component_name, e)
                components.append(
                    ComponentHealth(
                        name=component_name,
                        healthy=False,
                        status="error",
                        message=f"Health check failed: {e}",
                    )
                )

        issues = []
        warnings = []

        for c in components:
            if c.status == "error":
                issues.append(f"[{c.name}] {c.message}")
            elif c.status == "warning":
                warnings.append(f"[{c.name}] {c.message}")

        healthy = len(issues) == 0

        return HealthSummary(
            healthy=healthy,
            timestamp=datetime.now(timezone.utc).isoformat(),
            components=components,
            issues=issues,
            warnings=warnings,
        )

    def check_data_sync(self) -> ComponentHealth:
        """Check data sync daemon health."""
        name = "data_sync"

        # Check if merged database exists and is recent
        if not self.merged_db_path.exists():
            return ComponentHealth(
                name=name,
                healthy=False,
                status="error",
                message="Merged training database not found",
            )

        try:
            mtime = self.merged_db_path.stat().st_mtime
        except FileNotFoundError:
            return ComponentHealth(
                name=name,
                healthy=False,
                status="error",
                message="Merged training database not found",
            )
        except OSError as e:
            return ComponentHealth(
                name=name,
                healthy=False,
                status="error",
                message=f"Failed to stat merged database: {e}",
            )
        age = time.time() - mtime

        if age > self.DATA_SYNC_STALE_THRESHOLD:
            return ComponentHealth(
                name=name,
                healthy=False,
                status="warning",
                message=f"Data sync stale ({age/3600:.1f}h since last update)",
                last_activity=mtime,
                details={"age_seconds": age},
            )

        # Check game count
        try:
            with closing(open_readonly_sqlite(self.merged_db_path, timeout=5)) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM games")
                game_count = cursor.fetchone()[0]

            return ComponentHealth(
                name=name,
                healthy=True,
                status="ok",
                message=f"{game_count} games synced",
                last_activity=mtime,
                details={"game_count": game_count, "age_seconds": age},
            )
        except (sqlite3.Error, OSError, TypeError, ValueError) as e:
            return ComponentHealth(
                name=name,
                healthy=False,
                status="error",
                message=f"Failed to read merged database: {e}",
            )

    def check_training(self) -> ComponentHealth:
        """Check training component health."""
        name = "training"

        # Check for recent training runs
        runs_dir = AI_SERVICE_ROOT / "logs" / "unified_training"
        if not runs_dir.exists():
            return ComponentHealth(
                name=name,
                healthy=True,  # No training yet is OK
                status="ok",
                message="No training runs yet",
            )

        # Find most recent run directory (ignore loose files like .DS_Store)
        runs_with_mtime: list[tuple[float, Path]] = []
        try:
            entries = list(runs_dir.iterdir())
        except OSError as e:
            return ComponentHealth(
                name=name,
                healthy=False,
                status="warning",
                message=f"Failed to scan training runs: {e}",
            )
        for entry in entries:
            try:
                if entry.is_dir():
                    runs_with_mtime.append((entry.stat().st_mtime, entry))
            except OSError:
                continue

        if not runs_with_mtime:
            return ComponentHealth(
                name=name,
                healthy=True,
                status="ok",
                message="No training runs yet",
            )

        mtime, latest_run = max(runs_with_mtime, key=lambda item: item[0])
        age = time.time() - mtime

        # Check for training report
        report_path = latest_run / "training_report.json"
        if report_path.exists():
            import json
            try:
                with open(report_path, encoding="utf-8") as f:
                    report = json.load(f)
                if not isinstance(report, dict):
                    status = "warning"
                    message = f"Last run: {latest_run.name} (report unreadable)"
                else:
                    success = bool(report.get("success", False))
                    status = "ok" if success else "warning"
                    message = f"Last run: {latest_run.name} ({'success' if success else 'failed'})"
            except (json.JSONDecodeError, OSError, ValueError):
                status = "warning"
                message = f"Last run: {latest_run.name} (report unreadable)"
        else:
            status = "warning" if age < 3600 else "ok"  # In progress if recent
            message = f"Last run: {latest_run.name} (in progress or no report)"

        return ComponentHealth(
            name=name,
            healthy=status == "ok",
            status=status,
            message=message,
            last_activity=mtime,
            details={"latest_run": latest_run.name, "age_seconds": age},
        )

    def check_evaluation(self) -> ComponentHealth:
        """Check evaluation/tournament health."""
        name = "evaluation"

        if not self.elo_db_path.exists():
            return ComponentHealth(
                name=name,
                healthy=False,
                status="warning",
                message="Elo database not found",
            )

        try:
            with closing(open_readonly_sqlite(self.elo_db_path, timeout=5)) as conn:
                cursor = conn.cursor()

                # Check for recent matches
                cursor.execute("""
                    SELECT MAX(timestamp) FROM match_history
                """)
                row = cursor.fetchone()

                if row is None or row[0] is None:
                    return ComponentHealth(
                        name=name,
                        healthy=True,
                        status="ok",
                        message="No evaluations yet",
                    )

                # Parse timestamp (naive SQLite CURRENT_TIMESTAMP strings are UTC)
                last_match = row[0]
                last_match_ts: float | None = None
                if isinstance(last_match, str):
                    try:
                        dt = datetime.fromisoformat(last_match.replace("Z", "+00:00"))
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        last_match_ts = dt.timestamp()
                    except ValueError:
                        last_match_ts = None
                elif (
                    isinstance(last_match, (int, float))
                    and not isinstance(last_match, bool)
                    and math.isfinite(float(last_match))
                ):
                    last_match_ts = float(last_match)

                # Count total matches
                cursor.execute("SELECT COUNT(*) FROM match_history")
                match_count = cursor.fetchone()[0]

            if last_match_ts is None or not math.isfinite(last_match_ts):
                return ComponentHealth(
                    name=name,
                    healthy=False,
                    status="warning",
                    message=f"Evaluation timestamp invalid ({last_match!r})",
                    details={"match_count": match_count},
                )

            age = time.time() - last_match_ts

            if age > self.EVALUATION_STALE_THRESHOLD:
                return ComponentHealth(
                    name=name,
                    healthy=False,
                    status="warning",
                    message=f"Evaluation stale ({age/3600:.1f}h since last match)",
                    last_activity=last_match_ts,
                    details={"match_count": match_count, "age_seconds": age},
                )

            return ComponentHealth(
                name=name,
                healthy=True,
                status="ok",
                message=f"{match_count} matches recorded",
                last_activity=last_match_ts,
                details={"match_count": match_count, "age_seconds": age},
            )

        except (sqlite3.Error, OSError, TypeError, ValueError) as e:
            return ComponentHealth(
                name=name,
                healthy=False,
                status="error",
                message=f"Failed to read Elo database: {e}",
            )

    def check_coordinator(self) -> ComponentHealth:
        """Check cluster coordinator health."""
        name = "coordinator"

        if not self.coordinator_db_path.exists():
            return ComponentHealth(
                name=name,
                healthy=True,
                status="ok",
                message="No coordination database (standalone mode)",
            )

        try:
            with closing(open_readonly_sqlite(self.coordinator_db_path, timeout=5)) as conn:
                cursor = conn.cursor()

                # Check for active tasks
                cursor.execute("SELECT COUNT(*) FROM tasks")
                task_count = cursor.fetchone()[0]

                # Check for stale tasks
                cursor.execute("""
                    SELECT COUNT(*) FROM tasks
                    WHERE last_heartbeat < datetime('now', '-1 hour')
                """)
                stale_count = cursor.fetchone()[0]

            if stale_count > 0:
                return ComponentHealth(
                    name=name,
                    healthy=False,
                    status="warning",
                    message=f"{stale_count} stale tasks detected",
                    details={"task_count": task_count, "stale_count": stale_count},
                )

            return ComponentHealth(
                name=name,
                healthy=True,
                status="ok",
                message=f"{task_count} active tasks",
                details={"task_count": task_count},
            )

        except (sqlite3.Error, OSError, TypeError, ValueError) as e:
            return ComponentHealth(
                name=name,
                healthy=False,
                status="error",
                message=f"Failed to read coordinator database: {e}",
            )

    def check_coordinators(self) -> ComponentHealth:
        """Check coordinator manager health via metrics collection.

        This collects metrics from RecoveryManager, BandwidthManager, and
        SyncCoordinator, updating Prometheus metrics and returning health status.
        """
        name = "coordinator_managers"

        if not HAS_COORDINATOR_METRICS or collect_all_coordinator_metrics_sync is None:
            return ComponentHealth(
                name=name,
                healthy=True,
                status="ok",
                message="Coordinator metrics not available (optional)",
            )

        try:
            # Collect metrics from all coordinators (sync version for health checks)
            metrics = collect_all_coordinator_metrics_sync()
            coordinators = metrics.get("coordinators", {}) if isinstance(metrics, dict) else {}
            if not isinstance(coordinators, dict):
                coordinators = {}

            if not coordinators:
                return ComponentHealth(
                    name=name,
                    healthy=True,
                    status="ok",
                    message="No coordinators active (standalone mode)",
                )

            # Check status of each coordinator
            error_coordinators = []
            degraded_coordinators = []
            running_coordinators = []

            for coord_name, stats in coordinators.items():
                status = stats.get("status", "unknown") if isinstance(stats, dict) else "unknown"
                if status == "error":
                    error_coordinators.append(coord_name)
                elif status in ("warning", "degraded", "unhealthy"):
                    degraded_coordinators.append(coord_name)
                elif status in ("running", "ready"):
                    running_coordinators.append(coord_name)

            details = {
                "coordinators": list(coordinators.keys()),
                "running": running_coordinators,
                "degraded": degraded_coordinators,
                "errors": error_coordinators,
            }

            if error_coordinators:
                return ComponentHealth(
                    name=name,
                    healthy=False,
                    status="error",
                    message=f"Coordinators in error: {', '.join(error_coordinators)}",
                    details=details,
                )

            if degraded_coordinators:
                return ComponentHealth(
                    name=name,
                    healthy=False,
                    status="warning",
                    message=f"Coordinators degraded: {', '.join(degraded_coordinators)}",
                    details=details,
                )

            if running_coordinators:
                return ComponentHealth(
                    name=name,
                    healthy=True,
                    status="ok",
                    message=f"{len(running_coordinators)} coordinators running",
                    details=details,
                )

            return ComponentHealth(
                name=name,
                healthy=True,
                status="ok",
                message=f"{len(coordinators)} coordinators tracked",
                details=details,
            )

        except Exception as e:  # noqa: BLE001
            return ComponentHealth(
                name=name,
                healthy=False,
                status="warning",
                message=f"Failed to collect coordinator metrics: {e}",
            )

    def check_resources(self) -> ComponentHealth:
        """Check system resource health.

        Uses thresholds aligned with 80% max utilization policy (70% for disk).
        Now includes file descriptor and socket monitoring for P2P stability.
        """
        name = "resources"

        try:
            mem = psutil.virtual_memory()
            disk = psutil.disk_usage(str(AI_SERVICE_ROOT))
            cpu_percent = psutil.cpu_percent(interval=0.1)

            issues = []

            mem_percent = _finite_float(mem.percent)
            disk_percent = _finite_float(disk.percent)
            cpu_pct = _finite_float(cpu_percent)
            mem_avail = _finite_float(mem.available)
            disk_free = _finite_float(disk.free)

            # Memory thresholds - 80% max (flag non-finite readings explicitly)
            if mem_percent is None:
                issues.append(f"Memory invalid reading: {mem.percent!r}")
            elif mem_percent > MEMORY_CRITICAL_THRESHOLD:
                issues.append(f"Memory critical: {mem_percent:.1f}%")
            elif mem_percent > MEMORY_WARNING_THRESHOLD:
                issues.append(f"Memory high: {mem_percent:.1f}%")

            # Disk thresholds - 70% max (tighter because cleanup takes time)
            if disk_percent is None:
                issues.append(f"Disk invalid reading: {disk.percent!r}")
            elif disk_percent > DISK_CRITICAL_THRESHOLD:
                issues.append(f"Disk critical: {disk_percent:.1f}%")
            elif disk_percent > DISK_WARNING_THRESHOLD:
                issues.append(f"Disk high: {disk_percent:.1f}%")

            # CPU thresholds - 80% max
            if cpu_pct is None:
                issues.append(f"CPU invalid reading: {cpu_percent!r}")
            elif cpu_pct > CPU_CRITICAL_THRESHOLD:
                issues.append(f"CPU critical: {cpu_pct:.1f}%")
            elif cpu_pct > CPU_WARNING_THRESHOLD:
                issues.append(f"CPU high: {cpu_pct:.1f}%")

            # File descriptor check - prevents "too many open files" crash
            fd_check = check_file_descriptors()
            if fd_check["status"] in ("critical", "warning", "unknown"):
                issues.append(fd_check["message"])

            # Socket connection check - detects connection leaks
            socket_check = check_socket_connections()
            if socket_check["status"] in ("critical", "warning", "unknown"):
                if socket_check.get("issues"):
                    issues.extend(socket_check["issues"])
                elif socket_check.get("message"):
                    issues.append(socket_check["message"])

            details = {
                "memory_percent": mem_percent,
                "memory_available_gb": mem_avail / (1024**3) if mem_avail is not None else None,
                "disk_percent": disk_percent,
                "disk_free_gb": disk_free / (1024**3) if disk_free is not None else None,
                "cpu_percent": cpu_pct,
                "file_descriptors": fd_check,
                "sockets": socket_check,
            }

            if issues:
                # Determine severity: critical issues = error, warnings only = warning
                has_critical = any("critical" in i.lower() for i in issues)
                return ComponentHealth(
                    name=name,
                    healthy=False,
                    status="error" if has_critical else "warning",
                    message="; ".join(issues),
                    details=details,
                )

            return ComponentHealth(
                name=name,
                healthy=True,
                status="ok",
                message=f"Memory: {mem.percent:.0f}%, Disk: {disk.percent:.0f}%, CPU: {cpu_percent:.0f}%, FDs: {fd_check['count']}/{fd_check['limit']}",
                details=details,
            )

        except Exception as e:  # noqa: BLE001
            return ComponentHealth(
                name=name,
                healthy=False,
                status="error",
                message=f"Failed to check resources: {e}",
            )

    def check_file_resources(self) -> ComponentHealth:
        """Check file descriptor and socket resources specifically.

        Dedicated check for resource exhaustion monitoring, useful for
        P2P processes that maintain many connections.

        Returns:
            ComponentHealth with file descriptor and socket status
        """
        name = "file_resources"

        try:
            fd_check = check_file_descriptors()
            socket_check = check_socket_connections()

            issues = []

            # Aggregate issues from both checks
            if fd_check["status"] in ("warning", "critical", "unknown"):
                issues.append(fd_check["message"])

            if socket_check["issues"]:
                issues.extend(socket_check["issues"])
            elif socket_check["status"] == "unknown" and socket_check.get("message"):
                issues.append(socket_check["message"])

            # Determine overall status
            if fd_check["status"] == "critical" or socket_check["status"] == "critical":
                status = "error"
                healthy = False
            elif fd_check["status"] == "warning" or socket_check["status"] == "warning":
                status = "warning"
                healthy = False
            elif fd_check["status"] == "unknown" or socket_check["status"] == "unknown":
                status = "unknown"
                healthy = False
            else:
                status = "ok"
                healthy = True

            details = {
                "file_descriptors": fd_check,
                "sockets": socket_check,
            }

            if issues:
                return ComponentHealth(
                    name=name,
                    healthy=healthy,
                    status=status,
                    message="; ".join(issues),
                    details=details,
                )

            fd_msg = f"FDs: {fd_check['count']}/{fd_check['limit']} ({fd_check['percent_used']:.1f}%)"
            socket_msg = f"Sockets: {socket_check['total']} (TCP: {socket_check['by_type'].get('tcp', 0)})"
            return ComponentHealth(
                name=name,
                healthy=True,
                status="ok",
                message=f"{fd_msg}, {socket_msg}",
                details=details,
            )

        except Exception as e:  # noqa: BLE001
            return ComponentHealth(
                name=name,
                healthy=False,
                status="error",
                message=f"Failed to check file resources: {e}",
            )


def get_health_summary() -> HealthSummary:
    """Convenience function to get health summary."""
    checker = HealthChecker()
    return checker.check_all()


def format_health_report(summary: HealthSummary) -> str:
    """Format health summary as human-readable report."""
    lines = []
    lines.append("=" * 60)
    lines.append("HEALTH CHECK REPORT")
    lines.append(f"Timestamp: {summary.timestamp}")
    lines.append(f"Overall: {'HEALTHY' if summary.healthy else 'UNHEALTHY'}")
    lines.append("=" * 60)

    for component in summary.components:
        status_icon = {
            "ok": "✓",
            "warning": "⚠",
            "error": "✗",
            "unknown": "?",
        }.get(component.status, "?")

        lines.append(f"\n[{status_icon}] {component.name.upper()}")
        lines.append(f"    Status: {component.status}")
        lines.append(f"    Message: {component.message}")
        if component.last_activity is not None and math.isfinite(component.last_activity):
            age = max(0.0, time.time() - component.last_activity)
            lines.append(f"    Last activity: {age/60:.0f} minutes ago")

    if summary.issues:
        lines.append("\n" + "-" * 60)
        lines.append("ISSUES:")
        for issue in summary.issues:
            lines.append(f"  - {issue}")

    if summary.warnings:
        lines.append("\n" + "-" * 60)
        lines.append("WARNINGS:")
        for warning in summary.warnings:
            lines.append(f"  - {warning}")

    lines.append("\n" + "=" * 60)
    return "\n".join(lines)


class HealthRecoveryIntegration:
    """
    Integrates health checks with automatic recovery.

    When health checks detect issues:
    - Stale jobs → attempt job recovery
    - Unhealthy nodes → attempt node recovery
    - Persistent failures → escalate to human operators

    Usage:
        from app.distributed.health_checks import HealthRecoveryIntegration

        integration = HealthRecoveryIntegration(recovery_manager)
        integration.start_monitoring(check_interval=60)
    """

    def __init__(
        self,
        recovery_manager=None,
        notifier=None,
        auto_recover: bool = True,
        check_interval: int = 60,
    ):
        """
        Initialize health-recovery integration.

        Args:
            recovery_manager: RecoveryManager instance for triggering recovery
            notifier: Optional notifier for alerts
            auto_recover: Whether to automatically trigger recovery
            check_interval: Seconds between health checks
        """
        if (
            isinstance(check_interval, bool)
            or not isinstance(check_interval, (int, float))
            or not math.isfinite(check_interval)
            or check_interval <= 0
        ):
            raise ValueError(f"check_interval must be finite and > 0, got {check_interval!r}")
        self.recovery_manager = recovery_manager
        self.notifier = notifier
        self.auto_recover = auto_recover
        self.check_interval = check_interval
        self.checker = HealthChecker()
        self._running = False
        self._consecutive_failures: dict[str, int] = {}
        self._last_recovery_attempt: dict[str, float] = {}
        self._recovery_cooldown = RECOVERY_COOLDOWN  # From thresholds.py

    async def check_and_recover(self) -> HealthSummary:
        """
        Run health check and trigger recovery if needed.

        Returns:
            HealthSummary from the check
        """
        summary = self.checker.check_all()

        unhealthy_components = [
            c for c in summary.components if c.status in ("error", "warning")
        ]

        if summary.healthy and not unhealthy_components:
            # Reset failure counters when all components are healthy without warnings
            self._consecutive_failures.clear()
            return summary

        # Reset counters for components that have recovered
        for component in summary.components:
            if component.status == "ok":
                self._consecutive_failures.pop(component.name, None)

        # Process each unhealthy/warning component
        for component in unhealthy_components:
            await self._handle_unhealthy_component(component)

        return summary

    async def _handle_unhealthy_component(self, component: ComponentHealth) -> None:
        """Handle an unhealthy component."""
        component_name = component.name

        # Track consecutive failures
        self._consecutive_failures[component_name] = \
            self._consecutive_failures.get(component_name, 0) + 1

        failures = self._consecutive_failures[component_name]
        logger.warning(
            f"[Health→Recovery] {component_name} unhealthy "
            f"(consecutive={failures}): {component.message}"
        )

        # Check recovery cooldown
        last_attempt = self._last_recovery_attempt.get(component_name, 0)
        if time.time() - last_attempt < self._recovery_cooldown:
            logger.debug(f"[Health→Recovery] {component_name} in recovery cooldown")
            return

        # Trigger recovery/escalation based on component and failure count
        if self.auto_recover and (self.recovery_manager is not None or self.notifier is not None):
            await self._trigger_recovery(component, failures)

    async def _trigger_recovery(
        self,
        component: ComponentHealth,
        failure_count: int
    ) -> None:
        """Trigger appropriate recovery action."""
        component_name = component.name
        recovery_action = None
        recovery_success = False

        # Determine whether any concrete recovery/notification action applies
        # before burning cooldown or emitting RECOVERY_INITIATED.
        details = component.details or {}
        should_act = (
            (component_name == "coordinator" and failure_count >= 2 and details.get("stale_count", 0) > 0)
            or (component_name == "data_sync" and failure_count >= 3)
            or component_name == "resources"
            or failure_count >= 5
        )
        if not should_act:
            return

        self._last_recovery_attempt[component_name] = time.time()

        try:
            # Emit RECOVERY_INITIATED event
            await self._emit_recovery_event(
                DataEventType.RECOVERY_INITIATED if HAS_EVENT_BUS else None,
                component_name, failure_count, component.message
            )

            if component_name == "coordinator" and failure_count >= 2:
                # Stale tasks - try to recover stuck jobs
                stale_count = details.get("stale_count", 0)
                if stale_count > 0:
                    logger.info(f"[Health→Recovery] Attempting to recover {stale_count} stale jobs")
                    recovery_action = "cleanup_stale_jobs"
                    if self.recovery_manager and hasattr(self.recovery_manager, "cleanup_stale_jobs"):
                        await self.recovery_manager.cleanup_stale_jobs()
                        recovery_success = True

            elif component_name == "data_sync" and failure_count >= 3:
                # Data sync stale - restart sync daemon
                logger.info("[Health→Recovery] Data sync stale, triggering sync restart")
                recovery_action = "restart_data_sync"
                if self.recovery_manager and hasattr(self.recovery_manager, "restart_data_sync"):
                    await self.recovery_manager.restart_data_sync()
                    recovery_success = True

            elif component_name == "resources":
                # Resource issues - log for manual intervention
                logger.warning(f"[Health→Recovery] Resource issue: {component.message}")
                if self.notifier and failure_count >= 5:
                    recovery_action = "notify_resource_issue"
                    await self._notify_resource_issue(component)
                    recovery_success = True

                # Emit RESOURCE_CONSTRAINT event
                await self._emit_recovery_event(
                    DataEventType.RESOURCE_CONSTRAINT if HAS_EVENT_BUS else None,
                    component_name,
                    failure_count,
                    component.message,
                    details=component.details,
                )

            elif failure_count >= 5:
                # Persistent failures - escalate
                logger.error(
                    f"[Health→Recovery] Persistent failures for {component_name}, "
                    f"escalating to human operator"
                )
                recovery_action = "escalate_to_human"
                if self.notifier:
                    await self._notify_escalation(component, failure_count)
                    recovery_success = True

            # Emit RECOVERY_COMPLETED or RECOVERY_FAILED
            if recovery_action and HAS_EVENT_BUS:
                event_type = (
                    DataEventType.RECOVERY_COMPLETED if recovery_success
                    else DataEventType.RECOVERY_FAILED
                )
                await self._emit_recovery_event(
                    event_type, component_name, failure_count,
                    f"Recovery action: {recovery_action}",
                    action=recovery_action, success=recovery_success
                )

        except Exception as e:  # noqa: BLE001
            logger.error(f"[Health→Recovery] Recovery failed for {component_name}: {e}")
            # Emit RECOVERY_FAILED event
            if HAS_EVENT_BUS:
                await self._emit_recovery_event(
                    DataEventType.RECOVERY_FAILED,
                    component_name, failure_count, str(e)
                )

    async def _emit_recovery_event(
        self,
        event_type,
        component: str,
        failure_count: int,
        message: str,
        **kwargs
    ) -> None:
        """Emit a recovery-related event."""
        if not HAS_EVENT_BUS or event_type is None:
            return

        event_router = get_router()
        await event_router.publish(
            event_type,
            payload={
                "component": component,
                "failure_count": failure_count,
                "message": message,
                **kwargs,
            },
            source="health_recovery_integration",
        )

    async def _notify_resource_issue(self, component: ComponentHealth) -> None:
        """Notify about resource issues."""
        if self.notifier and hasattr(self.notifier, 'send_alert'):
            await self.notifier.send_alert(
                level="warning",
                title="Resource Issue Detected",
                message=component.message,
                details=component.details
            )

    async def _notify_escalation(
        self,
        component: ComponentHealth,
        failure_count: int
    ) -> None:
        """Notify about escalation to human operator."""
        if self.notifier and hasattr(self.notifier, 'send_alert'):
            await self.notifier.send_alert(
                level="critical",
                title=f"Persistent Failure: {component.name}",
                message=f"Component has failed {failure_count} consecutive times. "
                        f"Manual intervention may be required.",
                details={
                    **(component.details or {}),
                    "component": component.name,
                    "status": component.status,
                    "message": component.message,
                    "failure_count": failure_count,
                }
            )

    async def start_monitoring(self) -> None:
        """Start background health monitoring loop."""
        import asyncio

        self._running = True
        logger.info(
            f"[Health→Recovery] Starting health monitoring "
            f"(interval={self.check_interval}s, auto_recover={self.auto_recover})"
        )

        try:
            while self._running:
                try:
                    summary = await self.check_and_recover()
                    if not summary.healthy:
                        logger.info(
                            f"[Health→Recovery] Check complete: "
                            f"{len(summary.issues)} issues, {len(summary.warnings)} warnings"
                        )
                except Exception as e:  # noqa: BLE001
                    logger.error(f"[Health→Recovery] Health check error: {e}")

                await asyncio.sleep(self.check_interval)
        finally:
            self._running = False

    def stop_monitoring(self) -> None:
        """Stop background health monitoring."""
        self._running = False
        logger.info("[Health→Recovery] Health monitoring stopped")

    def get_status(self) -> dict[str, Any]:
        """Get integration status."""
        return {
            "running": self._running,
            "auto_recover": self.auto_recover,
            "check_interval": self.check_interval,
            "consecutive_failures": dict(self._consecutive_failures),
            "recovery_cooldown": self._recovery_cooldown,
        }


def integrate_health_with_recovery(
    recovery_manager=None,
    notifier=None,
    auto_recover: bool = True,
) -> HealthRecoveryIntegration:
    """
    Create health-recovery integration.

    Usage:
        from app.distributed.health_checks import integrate_health_with_recovery

        integration = integrate_health_with_recovery(
            recovery_manager=recovery_manager,
            notifier=slack_notifier,
            auto_recover=True
        )

        # Start monitoring (in async context)
        await integration.start_monitoring()

    Args:
        recovery_manager: RecoveryManager for triggering recovery
        notifier: Optional notification service
        auto_recover: Whether to automatically trigger recovery

    Returns:
        Configured HealthRecoveryIntegration
    """
    integration = HealthRecoveryIntegration(
        recovery_manager=recovery_manager,
        notifier=notifier,
        auto_recover=auto_recover
    )
    logger.info("[Health→Recovery] Integration created")
    return integration


if __name__ == "__main__":
    summary = get_health_summary()
    print(format_health_report(summary))
