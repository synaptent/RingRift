"""Cluster Health Checks.

Consolidates cluster_health_check.py, cluster_health_monitor.py, etc.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from scripts.p2p.cluster_config import get_cluster_config

from .dashboard import NodeStatus, get_cluster_status


class MonitorHealthStatus(Enum):
    """Health check result status.

    Note: This is script-local for the monitor module.
    For canonical health states, use app.core.health.HealthState.
    """
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


@dataclass
class HealthCheckResult:
    """Result of a health check."""
    status: MonitorHealthStatus
    message: str
    details: str | None = None


@dataclass
class ClusterHealth:
    """Overall cluster health assessment."""
    status: MonitorHealthStatus
    checks: list[HealthCheckResult]
    summary: str


def check_node_health(node: NodeStatus) -> HealthCheckResult:
    """Check health of a single node."""
    config = get_cluster_config()
    thresholds = config.alerts

    if not node.online:
        return HealthCheckResult(
            status=MonitorHealthStatus.CRITICAL,
            message=f"{node.node_id} is offline",
        )

    issues = []

    # Check disk
    if node.disk_percent >= thresholds.disk_usage_critical:
        issues.append(f"disk critical ({node.disk_percent:.0f}%)")
    elif node.disk_percent >= thresholds.disk_usage_warn:
        issues.append(f"disk warning ({node.disk_percent:.0f}%)")

    # Check memory
    if node.memory_percent >= thresholds.memory_warn:
        issues.append(f"memory high ({node.memory_percent:.0f}%)")

    # Check GPU with active jobs
    if node.selfplay_jobs > 0 or node.training_jobs > 0:
        if node.gpu_percent <= thresholds.gpu_util_critical:
            issues.append(f"GPU idle with active jobs ({node.gpu_percent:.0f}%)")
        elif node.gpu_percent <= thresholds.gpu_util_low:
            issues.append(f"GPU low with active jobs ({node.gpu_percent:.0f}%)")

    if not issues:
        return HealthCheckResult(
            status=MonitorHealthStatus.HEALTHY,
            message=f"{node.node_id} healthy",
        )

    # Determine severity
    critical_keywords = ["critical", "offline", "GPU idle"]
    is_critical = any(kw in " ".join(issues) for kw in critical_keywords)

    return HealthCheckResult(
        status=MonitorHealthStatus.CRITICAL if is_critical else MonitorHealthStatus.DEGRADED,
        message=f"{node.node_id}: {', '.join(issues)}",
    )


def check_cluster_health(entry_point: str = "localhost:8770") -> ClusterHealth:
    """Check health of entire cluster.

    Args:
        entry_point: Host:port of any P2P orchestrator node.

    Returns:
        ClusterHealth with detailed assessment.
    """
    cluster = get_cluster_status(entry_point)

    if cluster.total_nodes == 0:
        return ClusterHealth(
            status=MonitorHealthStatus.UNKNOWN,
            checks=[],
            summary="Cannot reach cluster",
        )

    checks = []

    # Check each node
    for node in cluster.nodes:
        checks.append(check_node_health(node))

    # Check cluster-level issues
    if cluster.online_nodes == 0:
        checks.append(HealthCheckResult(
            status=MonitorHealthStatus.CRITICAL,
            message="No nodes online",
        ))
    elif cluster.online_nodes < cluster.total_nodes * 0.5:
        checks.append(HealthCheckResult(
            status=MonitorHealthStatus.CRITICAL,
            message=f"Less than 50% nodes online ({cluster.online_nodes}/{cluster.total_nodes})",
        ))

    if not cluster.leader:
        checks.append(HealthCheckResult(
            status=MonitorHealthStatus.DEGRADED,
            message="No cluster leader elected",
        ))

    if cluster.avg_gpu_util < 20 and cluster.total_selfplay_jobs > 0:
        checks.append(HealthCheckResult(
            status=MonitorHealthStatus.DEGRADED,
            message=f"Low average GPU utilization ({cluster.avg_gpu_util:.0f}%) with active jobs",
        ))

    # Determine overall status
    has_critical = any(c.status == MonitorHealthStatus.CRITICAL for c in checks)
    has_degraded = any(c.status == MonitorHealthStatus.DEGRADED for c in checks)

    if has_critical:
        overall_status = MonitorHealthStatus.CRITICAL
    elif has_degraded:
        overall_status = MonitorHealthStatus.DEGRADED
    else:
        overall_status = MonitorHealthStatus.HEALTHY

    # Generate summary
    critical_count = sum(1 for c in checks if c.status == MonitorHealthStatus.CRITICAL)
    degraded_count = sum(1 for c in checks if c.status == MonitorHealthStatus.DEGRADED)
    healthy_count = sum(1 for c in checks if c.status == MonitorHealthStatus.HEALTHY)

    summary = f"{healthy_count} healthy, {degraded_count} degraded, {critical_count} critical"

    return ClusterHealth(
        status=overall_status,
        checks=checks,
        summary=summary,
    )


def print_health_report(health: ClusterHealth) -> None:
    """Print health report in readable format."""
    status_icon = {
        MonitorHealthStatus.HEALTHY: "[OK]",
        MonitorHealthStatus.DEGRADED: "[WARN]",
        MonitorHealthStatus.CRITICAL: "[CRIT]",
        MonitorHealthStatus.UNKNOWN: "[???]",
    }

    print(f"\n{'='*60}")
    print(f"  CLUSTER HEALTH: {status_icon[health.status]} {health.status.value.upper()}")
    print(f"{'='*60}")
    print(f"  Summary: {health.summary}")
    print(f"{'='*60}\n")

    # Group by status
    for status in [MonitorHealthStatus.CRITICAL, MonitorHealthStatus.DEGRADED, MonitorHealthStatus.HEALTHY]:
        checks = [c for c in health.checks if c.status == status]
        if checks:
            print(f"{status.value.upper()}:")
            for check in checks:
                print(f"  {status_icon[check.status]} {check.message}")
            print()


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Cluster Health Check")
    parser.add_argument("--host", default="localhost", help="P2P orchestrator host")
    parser.add_argument("--port", type=int, default=8770, help="P2P orchestrator port")
    parser.add_argument("--exit-code", action="store_true",
                        help="Exit with 0 healthy, 1 degraded, 2 critical, 3 unknown (no answer from the cluster)")
    args = parser.parse_args()

    entry = f"{args.host}:{args.port}"
    health = check_cluster_health(entry)

    print_health_report(health)

    if args.exit_code:
        exit({
            MonitorHealthStatus.HEALTHY: 0,
            MonitorHealthStatus.DEGRADED: 1,
            MonitorHealthStatus.CRITICAL: 2,
            MonitorHealthStatus.UNKNOWN: 3,
        }[health.status])


if __name__ == "__main__":
    main()
