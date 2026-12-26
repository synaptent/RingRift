"""Unified Cluster Monitoring Module.

This module consolidates the 24+ monitoring scripts into a single cohesive system.
It provides:
- CLI dashboard for quick cluster status
- Health checks for all nodes
- Metrics collection

Usage:
    # CLI dashboard
    python -m scripts.monitor status
    python -m scripts.monitor health
    python -m scripts.monitor metrics

    # Programmatic usage
    from scripts.monitor import get_cluster_status, check_cluster_health
"""

from .dashboard import (
    get_cluster_status,
    print_cluster_status,
    get_node_status,
)
from .health import (
    check_cluster_health,
    check_node_health,
    MonitorHealthStatus,
)

__all__ = [
    "MonitorHealthStatus",
    "check_cluster_health",
    "check_node_health",
    "get_cluster_status",
    "get_node_status",
    "print_cluster_status",
]
