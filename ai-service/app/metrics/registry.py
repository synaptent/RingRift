"""Unified metrics registry for safe metric creation.

This module consolidates the _safe_metric() pattern that was previously
duplicated across:
- app/metrics/orchestrator.py
- app/metrics/coordinator.py
- app/training/train.py
- app/ai/decision_log.py

Usage:
    from app.metrics.registry import safe_metric
    from prometheus_client import Counter, Gauge, Histogram

    MY_COUNTER = safe_metric(
        Counter,
        'my_counter_total',
        'Description of my counter',
        labelnames=['label1', 'label2'],
    )

The safe_metric function prevents duplicate metric registration errors
by returning existing metrics if they've already been registered.

December 2025: Centralized metric registration.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, TypeVar

from prometheus_client import (
    REGISTRY,
    Counter,
    Enum,
    Gauge,
    Histogram,
    Info,
    Summary,
)

logger = logging.getLogger(__name__)

# Type var for metric classes
M = TypeVar('M', Counter, Gauge, Histogram, Summary, Info, Enum)

# Thread-safe lock for metric registration
_registry_lock = threading.RLock()

# Track metrics we've registered for debugging
_registered_metrics: dict[str, str] = {}  # name -> type


def _resolve_metric_name(
    metric_class: type[Any],
    name: str,
    *,
    namespace: str = "",
    subsystem: str = "",
    unit: str = "",
) -> str:
    """Compute the full collector name prometheus_client registers in a registry."""
    full_name = ""
    if namespace:
        full_name += f"{namespace}_"
    if subsystem:
        full_name += f"{subsystem}_"
    full_name += name
    if getattr(metric_class, "_type", "") == "counter" and full_name.endswith("_total"):
        full_name = full_name[:-6]
    if unit and not full_name.endswith(f"_{unit}"):
        full_name = f"{full_name}_{unit}"
    return full_name


def _candidate_collector_names(
    metric_class: type[Any],
    full_name: str,
    raw_name: str,
    *,
    has_affixes: bool,
) -> tuple[str, ...]:
    """Return registry keys this metric would occupy in prometheus_client."""
    metric_type = getattr(metric_class, "_type", "")
    candidates = [full_name]
    if metric_type == "counter":
        candidates.extend((f"{full_name}_total", f"{full_name}_created"))
    elif metric_type == "histogram":
        candidates.extend(
            (
                f"{full_name}_bucket",
                f"{full_name}_count",
                f"{full_name}_sum",
                f"{full_name}_created",
            )
        )
    elif metric_type == "summary":
        candidates.extend(
            (f"{full_name}_count", f"{full_name}_sum", f"{full_name}_created")
        )
    elif metric_type == "info":
        candidates.append(f"{full_name}_info")
    if not has_affixes and raw_name not in candidates:
        candidates.append(raw_name)
    return tuple(candidates)


def safe_metric(
    metric_class: type[M],
    name: str,
    doc: str,
    **kwargs: Any,
) -> M:
    """Create a metric or return existing one to avoid duplicate registration.

    This function is thread-safe and handles the common pattern of checking
    if a metric is already registered before creating a new one.

    Args:
        metric_class: The prometheus_client metric class (Counter, Gauge, etc.)
        name: The metric name (must be unique)
        doc: The metric documentation string
        **kwargs: Additional arguments passed to the metric constructor
            (e.g., labelnames, buckets for Histogram)

    Returns:
        The metric instance (either newly created or existing)

    Raises:
        TypeError: If a metric with a conflicting name is already registered
            as a different metric class.
        ValueError: If the requested name collides with a derived timeseries
            of a different metric of the same class.

    Example:
        >>> from prometheus_client import Counter
        >>> counter = safe_metric(Counter, 'my_counter_total', 'My counter')
        >>> counter.inc()
    """
    target_registry = kwargs.get("registry", REGISTRY)
    if target_registry is None:
        return metric_class(name, doc, **kwargs)

    namespace = kwargs.get("namespace") or ""
    subsystem = kwargs.get("subsystem") or ""
    unit = kwargs.get("unit") or ""
    has_affixes = bool(namespace or subsystem or unit)
    full_name = _resolve_metric_name(
        metric_class,
        name,
        namespace=namespace,
        subsystem=subsystem,
        unit=unit,
    )

    with _registry_lock:
        collectors = target_registry._names_to_collectors
        for candidate in _candidate_collector_names(
            metric_class,
            full_name,
            name,
            has_affixes=has_affixes,
        ):
            if candidate not in collectors:
                continue
            existing = collectors[candidate]
            if not isinstance(existing, metric_class):
                raise TypeError(
                    f"Metric {full_name!r} is already registered as "
                    f"{type(existing).__name__}, not {metric_class.__name__}"
                )
            existing_name = getattr(existing, "_name", None)
            if isinstance(existing_name, str) and existing_name != full_name:
                raise ValueError(
                    f"Metric {full_name!r} collides with existing "
                    f"{type(existing).__name__} {existing_name!r}"
                )
            return existing

        # Create new metric
        metric = metric_class(name, doc, **kwargs)
        if target_registry is REGISTRY:
            tracked_name = full_name if has_affixes else name
            _registered_metrics[tracked_name] = metric_class.__name__
        return metric


def get_metric(name: str, *, registry: Any = REGISTRY) -> Any | None:
    """Get an existing metric by name.

    Args:
        name: The metric name
        registry: Prometheus CollectorRegistry to inspect (default: global REGISTRY)

    Returns:
        The metric instance or None if not found
    """
    with _registry_lock:
        return registry._names_to_collectors.get(name)


def is_metric_registered(name: str, *, registry: Any = REGISTRY) -> bool:
    """Check if a metric is already registered.

    Args:
        name: The metric name
        registry: Prometheus CollectorRegistry to inspect (default: global REGISTRY)

    Returns:
        True if the metric exists, False otherwise
    """
    with _registry_lock:
        return name in registry._names_to_collectors


def list_registered_metrics() -> dict[str, str]:
    """List all metrics registered through safe_metric.

    Returns:
        Dict mapping metric names to their types
    """
    with _registry_lock:
        return dict(_registered_metrics)


def get_all_prometheus_metrics(*, registry: Any = REGISTRY) -> dict[str, Any]:
    """Get all metrics from the Prometheus registry.

    Returns:
        Dict mapping metric names to metric instances
    """
    with _registry_lock:
        return dict(registry._names_to_collectors)


# Convenience aliases for common metric types
def safe_counter(name: str, doc: str, **kwargs: Any) -> Counter:
    """Create a safe Counter metric."""
    return safe_metric(Counter, name, doc, **kwargs)


def safe_gauge(name: str, doc: str, **kwargs: Any) -> Gauge:
    """Create a safe Gauge metric."""
    return safe_metric(Gauge, name, doc, **kwargs)


def safe_histogram(name: str, doc: str, **kwargs: Any) -> Histogram:
    """Create a safe Histogram metric."""
    return safe_metric(Histogram, name, doc, **kwargs)


def safe_summary(name: str, doc: str, **kwargs: Any) -> Summary:
    """Create a safe Summary metric."""
    return safe_metric(Summary, name, doc, **kwargs)


# For backwards compatibility, also export as _safe_metric
_safe_metric = safe_metric


__all__ = [
    '_safe_metric',  # Backwards compatibility
    'get_all_prometheus_metrics',
    # Introspection
    'get_metric',
    'is_metric_registered',
    'list_registered_metrics',
    # Type-specific helpers
    'safe_counter',
    'safe_gauge',
    'safe_histogram',
    # Main function
    'safe_metric',
    'safe_summary',
]
